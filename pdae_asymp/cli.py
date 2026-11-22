"""Command-line interface for PDE-Modelica + native parametric STEP transclusion."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import sympy as sp

from .geometry import GeometryError, StepGeometry
from .parser import ParseError, parse_modelica_file
from .solver import AsymptoticPdeSolve, SolveConfig, SolveResult
from .step_parser import StepParseError


def _parse_kv_or_list(
    raw: str | None,
    domain_names: list[str],
    value_parser,
    flag_name: str,
) -> dict[str, object]:
    if not raw:
        return {}
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return {}
    if all("=" in p for p in parts):
        out = {}
        for p in parts:
            k, v = p.split("=", 1)
            k = k.strip()
            if k not in domain_names:
                raise ValueError(
                    f"{flag_name}: unknown domain variable {k!r} (valid: {domain_names})"
                )
            out[k] = value_parser(v.strip())
        return out
    if len(parts) == 1:
        val = value_parser(parts[0])
        return {d: val for d in domain_names}
    if len(parts) == len(domain_names):
        return {d: value_parser(v) for d, v in zip(domain_names, parts)}
    raise ValueError(
        f"{flag_name}: expected 1 value, {len(domain_names)} positional values, or key=value pairs."
    )


def _parse_step_params(raw_list: list[str] | None) -> dict[str, sp.Expr]:
    overrides: dict[str, sp.Expr] = {}
    for item in raw_list or []:
        if "=" not in item:
            raise ValueError(f"--step-param expects NAME=EXPR, got {item!r}")
        k, v = item.split("=", 1)
        overrides[k.strip()] = sp.sympify(v.strip())
    return overrides


def _parse_pade(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError("--pade expects M,N (e.g., --pade 2,2)")
    m, n = int(parts[0]), int(parts[1])
    if m < 0 or n < 0:
        raise ValueError("--pade degrees must be non-negative integers.")
    return (m, n)


def _format_step_inspection(model) -> str:
    if not model.geometries:
        return "No transcluded STEP geometries declared in this model."
    lines = [f"=== Transcluded STEP Geometries in Model '{model.name}' ==="]
    for gname, gdecl in model.geometries.items():
        sg: StepGeometry = gdecl.geometry
        lines.append(f"\nGeometry '{gname}' <- {gdecl.resolved_path}")
        lines.append(f"  Coordinates : {sg.coord_names}")
        lines.append(f"  BoundingBox : {sg.bbox}")
        lines.append(f"  Centroid    : {sg.centroid}")
        if sg.step_parameters:
            lines.append(
                "  STEP Params : "
                + ", ".join(f"{k} = {v}" for k, v in sg.step_parameters.items())
            )
        lines.append(f"  Manifolds   : {len(sg.patches)} boundary patch(es)")
        for p in sg.patches:
            lines.append(
                f"    - {gname}.{p.name} (#{p.entity_id}, {p.kind}, dim={p.dim}): "
                f"r{p.param_symbols} = {list(p.position)}"
            )
            if p.unit_normal is not None:
                lines.append(f"      n = {list(p.unit_normal)}")
            if p.implicit_eq is not None:
                lines.append(f"      implicit: {p.implicit_eq} <= 0")
    return "\n".join(lines)


def _evaluate_at_point(
    result: SolveResult, eval_point: dict[str, float]
) -> dict[str, str]:
    subs_map = {
        result.model.domains[k].symbol: sp.Float(v) for k, v in eval_point.items()
    }
    out: dict[str, str] = {}
    for fname, expr in result.solutions.items():
        val = expr.subs(subs_map)
        out[fname] = str(val.evalf(10) if not val.free_symbols else val)
    return out


def _format_output(
    result: SolveResult,
    fmt: str,
    eval_point: dict[str, float] | None,
    verbose: bool,
) -> str:
    diag = result.diagnostics

    if fmt == "json":
        payload = {
            "model": result.model.name,
            "status": diag.status,
            "system_type": diag.system_type,
            "solver_used": diag.solver_used,
            "num_unknown_coeffs": diag.num_unknown_coeffs,
            "num_algebraic_equations": diag.num_algebraic_equations,
            "geometries": {
                gname: {
                    "source": str(gdecl.resolved_path),
                    "coords": list(gdecl.coord_names),
                    "step_parameters": {
                        k: str(v) for k, v in gdecl.geometry.step_parameters.items()
                    },
                    "bbox": gdecl.geometry.bbox,
                    "patches": [p.name for p in gdecl.geometry.patches],
                }
                for gname, gdecl in result.model.geometries.items()
            },
            "free_parameters": [str(p) for p in diag.free_parameters],
            "solutions": {k: str(v) for k, v in result.solutions.items()},
            "solutions_latex": {k: sp.latex(v) for k, v in result.solutions.items()},
            "pade_approximants": {
                k: str(v) for k, v in result.pade_approximants.items()
            },
            "recurrences": [str(r.relation) for r in result.recurrences],
            "residuals": {
                "max_pde": diag.max_pde_residual,
                "l2_pde": diag.l2_pde_residual,
                "max_bc": diag.max_bc_residual,
            },
            "estimated_convergence_radii": diag.estimated_convergence_radii,
            "warnings": diag.warnings,
        }
        if eval_point:
            payload["evaluation"] = _evaluate_at_point(result, eval_point)
        return json.dumps(payload, indent=2)

    if fmt == "latex":
        lines = [f"% Model: {result.model.name} (status: {diag.status})"]
        for fname, expr in result.solutions.items():
            args_str = ", ".join(result.model.fields[fname].domain_args)
            lhs = f"{fname}({args_str})" if args_str else fname
            lines.append(f"\\[{lhs} \\approx {sp.latex(expr)}\\]")
        for fname, pade in result.pade_approximants.items():
            lines.append(f"\\[{fname}_{{\\text{{Pad\\'e}}}} = {sp.latex(pade)}\\]")
        for rec in result.recurrences:
            lines.append(f"% Recurrence: \\[{sp.latex(rec.relation)}\\]")
        return "\n".join(lines)

    if fmt == "python":
        lines = [
            f"# Generated asymptotic solution for model '{result.model.name}'",
            "import sympy as sp",
        ]
        if result.model.domain_names:
            syms = ", ".join(result.model.domain_names)
            lines.append(
                f"{syms} = sp.symbols({', '.join(repr(d) for d in result.model.domain_names)})"
            )
        for fname, expr in result.solutions.items():
            lines.append(f"{fname} = {sp.srepr(expr)}")
            lines.append(f"# readable: {fname} = {expr}")
        return "\n".join(lines)

    lines = [
        f"=== Model: {result.model.name} ===",
        f"Status        : {diag.status}",
        f"System type   : {diag.system_type} ({diag.num_algebraic_equations} eqs, {diag.num_unknown_coeffs} coeffs)",
        f"Solver used   : {diag.solver_used}",
    ]

    if verbose:
        lines.append("\n--- Parsed Model Summary ---")
        if result.model.parameters:
            lines.append(
                "Parameters : "
                + ", ".join(
                    f"{k}={v.value}" for k, v in result.model.parameters.items()
                )
            )
        lines.append("Domains    : " + ", ".join(result.model.domain_names))
        lines.append(
            "Fields     : "
            + ", ".join(
                f"{k}({','.join(v.domain_args)})" if v.domain_args else k
                for k, v in result.model.fields.items()
            )
        )

    if result.model.geometries:
        lines.append("\n--- Transcluded STEP Geometries ---")
        for gname, gdecl in result.model.geometries.items():
            sg: StepGeometry = gdecl.geometry
            p_str = (
                ", ".join(f"{k}={v}" for k, v in sg.step_parameters.items()) or "none"
            )
            lines.append(
                f"  {gname}: {gdecl.resolved_path.name} | coords={sg.coord_names} | params=({p_str})"
            )
            lines.append(f"         patches={[p.name for p in sg.patches]}")

    lines.append("\n--- Asymptotic Series Solutions ---")
    for fname, expr in result.solutions.items():
        args_str = ", ".join(result.model.fields[fname].domain_args)
        lhs = f"{fname}({args_str})" if args_str else fname
        lines.append(f"{lhs} = {expr}")

    if result.pade_approximants:
        lines.append("\n--- Padé Rational Approximants ---")
        for fname, pade in result.pade_approximants.items():
            lines.append(f"{fname}_pade = {pade}")

    if result.recurrences:
        lines.append("\n--- General-Term Recurrence Relations ---")
        for rec in result.recurrences:
            lines.append(
                f"  {rec.relation.lhs} = {rec.relation.rhs}   (indices: {rec.index_symbols})"
            )

    if eval_point:
        lines.append(f"\n--- Evaluation at {eval_point} ---")
        for fname, val in _evaluate_at_point(result, eval_point).items():
            lines.append(f"  {fname} = {val}")

    if diag.max_pde_residual is not None or diag.max_bc_residual is not None:
        lines.append("\n--- Local Residual Verification ---")
        if diag.max_pde_residual is not None:
            lines.append(f"  Max PDE/algebraic residual : {diag.max_pde_residual:.3e}")
        if diag.l2_pde_residual is not None:
            lines.append(f"  L2  PDE/algebraic residual : {diag.l2_pde_residual:.3e}")
        if diag.max_bc_residual is not None:
            lines.append(f"  Max BC/IC residual         : {diag.max_bc_residual:.3e}")

    if diag.estimated_convergence_radii:
        lines.append("\n--- Empirical Cauchy-Hadamard Convergence Radii (Heuristic) ---")
        for fname, axes in diag.estimated_convergence_radii.items():
            axis_str = ", ".join(
                f"R_{ax} ~ {'inf' if r == float('inf') else f'{r:.4g}'}"
                for ax, r in axes.items()
            )
            lines.append(f"  {fname}: {axis_str}")

    if diag.free_parameters:
        preview = ", ".join(str(p) for p in diag.free_parameters[:12])
        suffix = (
            f" ... (+{len(diag.free_parameters) - 12} more)"
            if len(diag.free_parameters) > 12
            else ""
        )
        lines.append(
            f"\nFree parameters ({len(diag.free_parameters)}): {preview}{suffix}"
        )

    if diag.warnings:
        lines.append("\n--- Warnings ---")
        for w in diag.warnings:
            lines.append(f"  [!] {w}")

    return "\n".join(lines)


def _export_grid_csv(result: SolveResult, csv_path: Path, grid_points: int) -> None:
    dom_names = result.model.domain_names
    dom_syms = result.model.domain_symbols
    if not dom_syms:
        raise ValueError(
            "Cannot export grid CSV for a model with no domain variables."
        )

    axes = [
        np.linspace(
            result.model.domains[d].start, result.model.domains[d].end, grid_points
        )
        for d in dom_names
    ]
    mesh = np.meshgrid(*axes, indexing="ij")
    flat_coords = np.column_stack([m.ravel() for m in mesh])

    mask = np.ones(flat_coords.shape[0], dtype=bool)
    for gdecl in result.model.geometries.values():
        sgeom: StepGeometry = gdecl.geometry
        col_idx = [dom_names.index(c) for c in sgeom.coord_names]
        mask &= sgeom.contains_points(flat_coords[:, col_idx])

    pts = flat_coords[mask]
    field_names = list(result.solutions.keys())
    eval_cols: dict[str, np.ndarray] = {}
    for fname in field_names:
        sol = result.solutions[fname]
        if (sol.free_symbols - set(dom_syms)) or sol.atoms(sp.Indexed):
            raise ValueError(
                f"Cannot export {fname!r}: unresolved free parameters remain."
            )
        fn = sp.lambdify(dom_syms, sol, modules="numpy")
        vals = fn(*[pts[:, j] for j in range(len(dom_syms))])
        eval_cols[fname] = np.broadcast_to(
            np.asarray(vals, dtype=float), (pts.shape[0],)
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(dom_names + field_names)
        for i in range(pts.shape[0]):
            writer.writerow(
                [float(pts[i, j]) for j in range(len(dom_names))]
                + [float(eval_cols[f][i]) for f in field_names]
            )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pdae-asymp",
        description=(
            "Solve PDE/ODE/algebraic systems in PDE-Modelica (.pmo/.mo) with native "
            "parametric STEP geometry transclusion using asymptotic power series."
        ),
    )
    p.add_argument(
        "file",
        help="Relative or absolute path to a PDE-Modelica (.pmo / .mo) file.",
    )
    p.add_argument("-n", "--order", default=None, help="Truncation order override.")
    p.add_argument("-c", "--center", default=None, help="Expansion center override.")
    p.add_argument("--truncation", choices=("total", "tensor"), default="total")
    p.add_argument("--projection", choices=("strict", "full"), default="strict")
    p.add_argument(
        "--step-param",
        action="append",
        default=[],
        help="Override a native parametric STEP variable (repeatable, e.g., --step-param R=2.0).",
    )
    p.add_argument(
        "--bc-method",
        choices=("auto", "pullback", "collocation"),
        default="auto",
        help="Method for projecting boundary conditions on transcluded STEP manifolds (default: auto).",
    )
    p.add_argument(
        "--bc-points",
        type=int,
        default=8,
        help="Points per surface/curve parameter axis when --bc-method collocation is used.",
    )
    p.add_argument(
        "--overdetermined",
        choices=("error", "lsq"),
        default="error",
        help="Handling of overdetermined linear BCs: 'error' (strict) or 'lsq' (PDE-exact nullspace LSQ).",
    )
    p.add_argument(
        "--inspect-step",
        action="store_true",
        help="Print transcluded STEP geometry entities, parameters, normals, and bounds, then exit.",
    )
    p.add_argument("--solver", choices=("auto", "symbolic", "numeric"), default="auto")
    p.add_argument("--guess", type=float, default=0.0)
    p.add_argument("--show-recurrence", action="store_true")
    p.add_argument("--pade", default=None)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--eval", dest="eval_point", default=None)
    p.add_argument(
        "--format", choices=("text", "latex", "python", "json"), default="text"
    )
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--export-csv", default=None)
    p.add_argument("--grid-points", type=int, default=21)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        step_overrides = _parse_step_params(args.step_param)
        model = parse_modelica_file(args.file, step_param_overrides=step_overrides)

        if args.inspect_step:
            print(_format_step_inspection(model))
            return 0

        orders = _parse_kv_or_list(args.order, model.domain_names, int, "--order")
        centers = _parse_kv_or_list(
            args.center, model.domain_names, sp.sympify, "--center"
        )
        eval_pt = (
            _parse_kv_or_list(args.eval_point, model.domain_names, float, "--eval")
            if args.eval_point
            else None
        )
        pade_order = _parse_pade(args.pade)

        cfg = SolveConfig(
            orders=orders,
            centers=centers,
            truncation=args.truncation,
            projection=args.projection,
            bc_method=args.bc_method,
            bc_points=args.bc_points,
            overdetermined=args.overdetermined,
            solver=args.solver,
            initial_guess=args.guess,
            show_recurrence=args.show_recurrence,
            pade_order=pade_order,
            verify=args.verify,
            verbose=args.verbose,
        )

        result = AsymptoticPdeSolve(model, cfg)
        rendered = _format_output(result, args.format, eval_pt, args.verbose)

        if args.output:
            out_path = Path(args.output).expanduser().resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)

        if args.export_csv:
            _export_grid_csv(
                result,
                Path(args.export_csv).expanduser().resolve(),
                args.grid_points,
            )

        return 0 if result.diagnostics.status != "inconsistent" else 2

    except (FileNotFoundError, ParseError, StepParseError, GeometryError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
