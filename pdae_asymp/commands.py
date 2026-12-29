"""What the command line does once its arguments are parsed."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import sympy as sp

from . import report
from .basis_choice import planned
from .api import Solution, solve, solve_perturbation
from .expressions import ParseError, parse_expression, readable
from .coordinates import share_coordinates
from .geometry import GeometryError, StepGeometry, load_step_geometry
from .jets import NotApplicable
from .parser import parse_modelica_file
from .problem import IllPosed, build_problem
from .quantities import errors_of
from .results import SolveFailure, TaylorConfig
from .solver import SolveConfig, SolveResult
from .step_parser import StepParseError

EXIT_OK, EXIT_INPUT, EXIT_ILL_POSED, EXIT_NOT_SOLVED = 0, 1, 2, 3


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


def _parse_assignments(raw_list: list[str] | None, flag: str, allow_free: bool = False) -> dict[str, sp.Expr]:
    """NAME=EXPR items; expressions use model syntax and are never evaluated as Python."""
    out: dict[str, sp.Expr] = {}
    for item in raw_list or []:
        if "=" not in item:
            raise ValueError(f"{flag} expects NAME=EXPR, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = parse_expression(v.strip(), allow_free=allow_free)
    return out


def _parse_center(text: str) -> sp.Expr:
    if text.lstrip("+-") in ("inf", "oo"):
        return -sp.oo if text.startswith("-") else sp.oo
    return parse_expression(text)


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
    part = getattr(model, "metadata", {}).get("part")  # one that is a box in other coordinates
    geometries = {part.name: part} if part else model.geometries
    if not geometries:
        return "No transcluded STEP geometries declared in this model."
    lines = [f"=== Transcluded STEP Geometries in Model '{model.name}' ==="]
    for gname, gdecl in geometries.items():
        sg: StepGeometry = gdecl.geometry
        lines.append(f"\nGeometry '{gname}' <- {gdecl.resolved_path}")
        lines.append(f"  Coordinates : {sg.coord_names}")
        lines.append(f"  BoundingBox : {sg.bbox}")
        lines.append(f"  Centroid    : {sg.centroid}")
        if sg.metadata.get("length_unit"):
            lines.append(f"  Length unit      : {sg.metadata['length_unit']} (coordinates are used as written)")
        if sg.step_parameters:
            lines.append(
                "  STEP Params : "
                + ", ".join(f"{k} = {v}" for k, v in sg.step_parameters.items())
            )
        sizes = sg.metadata.get("dimensions", {})
        if sizes:
            lines.append("  Dimensions  : change them with --step-param or params=(...)")
            lines += [f"    {k} = {v}" for k, v in list(sizes.items())[:60]]
            if len(sizes) > 60:
                lines.append(f"    and {len(sizes) - 60} more")
        lines.append(f"  Manifolds   : {len(sg.patches)} boundary patch(es)")
        pieces = Counter(p.name for p in sg.patches)
        for p in sg.patches:
            if "SPLINE" in p.kind:  # pages of coefficients help nobody
                if pieces[p.name]:
                    lines.append(f"    - {gname}.{p.name} (#{p.entity_id}, {p.kind}, dim={p.dim}): {pieces[p.name]} piece(s)")
                pieces[p.name] = 0
                continue
            lines.append(
                f"    - {gname}.{p.name} (#{p.entity_id}, {p.kind}, dim={p.dim}): "
                f"r{p.param_symbols} = {list(p.position)}"
            )
            if p.unit_normal is not None:
                lines.append(f"      n = {list(p.unit_normal)}")
            if p.implicit_eq is not None:
                lines.append(f"      implicit: {p.implicit_eq} <= 0")
    return "\n".join(lines)


def _inspect_part(path: Path) -> str:
    """Faces of a body, or the edges of a flat part, when a STEP file is given instead of a model."""
    if not path.exists():
        raise FileNotFoundError(f"STEP file not found: {path}")
    solid = "_BREP" in path.read_text(encoding="utf-8", errors="replace").upper().replace("ADVANCED_BREP_SHAPE", "")
    names = ("x", "y", "z") if solid else ("x", "y")
    geometry = load_step_geometry(path, "Part", names, tuple(sp.Symbol(n, real=True) for n in names))
    part = SimpleNamespace(geometry=geometry, resolved_path=path)
    return _format_step_inspection(SimpleNamespace(name=path.stem, geometries={"Part": part}))


def _format_series(
    result: SolveResult,
    fmt: str,
    eval_points: list[tuple[dict[str, float], dict[str, str]]],
    verbose: bool,
) -> str | dict:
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
                "relative_over_domain": diag.domain_residual,
            },
            "estimated_convergence_radii": {
                f: {k: report.json_number(v) if v is not None else None for k, v in axes.items()}
                for f, axes in diag.estimated_convergence_radii.items()
            },
            "warnings": diag.warnings,
        }
        if result.branches:
            payload["branches"] = [{k: str(v) for k, v in b.items()} for b in result.branches]
        return payload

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

    if len(result.branches) > 1:
        lines.append(f"\n--- All {len(result.branches)} solution branches ---")
        for k, branch in enumerate(result.branches, start=1):
            lines.append(f"  {k}: " + ", ".join(f"{f} = {v}" for f, v in branch.items()))

    for point, values in eval_points:
        lines.append(f"\n--- Evaluation at {point} ---")
        lines += [f"  {fname} = {val}" for fname, val in values.items()]

    if diag.max_pde_residual is not None or diag.max_bc_residual is not None:
        lines.append("\n--- Local Residual Verification ---")
        if diag.max_pde_residual is not None:
            lines.append(f"  Max PDE/algebraic residual : {diag.max_pde_residual:.3e}")
        if diag.l2_pde_residual is not None:
            lines.append(f"  L2  PDE/algebraic residual : {diag.l2_pde_residual:.3e}")
        if diag.max_bc_residual is not None:
            lines.append(f"  Max BC/IC residual         : {diag.max_bc_residual:.3e}")
        if diag.domain_residual is not None:
            lines.append(f"  Relative, whole domain     : {diag.domain_residual:.3e}")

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


def _identifier(name: str) -> str:
    return "".join(c if c.isalnum() or c == "_" else "_" for c in name).strip("_")


def _python_source(solution: Solution) -> str:
    names = list(solution.model.domains)
    lines = [
        f"# Solution of model {solution.model.name!r} ({solution.method}, {solution.status})",
        "import sympy as sp",
        "from sympy import *  # noqa: F403 - constructors used below",
    ]
    if names:
        lines.append(f"{', '.join(names)} = sp.symbols({' '.join(names)!r}, real=True)")
    for f, expr in solution.expressions.items():
        lines.append(f"{_identifier(f)} = {sp.srepr(expr)}")
        lines.append(f"# readable: {f} = {expr}")
    return "\n".join(lines)


def _latex_source(solution: Solution) -> str:
    lines = [f"% Model: {solution.model.name} ({solution.method}, status: {solution.status})"]
    for f, expr in solution.expressions.items():
        args = ", ".join(solution.model.fields[f].domain_args) if f in solution.model.fields else ""
        relation = "=" if solution.method == "exact" else "\\approx"
        lines.append(f"\\[{f}({args}) {relation} {sp.latex(expr)}\\]" if args else f"\\[{f} = {sp.latex(expr)}\\]")
    return "\n".join(lines)


def _render(solution: Solution, args: argparse.Namespace, evaluations, extra: dict) -> str:
    raw = solution.raw
    fmt = args.format
    if fmt in ("latex", "python") and not solution.expressions:
        solution = replace(solution, expressions=solution.polynomials())
    if fmt == "python":
        return _python_source(solution)
    if fmt == "latex":
        return _format_series(raw, fmt, [], False) if isinstance(raw, SolveResult) else _latex_source(solution)
    if fmt == "json":
        payload = report.describe(solution)
        if isinstance(raw, SolveResult):
            payload |= _format_series(raw, fmt, [], False)
        if evaluations:
            plain = lambda v: report.json_number(float(v)) if _is_real(v) else v  # noqa: E731
            records = [{**p, **{k: plain(v) for k, v in values.items()}} for p, values in evaluations]
            payload["evaluation"] = records[0] if len(records) == 1 else records
        elif not raw or not solution.expressions:
            if not solution.eigenvalues:
                cols = report.sample_columns(solution)
                payload["samples"] = {k: [report.json_number(x) for x in v] for k, v in cols.items()}
        payload |= extra
        return json.dumps(payload, indent=2, allow_nan=False, default=str)

    if isinstance(raw, SolveResult):
        out = _format_series(raw, "text", evaluations, args.verbose)
        out += "".join(f"\nNote: {n}" for n in solution.notes)
    else:
        out = report.text(solution, args.verbose)
        for point, values in evaluations:
            shown = ", ".join(f"{k}={v:g}" for k, v in point.items())
            out += f"\n\n--- Evaluation at {shown} ---\n" + "\n".join(f"  {k} = {v}" for k, v in values.items())
    if "integrals" in extra:
        out += "\n\n--- Integrals ---\n" + "\n".join(
            f"  {k} = {v:.10g}{_about(extra['integral_errors'][k])}" for k, v in extra["integrals"].items()
        )
    if "ranges" in extra:
        out += "\n\n--- Smallest and largest values ---"
        for k, found in extra["ranges"].items():
            for word, (v, at) in zip(("min", "max"), found):
                out += f"\n  {word} {k} = {v:.10g} at " + ", ".join(f"{n}={p:.6g}" for n, p in at.items())
                out += _about(extra["range_errors"][k] and extra["range_errors"][k][word])
    if "comparison" in extra:
        out += "\n\n--- Deviation from the given reference (relative) ---\n"
        out += "\n".join(f"  {k}: {v:.2e}" for k, v in extra["comparison"].items())
    if "perturbation_series" in extra:
        out += f"\n\n--- Expansion in {args.perturb.split('=')[0]} ---\n"
        out += "\n".join(f"  {k} = {v}" for k, v in extra["perturbation_series"].items())
    return out


def _about(error: float | None) -> str:
    return "" if error is None else f"   (estimated error {error:.1e})"


def _is_real(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _evaluate(solution: Solution, points: list[dict[str, float]]) -> list[tuple[dict[str, float], dict[str, str]]]:
    out = []
    for point in points:
        missing = sorted(set(solution.model.domains) - set(point))
        if missing:
            raise ValueError(f"--eval: give a value for {', '.join(missing)}")
        if solution.expressions:
            subs = {solution.model.domains[k].symbol: sp.Float(v, 17) for k, v in point.items()}
            values = {}
            for name, expr in solution.expressions.items():
                v = expr.subs(subs)
                values[name] = str(v.evalf(12) if not v.free_symbols else v)
        else:
            values = {k: f"{complex(v):.12g}" if complex(v).imag else f"{v.real:.12g}" for k, v in solution(**point).items()}
        out.append((point, values))
    return out


def _analysis(model, basis: dict[str, str] | None = None) -> str:
    """What the solver understood, without solving."""
    chosen = planned(model, TaylorConfig(basis=basis))
    shared = share_coordinates(model)
    p = build_problem(shared.small if shared else model)
    lines = [f"=== Model: {model.name} ===", f"Unknowns      : {', '.join(p.unknowns)}"]
    if defined := model.metadata.get("defined"):
        lines.append(f"Defined       : {', '.join(defined)}")
    lines.append(f"Time variable : {p.time or 'none (steady problem)'}")
    lines.append(f"Space         : {', '.join(n for n in model.domains if n != p.time) or 'none'}")
    if system := model.metadata.get("system"):
        place = ", ".join(f"{n} = {readable(e)}" for n, e in zip(system.cartesian, system.place))
        lines.append(f"Coordinates   : {system.name}: {place}")
        if system.hidden:
            lines.append(f"Symmetry      : nothing depends on {', '.join(sorted(system.hidden))}")
        if closed := sorted(system.periodic - system.hidden):
            lines.append(f"Closed        : {', '.join(closed)}")
    if shared:
        same = (f"{n} as {new}" for n, (new, _, _) in shared.lines.items())
        lines.append(f"Never together: {', '.join(same)}, so they count as one coordinate")
    if chosen:
        lines.append(f"Series        : {f'{chr(10)}{16 * chr(32)}'.join(chosen)}")
    if p.eigenvalue:
        lines.append(f"Eigenvalue    : {p.eigenvalue}")
    if p.time:
        s = p.structure
        lines.append(f"DAE index     : {s.index}")
        if not p.axes:
            lines.append(f"Free initial values: {s.degrees_of_freedom}")
    lines.append(f"Interior equations : {len(p.interior)}")
    for axis, rows in p.boundary.items():
        closed = ", ".join(f"{r.field} ({r.side})" for r in rows) or "none"
        lines.append(f"Conditions along {axis}: {closed}")
    if p.faces:
        lines.append(f"Face conditions    : {len(p.faces)}")
    if p.gauges:
        lines.append(f"Gauge conditions   : {len(p.gauges)}")
    if (conflicts := model.metadata.get("unit_conflicts")) is not None:
        lines.append(f"Units         : {f'{len(conflicts)} contradiction(s)' if conflicts else 'no contradiction found'}")
        lines += [f"  [!] {w}" for w in conflicts]
    lines += [f"  [!] {w}" for w in p.warnings]
    return "\n".join(lines)


def _parse_basis(items: list[str] | None) -> dict[str, str] | None:
    """`x=fourier(terms=9),t=sine` or `chebyshev` for the whole model; commas in brackets belong to the series."""
    out = {}
    for item in re.findall(r"(?:[^,(]|\([^)]*\)?)+", ",".join(items or [])):
        name, sep, kind = re.fullmatch(r"\s*(?:([^=(]*)(=))?(.*)", item, re.DOTALL).groups()
        if kind.strip() or sep:
            out[(name or "").strip()] = kind.strip()
    return out or None


def _parse_perturb(raw: str | None) -> tuple[str, int] | None:
    if not raw:
        return None
    name, sep, order = raw.partition("=")
    if not sep or not order.strip().isdigit():
        raise ValueError("--perturb expects NAME=ORDER, e.g. --perturb eps=2")
    return name.strip(), int(order)


def _parsed(args: argparse.Namespace, perturb: tuple[str, int] | None):
    return parse_modelica_file(
        args.file,
        step_param_overrides=_parse_assignments(args.step_param, "--step-param", allow_free=True),
        param_overrides=_parse_assignments(args.param, "--param"),
        symbolic_params=[perturb[0]] if perturb else (),
        model_name=args.model,
        library=args.library or (),
        check_units=bool(args.check),
    )


def _of_time_only(path: Path) -> bool:
    """Whether the file is Modelica without the extensions for fields."""
    from .modelica.grammar import parse_text

    try:
        return bool(parse_text(path.read_text(encoding="utf-8-sig"), path.name)[1])
    except (OSError, SyntaxError, ValueError):
        return False


def _run(args: argparse.Namespace) -> int:
    args.tol = 1e-6 if args.tol is None else args.tol
    if Path(args.file).suffix.lower() in (".step", ".stp"):
        print(_inspect_part(Path(args.file)))
        return EXIT_OK
    perturb = _parse_perturb(args.perturb)
    if args.grid_points < 2:
        raise ValueError("--grid-points must be at least 2")
    if args.vary or args.processes != 1 or args.foreign_code:
        raise ValueError("--vary, --processes and --foreign-code are available with --engine time only")
    try:
        model = _parsed(args, perturb)
    except ParseError:
        if args.engine == "auto" and _of_time_only(Path(args.file)):
            from .modelica.command import execute

            args.tol = None if args.tol == 1e-6 else args.tol
            return execute(args)
        raise
    if args.inspect_step:
        print(_format_step_inspection(model))
        return EXIT_OK
    if args.check:
        print(_analysis(model, _parse_basis(args.basis)))
        return EXIT_OK

    names = model.domain_names
    orders = _parse_kv_or_list(args.order, names, int, "--order")
    centers = _parse_kv_or_list(args.center, names, _parse_center, "--center")
    if any(v < 0 for v in orders.values()):
        raise ValueError("--order must be non-negative")
    points = [_parse_kv_or_list(e, names, lambda v: float(parse_expression(v)), "--eval") for e in args.eval_points or []]
    series = SolveConfig(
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
        pade_order=_parse_pade(args.pade),
        verify=args.verify,
        verbose=args.verbose,
    )
    if args.degree is not None and args.degree < 2:
        raise ValueError("--degree must be at least 2")
    taylor = TaylorConfig(
        tol=args.tol,
        degree=args.degree,
        max_seconds=args.max_time,
        guess=args.guess,
        n_eigenvalues=args.eigenvalues,
        eigen_target=args.near,
        basis=_parse_basis(args.basis),
    )
    method = args.method
    wants_series = args.pade or args.show_recurrence or args.overdetermined == "lsq" or centers
    if taylor.basis or model.metadata.get("series"):
        if method not in ("auto", "polynomial"):
            raise ValueError(f"A series was chosen for a coordinate, but --method {method} always uses powers.")
        method = "polynomial"
    elif method == "auto" and wants_series:
        method = "series"  # these options only make sense for a symbolic expansion
    options = {
        "order": max(orders.values()) if orders else None,
        "series": series,
        "taylor": taylor,
        "center": next(iter(centers.values())) if centers else None,
    }
    extra: dict[str, object] = {}
    if perturb:
        solution, expansion = solve_perturbation(model, *perturb, method=method, **options)
        if expansion:
            extra["perturbation_series"] = {k: str(v) for k, v in expansion.items()}
    else:
        solution = solve(model, method, **options)
    if solution.status == "inconsistent":
        print(_render(solution, args, [], extra))
        return EXIT_ILL_POSED

    if args.compare:
        axes = {n: d.symbol for n, d in solution.model.domains.items()} | {
            k: v.value for k, v in solution.model.parameters.items()
        }
        reference = {}
        for item in args.compare:
            name, sep, expr = item.partition("=")
            if not sep:
                raise ValueError("--compare expects FIELD=EXPR")
            reference[name.strip()] = parse_expression(expr, axes)
        extra["comparison"] = report.compare(solution, reference)

    if args.integral:
        extra["integrals"] = {e: solution.integral(e) for e in args.integral}
        extra["integral_errors"] = {e: solution.error_of(lambda s, e=e: s.integral(e)) for e in args.integral}
    if args.range:
        extra["ranges"] = {e: solution.extremes(e) for e in args.range}
        ends = lambda s, e: [v for v, _ in s.extremes(e)]  # noqa: E731
        errors = {e: errors_of(solution, lambda s, e=e: ends(s, e)) for e in args.range}
        extra["range_errors"] = {e: None if v is None else dict(zip(("min", "max"), v.tolist())) for e, v in errors.items()}

    rendered = _render(solution, args, _evaluate(solution, points), extra)
    if args.output:
        out = Path(args.output).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    if args.export_csv:
        report.export_csv(solution, Path(args.export_csv).expanduser().resolve(), args.grid_points)
    if args.plot:
        report.plot(solution, Path(args.plot).expanduser().resolve())
    if solution.ok:
        return EXIT_OK
    return EXIT_ILL_POSED if solution.status == "underdetermined" else EXIT_NOT_SOLVED


def execute(args: argparse.Namespace) -> int:
    try:
        return _run(args)
    except IllPosed as exc:
        print(f"Ill-posed model ({exc.status}): {exc}", file=sys.stderr)
        return EXIT_ILL_POSED
    except SolveFailure as exc:
        print(f"Not solved: {exc}", file=sys.stderr)
        return EXIT_NOT_SOLVED
    except MemoryError as exc:
        print(f"Not solved: {str(exc) or 'There is not enough memory.'}", file=sys.stderr)
        return EXIT_NOT_SOLVED
    except (OSError, ParseError, StepParseError, GeometryError, NotApplicable, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_INPUT
