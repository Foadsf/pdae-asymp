"""Text, JSON, CSV and plot output for solutions of any method."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import sympy as sp

from .api import Solution
from .results import PolynomialResult


def sample_grid(solution: Solution, per_axis: int) -> dict[str, np.ndarray]:
    """Points of a uniform grid over the declared domain, clipped to the geometry."""
    model = solution.model
    names = list(model.domains)
    if not names:
        return {}
    axes = [np.linspace(d.start, d.end, per_axis) for d in model.domains.values()]
    points = np.column_stack([m.ravel() for m in np.meshgrid(*axes, indexing="ij")])
    points = points[inside_parts(model, {n: points[:, k] for k, n in enumerate(names)})]
    return {n: points[:, k] for k, n in enumerate(names)}


def _number(v: complex) -> str:
    if isinstance(v, complex) or np.iscomplexobj(v):
        v = complex(v)
        return f"{v.real:.8g}" if v.imag == 0 else f"{v.real:.8g}{v.imag:+.8g}j"
    return f"{v:.8g}"


def json_number(v):
    """JSON has no complex numbers or infinities; use [re, im] and null."""
    if np.iscomplexobj(v):
        v = complex(v)
        return float(v.real) if v.imag == 0 else [v.real, v.imag]
    return float(v) if math.isfinite(v) else None


def table(columns: dict[str, np.ndarray]) -> list[str]:
    cells = {k: [k, *(_number(x) for x in v)] for k, v in columns.items()}
    width = {k: max(map(len, c)) for k, c in cells.items()}
    rows = zip(*cells.values())
    return ["  " + "  ".join(c.rjust(w) for c, w in zip(row, width.values())) for row in rows]


def describe(solution: Solution) -> dict[str, object]:
    """Method-independent summary used by the JSON output."""
    out: dict[str, object] = {
        "model": solution.model.name,
        "method": solution.method,
        "status": solution.status,
        "estimated_relative_error": json_number(solution.estimated_error)
        if solution.estimated_error is not None
        else None,
        "notes": solution.notes,
        "warnings": solution.warnings,
    }
    raw = solution.raw
    if isinstance(raw, PolynomialResult):
        out["errors"] = {k: json_number(v) for k, v in raw.errors.items()}
        out["info"] = {k: json_number(v) if isinstance(v, float) else v for k, v in raw.info.items()}
        if raw.eigenvalues:
            out["eigenvalues"] = [json_number(v) for v in raw.eigenvalues]
            out["eigenvalue_changes"] = raw.eigen_errors
    if solution.expressions:
        out["solutions"] = {k: str(v) for k, v in solution.expressions.items()}
        out["solutions_latex"] = {k: sp.latex(v) for k, v in solution.expressions.items()}
        info = getattr(raw, "info", None)
        if info:
            out["info"] = {k: v if isinstance(v, (int, str, list, bool)) else str(v) for k, v in info.items()}
        if getattr(raw, "basis", None):
            out["basis"] = [str(b) for b in raw.basis]
    return out


def text(solution: Solution, verbose: bool = False) -> str:
    """Report for every method except the plain power series."""
    model, raw = solution.model, solution.raw
    lines = [f"=== Model: {model.name} ===", f"Method        : {solution.method}", f"Status        : {solution.status}"]
    if solution.estimated_error is not None:
        lines.append(f"Est. rel. err : {solution.estimated_error:.1e}")
    info = getattr(raw, "info", {}) or {}
    labels = {
        "principle": "Principle",
        "degree": "Degree",
        "coefficients": "Coefficients",
        "free_coefficients": "Set by BC",
        "expansions": "Expansions",
        "boundary_error": "Boundary error",
        "laurent_centres": "Laurent at",
        "corners": "Corners",
        "corner_terms": "Corner terms",
        "structural_index": "DAE index",
        "point": "Expanded at",
        "point_type": "Point type",
        "indicial_equation": "Indicial eq.",
        "indicial_roots": "Indicial roots",
        "Q": "Q(x)",
        "order": "Order",
    }
    for key, label in labels.items():
        if key in info and not (key == "free_coefficients" and info[key] == info.get("coefficients")):
            value = info[key]
            if isinstance(value, dict):
                value = ", ".join(f"{k}={v}" for k, v in value.items())
            elif isinstance(value, list):
                value = ", ".join(map(str, value))
            elif isinstance(value, float):
                value = f"{value:.1e}"
            elif key == "laurent_centres":
                value = f"{value} centre(s)"
            lines.append(f"{label:<14}: {value}")
    if verbose:
        for key, value in info.items():
            if key not in labels:
                lines.append(f"{key:<14}: {value:.3g}" if isinstance(value, float) else f"{key:<14}: {value}")
        if isinstance(raw, PolynomialResult):
            lines.append("Error by field: " + ", ".join(f"{k} {v:.1e}" for k, v in raw.errors.items()))

    if solution.eigenvalues:
        lines.append(f"\n--- Eigenvalues ({raw.eigenvalue}) ---")
        for k, (v, drift) in enumerate(zip(raw.eigenvalues, raw.eigen_errors), start=1):
            lines.append(f"  {k:>2}  {v.real:.12g}{f' {v.imag:+.12g}j' if v.imag else ''}   (change {drift:.1e})")
    elif solution.expressions:
        lines.append("\n--- Solution ---")
        for name, expr in solution.expressions.items():
            args = ", ".join(model.fields[name].domain_args) if name in model.fields else ""
            lines.append(f"{name}({args}) = {expr}" if args else f"{name} = {expr}")
        if getattr(raw, "basis", None) and raw.constants:
            lines.append("\n--- Independent solutions ---")
            lines += [f"  y{k} = {b}" for k, b in enumerate(raw.basis, start=1)]
    elif isinstance(raw, PolynomialResult):
        if raw.terms and sum(raw.terms.values()) <= 24:
            lines.append("\n--- Polynomial ---")
            lines += [f"{n} = {sp.N(e, 8)}" for n, e in raw.to_sympy().items()]
        lines.append("\n--- Sampled solution ---")
        lines += table(sample_columns(solution))
    if solution.notes:
        lines.append("")
        lines += [f"Note: {n}" for n in solution.notes]
    if solution.warnings:
        lines.append("\n--- Warnings ---")
        lines += [f"  [!] {w}" for w in solution.warnings]
    return "\n".join(lines)


def sample_columns(solution: Solution, limit: int = 27) -> dict[str, np.ndarray]:
    dims = len(solution.model.domains)
    per_axis = {0: 1, 1: 11, 2: 5}.get(dims, 3)
    points = sample_grid(solution, per_axis)
    if points and not len(next(iter(points.values()))):
        points = {n: np.array([float(sp.sympify(d.center))]) for n, d in solution.model.domains.items()}
    points = {k: v[:limit] for k, v in points.items()}
    return {**points, **solution(**points)}


def export_csv(solution: Solution, path: Path, per_axis: int) -> int:
    """Write a uniform grid; returns the number of rows."""
    points = sample_grid(solution, per_axis)
    if not points:
        raise ValueError("Cannot export grid CSV for a model with no domain variables.")
    values = solution(**points)
    columns: dict[str, np.ndarray] = dict(points)
    for name, v in values.items():
        if np.iscomplexobj(v) and np.any(v.imag != 0):
            columns[f"{name}_re"], columns[f"{name}_im"] = v.real, v.imag
        else:
            columns[name] = v.real
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        writer.writerows(zip(*(map(repr, map(float, c)) for c in columns.values())))
    return len(next(iter(columns.values())))


def inside_parts(model, points: dict[str, np.ndarray]) -> np.ndarray:
    """Mask of the points that lie in any part of the model; all of them if it has none."""
    masks = [g.geometry.contains(points) for g in model.geometries.values()]
    return np.any(masks, axis=0) if masks else np.ones(np.size(next(iter(points.values()), 0)), dtype=bool)


def compare(solution: Solution, reference: dict[str, sp.Expr], n: int = 500) -> dict[str, float]:
    """Largest relative deviation from given closed forms at random points of the domain."""
    model = solution.model
    names = list(model.domains)
    rng = np.random.default_rng(3)
    points = {a: rng.uniform(d.start, d.end, n) for a, d in model.domains.items()}
    points = {a: v[inside_parts(model, points)] for a, v in points.items()}
    values = solution(**points)
    out = {}
    for name, expr in reference.items():
        if name not in values:
            raise ValueError(f"--compare: unknown field {name!r} (available: {', '.join(values)})")
        fn = sp.lambdify([model.domains[a].symbol for a in names], expr, modules=["numpy", "scipy"])
        ref = np.broadcast_to(np.asarray(fn(*points.values()), dtype=float), values[name].shape)
        size = np.max(np.abs(ref))
        out[name] = float(np.max(np.abs(values[name] - ref)) / (size if size > 0 else 1.0))
    return out


def plot(solution: Solution, path: Path) -> None:
    """Curves for one variable, time snapshots or filled contours for two, midplane beyond."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise ValueError("--plot needs matplotlib: pip install 'pdae-asymp[plot]'") from None
    model = solution.model
    names = list(model.domains)
    if not names:
        raise ValueError("Nothing to plot: the model has no independent variables.")
    raw = solution.raw
    time = next((n for n in names if n in ("t", "time")), None)
    if isinstance(raw, PolynomialResult) and raw.problem:
        time = raw.problem.time
    space = [n for n in names if n != time]
    dom = model.domains

    if len(names) == 1 or (time and len(space) == 1):
        x = names[0] if len(names) == 1 else space[0]
        grid = np.linspace(dom[x].start, dom[x].end, 401)
        times = [None] if len(names) == 1 else list(np.linspace(dom[time].start, dom[time].end, 6))
        curves = [solution(**({x: grid} if t is None else {x: grid, time: t})) for t in times]
        fields = list(curves[0])
        fig, axs = plt.subplots(len(fields), 1, figsize=(7, 2.6 * len(fields) + 0.8), sharex=True, squeeze=False)
        for ax, f in zip(axs[:, 0], fields):
            for k, (t, c) in enumerate(zip(times, curves)):
                shade = plt.get_cmap("viridis")(0.9 * k / max(len(times) - 1, 1))
                ax.plot(grid, c[f].real, color=shade, label=None if t is None else f"{time} = {t:.3g}")
            ax.set_ylabel(f)
            ax.grid(alpha=0.3)
        axs[-1, 0].set_xlabel(x)
        if len(times) > 1:
            axs[0, 0].legend(fontsize=8)
    else:
        a, b = space[:2]
        n = 121
        ga, gb = np.meshgrid(np.linspace(dom[a].start, dom[a].end, n), np.linspace(dom[b].start, dom[b].end, n))
        rest = {k: np.full(ga.size, dom[k].end if k == time else 0.5 * (dom[k].start + dom[k].end)) for k in names}
        points = {**rest, a: ga.ravel(), b: gb.ravel()}
        mask = inside_parts(model, points)
        values = solution(**{k: v[mask] for k, v in points.items()})
        fig, axs = plt.subplots(1, len(values), figsize=(4.6 * len(values), 4), squeeze=False)
        for ax, (f, v) in zip(axs[0], values.items()):
            full = np.full(ga.size, np.nan)
            full[mask] = v.real
            image = ax.pcolormesh(ga, gb, full.reshape(ga.shape), shading="gouraud" if mask.all() else "nearest")
            fig.colorbar(image, ax=ax)
            ax.set(title=f, xlabel=a, ylabel=b, aspect="equal")
        fixed = [f"{k} = {rest[k][0]:.3g}" for k in names if k not in (a, b)]
        if fixed:
            fig.suptitle(", ".join(fixed))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
