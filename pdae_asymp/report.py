"""Text, JSON, CSV and plot output for solutions of any method."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import sympy as sp

from .api import Solution
from .geometry import _inside_loops, _joined, _outlines, _signed_area
from .lambdas import lambdify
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
        if found := defined_errors(solution):
            out["errors_of_defined_fields"] = found
        out["info"] = {k: json_number(v) if isinstance(v, float) else v for k, v in raw.info.items()}
        if raw.eigenvalues:
            out["eigenvalues"] = [json_number(v) for v in raw.eigenvalues]
            out["eigenvalue_errors"] = raw.eigen_errors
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
        "series": "Series",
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
                value = ("\n" + 16 * " " if key == "series" else ", ").join(map(str, value))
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
            lines.append(f"  {k:>2}  {v.real:.12g}{f' {v.imag:+.12g}j' if v.imag else ''}   (error {drift:.1e})")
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
        groups = _own_coordinates(model)
        for used, names in groups.items() if len(groups) > 1 else [(tuple(model.domains), None)]:
            lines += ([""] if lines[-1] and not lines[-1].endswith("---") else []) + table(sample_columns(solution, used, names))
        if found := defined_errors(solution):
            lines.append("Estimated largest error here: " + ", ".join(f"{n} {e:.1e}" for n, e in found.items()))
    if solution.notes:
        lines.append("")
        lines += [f"Note: {n}" for n in solution.notes]
    if solution.warnings:
        lines.append("\n--- Warnings ---")
        lines += [f"  [!] {w}" for w in solution.warnings]
    return "\n".join(lines)


def defined_errors(solution: Solution) -> dict[str, float]:
    """The errors of fields that are declared with their value, such as a flux, at the places of the table.

    They often contain derivatives, so that the error of the unknowns says little about them.
    """
    names = list(solution.model.metadata.get("defined", {}))
    columns = sample_columns(solution) if names else {}
    points = {n: v for n, v in columns.items() if n in solution.model.domains}
    found = {n: solution.error_of(lambda s, n=n: s(**points)[n]) for n in names if n in columns}
    return {n: e for n, e in found.items() if e is not None}


def _own_coordinates(model) -> dict[tuple[str, ...], list[str]]:
    """The unknowns by the coordinates on which they depend."""
    groups: dict[tuple[str, ...], list[str]] = {}
    for name, f in model.fields.items():
        if not f.is_eigenvalue:
            groups.setdefault(tuple(n for n in model.domains if n in f.domain_args), []).append(name)
    return groups


def _some_place(model) -> dict[str, float]:
    """The point of the domain, and of its parts, closest to the centre."""
    middle = {n: 0.5 * (d.start + d.end) for n, d in model.domains.items()}
    for g in model.geometries.values():
        own = list(g.coord_names)
        axes = [np.linspace(model.domains[n].start, model.domains[n].end, 25 if len(own) < 3 else 13) for n in own]
        points = {n: m.ravel() for n, m in zip(own, np.meshgrid(*axes, indexing="ij"))}
        others = {n: np.full(points[own[0]].size, v) for n, v in middle.items() if n not in own}
        inside = g.geometry.contains({**others, **points})
        if inside.any():
            far = sum(((points[n] - middle[n]) / (model.domains[n].end - model.domains[n].start)) ** 2 for n in own)
            best = int(np.argmin(np.where(inside, far, np.inf)))
            middle.update({n: float(points[n][best]) for n in own})
    return middle


def sample_columns(
    solution: Solution, used: tuple[str, ...] | None = None, names: list[str] | None = None, limit: int = 27
) -> dict[str, np.ndarray]:
    """Rows of a table over the coordinates `used`, all by default, for some or all of the unknowns."""
    model = solution.model
    used = tuple(model.domains) if used is None else used
    per_axis = {0: 1, 1: 11, 2: 5}.get(len(used), 3)
    if len(used) < len(model.domains):
        middle = _some_place(model)
        grid = np.meshgrid(*[np.linspace(model.domains[n].start, model.domains[n].end, per_axis) for n in used], indexing="ij")
        size = per_axis ** len(used)
        points = {n: np.full(size, v) for n, v in middle.items()} | {n: m.ravel() for n, m in zip(used, grid)}
        inside = inside_parts(model, points)
        points = {n: v[inside] for n, v in points.items()}
    else:
        points = sample_grid(solution, per_axis)
    if points and not len(next(iter(points.values()))):
        points = {n: np.array([v]) for n, v in _some_place(model).items()}
    points = {k: v[:limit] for k, v in points.items()}
    values = solution(**points)
    return {**{n: points[n] for n in used}, **{n: values[n] for n in (values if names is None else names)}}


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
        fn = lambdify([model.domains[a].symbol for a in names], expr, modules=["numpy", "scipy"])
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
    dom = model.domains
    if not dom:
        raise ValueError("Nothing to plot: the model has no independent variables.")
    raw = solution.raw
    time = next((n for n in dom if n in ("t", "time")), None)
    if isinstance(raw, PolynomialResult) and raw.problem and raw.problem.time:
        time = raw.problem.time
    middle = _some_place(model)
    panels = []  # draws itself on given axes
    for used, fields in _own_coordinates(model).items():
        used = used or tuple(dom)[:1]
        space = [n for n in used if n != time]
        if solution.eigenvalues:  # one panel for every mode
            fields = [f"{f}#{k}" for f in fields for k in range(1, len(solution.eigenvalues) + 1)]
        if len(used) == 1 or (time in used and len(space) == 1):
            found = _curves(solution, middle, used[0] if len(used) == 1 else space[0], time if len(used) > 1 else None)
        else:
            found = _maps(solution, middle, space, time if time in used else None)
        panels += [(names, draw) for names, draw in found(fields)]
    flat = all(draw.__name__ == "curves" for _, draw in panels)
    if len(panels) <= 4:
        rows, columns = (len(panels), 1) if flat else (1, len(panels))
    else:
        columns = math.ceil(math.sqrt(len(panels)))
        rows = math.ceil(len(panels) / columns)
    wide, high = (7, 2.6) if flat and columns == 1 else (4.6, 2.6 if flat else 4)
    fig, axs = plt.subplots(rows, columns, figsize=(wide * columns, high * rows + 0.8 * flat), squeeze=False)
    for ax, (names, draw) in zip(axs.flat, panels):
        draw(fig, ax, ", ".join(names))
    for ax in axs.flat[len(panels) :]:
        ax.set_axis_off()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _alike(values: dict[str, np.ndarray], fields: list[str]) -> list[list[str]]:
    """Unknowns to draw together: connected ones have equal values, and many panels would only repeat them."""
    if len(fields) <= 4:
        return [[f] for f in fields]
    groups: list[list[str]] = []
    for f in fields:
        size = np.nanmax(np.abs(values[f]), initial=0.0)
        same = (g for g in groups if np.nanmax(np.abs(values[g[0]] - values[f]), initial=0.0) <= 1e-6 * size)
        if (g := next(same, None)) is not None:
            g.append(f)
        else:
            groups.append([f])
    return groups


def _curves(solution: Solution, middle: dict[str, float], x: str, time: str | None):
    """Panels of unknowns over one coordinate, at several times if they change."""
    import matplotlib.pyplot as plt

    dom = solution.model.domains
    grid = np.linspace(dom[x].start, dom[x].end, 401)
    times = [None] if time is None else list(np.linspace(dom[time].start, dom[time].end, 6))
    rows = [solution(**{**middle, x: grid, **({} if t is None else {time: t})}) for t in times]

    def found(fields):
        for names in _alike({f: np.array([r[f].real for r in rows]) for f in fields}, fields):

            def curves(fig, ax, title, f=names[0]):
                for k, (t, r) in enumerate(zip(times, rows)):
                    shade = plt.get_cmap("viridis")(0.9 * k / max(len(times) - 1, 1))
                    ax.plot(grid, r[f].real, color=shade, label=None if t is None else f"{time} = {t:.3g}")
                ax.set(xlabel=x)
                ax.set_title(title, fontsize="medium", wrap=True)
                ax.grid(alpha=0.3)
                if time is not None:
                    ax.legend(fontsize=8)

            yield names, curves

    return found


def _maps(solution: Solution, middle: dict[str, float], space: list[str], time: str | None):
    """Panels of unknowns over two coordinates, at the end of time and halfway along all others."""
    from matplotlib.patches import PathPatch

    model, (a, b) = solution.model, space[:2]
    dom, n = model.domains, 121
    part = next((g.geometry for g in model.geometries.values() if {a, b} <= set(g.coord_names)), None)
    if part is not None or model.metadata.get("system"):
        n = 361
    ga, gb = np.meshgrid(np.linspace(dom[a].start, dom[a].end, n), np.linspace(dom[b].start, dom[b].end, n))
    fixed = {k: 0.5 * (dom[k].start + dom[k].end) for k in space[2:]} | ({time: dom[time].end} if time else {})
    points = {k: np.full(ga.size, v) for k, v in {**middle, **fixed}.items()} | {a: ga.ravel(), b: gb.ravel()}
    mask = inside_parts(model, points)
    values = solution(**{k: v[mask] for k, v in points.items()})
    if not mask.any():
        raise ValueError("Nothing to plot: the part does not meet the plane halfway along the other coordinates.")
    shape = None if part is None else _shape(model, points, ga, gb, mask.reshape(ga.shape), (a, b))
    edges: list[tuple[np.ndarray, np.ndarray]] = []
    if (system := model.metadata.get("system")) and {a, b} <= set(system.names):
        place_in_space = _in_space(system, points, ga.shape, (a, b))
        if place_in_space:
            (a, b), (ga, gb), edges = place_in_space
    ratio = float(np.ptp(ga) / np.ptp(gb))
    place = ", ".join(f"{k} = {v:.3g}" for k, v in fixed.items())

    def found(fields):
        for names in _alike({f: values[f].real for f in fields}, fields):

            def maps(fig, ax, title, f=names[0]):
                full = np.zeros(ga.size)
                full[mask] = values[f].real
                full = full.reshape(ga.shape)
                if shape is not None:
                    full = full[shape.nearest]
                low, high = np.min(values[f].real), np.max(values[f].real)
                image = ax.pcolormesh(ga, gb, full, shading="gouraud", vmin=low, vmax=high, rasterized=True)
                if shape is not None:
                    ax.add_patch(PathPatch(shape.outside, facecolor=ax.get_facecolor(), edgecolor="none", zorder=1.5))
                    for ring in shape.rings:
                        ax.plot(*ring.T, color="black", linewidth=1.2, solid_capstyle="round", clip_on=False)
                for line in edges:
                    ax.plot(*line, color="black", linewidth=1.2, solid_capstyle="round", clip_on=False)
                fig.colorbar(image, ax=ax)
                ax.set(xlabel=a, ylabel=b, aspect="equal" if 0.1 <= ratio <= 10 else "auto")
                ax.set_title(f"{title}\n{place}" if place else title, fontsize="medium", wrap=True)

            yield names, maps

    return found


def _in_space(system, points: dict[str, np.ndarray], size: tuple[int, int], axes: tuple[str, str]):
    """Names and values of the two Cartesian coordinates that vary over a picture, and its edges; None for a curved surface."""
    place = {n: v.reshape(size) for n, v in system.to_cartesian(points).items()}
    whole = max(np.ptp(v) for v in place.values())
    varied = [n for n, v in place.items() if np.ptp(v) > 1e-9 * whole]
    if len(varied) != 2:
        return None
    x, y = (place[n] for n in varied)
    edges = []
    inner = {(system.names[i], 0.5 * f.shift[i]) for f in system.folds for i, k in enumerate(f.slope) if k == -1}
    for name, lines in zip(axes, (((x[:, k], y[:, k]) for k in (0, -1)), ((x[k], y[k]) for k in (0, -1)))):
        i = system.names.index(name)
        for end, line in zip((system.lo[i], system.hi[i]), lines):  # not where the coordinate closes, or on an axis
            if name not in system.periodic and not any(n == name and abs(v - end) < 1e-12 for n, v in inner):
                edges.append(line)
    return tuple(varied), (x, y), edges


@dataclass
class _Shape:
    """What hides the pixels beyond the edge of a part, so that a picture ends exactly on its outline."""

    nearest: tuple[np.ndarray, ...]  # for every pixel the closest one inside, which lends its colour
    rings: list[np.ndarray]
    outside: object  # a matplotlib path: everything but the part


def _shape(model, points: dict[str, np.ndarray], ga: np.ndarray, gb: np.ndarray, inside: np.ndarray, axes) -> _Shape:
    from matplotlib.path import Path as Outline
    from scipy.ndimage import distance_transform_edt

    rings: list[np.ndarray] = []
    for g in model.geometries.values():
        if set(axes) <= set(g.coord_names):
            if len(g.coord_names) == 2:
                now = {d.symbol: float(points[n][0]) for n, d in model.domains.items() if n not in axes}
                lines = g.geometry.boundary_polylines(values=now or None)
                if lines and tuple(g.coord_names) != tuple(axes):
                    lines = [ln[:, ::-1] for ln in lines]
                found = [_joined(lines, loop) for loop in _outlines(lines)] if lines else None
            else:
                found = None
            found = found or _section(g.geometry, points, ga, gb, axes)
            # Outer edges run one way and holes the other; a point is in the part where the turns do not cancel.
            for k, ring in enumerate(found):
                others = [r for j, r in enumerate(found) if j != k]
                hole = sum(bool(_inside_loops(ring[:1], [r], 0.0)[0]) for r in others) % 2 == 1
                rings.append(ring if (_signed_area(ring) > 0) != hole else ring[::-1])
    step = 9 * (ga[0, 1] - ga[0, 0]), 9 * (gb[1, 0] - gb[0, 0])  # wide enough to cover the rim of the picture
    (a0, a1), (b0, b1) = (ga[0, 0] - step[0], ga[0, -1] + step[0]), (gb[0, 0] - step[1], gb[-1, 0] + step[1])
    frame = np.array([(a0, b0), (a1, b0), (a1, b1), (a0, b1), (a0, b0)])
    parts = [Outline(np.vstack([r, r[:1]]), closed=True) for r in [frame, *(r[::-1] for r in rings)]]
    nearest = distance_transform_edt(~inside, return_distances=False, return_indices=True)
    return _Shape(tuple(nearest), rings, Outline.make_compound_path(*parts))


def _section(geometry, points: dict[str, np.ndarray], ga: np.ndarray, gb: np.ndarray, axes) -> list[np.ndarray]:
    """The outline of a plane cut through a body: where each line of the picture enters or leaves it."""
    import matplotlib.pyplot as plt

    def within(place: np.ndarray) -> np.ndarray:
        rest = {n: np.full(len(place), v[0]) for n, v in points.items()}
        return geometry.contains({**rest, axes[0]: place[:, 0], axes[1]: place[:, 1]})

    step = np.array([ga[0, 1] - ga[0, 0], gb[1, 0] - gb[0, 0]])
    x = np.concatenate([[ga[0, 0] - step[0]], ga[0], [ga[0, -1] + step[0]]])
    y = np.concatenate([[gb[0, 0] - step[1]], gb[:, 0], [gb[-1, 0] + step[1]]])
    gx, gy = np.meshgrid(x, y)
    mask = within(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    mask[[0, -1]] = mask[:, [0, -1]] = False
    fig, ax = plt.subplots()
    lines = [ln for ln in ax.contour(gx, gy, mask.astype(float), levels=[0.5]).allsegs[0] if len(ln) > 3]
    plt.close(fig)
    out = []
    for line in lines:  # its points lie halfway between a pixel inside and one outside
        place = (line - [x[0], y[0]]) / step
        across = np.abs(place - np.round(place)) > 0.25
        low, high = np.floor(place + 1e-6), np.ceil(place - 1e-6)
        ends = [np.where(across, e, np.round(place)).astype(int) for e in (low, high)]
        first = mask[ends[0][:, 1], ends[0][:, 0]]
        a, b = np.where(first[:, None], *ends), np.where(first[:, None], *ends[::-1])
        a, b = [x[0], y[0]] + a * step, [x[0], y[0]] + b * step
        for _ in range(20):
            middle = 0.5 * (a + b)
            hit = within(middle)[:, None]
            a, b = np.where(hit, middle, a), np.where(hit, b, middle)
        out.append(a)
    return out
