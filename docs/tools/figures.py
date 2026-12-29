"""Solve the first tutorial models and draw their charts; the films are in figures_films.py.

    pip install -e ".[plot]"
    python docs/tools/figures.py              # everything
    python docs/tools/figures.py flow beam    # only these

Each function solves its model with pdae-asymp and prints the numbers quoted in the text,
with the true error where an exact solution is known.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import checkout  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import numpy as np
import sympy as sp
from charts import chart, narrow, panels
from matplotlib.path import Path as Outline
from scipy.ndimage import binary_dilation
from studio import HEAT, SIGNED, WATER, legend  # noqa: F401

from pdae_asymp import TaylorConfig, parse_modelica_file, solve

ROOT = Path(__file__).parents[2]
DOCS, EXAMPLES = ROOT / "docs/modules/ROOT/attachments", ROOT / "examples"


def load(path: Path, **options):
    start = time.time()
    solution = solve(parse_modelica_file(path), taylor=TaylorConfig(**options))
    info = solution.raw.info
    print(f"{path.name}: {solution.status}, est. {solution.estimated_error:.1e}, {time.time() - start:.1f} s, {info}")
    return solution


def at(solution, x, y, **rest):
    """Evaluate, taking points a pixel outside the bounding box from its edge."""
    dx, dy = (solution.model.domains[n] for n in ("x", "y"))
    fixed = {k: np.full(np.shape(x), v) for k, v in rest.items()}
    return solution(x=np.clip(x, dx.start, dx.end), y=np.clip(y, dy.start, dy.end), **fixed)


def part(solution, name: str):
    return solution.model.geometries[name].geometry


def field(solution, expression):
    """A function of x and y from a function of the values of all unknowns."""
    return lambda x, y: expression(solution(x=clip(solution, "x", x), y=clip(solution, "y", y)))


def clip(solution, name: str, values):
    d = solution.model.domains[name]
    return np.clip(values, d.start, d.end)


def beside_hole(solution, expr: str, radius: float):
    """An expression on a plate with a round hole at the origin; inside the hole the value at its edge continues."""

    def f(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        r, a = np.hypot(x, y), np.arctan2(y, x)
        r = np.maximum(r, radius * (1 + 1e-10))
        return solution.evaluate(expr, x=np.maximum(r * np.cos(a), 0), y=np.maximum(r * np.sin(a), 0))

    return f


def outline(geometry, **values) -> Outline:
    """The exact CAD outline as a matplotlib path; holes stay holes."""
    place = {sp.Symbol(k, real=True): v for k, v in values.items()} or None
    edges = list(geometry.boundary_polylines(n=600, values=place))
    size = np.ptp(np.vstack(edges), axis=0).max()
    loops = []
    while edges:  # join the edges end to end
        loop = edges.pop(0)
        while np.linalg.norm(loop[0] - loop[-1]) > 1e-6 * size and edges:
            gaps = [(min(np.linalg.norm(e[0] - loop[-1]), np.linalg.norm(e[-1] - loop[-1])), k) for k, e in enumerate(edges)]
            gap, k = min(gaps)
            if gap > 1e-4 * size:
                break
            e = edges.pop(k)
            loop = np.vstack([loop, e if np.linalg.norm(e[0] - loop[-1]) <= gap else e[::-1]])
        steps = np.linalg.norm(loop - np.roll(loop, 1, axis=0), axis=1)
        loops.append(loop[steps > 1e-7 * size])  # a corner that stands there twice would be drawn with a spike
    area = [0.5 * np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]) for p in loops]
    outer = int(np.argmax(np.abs(area)))
    # Holes run the other way round, so that they are cut out of the filled shape.
    loops = [p if (area[k] > 0) == (k == outer) else p[::-1] for k, p in enumerate(loops)]
    parts = [Outline(np.vstack([p, p[:1]]), closed=True) for p in loops]
    return Outline.make_compound_path(*parts)


def field_on(geometry, function, n: int = 420, pad: float = 0.02, **values):
    """Sample `function(x, y)` on pixels around the part; pixels outside are cut off by the outline."""
    path = outline(geometry, **values)
    lo, hi = path.vertices.min(0), path.vertices.max(0)
    margin = pad * (hi - lo).max()
    lo, hi = lo - margin, hi + margin
    step = (hi - lo).max() / n
    x, y = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step))
    place = {sp.Symbol(k, real=True): v for k, v in values.items()} or None
    inside = geometry.contains_points(np.column_stack([x.ravel(), y.ravel()]), values=place).reshape(x.shape)
    near = inside.copy()
    for _ in range(3):  # a few pixels beyond the edge, so that the cut is clean
        grown = near.copy()
        grown[1:] |= near[:-1]
        grown[:-1] |= near[1:]
        grown[:, 1:] |= near[:, :-1]
        grown[:, :-1] |= near[:, 1:]
        near = grown
    values = np.asarray(function(x[near], y[near]))
    z = np.full(x.shape, np.nan, dtype=np.result_type(values, float))
    z[near] = values
    return x, y, z, inside, path


def field_on_all(parts, n: int = 420, pad: float = 0.02):
    """The same for several parts that touch, as one picture; two pictures side by side would show a seam."""
    paths = [outline(g) for g, _ in parts]
    every = np.vstack([p.vertices for p in paths])
    lo, hi = every.min(0), every.max(0)
    margin = pad * (hi - lo).max()
    lo, hi = lo - margin, hi + margin
    step = (hi - lo).max() / n
    x, y = np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step))
    spots = np.column_stack([x.ravel(), y.ravel()])
    own = [g.contains_points(spots).reshape(x.shape) for g, _ in parts]
    near = [binary_dilation(m, iterations=3) for m in own]
    found = [np.asarray(f(x[m], y[m])) for (_, f), m in zip(parts, near)]
    z = np.full(x.shape, np.nan, dtype=np.result_type(*found, float))
    for m, v in zip(near, found):
        z[m] = v
    for k, m in enumerate(own):  # inside a part, its own values count
        z[m] = found[k][m[near[k]]]
    return x, y, z, np.any(own, axis=0), Outline.make_compound_path(*paths)


# ---------------------------------------------------------------------------------------------


def annulus() -> None:
    """How fast the error falls; the part itself is drawn by figures_parts.py."""
    model = parse_modelica_file(EXAMPLES / "annulus.pmo")
    rng = np.random.default_rng(1)
    r, phi = 1 + rng.random(4000), rng.random(4000) * np.pi / 2
    px, py = r * np.cos(phi), r * np.sin(phi)
    warm = parse_modelica_file(DOCS / "warm_edge.pmo")
    best = solve(warm, "polynomial", taylor=TaylorConfig(degree=24, tol=1e-12))(x=px, y=py)["T"]
    rows = []
    for degree in range(3, 17):
        s = solve(warm, "polynomial", taylor=TaylorConfig(degree=degree, tol=1e-12))
        error = np.max(np.abs(s(x=px, y=py)["T"] - best)) / 80
        rows.append((degree, s.raw.info["free_coefficients"], error))
        print(f"  one warm edge, degree {degree}: {rows[-1][1]} free coefficients, difference from degree 24 {error:.1e}")
    s = solve(model, taylor=TaylorConfig())
    print(f"  true error {np.max(np.abs(s(x=px, y=py)['u'] - np.log(r) / np.log(2))):.1e}")
    d, free, e = np.array(rows).T

    def draw(fig, c) -> None:
        ax = fig.subplots()
        ax.semilogy(d, e, "o-", color=c.blue)
        for k in (1, 5, 9, 13):
            ax.annotate(f"{int(free[k])} numbers", (d[k], e[k]), textcoords="offset points", xytext=(9, 5))
        ax.set(xlabel="polynomial degree", ylabel="error", xlim=(2.5, 18.5 if not narrow(fig) else 20.5), xticks=range(4, 17, 4), yticks=10.0 ** np.arange(-12, -2, 2))

    chart("annulus-error", draw, 3.4, 3.2)


def guitar_modes(tol: float = 0.02):
    s = load(DOCS / "guitar_modes.pmo", n_eigenvalues=6, tol=tol, degree=22)
    values = [v.real for v in s.eigenvalues]
    for v, c in zip(values, s.raw.eigen_errors):
        print(f"  k2 = {v:.4f}, error {c:.1e}")
    return s, s.model.geometries["Top"].geometry, [f"w#{k + 1}" for k in range(6)], values


def flow() -> None:
    s = load(EXAMPLES / "kovasznay.pmo", degree=25)
    lam = 20 - np.sqrt(400 + 4 * np.pi**2)
    x, y = np.meshgrid(np.linspace(-0.5, 1, 601), np.linspace(-0.5, 0.5, 401))
    v = s(x=x, y=y)
    print(f"  true error u {np.max(np.abs(v['u'] - 1 + np.exp(lam * x) * np.cos(2 * np.pi * y))):.1e}")
    p = s.polynomials()
    sx, sy = (s.model.domains[n].symbol for n in ("x", "y"))
    curl = sp.lambdify((sx, sy), p["v"].diff(sx) - p["u"].diff(sy))(x, y)
    true = (lam**2 / (2 * np.pi) - 2 * np.pi) * np.exp(lam * x) * np.sin(2 * np.pi * y)
    print(f"  true relative error of the vorticity {np.max(np.abs(curl - true)) / np.max(np.abs(true)):.1e}")
    divergence = sp.lambdify((sx, sy), p["u"].diff(sx) + p["v"].diff(sy))(x, y)
    print(f"  largest divergence {np.max(np.abs(divergence)):.1e}")
    m = np.abs(curl).max()
    # The flow follows the level lines of the stream function, which is an integral of the polynomials.
    start = sp.integrate(sp.expand(p["v"].subs(sy, 0)), sx)
    stream = sp.integrate(sp.expand(p["u"]), sy) - (start - start.subs(sx, 1))
    psi = sp.lambdify((sx, sy), sp.expand(stream - sp.integrate(sp.expand(p["u"]), sy).subs(sy, 0)))(x, y)
    levels = np.sort(np.concatenate([sign * np.array([0.004, 0.015, 0.03, *np.arange(0.055, 0.6, 0.045)]) for sign in (1, -1)]))
    speed = sp.lambdify((sx, sy), (p["u"], p["v"]))

    def draw(fig, c) -> None:
        ax = fig.add_axes((0, 0, 1, 1))
        fig.set_layout_engine("none")
        ax.imshow(curl, extent=(-0.5, 1, -0.5, 0.5), origin="lower", cmap=SIGNED, vmin=-m, vmax=m, interpolation="bicubic", aspect="auto")
        lines = ax.contour(x, y, psi, levels=levels, colors="#10182890", linewidths=0.9 if not narrow(fig) else 0.6, linestyles="solid")
        for k, group in enumerate(lines.allsegs):
            for way in group:
                length = np.r_[0, np.cumsum(np.hypot(*np.diff(way, axis=0).T))]
                if length[-1] > 0.15:
                    middle = (0.5, 0.32, 0.68, 0.41, 0.77)[k % 5] * length[-1]  # not all arrows below each other
                    a, b = (np.array([np.interp(d, length, q) for q in way.T]) for d in (middle, middle + 0.004))
                    if np.dot(speed(*a), b - a) < 0:
                        a, b = b, a
                    ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": "#101828", "linewidth": 0, "mutation_scale": 11 if not narrow(fig) else 7, "shrinkA": 0, "shrinkB": 0})
        ax.set(xlim=(-0.5, 1), ylim=(-0.5, 0.5))
        ax.axis("off")

    chart("kovasznay", draw, 8 / 1.5, 3.6 / 1.5)
    legend("kovasznay", ("vorticity ∂v/∂x − ∂u/∂y", SIGNED, {0.5 + 0.5 * v / m: f"{v:g}" for v in (-8, -4, 0, 4, 8)}))


def layers() -> None:
    """Where one Taylor polynomial stops, and what WKB gives there."""
    model = parse_modelica_file(EXAMPLES / "boundary_layer.pmo")
    x = np.linspace(0, 1, 2001)
    falls, waves = [], []
    text = (EXAMPLES / "boundary_layer.pmo").read_text(encoding="utf-8")
    from pdae_asymp import parse_modelica_source

    for eps in (0.1, 0.03, 0.01):
        model = parse_modelica_source(text.replace("eps = 0.05", f"eps = {eps}"))
        exact = -np.expm1(-x / eps) / -np.expm1(-1 / eps)
        d, e = [], []
        for degree in (6, 10, 14, 20, 26, 32, 40, 50, 60, 75, 90, 110, 130, 150):
            s = solve(model, "polynomial", taylor=TaylorConfig(degree=degree, tol=1e-12))
            d.append(degree)
            e.append(max(np.max(np.abs(s(x=x)["u"] - exact)), 1e-16))
        print(f"  eps {eps}: " + " ".join(f"{i}:{j:.0e}" for i, j in zip(d, e)))
        falls.append((d, e, f"ε = {eps}"))
    from scipy.special import airy

    airy_model = parse_modelica_file(EXAMPLES / "airy.pmo")
    z = np.linspace(1, 10, 400)
    x = airy_model.domains["x"].symbol
    for order in (1, 2, 3):
        expr = solve(airy_model, "wkb", order=order).polynomials()["y"]
        constants = sorted(expr.free_symbols - {x}, key=str)
        decays = [c for c in constants if sp.limit(expr.coeff(c), x, sp.oo) == 0]
        shape = sp.lambdify(x, expr.subs({c: int(c in decays) for c in constants}))(z)
        approx = shape / (2 * np.sqrt(np.pi))  # Ai(x) decays with this factor
        error = np.abs(approx / airy(z)[0] - 1)
        print(f"  WKB order {order}: error {error[0]:.1e} at x = 1, {error[-1]:.1e} at x = 10")
        waves.append((error, f"order {order}"))

    def draw(fig, c) -> None:
        a, b = panels(fig)
        for (d, e, name), color in zip(falls, c.series):
            a.semilogy(d, e, "o-", color=color, markersize=5.5, label=name)
        a.set(xlabel="polynomial degree", yticks=10.0 ** np.arange(-16, 1, 4), title="Boundary layer: true error")
        a.legend(loc="upper right")
        for (error, name), color in zip(waves, c.series):
            b.semilogy(z, error, color=color)
            b.annotate(name, (z[-1], error[-1]), xytext=(6, 0), textcoords="offset points", va="center")
        b.set(xlabel="x", xlim=(1, 12.4), xticks=range(2, 11, 2), title="WKB for Airy's equation: relative error")

    chart("limits", draw, 3.7, 6.0)


def beam() -> None:
    s = load(EXAMPLES / "cantilever_modes.pmo", n_eigenvalues=4)
    x = np.linspace(0, 1, 300)
    v = s(x=x)
    shapes = [(v[n].real / v[n].real[-1], k.real) for n, k in zip(v, s.eigenvalues)]

    def draw(fig, c) -> None:
        ax = fig.subplots()
        for (w, k), color in zip(shapes, c.series):
            ax.plot(x, w, color=color, label=f"k = {k:.4f}")
        ax.set(xlabel="distance from the clamp / length", ylabel="deflection", xlim=(0, 1))
        fig.legend(ncols=4 if not narrow(fig) else 2, loc="outside upper left")

    chart("cantilever", draw, 3.6, 3.8)


ALL = {f.__name__: f for f in (annulus, flow, layers, beam)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
