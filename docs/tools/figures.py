"""Solve the tutorial models and draw every figure and animation of the documentation.

    pip install -e ".[plot]"          # animations also need ffmpeg on the PATH
    python docs/tools/figures.py              # everything
    python docs/tools/figures.py guitar blade # only these

Each function solves its model with pdae-asymp and prints the numbers quoted in the text,
with the true error where an exact solution is known.
"""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import checkout  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline
from PIL import Image
from scipy.ndimage import binary_dilation

from pdae_asymp import TaylorConfig, parse_modelica_file, solve

ROOT = Path(__file__).parents[2]
DOCS, EXAMPLES = ROOT / "docs/modules/ROOT/attachments", ROOT / "examples"
OUT = ROOT / "docs/modules/ROOT/images"

PAPER, INK, MUTED, GRID = "#fffefb", "#1d1c1a", "#6b675f", "#e4e0d7"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
# Even steps in lightness, dark to bright, so that a field reads the same in print and with colour blindness:
# glowing for temperatures, water for other magnitudes, and two hues that meet in the colour of the page for signs.
HEAT = LinearSegmentedColormap.from_list("heat", matplotlib.colormaps["inferno"](np.linspace(0.1, 0.96, 256)), N=1024)
WATER = LinearSegmentedColormap.from_list("water", ["#0d1b3e", "#1b4b7f", "#1f7f96", "#3fb28f", "#a5d96a", "#fdf5a6"], N=1024)
SIGNED = LinearSegmentedColormap.from_list(
    "signed", ["#08306b", "#1c64a8", "#5ba3d0", "#b7d6ea", "#faf8f3", "#fbc3a4", "#f0764b", "#c5231f", "#6d0010"], N=1024
)
plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "font.size": 11,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})  # fmt: skip


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with io.BytesIO() as big:  # drawn twice as large and scaled down, so that no edge shows steps
        fig.savefig(big, dpi=440, format="png")
        picture = Image.open(big).convert("RGB")
        picture = picture.resize((picture.width // 2, picture.height // 2), Image.Resampling.LANCZOS)
    picture.save(OUT / f"{name}.webp", quality=92, method=6)
    plt.close(fig)
    print(f"  {name}.webp {(OUT / f'{name}.webp').stat().st_size / 1024:.0f} kB")


def animate(fig, draw, frames: int, name: str, fps: int = 30, gif: bool = False) -> None:
    """Render frames and encode them as MP4 (and GIF for the README), with the first frame as poster."""
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(frames):
            draw(k)
            fig.savefig(f"{tmp}/{k:04d}.png", dpi=300)
        source = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/%04d.png"]
        even = "scale=trunc(iw/4)*2:trunc(ih/4)*2:flags=lanczos"  # half the size, so that edges are smooth
        quality = ["-c:v", "libx264", "-crf", "24", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        subprocess.run([*source, "-vf", even, *quality, "-map_metadata", "-1", str(OUT / f"{name}.mp4")], check=True)
        if gif:
            palette = "fps=20,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p]"
            palette += ";[b][p]paletteuse=dither=none"
            subprocess.run([*source, "-vf", palette, str(OUT / f"{name}.gif")], check=True)
    draw(frames // 3)
    save(fig, f"{name}-still")
    print(f"  {name}.mp4 {(OUT / f'{name}.mp4').stat().st_size / 1024:.0f} kB")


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


def paint(ax, data, cmap, vmin=None, vmax=None, levels=None, line=1.4, contour_color="#ffffff90"):
    x, y, z, inside, path = data
    vmin = np.min(z[inside]) if vmin is None else vmin
    vmax = np.max(z[inside]) if vmax is None else vmax
    patch = PathPatch(path, facecolor="none", edgecolor=INK if line else "none", linewidth=line, zorder=5)
    ax.add_patch(patch)
    half = 0.5 * (x[0, 1] - x[0, 0])  # the values belong to the centres of the pixels
    extent = (x[0, 0] - half, x[0, -1] + half, y[0, 0] - half, y[-1, 0] + half)
    image = ax.imshow(np.ma.masked_invalid(z), extent=extent, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
                      interpolation="bilinear", zorder=2)  # fmt: skip
    image.set_clip_path(patch)
    if levels is not None:
        lines = ax.contour(x, y, z, levels=levels, colors=contour_color, linewidths=0.9, linestyles="solid", zorder=3)
        lines.set_clip_path(patch)
    ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")
    ax.axis("off")
    return image


def bar(fig, image, ax, label: str) -> None:
    c = fig.colorbar(image, ax=ax, shrink=0.75, pad=0.03, aspect=24)
    c.outline.set_visible(False)
    c.set_label(label, color=MUTED)


# ---------------------------------------------------------------------------------------------


def annulus() -> None:
    model = parse_modelica_file(EXAMPLES / "annulus.pmo")
    part = model.geometries["Omega"].geometry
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
    s = load(EXAMPLES / "annulus.pmo")
    print(f"  true error {np.max(np.abs(s(x=px, y=py)['u'] - np.log(r) / np.log(2))):.1e}")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.3), width_ratios=(1, 1.15), layout="constrained")
    data = field_on(part, lambda x, y: at(s, x, y)["u"])
    bar(fig, paint(a, data, WATER, levels=np.arange(0.1, 1, 0.1)), a, "u")
    a.set_title("One formula on the CAD outline")
    d, free, e = np.array(rows).T
    b.semilogy(d, e, "o-", color=BLUE, markersize=7, markeredgecolor=PAPER)
    for k in (1, 5, 9, 13):
        b.annotate(f"{int(free[k])} numbers", (d[k], e[k]), textcoords="offset points", xytext=(9, 5), color=INK, fontsize=10)
    b.set(xlabel="polynomial degree", xlim=(2, 21))
    b.set_title("One warm edge: error over the degree")
    save(fig, "annulus")


def family() -> None:
    from pdae_asymp import AsymptoticPdeSolve

    x, y = sp.symbols("x y", real=True)
    u = sp.Function("u")(x, y)
    general = sp.expand(AsymptoticPdeSolve([sp.Eq(u.diff(x, 2) + u.diff(y, 2), 0)], [u], [x, y], (5, 5))[u])
    free = sorted(general.atoms(sp.Indexed), key=lambda a: (sum(a.indices), a.indices))
    print("  general solution:", general)
    members = [(a, general.coeff(a)) for a in free if sum(a.indices) >= 1][:8]
    fig, axs = plt.subplots(2, 4, figsize=(10, 5.6), layout="constrained")
    gx, gy = np.meshgrid(np.linspace(-1, 1, 200), np.linspace(-1, 1, 200))
    for ax, (_, p) in zip(axs.flat, members):
        assert sp.expand(p.diff(x, 2) + p.diff(y, 2)) == 0
        z = sp.lambdify((x, y), p)(gx, gy) * np.ones_like(gx)
        m = np.abs(z).max()
        ax.imshow(z, extent=(-1, 1, -1, 1), origin="lower", cmap=SIGNED, vmin=-m, vmax=m, interpolation="bilinear")
        ax.contour(gx, gy, z, levels=np.linspace(-m, m, 12), colors="#1d1c1a40", linewidths=0.6)
        ax.axis("off")
        ax.set_title(sp.latex(p, mode="inline"), fontsize=10, loc="center", fontweight="normal")
    save(fig, "family")


def guitar_modes(tol: float = 0.02):
    s = load(DOCS / "guitar_modes.pmo", n_eigenvalues=6, tol=tol, degree=22)
    values = [v.real for v in s.eigenvalues]
    for v, c in zip(values, s.raw.eigen_errors):
        print(f"  k2 = {v:.4f}, error {c:.1e}")
    return s, s.model.geometries["Top"].geometry, [f"w#{k + 1}" for k in range(6)], values


def guitar() -> None:
    s, part, names, values = guitar_modes()
    fig, axs = plt.subplots(1, 6, figsize=(12, 3.1), layout="constrained")
    for ax, n, v in zip(axs, names, values):
        x, y, z, inside, path = field_on(part, lambda a, b, n=n: at(s, a, b)[n].real)
        paint(ax, (x, y, z / np.max(np.abs(z[inside])), inside, path), SIGNED, -1, 1)
        ax.set_title(f"{np.sqrt(v / values[0]):.2f} f₁", loc="center", fontsize=12)
    save(fig, "guitar-modes")


def blade() -> None:
    s = load(DOCS / "blade_cooling.pmo", tol=5e-3)
    part = s.model.geometries["Blade"].geometry
    data = field_on(part, lambda x, y: at(s, x, y)["T"].real, n=700)
    z, inside = data[2], data[3]
    print(f"  T from {z[inside].min():.3f} to {z[inside].max():.3f}")
    fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
    bar(fig, paint(ax, data, HEAT, levels=np.arange(0.05, 1, 0.05)), ax, "0 = cooling air, 1 = hot gas")
    ax.set_title("Temperature in a cooled turbine blade")
    save(fig, "blade")


def breathing() -> None:
    s = load(EXAMPLES / "breathing_disk.pmo")
    part = s.model.geometries["Disk"].geometry
    rng = np.random.default_rng(2)
    t, r, a = rng.random(5000), np.sqrt(rng.random(5000)), rng.random(5000) * 2 * np.pi
    r = r * (1 + 0.3 * np.sin(2 * t))
    x, y = r * np.cos(a), r * np.sin(a)
    print(f"  true error {np.max(np.abs(s(x=x, y=y, t=t)['u'] - np.exp(-2 * t) * np.cos(x) * np.cos(y))):.1e}")
    fig = plt.figure(figsize=(8, 4.5))
    left, right = fig.add_axes((0.02, 0.05, 0.5, 0.82)), fig.add_axes((0.62, 0.16, 0.34, 0.66))
    times = np.concatenate([np.linspace(0, 1, 90), np.linspace(1, 0, 60)[1:-1]])
    line = np.linspace(-1.3, 1.3, 201)

    def u(x, y, now):
        return at(s, x, y, t=now)["u"]

    title = fig.text(0.03, 0.92, "", fontsize=13, fontweight="bold")

    def draw(k: int) -> None:
        now = float(times[k])
        left.clear()
        paint(left, field_on(part, lambda a, b: u(a, b, now), n=170, t=now), HEAT, 0, 1, levels=np.arange(0.1, 1, 0.1))
        left.set(xlim=(-1.36, 1.36), ylim=(-1.36, 1.36))
        radius = 1 + 0.3 * np.sin(2 * now)
        right.clear()
        inner = line[np.abs(line) <= radius]
        right.plot(inner, u(inner, 0 * inner, now), color=ORANGE)
        right.plot([-radius, radius], u(np.array([-radius, radius]), np.zeros(2), now), "o", color=INK, markersize=7)
        right.set(xlim=(-1.36, 1.36), ylim=(0, 1.05), xlabel="x", title="u along the diameter")
        title.set_text(f"One polynomial in x, y and t:  t = {now:.2f},  R = {radius:.2f}")

    animate(fig, draw, len(times), "breathing-disk")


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
    fig, ax = plt.subplots(figsize=(9.5, 5.2), layout="constrained")
    m = np.abs(curl).max()
    image = ax.imshow(curl, extent=(-0.5, 1, -0.5, 0.5), origin="lower", cmap=SIGNED, vmin=-m, vmax=m, interpolation="bilinear")
    # The flow follows the level lines of the stream function, which is an integral of the polynomials.
    start = sp.integrate(sp.expand(p["v"].subs(sy, 0)), sx)
    stream = sp.integrate(sp.expand(p["u"]), sy) - (start - start.subs(sx, 1))
    psi = sp.lambdify((sx, sy), sp.expand(stream - sp.integrate(sp.expand(p["u"]), sy).subs(sy, 0)))(x, y)
    levels = np.sort(np.concatenate([sign * np.array([0.004, 0.015, 0.03, *np.arange(0.055, 0.6, 0.045)]) for sign in (1, -1)]))
    lines = ax.contour(x, y, psi, levels=levels, colors="#1d1c1ab0", linewidths=0.9, linestyles="solid")
    speed = sp.lambdify((sx, sy), (p["u"], p["v"]))
    for k, group in enumerate(lines.allsegs):
        for way in group:
            length = np.r_[0, np.cumsum(np.hypot(*np.diff(way, axis=0).T))]
            if length[-1] > 0.15:
                middle = (0.5, 0.32, 0.68, 0.41, 0.77)[k % 5] * length[-1]  # not all arrows below each other
                a, b = (np.array([np.interp(d, length, c) for c in way.T]) for d in (middle, middle + 0.004))
                if np.dot(speed(*a), b - a) < 0:
                    a, b = b, a
                ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": "#1d1c1a", "linewidth": 0, "mutation_scale": 9, "shrinkA": 0, "shrinkB": 0})
    ax.set(xlim=(-0.5, 1), ylim=(-0.5, 0.5), xlabel="x", ylabel="y")
    ax.grid(False)
    bar(fig, image, ax, "vorticity ∂v/∂x − ∂u/∂y")
    ax.set_title("Kovasznay flow at Re = 40")
    save(fig, "kovasznay")


def pendulum() -> None:
    start = time.time()
    s = solve(parse_modelica_file(DOCS / "triple_pendulum.mo"))
    print(f"triple_pendulum: {s.status}, est. {s.estimated_error:.1e}, {time.time() - start:.1f} s, {s.raw.info}")
    t = np.linspace(0, 8, 2001)
    v = s(time=t)
    px = np.stack([0 * t, *(v[f"x[{k}]"] for k in (1, 2, 3))])
    py = np.stack([0 * t, *(v[f"y[{k}]"] for k in (1, 2, 3))])
    rods = np.max(np.abs(np.hypot(np.diff(px, axis=0), np.diff(py, axis=0)) - 1))
    energy = sum(0.5 * (v[f"vx[{k}]"] ** 2 + v[f"vy[{k}]"] ** 2) + 9.81 * v[f"y[{k}]"] for k in (1, 2, 3))
    print(f"  largest change of a rod length {rods:.1e}, of the energy {np.max(np.abs(energy)):.1e}")
    fig = plt.figure(figsize=(8, 4.5))
    ax, side = fig.add_axes((0.0, 0.0, 0.56, 1)), fig.add_axes((0.64, 0.17, 0.33, 0.66))
    fig.text(0.6, 0.91, "Triple pendulum, index-3 DAE", fontsize=13, fontweight="bold")
    frames, tail = 240, 260

    def draw(k: int) -> None:
        i = int(k * 2000 / (frames - 1))
        ax.clear()
        lo = max(0, i - tail)
        n = max(i - lo, 1)
        for j in range(lo, i, 4):
            fade = ((j - lo) / n) ** 1.5
            ax.plot(px[3, j : j + 5], py[3, j : j + 5], color=ORANGE, alpha=fade, linewidth=2.2, solid_capstyle="butt")
        ax.plot(px[:, i], py[:, i], color=INK, linewidth=2.4)
        ax.plot(px[1:, i], py[1:, i], "o", color=BLUE, markersize=13, markeredgecolor=PAPER, markeredgewidth=2)
        ax.plot(0, 0, "s", color=INK, markersize=7)
        ax.set(xlim=(-3.3, 3.3), ylim=(-3.3, 3.3), aspect="equal")
        ax.axis("off")
        side.clear()
        side.plot(t, v["f[1]"], color=GRID, linewidth=1.4)
        side.plot(t[: i + 1], v["f[1]"][: i + 1], color=BLUE)
        side.set(xlim=(0, 8), xlabel="time", title="Force in the first rod")

    animate(fig, draw, frames, "triple-pendulum")


def layers() -> None:
    """Where one Taylor polynomial stops, and what WKB gives there."""
    model = parse_modelica_file(EXAMPLES / "boundary_layer.pmo")
    x = np.linspace(0, 1, 2001)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.3), layout="constrained")
    text = (EXAMPLES / "boundary_layer.pmo").read_text(encoding="utf-8")
    from pdae_asymp import parse_modelica_source

    for eps, color in ((0.1, BLUE), (0.03, AQUA), (0.01, ORANGE)):
        model = parse_modelica_source(text.replace("eps = 0.05", f"eps = {eps}"))
        exact = -np.expm1(-x / eps) / -np.expm1(-1 / eps)
        d, e = [], []
        for degree in (6, 10, 14, 20, 26, 32, 40, 50, 60, 75, 90, 110, 130, 150):
            s = solve(model, "polynomial", taylor=TaylorConfig(degree=degree, tol=1e-12))
            d.append(degree)
            e.append(max(np.max(np.abs(s(x=x)["u"] - exact)), 1e-16))
        print(f"  eps {eps}: " + " ".join(f"{i}:{j:.0e}" for i, j in zip(d, e)))
        a.semilogy(d, e, "o-", color=color, markersize=6, markeredgecolor=PAPER, label=f"ε = {eps}")
    a.set(xlabel="polynomial degree")
    a.set_title("Boundary layer: true error")
    a.legend()
    from scipy.special import airy

    airy_model = parse_modelica_file(EXAMPLES / "airy.pmo")
    z = np.linspace(1, 10, 400)
    x = airy_model.domains["x"].symbol
    for order, color in ((1, ORANGE), (2, AQUA), (3, BLUE)):
        expr = solve(airy_model, "wkb", order=order).polynomials()["y"]
        constants = sorted(expr.free_symbols - {x}, key=str)
        decays = [c for c in constants if sp.limit(expr.coeff(c), x, sp.oo) == 0]
        shape = sp.lambdify(x, expr.subs({c: int(c in decays) for c in constants}))(z)
        approx = shape / (2 * np.sqrt(np.pi))  # Ai(x) decays with this factor
        error = np.abs(approx / airy(z)[0] - 1)
        print(f"  WKB order {order}: error {error[0]:.1e} at x = 1, {error[-1]:.1e} at x = 10")
        b.semilogy(z, error, color=color, label=f"order {order}")
    b.set(xlabel="x")
    b.set_title("WKB for Airy's equation: relative error")
    b.legend()
    save(fig, "limits")


def beam() -> None:
    s = load(EXAMPLES / "cantilever_modes.pmo", n_eigenvalues=4)
    x = np.linspace(0, 1, 300)
    v = s(x=x)
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for n, k, color in zip(v, s.eigenvalues, (BLUE, ORANGE, AQUA, VIOLET)):
        w = v[n].real / v[n].real[-1]
        ax.plot(x, w, color=color, label=f"k = {k.real:.4f}")
    ax.set(xlabel="x", ylabel="deflection", xlim=(0, 1))
    ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "cantilever")


ALL = {f.__name__: f for f in (annulus, family, guitar, blade, breathing, flow, pendulum, layers, beam)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
