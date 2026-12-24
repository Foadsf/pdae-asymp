"""Figures and animations of the page about the Elmer cases; the same conventions as figures.py.

    python docs/tools/figures_elmer.py                # everything
    python docs/tools/figures_elmer.py waveguide      # only these
"""

from __future__ import annotations

import sys

from elmer_cases import MODELS
from figures import WATER, SIGNED, HEAT, INK, MUTED, ORANGE, PAPER, animate, field_on, field_on_all, load, outline, paint, plt, save
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline
import numpy as np


def part(solution, name: str):
    return solution.model.geometries[name].geometry


def field(solution, expression):
    """A function of x and y from a function of the values of all unknowns."""
    return lambda x, y: expression(solution(x=clip(solution, "x", x), y=clip(solution, "y", y)))


def clip(solution, name: str, values):
    d = solution.model.domains[name]
    return np.clip(values, d.start, d.end)


def frame(ax, paths) -> None:
    every = np.vstack([p.vertices for p in paths])
    lo, hi = every.min(0), every.max(0)
    pad = 0.02 * (hi - lo).max()
    ax.set(xlim=(lo[0] - pad, hi[0] + pad), ylim=(lo[1] - pad, hi[1] + pad), aspect="equal")
    ax.axis("off")


def gallery() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.4), layout="constrained")
    panels = axes.ravel()

    s = load(MODELS / "angle.pmo")
    paint(panels[0], field_on(part(s, "Plate"), field(s, lambda v: v["T"])), HEAT, levels=np.linspace(0.015, 0.135, 9))
    panels[0].set_title("Heated plate (GUI 2)")

    s = load(MODELS / "pentagon.pmo", tol=1e-3, n_eigenvalues=4)
    data = field_on(part(s, "Plate"), field(s, lambda v: np.real(v["w#4"])))
    size = np.nanmax(np.abs(data[2]))
    paint(panels[1], data, SIGNED, vmin=-size, vmax=size, levels=[0], contour_color="#1d1c1a80")
    panels[1].set_title("Mode of a pentagon (GUI 10)")

    s = load(MODELS / "fringe.pmo", tol=5e-3)
    paint(panels[2], field_on(part(s, "Air"), field(s, lambda v: v["V"])), SIGNED, levels=np.linspace(-0.9, 0.9, 19))
    panels[2].set(xlim=(-1.6, 1.6), ylim=(-1.6, 1.6))
    panels[2].set_title("Fringe field (GUI 11)")

    s = load(MODELS / "cavity.pmo", tol=1e-5)
    parts = (("Room", "a", "b"), ("Pipe", "p", "q"))
    data = [field_on(part(s, g), field(s, lambda v, a=a, b=b: np.hypot(v[a], v[b]))) for g, a, b in parts]
    for d in data:
        paint(panels[3], d, WATER, vmin=0.21, vmax=0.325, levels=np.linspace(0.22, 0.32, 11))
    frame(panels[3], [d[4] for d in data])
    panels[3].set_title("Sound in a cavity (GUI 17)")

    s = load(MODELS / "driven_cavity.pmo", degree=32)
    data = field_on(part(s, "Box"), field(s, lambda v: v["f"]))
    levels = [-0.11, -0.1, -0.08, -0.06, -0.04, -0.02, -0.005, 0.0001, 0.0004]
    paint(panels[4], data, WATER.reversed(), vmin=-0.114, vmax=0.0, levels=levels)
    panels[4].set_title("Driven cavity (GUI 20)")

    s = load(MODELS / "bedrock.pmo", tol=1e-2)
    ice = field_on(part(s, "Ice"), field(s, lambda v: -np.log(v["U"]) / 0.0057))
    rock = field_on(part(s, "Rock"), field(s, lambda v: v["R"]))
    for d in (rock, ice):
        paint(panels[5], d, HEAT, vmin=-10, vmax=13, levels=np.arange(-8, 13, 2))
    frame(panels[5], [ice[4], rock[4]])
    panels[5].set_title("Glacier on rock (GUI 28)")
    for ax in panels:
        ax.title.set_fontsize(10.5)
    save(fig, "elmer-cases")


def waveguide() -> None:
    s = load(MODELS / "waveguide.pmo", tol=1e-3)
    parts = [("In", "u1", "v1"), ("Bend", "u2", "v2"), ("Out", "u3", "v3")]
    data = field_on_all([(part(s, g), field(s, lambda v, a=a, b=b: v[a] + 1j * v[b])) for g, a, b in parts], n=520)
    x, y, wave, inside, path = data
    ends = {"In": ("east", "west"), "Bend": ("outer", "inner"), "Out": ("south", "north")}
    walls = [p for g, names in ends.items() for n in names for p in part(s, g).resolve_selector(n)]
    fig = plt.figure(figsize=(6.4, 6.6))
    ax = fig.add_axes((0.03, 0.02, 0.94, 0.86))
    fig.text(0.04, 0.93, "A microwave goes round a bend", fontsize=14, fontweight="bold")

    def draw(k: int) -> None:
        ax.clear()
        turn = np.exp(2j * np.pi * k / 60)
        paint(ax, (x, y, (wave * turn).real, inside, path), SIGNED, vmin=-1.05, vmax=1.05, line=0.0)
        for patch in walls:
            line = patch.evaluate(np.linspace(*patch.param_ranges[0], 200)[:, None])[0]
            ax.plot(*line.T, color=INK, linewidth=2, zorder=6, solid_capstyle="butt")
        (x0, y0), (x1, y1) = path.vertices.min(0), path.vertices.max(0)
        ax.set(xlim=(x0, x1 + 0.012), ylim=(y0, y1 + 0.012), aspect="equal")
        ax.axis("off")

    animate(fig, draw, 60, "waveguide")


def step() -> None:
    """Particles that follow the flow, coloured by nothing: the motion shows the speed."""
    from pdae_asymp.jets import Jet

    s = load(MODELS / "step.pmo", degree=30)
    fit = s.raw.fit
    axes = fit.ansatz.s.space.field_axes("f")
    jets = Jet("f", (0, 1), axes), Jet("f", (1, 0), axes)

    def velocity(p: np.ndarray) -> np.ndarray:
        return np.column_stack([sign * (fit.ansatz.jet_matrix(j, p) @ fit.c + fit.extra.matrix(j, p) @ fit.q)
                                for sign, j in zip((1, -1), jets)])  # fmt: skip

    geometry = part(s, "Channel")
    # The velocity on a fine lattice is only for the picture: thousands of particles need it in every frame.
    from scipy.interpolate import RegularGridInterpolator

    gx, gy = np.linspace(-2, 10, 1201), np.linspace(0, 2, 201)
    at = np.array(np.meshgrid(gx, gy, indexing="ij")).reshape(2, -1).T
    inside = geometry.contains_points(at)
    v = np.zeros((len(at), 2))
    for start in range(0, len(at), 20000):
        k = np.flatnonzero(inside[start : start + 20000]) + start
        v[k] = velocity(at[k])
    look = RegularGridInterpolator((gx, gy), v.reshape(len(gx), len(gy), 2), bounds_error=False, fill_value=0.0)
    rng = np.random.default_rng(4)
    count, life, dt = 2600, 90, 0.035
    frames = 2 * life
    spots = rng.uniform((-2, 0), (10, 2), (6 * count, 2))
    spots = spots[geometry.contains_points(spots)][:count]
    phase = rng.integers(0, life, len(spots))
    # Every particle lives for `life` frames and starts again at its place, so the animation closes.
    path = [spots]
    for _ in range(life + 6):
        p = path[-1]
        path.append(p + dt * look(p + 0.5 * dt * look(p)))
    path = np.array(path)
    speed = np.hypot(*np.moveaxis(v.reshape(len(gx), len(gy), 2), 2, 0))
    fig = plt.figure(figsize=(10, 2.6))
    ax = fig.add_axes((0.01, 0.02, 0.98, 0.78))
    fig.text(0.015, 0.88, "Flow over a step, Reynolds number 100", fontsize=13, fontweight="bold")
    shape = outline(geometry)
    deep = LinearSegmentedColormap.from_list("deep", WATER(np.linspace(0, 0.62, 256)), N=1024)  # particles are white
    from matplotlib.collections import LineCollection

    def draw(k: int) -> None:
        ax.clear()
        patch = PathPatch(shape, facecolor="none", edgecolor=INK, linewidth=1.6, zorder=5)
        ax.add_patch(patch)
        image = ax.imshow(speed.T, extent=(-2.005, 10.005, -0.005, 2.005), origin="lower", cmap=deep, vmin=0, vmax=1.5, interpolation="bilinear")
        image.set_clip_path(patch)
        age = (phase + k) % life
        tail = np.stack([path[np.maximum(age - j, 0), np.arange(len(spots))] for j in range(6)], axis=1)
        fade = np.minimum(1, np.minimum(age, life - age) / 12)
        lines = LineCollection(tail, colors=[(1, 1, 0.98, 0.95 * f) for f in fade], linewidths=1.1, zorder=4)
        ax.add_collection(lines)
        lines.set_clip_path(patch)
        ax.plot([4.94], [0.0], marker="^", color=ORANGE, markersize=9, zorder=6, clip_on=False)
        ax.annotate("the flow touches the floor again", (4.94, 0.0), textcoords="offset points", xytext=(10, -11), fontsize=9, color=MUTED, annotation_clip=False)
        ax.set(xlim=(-2.05, 10.05), ylim=(-0.32, 2.05), aspect="equal")
        ax.axis("off")

    animate(fig, draw, frames // 2, "step-flow")


def rod_section(across: int = 161, along: int = 700) -> dict[str, np.ndarray]:
    """The plane of the bent rod: places before and after, and the axial stress, for the right half."""
    s = load(MODELS / "hook.pmo", tol=5e-3, max_seconds=1500)
    a = np.linspace(-0.3, 0.3, across)[:, None]
    out = []
    for name, stress, ends in (("u", "P", (0, 1)), ("v", "Q", (1, 1 + np.pi / 2))):
        at = np.linspace(*ends, along)[None, :]
        place = {"a": np.broadcast_to(a, (across, along)), "b": 0.0, "s": np.broadcast_to(at, (across, along))}
        angle = np.maximum(place["s"] - 1, 0)
        outward, forward = (np.cos(angle), np.sin(angle)), (-np.sin(angle), np.cos(angle))
        x, y = (1 + a) * outward[0], (1 + a) * outward[1] + np.minimum(place["s"] - 1, 0)
        moved = [s.evaluate(f"{name}[{k}]", **place) for k in (1, 3)]
        after = [o + moved[0] * p + moved[1] * q for o, p, q in zip((x, y), outward, forward)]
        out.append((x, y, *after, s.evaluate(f"{stress}[3,3]", **place)))
    # The stresses of the two parts differ a little where they meet, at most 7 % of the largest
    # stress, at the surface. The picture shares this out over 0.1 cm; the page says so.
    (arm, bend), s_arm, s_bend = (o[4] for o in out), np.linspace(0, 1, along), np.linspace(0, np.pi / 2, along)
    jump = bend[:, :1] - arm[:, -1:]
    print("largest jump of the stress:", np.abs(jump).max(), "of", np.abs(bend).max())
    out[0] = (*out[0][:4], arm + 0.5 * jump * np.exp(-(((1 - s_arm) / 0.1) ** 2)))
    out[1] = (*out[1][:4], bend - 0.5 * jump * np.exp(-((s_bend / 0.1) ** 2)))
    return dict(zip(("x", "y", "X", "Y", "stress"), (np.hstack(v) for v in zip(*out))))


def rod(values: dict[str, np.ndarray] | None = None) -> None:
    v = values or rod_section()
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.6), layout="constrained")
    for ax, x, y, stress, title in ((axes[0], v["x"], v["y"], 0 * v["stress"], "Before"), (axes[1], v["X"], v["Y"], v["stress"], "Pressed together")):
        for side in (1, -1):
            # The lattice is finer than the pixels, and colours run smoothly between its points.
            image = ax.pcolormesh(side * x, y, stress, cmap=SIGNED, vmin=-0.16, vmax=0.16, shading="gouraud", rasterized=True)
        around = np.vstack([np.column_stack([x[0], y[0]]), np.column_stack([-x[0, ::-1], y[0, ::-1]]), np.column_stack([-x[-1], y[-1]]), np.column_stack([x[-1, ::-1], y[-1, ::-1]])])
        ax.add_patch(PathPatch(Outline(np.vstack([around, around[:1]]), closed=True), facecolor="none", edgecolor=INK, linewidth=1.4, joinstyle="round"))
        ax.set(xlim=(-1.45, 1.45), ylim=(-1.12, 1.55), aspect="equal", title=title)
        ax.axis("off")
    c = fig.colorbar(image, ax=axes, shrink=0.75, pad=0.03, aspect=24)
    c.outline.set_visible(False)
    c.set_label("axial stress / Young's modulus", color=MUTED)
    save(fig, "bent-rod")


if __name__ == "__main__":
    plt.rcParams["figure.facecolor"] = PAPER
    known = {k: v for k, v in globals().items() if k in ("gallery", "waveguide", "step", "rod")}
    for name in sys.argv[1:] or known:
        print(name)
        known[name]()
