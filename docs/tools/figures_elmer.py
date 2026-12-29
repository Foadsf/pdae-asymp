"""Figures and animations of the page about the Elmer cases; the same conventions as figures.py.

    python docs/tools/figures_elmer.py                # everything
    python docs/tools/figures_elmer.py waveguide      # only these
"""

from __future__ import annotations

import sys

from elmer_cases import MODELS
from figures import WATER, SIGNED, INK, MUTED, ORANGE, PAPER, animate, field_on_all, load, outline, paint, plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch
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


if __name__ == "__main__":
    plt.rcParams["figure.facecolor"] = PAPER
    known = {k: v for k, v in globals().items() if k in ("waveguide", "step")}
    for name in sys.argv[1:] or known:
        print(name)
        known[name]()
