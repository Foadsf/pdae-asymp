"""Film: a wing rib whose Voronoi web gets stiffer step by step at constant weight.

    python docs/tools/figures_rib.py

The designs and their solutions come from rib.py.
"""

from __future__ import annotations

import json

from matplotlib.path import Path as Outline
import numpy as np
import rib
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
from studio import LOAD, Lamp, Stage, film, legend, plate, tube

LARGER = 0.055 / 700  # movement in the picture / computed movement
DEEP = 0.055  # depth of the rib / chord


def bent(points, struts, width, move, fine: int = 24) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Centre line of every strut, moved, and the highest stress across its width (times chord * depth / lift)."""
    s = np.linspace(0, 1, fine)
    long, du, first, last = rib.ends(points, struts, move)
    lines, stress = [], []
    for k, (i, j) in enumerate(struts):
        d = (points[j] - points[i]) / long[k]
        side = np.array([-d[1], d[0]])
        u = (1 - s) * (d @ move[i, :2]) + s * (d @ move[j, :2])
        a, b, sa, sb = side @ move[i, :2], side @ move[j, :2], long[k] * move[i, 2], long[k] * move[j, 2]
        w = a * (1 - 3 * s**2 + 2 * s**3) + b * (3 * s**2 - 2 * s**3) + sa * (s - 2 * s**2 + s**3) + sb * (s**3 - s**2)
        lines.append(points[i] + np.outer(long[k] * s, d) + LARGER * (np.outer(u, d) + np.outer(w, side)))
        stress.append(np.abs(du[k]) / long[k] + width[k] / 2 / long[k] ** 2 * np.abs((1 - s) * first[k] + s * last[k]))
    return lines, stress


def main() -> None:
    found = json.loads((rib.HERE / "rib_results.json").read_text(encoding="utf-8"))
    for name, r in found.items():
        steps = [p["work"] for p in r["steps"]]
        print(f"  {name}: {len(r['struts'])} struts, lift times movement {steps[0]:.1f} with even widths, {steps[-1]:.1f} at the end")
    r = found["voronoi"]
    points, struts = np.array(r["points"]), r["struts"]
    shown = np.array([[*map(np.array, (p["width"], p["move"]))] for p in r["steps"]], dtype=object)
    values = [np.concatenate(bent(points, struts, w, m)[1]) for w, m in shown]
    top = np.quantile(values[0], 0.97)
    print(f"  highest stress * chord * depth / lift: {values[0].max():.0f} with even widths, {values[-1].max():.0f} at the end; the colour ends at {top:.0f}")
    left, right, low, high = extent = (-0.04, 1.04, -0.12, 0.2)
    across, up = np.meshgrid(np.linspace(left, right, 1600), np.linspace(low, high, 480))
    stage = Stage(eye=(0.22, -0.72, 1.12), at=(0.485, 0.025, 0.0), view=24, ground=None, bloom=0.12, lamps=[
        Lamp((0.1, -0.5, 1.5), 0.9, 0.6, 1.15, "#fff6ec"), Lamp((1.7, -0.6, 0.6), 0.6, 1.0, 0.45, "#dbe8ff"), Lamp((0.5, 1.4, 0.9), 1.8, 0.4, 0.4, "#f2f6ff")])  # fmt: skip
    around = np.linspace(0, 2 * np.pi, 97)
    ring = np.column_stack([np.cos(around), np.sin(around)])
    spar = [tube(np.column_stack([np.tile(rib.SPAR, (2, 1)), [-0.16, DEEP + 0.16]]), rib.HOLE * 0.93, "#737f90", 120)]
    grow, rest = 60, 24
    frames, done = 2 * grow + rest, {}

    def picture(place: float) -> np.ndarray:
        i = min(int(place), len(shown) - 2)
        part = place - i
        width, move = ((1 - part) * shown[i][k] + part * shown[i + 1][k] for k in (0, 1))
        lines, stress = bent(points, struts, width, move)
        solid = [LineString(q).buffer(t / 2, cap_style="round") for q, t in zip(lines, width)]
        solid.append(Point(*rib.SPAR).buffer(rib.HOLE + 0.004, 48))
        shape = unary_union(solid).buffer(0.004, 8).buffer(-0.004, 8).difference(Point(*rib.SPAR).buffer(rib.HOLE * 0.95, 48))
        path = Outline.make_compound_path(*(Outline(np.array(c.coords)) for c in (shape.exterior, *shape.interiors)))
        spots = np.vstack(lines + [rib.SPAR + rib.HOLE * ring])
        colour = np.concatenate([*stress, np.zeros(len(ring))])
        gap, near = cKDTree(spots).query(np.column_stack([across.ravel(), up.ravel()]), k=8)
        near_by = 1 / (gap**2 + 1e-5)
        value = ((near_by * colour[near]).sum(axis=1) / near_by.sum(axis=1)).reshape(across.shape)
        tint = LOAD(np.clip(value / top, 0, 1))[..., :3]
        stage.clear().add(spar, "metal", rough=0.3).add(plate(path, tint, extent, DEEP, 0.0012), "satin", rough=0.26)
        return stage.on_stage(1600, 800, samples=4, over=2)

    def frame(k: int) -> np.ndarray:
        k = min(k, grow) if k <= grow + rest else frames - k  # the way back looks like the way there
        if k not in done:
            done[k] = picture((len(shown) - 1) * ((1 - np.cos(np.pi * k / grow)) / 2) ** 1.5)
        return done[k]

    film("wing-rib", frame, frames, still=grow)
    legend("wing-rib", ("stress", LOAD, {0: "0", 1: "high"}))


if __name__ == "__main__":
    main()
