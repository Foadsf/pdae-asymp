"""Plane parts as things that lie on the stage: cut from their CAD outline and coloured with the solution.

    python docs/tools/figures_parts.py            # everything
    python docs/tools/figures_parts.py blade      # only this
"""

from __future__ import annotations

import sys

from figures import DOCS, at, load, outline
from matplotlib.path import Path as Outline
import numpy as np
from pdae_asymp import parse_modelica_file
from studio import HEAT, Stage, kept, legend, lines, plate, rings


def coloured(z: np.ndarray, inside: np.ndarray, cmap, lo: float, hi: float, levels=(), strength: float = 0.4) -> np.ndarray:
    """An image of a field with fine lines of equal values. Pixels outside take the colour of the nearest one inside."""
    from scipy.ndimage import distance_transform_edt, zoom

    near = distance_transform_edt(~np.isfinite(z), return_distances=False, return_indices=True)
    z = zoom(z[tuple(near)], 3, order=3, grid_mode=True, mode="nearest")  # finer pixels for the lines
    image = cmap(np.clip((z - lo) / (hi - lo), 0, 1))[..., :3]
    if len(levels):
        w = strength * lines(z, levels)[..., None]
        image = image * (1 - w) + w
    return image


def on_part(path, function, n: int = 800) -> dict[str, np.ndarray]:
    """Values on pixels in and just around a part, given by its outline."""
    from scipy.ndimage import binary_dilation

    lo, hi = path.vertices.min(0), path.vertices.max(0)
    step = (hi - lo).max() / n
    x, y = (np.arange(a - 4 * step, b + 5 * step, step) for a, b in zip(lo, hi))
    u, v = np.meshgrid(x, y)
    spots = np.column_stack([u.ravel(), v.ravel()])
    inside, *holes = (Outline(np.vstack([line, line[:1]])).contains_points(spots).reshape(u.shape) for line in rings(path))
    for hole in holes:
        inside = inside & ~hole
    near = binary_dilation(inside, iterations=3)
    z = np.full(u.shape, np.nan)
    z[near] = function(u[near], v[near])
    return {"x": x, "y": y, "z": z, "inside": inside}


def blade() -> None:
    part = parse_modelica_file(DOCS / "blade_cooling.pmo").geometries["Blade"].geometry

    def values() -> dict:
        s = load(DOCS / "blade_cooling.pmo", tol=5e-3)
        return on_part(outline(part), lambda x, y: at(s, x, y)["T"].real)

    v = kept("blade", values)
    z, inside = v["z"], v["inside"]
    print(f"  T from {z[inside].min():.3f} to {z[inside].max():.3f}")
    half = 0.5 * (v["x"][1] - v["x"][0])
    extent = (v["x"][0] - half, v["x"][-1] + half, v["y"][0] - half, v["y"][-1] + half)
    path = outline(part)
    lo, hi = path.vertices.min(0), path.vertices.max(0)
    size, middle = (hi - lo).max(), 0.5 * (lo + hi)
    picture = coloured(z, inside, HEAT, 0.1, 1.0, np.arange(0.05, 1, 0.05), 0.35)
    stage = Stage(eye=(middle[0] - 0.55 * size, middle[1] - 1.55 * size, 1.45 * size), at=(middle[0], middle[1] - 0.01 * size, 0.06 * size), view=21)
    plain = coloured(z, inside, HEAT, 0.1, 1.0)
    stage.add(plate(path, picture, extent, 0.16 * size, plain=plain), "gloss", rough=0.16)
    stage.still("blade", 1600, 1000)
    legend("blade", ("temperature: 0 is the cooling air, 1 the hot gas", HEAT, {(t - 0.1) / 0.9: f"{t:g}" for t in (0.2, 0.4, 0.6, 0.8, 1)}))


ALL = {f.__name__: f for f in (blade,)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
