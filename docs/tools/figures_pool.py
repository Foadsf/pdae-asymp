"""Film: the water in an elliptical pool whose rim is shaken.

    python docs/tools/figures_pool.py

The surface is the solution of shaken_pool.pmo: 212 coefficients of plane waves for the whole pool. The water swings
with one frequency, so its height is the solution times cos(omega t). The equation is linear, therefore the size of the
waves is free; it is chosen here so that they are well visible. Rim, light and colours are scenery.
"""

from __future__ import annotations

import checkout  # noqa: F401
from figures import DOCS
from figures_language import solved
import numpy as np
from studio import Lamp, Stage, TIDE, film, relief, tube

FRAMES = 96
LAMPS = [
    Lamp((-3.6, -0.6, 2.6), 2.4, 2.2, 0.95, "#eef4ff"),
    Lamp((2.2, 4.2, 1.7), 7.0, 1.6, 0.46, "#ffdfb8"),
    Lamp((3.5, -2.0, 2.0), 2.0, 3.0, 0.16, "#8fc4ff"),
]


def water() -> dict[str, np.ndarray]:
    """Places on the pool, height and slope of the water there, and how well the solution fits."""
    s = solved(DOCS / "shaken_pool.pmo", basis="plane-waves")
    r, phi = np.meshgrid(np.linspace(0, 1, 361), np.linspace(0, 2 * np.pi, 1101), indexing="ij")
    x, y = r * np.cos(phi), 0.8 * r * np.sin(phi)
    box = [s.model.domains[n] for n in ("x", "y")]
    spots = {n: np.clip(v, d.start, d.end).ravel() for n, v, d in zip(("x", "y"), (x, y), box)}
    out = {"x": x, "y": y, "u": np.asarray(s(**spots)["u"]).reshape(x.shape)}
    for n in ("x", "y"):
        out[f"u{n}"] = np.asarray(s.evaluate(f"pder(u, {n})", **spots)).reshape(x.shape)
    inner = {n: v.reshape(x.shape)[5:-5:40, ::50].ravel() for n, v in spots.items()}
    rest = s.evaluate("(pder(u, x, 2) + pder(u, y, 2))/k^2 + u", **inner)
    print(f"  largest error at the rim {np.abs(out['u'][-1] - 1).max():.1e}, in the equation {np.abs(rest).max():.1e}")
    print(f"  height from {out['u'].min():.2f} to {out['u'].max():.2f} times that of the rim")
    return out


def main() -> None:
    w = water()
    top = np.abs(w["u"]).max()
    phi = np.linspace(0, 2 * np.pi, 901)
    rim = tube(np.column_stack([1.022 * np.cos(phi), 0.822 * np.sin(phi), 0 * phi - 0.005])[:-1], 0.022, "#d9b48a", closed=True)
    wall = relief(*(np.stack([v, v]) for v in (1.03 * np.cos(phi), 0.83 * np.sin(phi))), np.stack([0 * phi - 0.2, 0 * phi - 0.005]), "#20242e")
    stage = Stage(eye=(-1.33, -1.72, 0.92), at=(-0.68, 0.06, 0.16), view=31, ground=-0.2, mirror=0.5, lamps=LAMPS)
    done: dict[int, np.ndarray] = {}

    def frame(k: int) -> np.ndarray:
        k = min(k % FRAMES, FRAMES - k % FRAMES)  # the way back looks like the way there
        if k not in done:
            now = np.cos(2 * np.pi * k / FRAMES) / top
            size = 0.024 * now
            tilt = np.stack([-size * w["ux"], -size * w["uy"], np.ones_like(w["u"])], axis=-1)
            tilt /= np.linalg.norm(tilt, axis=-1, keepdims=True)
            stage.clear().add(relief(w["x"], w["y"], size * w["u"], TIDE(0.5 + 0.5 * now * w["u"]), normals=tilt), "water")
            stage.add(rim, "metal").add(wall, "satin")
            done[k] = stage.on_stage(1600, 800, samples=4, over=2)
        return done[k]

    film("shaken-pool", frame, FRAMES, crf=22)


if __name__ == "__main__":
    main()
