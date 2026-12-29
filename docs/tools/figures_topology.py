"""Film: a bracket whose thickness is optimized step by step.

    python docs/tools/figures_topology.py

The designs come from topology.py; the stress of each one is solved again here.
"""

from __future__ import annotations

import json

import numpy as np
from numpy.polynomial import chebyshev
from studio import LOAD, Lamp, Stage, ball, film, kept, legend, relief, tube
import topology

SHOWN = 9  # after these steps the design hardly changes
DEEP = 0.5  # largest thickness / height of the bracket, in the picture


def main() -> None:
    steps = json.loads((topology.HERE / "topology_results.json").read_text(encoding="utf-8"))["steps"]
    first, last = steps[0]["work"], steps[-1]["work"]
    print(f"  {first / last:.3f} times as stiff as an even sheet of the same weight; work and energy differ by {max(abs(s['work'] / s['stored'] - 1) for s in steps):.1e}")
    x, y = np.meshgrid(np.linspace(-1, 1, 321), np.linspace(-1, 1, 161), indexing="ij")

    def values() -> dict:
        stress = []
        for k in [*range(SHOWN), len(steps) - 1]:
            s = topology.solution(np.array(steps[k]["h"]), topology.DOCS / "step.pmo")
            a, b, g = (s.evaluate(e, x=x.ravel(), y=y.ravel() / 2).reshape(x.shape) for e in ("pder(u,x)", "pder(v,y)", "pder(u,y) + pder(v,x)"))
            sx, sy, t = (a + 0.3 * b) / 0.91, (b + 0.3 * a) / 0.91, g / 2.6
            stress.append(np.sqrt(sx * sx - sx * sy + sy * sy + 3 * t * t))
        (topology.DOCS / "step.pmo").unlink()
        return {"stress": np.array(stress)}

    stress = kept("topology", values)["stress"]
    series = [np.array(steps[k]["h"]) for k in [*range(SHOWN), len(steps) - 1]]
    height = np.array([chebyshev.chebvander(x[:, 0], topology.NX) @ c @ chebyshev.chebvander(y[0], topology.NY).T for c in series])
    top = np.quantile(stress[0], 0.995)
    print(f"  stress / (load / largest thickness / height): even sheet up to {np.quantile(stress[0], 0.995):.1f}, optimum {np.quantile(stress[-1], 0.995):.1f}")
    stage = Stage(eye=(1.75, -2.75, 1.75), at=(-0.05, 0, -0.10), view=31, ground=None, bloom=0.12, lamps=[
        Lamp((-0.6, -0.9, 3.4), 1.6, 1.0, 1.15, "#fff6ec"), Lamp((3.2, -1.2, 0.2), 1.0, 2.0, 0.45, "#dbe8ff"), Lamp((0.4, 3.0, 2.0), 4.0, 0.6, 0.4, "#f2f6ff")])  # fmt: skip

    def box(x0, x1, y0, y1, z0, z1, colour):
        out = []
        for a, b, c in (((x0, x1), (y0, y0), (z0, z1)), ((x1, x1), (y0, y1), (z0, z1)), ((x0, x1), (y0, y1), (z1, z1)), ((x0, x1), (y0, y1), (z0, z0)), ((x0, x1), (y1, y1), (z0, z1))):
            flat = a[0] != a[1] and b[0] != b[1]
            u, w = np.meshgrid(a if a[0] != a[1] else b, b if flat else c, indexing="ij")
            side = relief(u if a[0] != a[1] else a[0], (w if flat else b[0]) if a[0] != a[1] else u, c[0] if flat else w, colour)
            middle = side.points.mean(axis=0) - np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])
            side.normals = side.normals * np.sign(side.normals[0] @ middle)
            out.append(side)
        return out

    wall = box(-1.16, -1.0, -0.36, 0.36, -0.66, 0.66, "#46505f")
    wire = tube(np.array([[1.0, 0, 0.0], [1.0, 0, -0.2], [1.0, 0, -0.42]]), 0.010, "#c9ced6", 16)
    weight = ball((1.0, 0, -0.55), 0.14, "#59657a", 90)
    pin = tube(np.array([[1.0, -0.24, 0.0], [1.0, 0, 0.0], [1.0, 0.24, 0.0]]), 0.030, "#c9ced6", 40)
    grow, rest = 60, 24  # pictures while it changes, and at rest at the end
    frames = 2 * grow + rest
    done: dict[int, np.ndarray] = {}

    def frame(k: int) -> np.ndarray:
        k = min(k, grow) if k <= grow + rest else frames - k  # the way back looks like the way there
        if k not in done:
            done[k] = picture((len(series) - 1) * (1 - np.cos(np.pi * k / grow)) / 2)
        return done[k]

    def picture(place: float) -> np.ndarray:
        i = min(int(place), len(series) - 2)
        part = place - i
        h = DEEP / 2 * ((1 - part) * height[i] + part * height[i + 1])
        tint = LOAD(np.clip(((1 - part) * stress[i] + part * stress[i + 1]) / top, 0, 1))
        stage.clear().add(wall, "satin", rough=0.4).add([wire, pin], "metal", rough=0.25).add(weight, "metal", rough=0.3)
        front, back = relief(x, -h, y / 2, tint), relief(x, h, y / 2, tint)
        front.normals = front.normals * np.sign(-front.normals[len(front.normals) // 2, 1])
        back.normals = back.normals * np.sign(back.normals[len(back.normals) // 2, 1])
        stage.add([front, back], "satin", rough=0.28)
        for a, b, c, d in ((x[:, 0], y[:, 0] / 2, h[:, 0], tint[:, 0]), (x[:, -1], y[:, -1] / 2, h[:, -1], tint[:, -1]), (x[-1], y[-1] / 2, h[-1], tint[-1])):
            rim = relief(np.stack([a, a]), np.stack([-c, c]), np.stack([b, b]), np.stack([d, d]))
            out = np.array([1.0, 0, 0]) if a[0] == a[-1] else np.array([0, 0, np.sign(b[0])])
            rim.normals = rim.normals * np.where(rim.normals @ out < 0, -1, 1)[:, None]
            stage.add(rim, "satin", rough=0.28)
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("topology", frame, frames, still=grow)
    legend("topology", ("stress (von Mises)", LOAD, {0: "0", 1: "highest in the even sheet"}))


if __name__ == "__main__":
    main()
