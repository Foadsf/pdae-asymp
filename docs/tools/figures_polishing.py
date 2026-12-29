"""Film: the current that polishes a lobed rotor, from electropolishing to plasma electrolytic polishing.

    python docs/tools/figures_polishing.py

In every solution the current that leaves the rotor is compared with the current that reaches the tank.
"""

from __future__ import annotations

from figures import DOCS
from figures_flexure import plain
from figures_language import solved
from matplotlib.path import Path as Outline
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from studio import LOAD, Lamp, Stage, film, kept, legend, plate, relief, tube

DEEP, TANK = 0.19, 1.1  # the lobes; the logarithm of the size of the tank
WAGNER = 0.05 * 40 ** np.linspace(0, 1, 9)  # 0.05 to 2
HIGH = 0.62  # height of the rotor in the picture


def place(q, phi):
    """The map of the model."""
    return q * np.cos(phi) + DEEP * np.cos(4 * phi) / q**4, q * np.sin(phi) - DEEP * np.sin(4 * phi) / q**4


def stretch(far, s):
    b = 4 * DEEP * np.exp(-5 * far)
    return np.exp(far) * np.sqrt(1 + b * b - 2 * b * np.cos(s))


def main() -> None:
    far, s = np.linspace(0, TANK, 111), np.linspace(0, 2 * np.pi, 145)
    ll, ss = np.meshgrid(far, s, indexing="ij")

    def values() -> dict:
        out = {"l": [], "s": []}
        for w in WAGNER:
            found = solved(DOCS / "polishing.pmo", params={"Wa": round(float(w), 4)}, basis={"s": "fourier"}, tol=1e-5)
            for name in out:
                out[name].append(found.evaluate(f"pder(V,{name})", l=ll.ravel(), s=ss.ravel()).reshape(ll.shape))
            here, there = (-np.trapezoid(out["l"][-1][k], s) for k in (0, -1))
            j = -out["l"][-1][0] / stretch(0, s)
            print(f"    current from the rotor {here:.6f}, into the tank {there:.6f}; on the tips {j[0]:.3f}, in the recesses {j[72]:.3f}, highest / lowest {j.max() / j.min():.3f}")
        return {k: np.array(v) for k, v in out.items()}

    v = kept("polishing", values)
    vl, vs = v["l"], 5 * v["s"]  # along l and along phi: the same length
    phi = np.linspace(0, 2 * np.pi, 721)
    stage = Stage(eye=(0, -7.4, 6.2), at=(0, -0.02, 0.1), view=31, ground=None, bloom=0.35, lamps=[
        Lamp((-3.0, -1.5, 6.5), 3.0, 2.2, 1.0, "#fff6ec"), Lamp((7.0, -3.0, 2.0), 1.5, 4.0, 0.4, "#dbe8ff"), Lamp((0.5, 7.0, 4.0), 7.0, 1.0, 0.4, "#f2f6ff")])  # fmt: skip
    edge = np.exp(TANK)
    ring = np.array(place(edge, phi)).T
    grow = 60
    frames, done = 2 * grow, {}

    def picture(part: float) -> np.ndarray:
        i = min(int(part * 8), 7)
        t = part * 8 - i
        dl, dp = ((1 - t) * q[i] + t * q[i + 1] for q in (vl, vs))
        current = np.hypot(dl, dp) / stretch(ll, ss)
        size = np.trapezoid(-dl[0], s) / np.trapezoid(stretch(0, s), s)  # mean on the rotor
        value = RegularGridInterpolator((far, s), current / size)
        shade = lambda q: LOAD(np.clip((q - 0.0) / 2.0, 0, 1))[..., :3]  # noqa: E731

        a, b = np.meshgrid(far, phi, indexing="ij")
        x, y = place(np.exp(a), b)
        bath = relief(x, y, np.zeros_like(x), 0.55 * shade(value((a, (5 * b) % (2 * np.pi)))) + 0.02, glow=0.25)
        tone = shade(np.interp((5 * phi) % (2 * np.pi), s, -dl[0] / stretch(0, s) / size))  # what flows along the wall does not polish
        px, py = place(1.0, phi)
        z = np.linspace(-0.02, HIGH - 0.03, 5)
        wall = relief(np.tile(px, (5, 1)), np.tile(py, (5, 1)), np.tile(z[:, None], (1, len(phi))), np.tile(tone, (5, 1, 1)))
        out = np.stack([wall.points[:, 0], wall.points[:, 1], 0 * wall.points[:, 2]], 1)
        wall.normals = wall.normals * np.where((wall.normals * out).sum(axis=1) < 0, -1, 1)[:, None]
        cap = plate(Outline(0.997 * np.column_stack([px, py])), *plain("#c3cad4"), HIGH, 0.03, side="#c3cad4")
        shaft = [tube(np.array([[0, 0, HIGH - 0.02], [0, 0, HIGH + 0.55]]), 0.2, "#8b95a3", 90)]
        tank = relief(np.stack([1.0 * ring[:, 0], ring[:, 0], 1.06 * ring[:, 0], 1.06 * ring[:, 0]]), np.stack([ring[:, 1], ring[:, 1], 1.06 * ring[:, 1], 1.06 * ring[:, 1]]),
                      np.array([-0.02, 0.2, 0.2, -0.5])[:, None] * np.ones(len(ring)), "#5b677a")  # fmt: skip
        lines = []
        right, up = RegularGridInterpolator((far, s), -dl), RegularGridInterpolator((far, s), -dp)
        flow = np.concatenate([[0], np.cumsum((dl[0, 1:] + dl[0, :-1]) / 2 * np.diff(s))])
        starts = np.interp((np.arange(8) + 0.5) / 8, flow / flow[-1], s) / 5  # the same current between two lines
        for lobe in range(5):
            at = np.column_stack([np.full(8, 1e-9), starts + lobe * 2 * np.pi / 5])
            way = [at]
            for _ in range(60):  # dphi / dl along the current
                step = TANK / 60 * 0.999
                slope = lambda q, w: up((np.clip(q, 0, TANK), (5 * w) % (2 * np.pi))) / right((np.clip(q, 0, TANK), (5 * w) % (2 * np.pi)))  # noqa: E731
                half = at[:, 1] + step / 2 * slope(at[:, 0], at[:, 1])
                at = np.column_stack([at[:, 0] + step, at[:, 1] + step * slope(at[:, 0] + step / 2, half)])
                way.append(at)
            for q in np.moveaxis(np.array(way), 1, 0):
                xx, yy = place(np.exp(q[:, 0]), q[:, 1])
                lines.append(tube(np.column_stack([xx, yy, np.full(len(xx), 0.06)]), 0.011, "#fff0d6", 10))
        for t_ in lines:
            t_.glow = np.full(len(t_.points), 0.8)
        stage.clear().add(bath, "satin", rough=0.3).add(wall, "gloss", rough=0.22).add([*cap, *shaft], "metal", rough=0.25).add(tank, "metal", rough=0.35).add(lines, "satin")
        return stage.on_stage(1280, 800, samples=4, over=2)

    def frame(k: int) -> np.ndarray:
        k = min(k, frames - k)
        if k not in done:
            done[k] = picture((1 - np.cos(np.pi * k / grow)) / 2)
        return done[k]

    film("polishing", frame, frames)
    legend("polishing", ("current / its mean on the rotor", LOAD, {0: "0", 0.5: "1", 1: "2"}))


if __name__ == "__main__":
    main()
