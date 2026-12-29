"""Films about quiet machines: a bellows between a pump and a table, and a mirror that bends under its own weight.

    python docs/tools/figures_motion.py            # everything
    python docs/tools/figures_motion.py bellows    # only this: bellows, transmission, mirror

Each function compares the solution with a known answer before it draws. The rules for pictures are in docs/ui/README.md.
"""

from __future__ import annotations

import sys

from figures import DOCS
from figures_flexure import disk
from figures_language import solved
import numpy as np
from pdae_asymp import TaylorConfig, parse_modelica_file, solve
from scipy.interpolate import CubicSpline
from studio import LOAD, Lamp, Stage, film, kept, legend, ramp, relief, tube

INNER, OUTER, PLATES, LONG = 20.0, 30.0, 60, 96.0  # radii, number of diaphragms and length of the bellows: mm
FIRST = 64.7  # first own frequency of this bellows, held at both ends: Hz


def along(f: float, x: np.ndarray) -> np.ndarray:
    """Movement along the bellows, a complex number per place, for a pump that moves by 1."""
    s = solve(parse_modelica_file(DOCS / "bellows.pmo", param_overrides={"f": f}), "polynomial", taylor=TaylorConfig(tol=1e-6))
    v = s(x=x)
    got = v["u"] + 1j * v["v"]
    k = np.pi * f / np.sqrt(1 + 0.02j)
    b = 20 * (np.pi * f) ** 2 / (1 + 0.02j) / k  # exact: a cos + b sin, the force at the table moves its mass
    a = (np.sin(k) + b * np.cos(k)) / (np.cos(k) - b * np.sin(k))
    off = min(abs(got - (np.cos(k * x) + c * np.sin(k * x))).max() for c in (a, np.conj(a)))
    print(f"  f = {f:.3f}: {s.status}, table / pump {abs(got[-1]):.4f}, differs from the exact answer by {off:.1e}")
    return got


def bellows() -> None:
    big, hertz = 3.0, 50.0  # movement of the pump in mm (so large that it can be seen), its frequency
    r = INNER + (OUTER - INNER) * (1 - np.cos(np.linspace(0, np.pi, 15))) / 2

    def values() -> dict:
        s = solved(DOCS / "bellows_diaphragm.pmo", params={"stroke": 0.02, "p": 0.0})
        a, b = s.evaluate("sr", r=r), s.evaluate("st", r=r)
        return {"w": s.evaluate("w", r=r) / 0.02, "stress": np.sqrt(a * a - a * b + b * b) / 0.02, "u": along(hertz / FIRST, np.linspace(0, 1, PLATES + 1))}

    v = kept("bellows", values)
    pitch, turn = LONG / PLATES, np.linspace(0.5 * np.pi, 2 * np.pi, 181)  # a quarter is left out
    step = np.diff(v["u"]) * big
    top = abs(step).max() * v["stress"].max()
    print(f"  highest stress from the movement {top:.0f} N/mm2; the table moves by {abs(v['u'][-1]) * big:.3f} mm")
    stage = Stage(eye=(4, -215, 92), at=(3, 0, -4), view=33, ground=None, bloom=0.12, lamps=[
        Lamp((-90, -120, 190), 150, 110, 1.15, "#fff6ec"), Lamp((190, -90, 60), 90, 150, 0.45, "#dbe8ff"), Lamp((20, 190, 130), 240, 40, 0.45, "#f2f6ff")])  # fmt: skip

    def lying(things, at: float, by: float = 1.0):  # from upright to along x
        out = []
        for t in things:
            p, n = t.points, t.normals
            out.append(type(t)(np.column_stack([at + by * p[:, 2], -by * p[:, 1], p[:, 0]]), t.faces, np.column_stack([by * n[:, 2], -by * n[:, 1], n[:, 0]]), t.colour, t.glow, t.uv, t.picture))
        return out

    bolts = [((34.5 * np.cos(a), 34.5 * np.sin(a)), 1.7) for a in (np.arange(8) + 0.5) * np.pi / 4]
    flange = disk(39, bolts, 0, 6, "#b3bbc6", 0.8)
    pump = disk(30, (), 6, 13, "#414b5a", 0.8) + sum((disk(27 if k % 2 else 31, (), 13 + 3.2 * k, 16.2 + 3.2 * k, "#414b5a", 0.8) for k in range(14)), [])
    table = lying(disk(39, bolts, 0, 6, "#b3bbc6", 0.8), LONG / 2) + lying(disk(62, [((52 * np.cos(a), 52 * np.sin(a)), 2.2) for a in np.arange(16) * np.pi / 8], 6, 20, "#5b677a", 1.2), LONG / 2)
    rod = [tube(np.array([[LONG / 2 - 1, 0, 0], [LONG / 2 + 0.5, 0, 0]]), INNER, "#1c222c", 120)]
    frames = 48

    def frame(k: int) -> np.ndarray:
        now = np.exp(2j * np.pi * k / frames)
        move = (v["u"] * now).real * big
        stage.clear().add(lying(flange + pump, -LONG / 2 + move[0], -1.0), "metal", rough=0.3).add(table, "metal", rough=0.34).add(rod, "satin")
        x, radius, load = [], [], []
        for n in range(PLATES):
            out = n % 2 == 0  # from the inner edge to the outer one, then back
            share = v["w"] if out else 1 - v["w"][::-1]
            x.append(-LONG / 2 + n * pitch + move[n] + (pitch + move[n + 1] - move[n]) * share)
            radius.append(r if out else r[::-1])
            tension = abs((step[n] * now).real) * v["stress"]
            load.append(tension if out else tension[::-1])
        x, radius, load = (np.concatenate(q) for q in (x, radius, load))
        tint = np.broadcast_to(LOAD(np.clip(load / top, 0, 1))[:, None, :3], (len(x), len(turn), 3))
        stage.add(relief(x[:, None], radius[:, None] * np.cos(turn + np.pi / 4), radius[:, None] * np.sin(turn + np.pi / 4), tint), "gloss", rough=0.2)
        return stage.on_stage(1600, 800, samples=4, over=2)

    film("bellows", frame, frames, fps=24)
    legend("bellows", ("stress from the movement", LOAD, {0: "0", 1: f"{top:.0f} N/mm²"}))


FRINGE = ramp("fringe", "#0b0f18", "#5a1420", "#e23b2e", "#ffb48a")  # red light of a laser, dark to bright


def mirror() -> None:
    """The bent surface as an interferometer sees it."""
    radius, thick, young, nu, dense = 0.2, 0.016, 90.3e9, 0.24, 2530.0  # m, N/m2, kg/m3
    unit = dense * 9.81 * thick * radius**4 / (young * thick**3 / 12 / (1 - nu**2))
    r, phi = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 2 * np.pi, 481), indexing="ij")

    def values() -> dict:
        s = solved(DOCS / "mirror.pmo", basis={"phi": "fourier"}, tol=1e-3)
        w = s(r=r.ravel(), phi=phi.ravel())["w"].reshape(r.shape)
        return {"w": w}

    w = kept("mirror", values)["w"]
    path = 2 * unit * w / 633e-9  # there and back, in wavelengths
    print(f"  sag {unit * np.ptp(w) * 1e6:.2f} um, that is {np.ptp(path):.1f} fringes")
    x, y, z = r * np.cos(phi), r * np.sin(phi), -1.1 * w
    stage = Stage(eye=(1.55, -2.68, 2.45), at=(0, 0.0, -0.20), view=31, ground=None, bloom=0.25, lamps=[
        Lamp((-1.2, 0.6, 3.6), 1.4, 1.0, 0.8, "#fff6ec"), Lamp((3.2, -1.4, 1.0), 0.8, 2.0, 0.35, "#dbe8ff"), Lamp((0.3, 3.4, 1.6), 3.4, 0.5, 0.4, "#f2f6ff")])  # fmt: skip
    rim = np.linspace(0, 1, 9)[:, None]
    side = relief(np.repeat(x[-1:], 9, 0), np.repeat(y[-1:], 9, 0), z[-1:] - 0.09 * rim, "#9fb6c8")
    legs = []
    for a in np.arange(3) * 2 * np.pi / 3:
        at = np.array([0.985 * np.cos(a), 0.985 * np.sin(a)])
        foot = z[-1, np.argmin(abs(phi[0] - a))] - 0.09
        legs += [t.moved((*at, 0)) for t in disk(0.065, (), foot - 0.05, foot, "#c9a45c", 0.012) + disk(0.105, (), foot - 0.36, foot - 0.05, "#4c5768", 0.012)]
    base = disk(1.2, [((0, 0), 0.55)], z.min() - 0.09 - 0.46, z.min() - 0.09 - 0.34, "#3b4554", 0.02)
    frames = 48

    def frame(k: int) -> np.ndarray:
        light = (1 + np.cos(2 * np.pi * (path - k / frames))) / 2
        stage.clear().add(relief(x, y, z, FRINGE(light)[..., :3], glow=0.55), "gloss", rough=0.08).add(side, "gloss").add([*legs, *base], "metal", rough=0.32)
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("mirror-sag", frame, frames, fps=20)


def transmission() -> None:
    """How much of the vibration reaches the table."""
    import matplotlib.pyplot as plt

    near = np.geomspace(0.003, 0.12, 9)  # more points where the curve turns sharply
    f = np.unique(np.concatenate([np.geomspace(0.03, 3.6, 36), *(top * (1 + np.r_[-near[::-1], 0, near]) for top in (0.0712, 1.004, 2.002, 3.001))]))
    t = kept("bellows_transmission", lambda: {"t": np.array([abs(along(q, np.array([0.0, 1.0]))[-1]) for q in f])})["t"]
    fine = np.geomspace(f[0], f[-1], 3000)  # a smooth line through the computed points
    smooth = np.exp(CubicSpline(np.log(f), np.log(t))(np.log(fine)))
    from studio import OUT

    for dark in (False, True):
        ink, soft, line = ("#e8ecf2", "#39424f", "#338ced") if dark else ("#1d2530", "#dfe4ea", "#257de0")
        fig, ax = plt.subplots(figsize=(8, 3.9), dpi=200)
        ax.loglog(FIRST * fine, smooth, color=line, lw=2)
        ax.axhline(1, color=ink, lw=1, alpha=0.5)
        ax.set(xlim=(2, 230), ylim=(1e-3, 80), xlabel="frequency of the pump in Hz", ylabel="table / pump")
        ax.set_xticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
        ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"])
        ax.minorticks_off()
        ax.grid(color=soft, lw=0.8)
        ax.tick_params(colors=ink, length=0)
        ax.annotate("the table swings\non the bellows", (4.75, 30), (8, 22), color=ink, va="center")
        ax.annotate("the bellows itself swings", (66, 0.5), (66, 2.2), color=ink, ha="center")
        for q in (ax.xaxis.label, ax.yaxis.label):
            q.set_color(ink)
        for side in ax.spines.values():
            side.set_visible(False)
        fig.tight_layout()
        fig.savefig(OUT / f"bellows-transmission{'-dark' if dark else ''}.webp", transparent=True)
        plt.close(fig)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["bellows", "transmission", "mirror"]:
        globals()[name]()
