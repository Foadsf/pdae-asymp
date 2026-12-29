"""Pictures of thermal hardware and of an air bearing: cooling plate, heat shield, air pad.

    python docs/tools/figures_thermal.py              # everything
    python docs/tools/figures_thermal.py shield       # only this

Each function prints a balance that the solution has to satisfy before it draws. The rules for pictures are in docs/ui/README.md.
"""

from __future__ import annotations

from dataclasses import replace
import sys

from figures import DOCS, at, load, outline
from figures_flexure import block, disk
from figures_language import solved
from figures_parts import coloured, on_part
import numpy as np
from scipy.interpolate import CubicSpline
from studio import EMBER, HEAT, TIDE, Lamp, Stage, film, kept, legend, plate, relief, there_and_back, tube


def upright(things: list) -> list:
    """What was cut lying down, set on its edge with the cut face to the front."""
    turn = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    return [replace(t, points=t.points @ turn.T, normals=t.normals @ turn.T) for t in things]


def cooling() -> None:
    from pdae_asymp import parse_modelica_file

    part = parse_modelica_file(DOCS / "cooling_plate.pmo").geometries["P"].geometry
    path = outline(part)

    def values() -> dict:
        s = load(DOCS / "cooling_plate.pmo", tol=1e-3)
        given, taken = s.integral("on(P.top): pder(T,n)"), [s.integral(f"on(P.channel{k}): pder(T,n)") for k in range(1, 5)]
        print(f"  heat in {given:.4f}, out {-sum(taken):.4f}; per channel " + " ".join(f"{-100 * v / given:.0f} %" for v in taken))
        return on_part(path, lambda x, y: at(s, x, y)["T"].real)

    v = kept("cooling_plate", values)
    z, inside = v["z"], v["inside"]
    print(f"  T from {z[inside].min():.2f} to {z[inside].max():.2f} K above the water")
    half = 0.5 * (v["x"][1] - v["x"][0])
    extent = (v["x"][0] - half, v["x"][-1] + half, v["y"][0] - half, v["y"][-1] + half)
    deep, lo, hi = 46.0, 9.0, 34.0
    stage = Stage(eye=(8, -128, 66), at=(41.5, 20, 4.5), view=25)
    body = plate(path, coloured(z, inside, HEAT, lo, hi, np.arange(10, 35, 2.0), 0.35), extent, deep, 0.35, plain=coloured(z, inside, HEAT, lo, hi))
    stage.add([t for t in (replace(b, points=b.points + (0, deep, 0)) for b in upright(body))], "satin", rough=0.22)
    for left, right in ((15, 29), (51, 65)):
        stage.add(block(((left + right) / 2, 21), (1, 0), right - left, 24, 15.0, 17.2, "#20242c", 0.4), "satin", rough=0.3)
        stage.add(block(((left + right) / 2, 21), (1, 0), right - left - 4, 20, 17.2, 18.0, "#aeb6c2", 0.3), "metal", rough=0.25)
    for k in range(4):  # the water, as far as the tubes behind the plate
        c = 13 + 18 * k
        turn = np.linspace(0, 2 * np.pi, 121)
        q = np.linspace(0, 3.45, 20)[:, None]
        stage.add(relief(c + q * np.cos(turn), 0 * q * turn + 7.0, 6.5 + q * np.sin(turn), "#1d6fb8", normals=np.array([0.0, -1.0, 0.0])), "gloss")
    stage.still("cooling-plate", 1600, 1000)
    legend("cooling-plate", ("K above the incoming water", HEAT, {(t - lo) / (hi - lo): f"{t:g}" for t in (10, 15, 20, 25, 30)}))


def shield() -> None:
    """The heater gets hotter, up to 1400 K, slowly enough for the shield to follow."""
    r, phi = np.meshgrid(np.linspace(0.15, 1, 121), np.linspace(0, 2 * np.pi, 481), indexing="ij")
    heater = np.array([400.0, 600, 800, 1000, 1200, 1400])

    def values() -> dict:
        out = []
        for hot in heater:
            m2, cold = 0.3 * 5.67e-8 * hot**3 * 0.1**2 / (105 * 0.0005), 300 / hot
            s = solved(DOCS / "heat_shield.pmo", params={"m2": m2, "cold": cold}, basis={"phi": "fourier"}, tol=2e-3)
            out.append(hot * s(r=r.ravel(), phi=phi.ravel())["T"].reshape(r.shape))
            lost, got = -s.integral("at(r=1): pder(T,r)"), s.integral(f"{m2}*(1 + {cold}^4 - 2*T^4)")
            print(f"  heater {hot:.0f} K, m2 {m2:.2f}: through the clamps {lost:.4f}, from radiation {got:.4f}; shield {out[-1].min():.0f} to {out[-1].max():.0f} K")
        return {"T": np.array(out)}

    fields = CubicSpline(heater, kept("heat_shield", values)["T"])
    x, y = r * np.cos(phi), r * np.sin(phi)
    stage = Stage(eye=(-0.35, -3.1, 2.25), at=(0, -0.03, -0.06), view=39, ground=-0.62, mirror=0.25, glows=True, bloom=0.35, lamps=[
        Lamp((-2.6, 0.6, 2.8), 2.0, 1.4, 0.55, "#eaf0ff"), Lamp((2.8, -1.4, 1.2), 1.6, 1.6, 0.25, "#c9dcff"), Lamp((0.4, 3.0, 1.4), 4.0, 0.5, 0.35, "#f2f6ff")])  # fmt: skip
    fixed = []
    for k in range(3):
        a = 2 * np.pi * k / 3
        ahead = np.array([np.cos(a), np.sin(a)])
        for low, high in ((0.012, 0.075), (-0.075, -0.012)):
            fixed += block(1.10 * ahead, ahead, 0.28, 0.30, low, high, "#d58a5c", 0.012)
        fixed += block(1.30 * ahead, ahead, 0.14, 0.30, -0.62, 0.075, "#59657a", 0.012)
    frames, thin = 80, 0.006

    def heat(t):
        return np.clip((t - 300) / 1350, 0, 1)

    def frame(k: int) -> np.ndarray:
        hot = 900 - 500 * np.cos(2 * np.pi * k / frames)
        t = fields(hot)
        stage.clear().add(fixed, "metal", rough=0.5)
        for side in (1, -1):
            tint = EMBER(0.10 + 0.90 * heat(t))[..., :3]
            face = relief(x, y, side * thin + 0 * x, tint, glow=0.75 * heat(t) ** 2.2)
            face.normals = np.tile([0.0, 0.0, float(side)], (len(face.points), 1))
            stage.add(face, "satin", rough=0.35)
        for row in (0, -1):
            tint = EMBER(0.10 + 0.90 * heat(t[row]))[..., :3]
            rim = relief(np.stack([x[row]] * 2), np.stack([y[row]] * 2), np.stack([0 * x[row] - thin, 0 * x[row] + thin]), np.stack([tint] * 2), glow=np.stack([0.75 * heat(t[row]) ** 2.2] * 2))
            stage.add(rim, "satin")
        q = np.linspace(0, 0.98, 30)[:, None]
        turn = np.linspace(0, 2 * np.pi, 181)
        lamp = relief(q * np.cos(turn), q * np.sin(turn), 0 * q * turn - 0.42, EMBER(0.10 + 0.90 * heat(hot))[:3], glow=1.2 * heat(hot) ** 2.2)
        lamp.normals = np.tile([0.0, 0.0, 1.0], (len(lamp.points), 1))
        stage.add(lamp, "dull")
        return stage.on_stage(1280, 800, samples=8, over=2)

    film("heat-shield", there_and_back(frame, frames), frames, still=frames // 2)
    legend("heat-shield", ("temperature in K", EMBER, {0.10 + 0.90 * heat(t): f"{t:g}" for t in (300, 600, 900, 1200)}))


def air() -> None:
    """The pressure under a pad for every gap, from one solution: the squared pressure depends on the gap in one number only."""
    n = 97
    x, y = np.meshgrid(np.linspace(0, 40, n), np.linspace(0, 30, n), indexing="ij")
    hole = np.hypot(x - 21, y - 15) < 1.5

    def values() -> dict:
        s = load(DOCS / "air_pad.pmo", tol=1e-5)
        qh = float(np.ravel(s(x=np.array([5.0]), y=np.array([5.0]))["qh"])[0])
        out, edges = s.integral("on(P.hole): pder(q,n)"), s.integral("on(P.side): pder(q,n)") + s.integral("on(P.front): pder(q,n)")
        print(f"  flow out of the hole {out:.5f}, over the edges {-edges:.5f}")
        q = np.where(hole, qh, s(x=x.ravel(), y=y.ravel())["q"].reshape(x.shape))
        return {"shape": (q - 1) / (qh - 1), "through": np.array(out / (qh - 1)), "load": np.array(0.4 * s.integral("sqrt(q) - 1"))}

    v = kept("air_pad", values)
    shape, through = v["shape"], float(v["through"])

    def pressure(gap: float) -> np.ndarray:
        c = 24 * np.pi * 40**4 / (256 * 1000 * gap**3)
        return np.sqrt(1 + (c * 36 + through) / (c + through) * shape - shape)

    trapezoid = np.ones(n)
    trapezoid[[0, -1]] = 0.5
    area = np.outer(trapezoid, trapezoid) * (40 / (n - 1)) * (30 / (n - 1))
    gaps = np.linspace(2, 14, 241)
    loads = np.array([0.4 * ((pressure(g) - 1) * area).sum() for g in gaps])
    stiff = -np.gradient(loads, gaps)
    print(f"  load at 6 micrometres {np.interp(6, gaps, loads):.0f} N (the model gives {float(v['load']):.0f} N)")
    for g in (4, 6, 8, 10):
        print(f"  gap {g}: load {np.interp(g, gaps, loads):.0f} N, stiffness {np.interp(g, gaps, stiff):.0f} N/um, highest pressure {pressure(g).max():.2f} bar")
    print(f"  stiffest at {gaps[stiff.argmax()]:.1f} micrometres: {stiff.max():.0f} N/um, load {loads[stiff.argmax()]:.0f} N")
    whole = lambda f: np.block([[f[::-1, ::-1][:-1, :-1], f[::-1][:-1]], [f[:, ::-1][:, :-1], f]])  # noqa: E731
    px, py = np.meshgrid(np.r_[-x[:0:-1, 0], x[:, 0]], np.r_[-y[0, :0:-1], y[0]], indexing="ij")
    stage = Stage(eye=(-62, -158, 74), at=(0, -1, 16), view=32, ground=None, bloom=0.15)
    table = block((0, 0), (1, 0), 128, 100, -16, 0, "#23272f", 1.5)
    spots = [(a * 21, b * 15) for a in (-1, 1) for b in (-1, 1)]
    frames = 80

    def frame(k: int) -> np.ndarray:
        gap = 7 - 3 * np.cos(2 * np.pi * k / frames)
        p = whole(pressure(gap))
        stage.clear().add(table, "gloss", rough=0.12)
        stage.add(relief(px, py, 0.3 + 4.4 * (p - 1), TIDE(0.12 + 0.86 * np.clip((p - 1) / 5, 0, 1))), "gloss", rough=0.18)
        low = 36 + 1.6 * (gap - 4)
        stage.add(block((0, 0), (1, 0), 80, 60, low, low + 9, "#dfe9f5", 1.0), "glass", hides=0.06)
        for a, b in spots:
            stage.add(tube(np.array([[a, b, low + 0.2], [a, b, low + 5], [a, b, low + 15]]), 1.7, "#c9a15f", 32), "metal", rough=0.2)
            stage.add(disk(3.6, low=0, high=2.4, colour="#c9ced6", round_=0.4)[0].moved((a, b, low + 9)), "metal", rough=0.25)
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("air-pad", there_and_back(frame, frames), frames)
    legend("air-pad", ("pressure in bar", TIDE, {0.12 + 0.86 * (p - 1) / 5: f"{p:g}" for p in (1, 2, 3, 4, 5, 6)}))


ALL = {f.__name__: f for f in (cooling, shield, air)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
