"""Films about flexures: a stage on folded leaf springs.

    python docs/tools/figures_flexure.py          # everything
    python docs/tools/figures_flexure.py planar   # only this

Each function compares the solution with a known answer before it draws. The rules for pictures are in docs/ui/README.md.
"""

from __future__ import annotations

import subprocess
import sys

from figures import DOCS
from figures_language import solved
from matplotlib.path import Path as Outline
import numpy as np
from studio import LOAD, OUT, Lamp, Stage, film, kept, legend, plate, relief, there_and_back

NU, HEIGHT = 0.3, 0.6
UP = np.array([0.0, 0.0, 1.0])


def block(centre, along, long: float, wide: float, low: float, high: float, colour: str, round_: float = 0.8):
    """An upright box with rounded edges; `along` is the direction of its length."""
    a = np.array([along[0], along[1]])
    b = np.array([-a[1], a[0]])
    p = np.array([np.asarray(centre)[:2] + u * long / 2 * a + v * wide / 2 * b for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
    return plate(Outline(p), *plain(colour), high - low, round_, side=colour, z=low)


def plain(colour: str):
    from matplotlib.colors import to_rgb

    return np.broadcast_to(np.array(to_rgb(colour)), (2, 2, 3)).copy(), (-1e3, 1e3, -1e3, 1e3)


def disk(radius: float, holes=(), low: float = 0.0, high: float = 1.0, colour: str = "#888888", round_: float = 1.0):
    turn = np.linspace(0, 2 * np.pi, 241)
    circle = np.column_stack([np.cos(turn), np.sin(turn)])
    small = circle[::-6]
    path = Outline.make_compound_path(Outline(radius * circle), *(Outline(np.asarray(c) + r * small) for c, r in holes))
    return plate(path, *plain(colour), high - low, round_, side=colour, z=low)


def leaves() -> dict:
    """Deflection and curvatures of both leaves for a unit movement of the stage along each of them."""
    s, z = np.meshgrid((1 - np.cos(np.linspace(0, np.pi, 161))) / 2, np.linspace(0, HEIGHT, 61), indexing="ij")
    at = {"s": s.ravel(), "z": z.ravel()}
    out = {"s": s, "z": z}
    for name, move in (("X", {"X": 1, "Y": 0}), ("Y", {"X": 0, "Y": 1})):
        found = solved(DOCS / "folded_leaf_spring.pmo", params=move, tol=1e-3)
        force = found.integral("at(s=0.5): pder(w2,s,3) + 1.7*pder(w2,s,1,z,2)") - 1.4 * np.diff(found.evaluate("pder(w2,s,1,z,1)", s=np.full(2, 0.5), z=np.array([0, HEIGHT])))[0]
        print(f"  {name}: {found.status}, estimated error {found.estimated_error:.1e}; force on leaf 2 / (height * D / L^3) = {force / HEIGHT:.3f}, beams give 7.5 (1 - nu^2) = {7.5 * (1 - NU**2):.3f} to 7.5")
        for w in ("w1", "w2"):
            out[name + w] = np.stack([found.evaluate(e.format(w), **at).reshape(s.shape) for e in ("{0}", "pder({0},s,2)", "pder({0},z,2)", "pder({0},s,1,z,1)")])
    return out


def planar(name: str = "folded-leaf-springs", wide: int = 1600, high: int = 800, eye=(-66, -372, 243), at=(-66, -4, 0), view: float = 31, frames: int = 96) -> None:
    """A table on three folded leaf springs. It can move in the plane and turn, but not rise or tilt."""
    v = kept("folded_leaf", leaves)
    long, thick, reach = 60.0, 0.4, 4.0  # length and thickness of a leaf, radius of the circle on which the table moves: mm
    young, hub, floor = 200e3, 36.0, 4.0  # MPa; radius of the table and gap under the leaves, mm
    top = 250.0
    s, z = v["s"], floor + long * v["z"]
    metal, dark = "#aab2bd", "#566173"
    holes = [((0, 0), 9.0)] + [((24 * np.cos(a), 24 * np.sin(a)), 2.0) for a in np.arange(6) * np.pi / 3 + np.pi / 6]
    still, moving = disk(124, [((112 * np.cos(a), 112 * np.sin(a)), 3.2) for a in np.arange(12) * np.pi / 6], low=-9, high=0, colour=dark, round_=1.2), disk(hub, holes, low=floor - 1, high=floor + 37, colour=metal)
    arms = []
    for k in range(3):
        a = np.radians(-68 + 120 * k)
        out, side = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
        start, fold = (hub + 5) * out, (hub + 5 + long) * out
        still += block(fold - (long + 7) * side, side, 14, 20, 0, floor + 38, dark, 1.0)
        moving += block(start - 5 * out, out, 10, 13, floor - 1, floor + 37, metal)
        arms.append((out, side, start, fold))
    stage = Stage(eye=eye, at=at, view=view, ground=None, bloom=0.15, lamps=[
        Lamp((-240, -60, 340), 260, 220, 1.1, "#fff6ec"), Lamp((330, -200, 180), 220, 260, 0.42, "#dbe8ff"), Lamp((60, 380, 210), 420, 70, 0.5, "#f2f6ff")])  # fmt: skip
    highest = []

    def frame(k: int) -> np.ndarray:
        turn = 2 * np.pi * k / frames
        move = reach * np.array([np.cos(turn), np.sin(turn), 0])
        stage.clear().add(still, "metal", rough=0.42)
        stage.add([t.moved(move) for t in moving], "metal", rough=0.24)
        for out, side, start, fold in arms:
            x, y = move @ side / long, -move @ out / long
            for w, from_, ahead, across in (("w1", fold - long * side, side, -out), ("w2", start + (move @ out) * out, out, side)):
                bent, ss, zz, sz = x * v["X" + w] + y * v["Y" + w]
                scale = young * thick / (2 * (1 - NU**2) * long)
                a, b, c = scale * (ss + NU * zz), scale * (zz + NU * ss), scale * (1 - NU) * sz
                stress = np.sqrt(a * a - a * b + b * b + 3 * c * c)
                highest.append(stress[2:-2].max())
                line = from_ + long * (s[..., None] * ahead + bent[..., None] * across) + z[..., None] * UP
                tint = LOAD(np.clip(stress / top, 0, 1))
                for face in (-0.5, 0.5):
                    stage.add(relief(*np.moveaxis(line + face * thick * across, -1, 0), tint), "gloss", rough=0.16)
                for row in (0, -1):
                    rim = np.stack([line[:, row] - 0.5 * thick * across, line[:, row] + 0.5 * thick * across])
                    stage.add(relief(*np.moveaxis(rim, -1, 0), "#e8ebf0"), "metal")
        return stage.on_stage(wide, high, samples=4, over=2)

    film(name, frame, frames, fps=30 * frames // 96)
    print(f"  highest stress in the leaves {max(highest):.0f} MPa")
    legend(name, ("stress in MPa (von Mises, at the surface)", LOAD, {0: "0", 0.4: "100", 0.8: "200"}))


def phone() -> None:
    """The same for the first page on a phone: upright, with room for words above."""
    planar("folded-leaf-springs-tall", 720, 1080, eye=(0, -470, 330), at=(0, 14, 54), view=43, frames=48)


def readme() -> None:
    """The film again as a picture that moves, for the README on GitHub, which shows no MP4."""
    look = "crop=iw*0.72:ih:iw*0.28:0,fps=20,scale=920:-2:flags=lanczos"
    encoder = ["-c:v", "libwebp_anim", "-loop", "0", "-quality", "72", "-compression_level", "6"]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT / "folded-leaf-springs.mp4"), "-vf", look, *encoder, str(OUT / "readme.webp")], check=True)


def notch() -> None:
    """A hinge cut from one block: two circular notches leave a neck of 1 mm. It turns to and fro."""
    neck, r, end, deep, young = 1.0, 5.0, 8.0, 9.0, 71e3
    amplitude = 200.0  # highest stress at the largest angle, MPa
    span = np.linspace(0, 1, 241)
    # rows across the block, from the middle plane to the surface: denser columns where the notch is steep
    x = np.concatenate([r * np.sin(span * np.pi / 2), np.linspace(r, end, 61)[1:]])
    half = np.where(x < r, neck / 2 + r - np.sqrt(np.maximum(r * r - x * x, 0)), neck / 2 + r)
    q = np.linspace(-1, 1, 161)
    px, py = np.repeat(x[:, None], len(q), 1), half[:, None] * q[None]

    def values() -> dict:
        s = solved(DOCS / "flexure_hinge.pmo", tol=1e-3)
        at = {"x": px.ravel(), "y": np.abs(py).ravel()}
        out = {n: s.evaluate(n, **at).reshape(px.shape) for n in ("u", "v", "sx", "sy", "sxy")}
        out["u"] *= np.sign(py)  # what the notch does above the middle plane it does below it with the other sign
        out["sx"] *= np.sign(py)
        out["sy"] *= np.sign(py)
        turned = float(s.evaluate("pder(u,y)", x=np.array([end]), y=np.array([1.0]))[0])
        return out | {"turned": np.array(turned)}

    v = kept("flexure_hinge", values)
    stress = np.sqrt(v["sx"] ** 2 - v["sx"] * v["sy"] + v["sy"] ** 2 + 3 * v["sxy"] ** 2)
    moment = amplitude / stress.max()
    angle = 2 * moment * v["turned"] / young
    print(f"  stress factor {stress.max() * neck**2 / 6:.4f}, design formula (1 + t/2R)^0.45 = {(1 + neck / 2 / r) ** 0.45:.4f}")
    print(f"  {amplitude:.0f} MPa at {1e3 * angle:.2f} mrad between both ends, moment {moment:.2f} N.mm per mm of depth")
    larger = 12.0  # the movement in the film / the true one
    stage = Stage(eye=(-13, -46, 47), at=(0.3, -0.6, 4.0), view=26, ground=None, bloom=0.15, lamps=[
        Lamp((-34, -22, 30), 24, 20, 1.0, "#fff6ec"), Lamp((30, -30, 14), 20, 24, 0.55, "#dbe8ff"), Lamp((4, 34, 20), 40, 7, 0.5, "#f2f6ff")])  # fmt: skip
    frames = 96

    def frame(k: int) -> np.ndarray:
        now = np.cos(2 * np.pi * k / frames)
        stage.clear()
        c, s = np.cos(0.5 * larger * angle * now), np.sin(0.5 * larger * angle * now)
        # the shape bends as computed, larger; far from the neck both halves only turn
        ex = px + larger * now * moment / young * v["u"]
        ey = py + larger * now * moment / young * (v["v"] - v["v"][0, 80])
        tint = LOAD(np.clip(abs(now) * moment * stress / amplitude, 0, 1))
        for side in (1, -1):
            top = relief(side * ex, ey, np.full_like(ex, deep), tint)
            top.normals = np.tile([0.0, 0.0, 1.0], (len(top.points), 1))
            stage.add(top, "satin", rough=0.3)
            for edge in (0, -1):
                wall = relief(np.repeat(side * ex[:, edge, None], 2, 1), np.repeat(ey[:, edge, None], 2, 1), np.array([[0.0, deep]]), np.repeat(tint[:, edge, None], 2, 1))
                out = 1 if edge else -1
                if np.sum(wall.normals[:, 1]) * out < 0:
                    wall.normals = -wall.normals
                stage.add(wall, "satin", rough=0.2)
            middle, tilt = np.array([side * ex[-1, 80], ey[-1, 80]]), np.array([[c, side * s], [-side * s, c]])
            long, high = 13.0, neck / 2 + r
            back = -0.05 * side  # a little into the computed part, so that no gap shows
            corners = np.array([[back, -high], [side * long, -high], [side * long, high], [back, high], [back, -high]]) @ tilt.T + middle
            turn = np.linspace(0, -2 * np.pi, 97)
            hole = lambda y: (np.array([side * 7.5, y]) + 1.7 * np.column_stack([np.cos(turn), np.sin(turn)])) @ tilt.T + middle  # noqa: E731, B023
            path = Outline.make_compound_path(Outline(corners), Outline(hole(0.0)))
            stage.add(plate(path, *plain("#dde3ea"), deep, 0.0, side="#dde3ea"), "satin", rough=0.3)
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("flexure-hinge", there_and_back(frame, frames), frames)
    legend("flexure-hinge", ("stress in MPa (von Mises)", LOAD, {0: "0", 0.5: "100", 1: "200"}))

ALL = {f.__name__: f for f in (planar, phone, readme, notch)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
