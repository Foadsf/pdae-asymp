"""How the pictures of this site look: colours, light, camera, and how they are written to files.

    from studio import Stage, HEAT, relief, plate

    stage = Stage(eye=(3, -4, 3), at=(0, 0, 0), view=28)
    stage.add(relief(x, y, z, HEAT(value)), "gloss")
    stage.still("pool-still", 1600, 1000)

The rules behind it are in docs/ui/README.md. The values of the solution decide the shape and the colour of what is
drawn; light, material and background are scenery. A still has a transparent background with a soft shadow, so that
one file fits the light and the dark page. A film has the dark stage behind it. Neither contains text.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import matplotlib
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import tracer

OUT = Path(__file__).parents[2] / "docs/modules/ROOT/images"
if sys.platform == "win32" and os.environ.get("STUDIO_DRAFT") != "0" and os.environ.get("STUDIO_PRIORITY") != "normal":  # the computer stays usable during a long film
    import ctypes

    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # this process, below normal

# ------------------------------------------------------------------------------------ colours


def linear(colour) -> np.ndarray:
    """Amount of light for a colour as screens write it ('#rrggbb' or 0...1)."""
    c = np.asarray(matplotlib.colors.to_rgb(colour) if isinstance(colour, str) else colour, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def screen(light: np.ndarray) -> np.ndarray:
    light = np.maximum(light, 0)
    return np.where(light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055)


_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def _seen(colours: np.ndarray) -> np.ndarray:
    return np.cbrt(linear(colours) @ _LMS.T) @ _LAB.T  # OKLab: equal distances look equally different


def _shown(lab: np.ndarray) -> np.ndarray:
    return np.clip(screen(((lab @ np.linalg.inv(_LAB).T) ** 3) @ np.linalg.inv(_LMS).T), 0, 1)


def ramp(name: str, *colours: str) -> LinearSegmentedColormap:
    """A colour map through the given colours whose steps look equally large everywhere."""
    lab = _seen(np.array([matplotlib.colors.to_rgb(c) for c in colours]))
    fine = np.linspace(0, len(colours) - 1, 2001)
    from scipy.interpolate import PchipInterpolator

    path = PchipInterpolator(np.arange(len(colours)), lab)(fine)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    even = np.interp(np.linspace(0, length[-1], 512), length, fine)
    return LinearSegmentedColormap.from_list(name, _shown(PchipInterpolator(np.arange(len(colours)), lab)(even)), N=2048)


HEAT = ramp("heat", "#1a0b33", "#51127c", "#a3286f", "#e2513f", "#fb9a1c", "#fff3a0")
WATER = ramp("water", "#071a3d", "#0b4f86", "#0f8f9d", "#4fc78e", "#c6e86b", "#fffbd0")
SIGNED = ramp("signed", "#04285e", "#1b6fc0", "#7dbbe6", "#f5f1ea", "#fba27c", "#d8352c", "#6a0217")
TIDE = ramp("tide", "#03102b", "#08386f", "#0a6fa6", "#1fb0bd", "#a6ead2", "#fffdf0")
EMBER = ramp("ember", "#14161c", "#2a1a2e", "#6e1d2e", "#cc3a16", "#ff8a1f", "#ffd772", "#fffbe8")

LOAD = ramp("load", "#dde3ea", "#ffdf9a", "#ffa53f", "#f25a2c", "#cb2036", "#7c0d3e")  # for stress: a part without load keeps the colour of metal

DARK, NIGHT = "#0d1017", "#161b26"  # the dark stage: its edge and the light spot behind the thing


# ------------------------------------------------------------------------------------ things


LOOKS = {  # coat, roughness of the coat, metal, roughness of the metal, clear, how much a clear skin hides
    "dull": (0.0, 0.5, 0, 0.5, 0, 0),
    "satin": (1.0, 0.32, 0, 0.5, 0, 0),
    "gloss": (1.0, 0.08, 0, 0.5, 0, 0),
    "water": (1.6, 0.0, 0, 0.5, 0, 0),
    "metal": (0.0, 0.0, 1, 0.28, 0, 0),
    "polished": (0.0, 0.0, 1, 0.12, 0, 0),
    "glass": (1.0, 0.0, 0, 0.5, 1, 0.08),
    "veil": (0.5, 0.15, 0, 0.5, 1, 0.3),
}


@dataclass
class Thing:
    """A surface: corners with a direction and a colour each (light, not screen values), and triangles between them."""

    points: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    colour: np.ndarray
    glow: np.ndarray | float = 0.0
    uv: np.ndarray | None = None
    picture: np.ndarray | None = None  # colour (and glow) as an image, for detail finer than the triangles

    def moved(self, by=(0, 0, 0), turn: float = 0.0, scale: float = 1.0) -> Thing:
        c, s = np.cos(turn), np.sin(turn)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        return Thing(scale * self.points @ r.T + by, self.faces, self.normals @ r.T, self.colour, self.glow, self.uv, self.picture)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def relief(x, y, z, colour, glow=0.0, normals=None, around: bool = False) -> Thing:
    """A surface over a table of points; `colour` in screen values, one for all or one per point.
    `around`: the first and the last row are the same line, as in a pipe."""
    p = np.stack(np.broadcast_arrays(x, y, z), axis=-1).astype(float)
    if normals is None:
        if around:
            wrap = np.concatenate([p[-2:-1], p, p[1:2]])
            du = (wrap[2:] - wrap[:-2]) / 2
        else:
            du = np.gradient(p, axis=0)
        normals = np.cross(du, np.gradient(p, axis=1))
        size = np.linalg.norm(normals, axis=-1)
        for k, beside in ((0, 1), (-1, -2)):  # the middle of a disk, where a whole row of the table is one point
            if size[k].max() < 1e-9 * max(size.max(), 1e-30):
                normals[k] = _unit(normals[beside]).mean(axis=0)
        normals = _unit(normals)
    n, m = p.shape[:2]
    k = np.arange(n * m).reshape(n, m)
    a, b, c, d = (v.ravel() for v in (k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]))
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    rgb = np.broadcast_to(linear(colour if isinstance(colour, str) else np.asarray(colour)[..., :3]), (n, m, 3)).reshape(-1, 3)
    return Thing(p.reshape(-1, 3), faces, np.broadcast_to(normals, p.shape).reshape(-1, 3), rgb, np.broadcast_to(glow, (n, m)).ravel())


def ball(centre, radius: float, colour, fine: int = 160) -> Thing:
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 2 * fine), np.linspace(0, np.pi, fine), indexing="ij")
    n = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)], axis=-1)
    return relief(*np.moveaxis(np.asarray(centre) + radius * n, -1, 0), colour, normals=n)


def tube(line: np.ndarray, radius, colour, fine: int = 28, closed: bool = False) -> Thing:
    """A round bar along a line; its radius may change along the way."""
    line = np.asarray(line, dtype=float)
    ahead = np.gradient(line, axis=0) if not closed else np.roll(line, -1, 0) - np.roll(line, 1, 0)
    ahead = _unit(ahead)
    side = np.empty_like(ahead)  # carried along without turning
    start = np.eye(3)[np.argmin(np.abs(ahead[0]))]
    side[0] = _unit(np.cross(ahead[0], start))
    for i in range(1, len(line)):
        side[i] = _unit(side[i - 1] - (side[i - 1] @ ahead[i]) * ahead[i])
    if closed:  # what is missing at the end is spread over the whole ring
        off = np.arctan2(np.cross(side[-1], side[0]) @ ahead[0], side[-1] @ side[0])
        spin = np.linspace(0, off, len(line))[:, None]
        side = np.cos(spin) * side + np.sin(spin) * np.cross(ahead, side)
        line, ahead, side = (np.vstack([v, v[:1]]) for v in (line, ahead, side))
    phi = np.linspace(0, 2 * np.pi, fine + 1)
    n = np.cos(phi)[:, None, None] * side + np.sin(phi)[:, None, None] * np.cross(ahead, side)
    p = line + np.broadcast_to(radius, len(line))[:, None] * n
    rgb = colour if isinstance(colour, str) or np.ndim(colour) == 1 else np.broadcast_to(np.asarray(colour)[None], (*p.shape[:2], np.shape(colour)[-1]))
    return relief(*np.moveaxis(p, -1, 0), rgb, normals=n)


def rings(path) -> list[np.ndarray]:
    """The closed lines of a matplotlib path, the outer one first, with the inside on the left."""
    out, start = [], 0
    codes = path.codes if path.codes is not None else np.r_[1, np.full(len(path.vertices) - 1, 2)]
    for end in [*np.flatnonzero(codes == 1)[1:], len(codes)]:
        p = path.vertices[start:end]
        p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-12]]
        out.append(p[:-1] if np.allclose(p[0], p[-1]) else p)
        start = end
    area = [0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) for p in out]
    order = np.argsort(-np.abs(area))
    return [out[k] if (area[k] > 0) == (n == 0) else out[k][::-1] for n, k in enumerate(order)]


def plate(path, picture: np.ndarray, extent, thick: float, round_: float | None = None, side=None, z: float = 0.0, plain: np.ndarray | None = None) -> list[Thing]:
    """A flat part cut from its outline, with an image on top and a small rounding that catches the light.

    `picture` has rows from the bottom to the top, three or four numbers (the fourth is glow) in screen values;
    `extent` is (left, right, bottom, top). The side takes the colours of the edge of the image, or of
    `plain`, the same image without lines, or the colour `side`."""
    import shapely
    from shapely.geometry import Polygon

    lines = rings(path)
    size = np.ptp(lines[0], axis=0).max()
    r = 0.008 * size if round_ is None else round_
    r = min(r, 0.45 * thick)
    left, right, bottom, top = extent

    def sheet(rows: np.ndarray) -> np.ndarray:
        out = np.zeros((*rows.shape[:2], 4), np.float32)
        out[..., :3] = linear(rows[..., :3])
        out[..., 3] = rows[..., 3] if rows.shape[-1] == 4 else 0
        return out

    image = sheet(picture)
    around = image if plain is None else sheet(plain)

    def uv(p):
        return np.column_stack([(p[:, 0] - left) / (right - left), (p[:, 1] - bottom) / (top - bottom)])

    def fine(p, step):
        closed = np.vstack([p, p[:1]])
        out = []
        for a, b in zip(closed[:-1], closed[1:]):
            m = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
            out.append(a + (b - a) * np.arange(m)[:, None] / m)
        return np.vstack(out)

    inner = Polygon(lines[0], lines[1:]).buffer(0).buffer(-r, join_style="mitre", mitre_limit=4)
    parts = []
    for shape in getattr(inner, "geoms", [inner]):
        cap = shapely.constrained_delaunay_triangles(shape)
        tri = np.array([np.asarray(t.exterior.coords)[:3] for t in cap.geoms])
        p = tri.reshape(-1, 2)
        n = np.tile([0.0, 0.0, 1.0], (len(p), 1))
        ones = np.ones((len(p), 3))
        parts.append(Thing(np.column_stack([p, np.full(len(p), z + thick)]), np.arange(len(p)).reshape(-1, 3), n, ones, 1.0, uv(p), image))
        parts.append(Thing(np.column_stack([p, np.full(len(p), z)]), np.arange(len(p)).reshape(-1, 3), -n, ones, 1.0, uv(p), image))
    for line in lines:
        line = fine(line, size / 500)
        ahead, back = _unit(np.roll(line, -1, 0) - line), _unit(line - np.roll(line, 1, 0))
        corner = np.sum(ahead * back, axis=1) < np.cos(np.radians(20))
        # at a corner the line stands twice, once with the direction of either side, so that the edge stays sharp
        spots, out, mitre = [], [], []
        for i in range(len(line)):
            sides = (back[i], ahead[i]) if corner[i] else (_unit(ahead[i] + back[i]),)
            both = _unit(ahead[i] + back[i] + 1e-9)
            for s in sides:
                spots.append(line[i])
                out.append((s[1], -s[0]))
                mitre.append(np.array([both[1], -both[0]]) / max(abs(both @ back[i]), 0.25))
        spots, out, mitre = (np.vstack([v, v[:1]]) for v in (spots, out, mitre))
        bend = np.linspace(0, np.pi / 2, 7)
        rows, normals = [], []
        for zc, sign in ((z + thick - r, 1), (z + r, -1)):
            for b in bend[::-1] if sign > 0 else bend:
                rows.append(np.column_stack([spots - r * (1 - np.cos(b)) * mitre, np.full(len(spots), zc + sign * r * np.sin(b))]))
                normals.append(np.column_stack([np.cos(b) * out, np.full(len(spots), sign * np.sin(b))]))
        band = relief(*np.moveaxis(np.array(rows), -1, 0), side if side is not None else "#ffffff", normals=np.array(normals))
        if side is None:
            band.uv, band.picture, band.glow = uv(np.array(rows).reshape(-1, 3)), around, np.ones(len(band.points))
        parts.append(band)
    return parts


# ------------------------------------------------------------------------------------ the stage


@dataclass
class Lamp:
    place: tuple[float, float, float]
    wide: float
    high: float
    level: float  # how bright a white surface at the middle of the scene gets that faces the lamp
    colour: str = "#ffffff"


@dataclass
class Stage:
    """A camera, lamps and things on an endless ground. Lengths are those of the model."""

    eye: tuple[float, float, float]
    at: tuple[float, float, float]
    view: float = 30.0  # angle from the bottom to the top of the picture, degrees
    ground: float | None = 0.0
    lens: float = 0.0  # radius of the lens; above 0, things far from `at` get soft
    lamps: list[Lamp] | None = None
    sky: tuple[str, str] = ("#1c2230", "#8c97ad")
    shadow: float = 0.75
    mirror: float = 0.0  # how much the ground reflects
    glows: bool | None = None  # whether things light the ground; a film in which they start to glow has to say so
    bloom: float = 0.0
    beams: list[tuple] = field(default_factory=list)  # (from, to, radius there, radius here, colour, strength): glowing air
    things: list[tuple[Thing, tuple]] = field(default_factory=list)
    _tree: tuple | None = None

    def clear(self) -> Stage:
        self.things = []
        return self

    def add(self, thing: Thing | list[Thing], look: str | tuple = "satin", **changes) -> Stage:
        """`look` is a name from LOOKS; `coat`, `rough`, `hides` change it."""
        values = list(LOOKS[look] if isinstance(look, str) else look)
        for name, value in changes.items():
            values[{"coat": 0, "rough": 3 if values[2] else 1, "hides": 5}[name]] = value
        for t in thing if isinstance(thing, list) else [thing]:
            self.things.append((t, tuple(values)))
        return self

    def _scene(self) -> tuple:
        points, normals, colours, glows, faces, which, uv, looks, sheets, texels = ([] for _ in range(10))
        known: dict[int, int] = {}
        start = pixel = 0
        for k, (t, look) in enumerate(self.things):
            n = len(t.points)
            points.append(t.points)
            normals.append(t.normals)
            colours.append(np.broadcast_to(t.colour, (n, 3)))
            glows.append(np.broadcast_to(t.glow, n))
            uv.append(t.uv if t.uv is not None else np.zeros((n, 2)))
            faces.append(t.faces + start)
            which.append(np.full(len(t.faces), k))
            start += n
            sheet = -1
            if t.picture is not None:
                if id(t.picture) not in known:
                    known[id(t.picture)] = len(sheets)
                    high, wide = t.picture.shape[:2]
                    sheets.append((pixel, wide, high))
                    texels.append(t.picture.reshape(-1, 4))
                    pixel += high * wide
                sheet = known[id(t.picture)]
            looks.append((*look, 0, sheet))
        corners = np.concatenate(points).astype(np.float32)
        faces = np.concatenate(faces).astype(np.int32)
        if self._tree is not None and self._tree[0].shape == faces.shape and np.array_equal(self._tree[0], faces):
            _, nodes, link, order = self._tree
            tracer.refit(corners, faces, nodes, link, order)
        else:
            nodes, link, order = tracer.build(corners, faces)
            self._tree = (faces, nodes, link, order)
        return (
            nodes, link, tracer.flatten(corners, faces, order), faces[order], np.concatenate(normals).astype(np.float32),
            np.concatenate(colours).astype(np.float32), np.concatenate(glows).astype(np.float32),
            np.concatenate(which).astype(np.int32)[order], np.array(looks, np.float32),
            np.array(sheets or [(0, 0, 0)], np.int64), np.concatenate(uv).astype(np.float32),
            np.concatenate(texels).astype(np.float32) if texels else np.zeros((1, 4), np.float32),
        )  # fmt: skip

    def _lamps(self, size: float) -> np.ndarray:
        middle = np.array(self.at, dtype=float)
        lamps = self.lamps
        if lamps is None:  # a large soft lamp from the left, a wide weak one from the right, a strip behind
            ahead = middle - self.eye
            ahead = _unit(np.array([ahead[0], ahead[1], 0]))
            right = np.array([ahead[1], -ahead[0], 0])
            up = np.array([0, 0, 1])
            lamps = [
                Lamp(tuple(size * (-2.2 * right + 0.6 * ahead + 2.6 * up)), 2.4 * size, 1.6 * size, 0.85, "#fff6ea"),
                Lamp(tuple(size * (2.8 * right - 1.0 * ahead + 1.6 * up)), 2.2 * size, 2.2 * size, 0.22, "#dfe9ff"),
                Lamp(tuple(size * (0.6 * right + 3.0 * ahead + 1.7 * up)), 3.6 * size, 0.7 * size, 0.35, "#f2f6ff"),
            ]
        rows = []
        for lamp in lamps:
            c = np.array(lamp.place, dtype=float)
            n = _unit(-c)
            u = _unit(np.cross([0, 0, 1], n) if abs(n[2]) < 0.99 else np.array([1.0, 0, 0]))
            v = np.cross(n, u)
            area = lamp.wide * lamp.high
            bright = lamp.level * np.pi * (c @ c) / area
            rows.append([*(c + middle), *(u * lamp.wide / 2), *(v * lamp.high / 2), *n, *(bright * linear(lamp.colour)), area])
        return np.array(rows).reshape(-1, 16)

    def layers(self, wide: int, high: int, samples: int, over: int, seed: int = 1, clean: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """Light of the picture and the part of the background that is seen through it, `over` times as large."""
        eye, at = np.array(self.eye, dtype=float), np.array(self.at, dtype=float)
        ahead = _unit(at - eye)
        right = _unit(np.cross(ahead, [0, 0, 1]))
        up = np.cross(right, ahead)
        t = np.tan(np.radians(self.view) / 2)
        far = np.linalg.norm(at - eye)
        camera = np.array([eye, right * t * wide / high, up * t, ahead, [self.lens, far, 0]])
        scene = self._scene()
        size = 0.5 * np.linalg.norm(np.ptp(np.concatenate([p.points[:: max(len(p.points) // 500, 1)] for p, _ in self.things]), axis=0))
        glows = self.glows if self.glows is not None else any(np.max(t.glow) > 0.5 and (t.picture is None or t.picture[..., 3].max() > 0) for t, _ in self.things)
        ground = np.array([self.ground is not None, self.ground or 0, 0.5, 0.5, 0.5, self.mirror, 0.12, glows], dtype=float)
        sky = np.array([linear(c) for c in self.sky])
        colour, light, shine, cover, shape = tracer.render(
            scene, sky, self._lamps(size), ground, camera, wide * over, high * over, samples, 3, 2e-4 * size, seed
        )
        solid = cover[..., 0]
        rest = np.concatenate([light, cover[..., 1:]], axis=2)
        for k in range(clean):
            guide = rest[..., :3].mean(axis=2) if k else gaussian_filter(rest[..., :3].mean(axis=2), 1.5)
            rest = tracer.smooth(rest, shape, solid, 2**k, 6, guide, 0.6 if k else 1.2)
        light, dark = rest[..., :3], np.clip(rest[..., 3], 0, 1)
        floor = (solid < 0.01) & (shape[..., 3] < 9e3)
        if glows and floor.any():  # what glowing things throw on the ground has no sharp edges, but few rays find them
            part = np.repeat(floor[..., None], 3, axis=2).astype(np.float32)
            soft = _soft(light * part, 0.008 * wide * over) / np.maximum(_soft(part, 0.008 * wide * over), 1e-3)
            light = np.where(floor[..., None], soft, light)
        for k in range(min(clean, 2)):
            shine = tracer.smooth(shine, shape, solid, 2**k, 8, gaussian_filter(shine.mean(axis=2), 1.0), 0.35)
        out = colour * light + shine
        out = out + self._air(camera, wide * over, high * over)
        if self.bloom:
            hot = np.minimum(np.maximum(out - 0.9, 0), 6)
            for width, share in ((0.004, 0.5), (0.015, 0.3), (0.05, 0.2)):
                out = out + self.bloom * share * _soft(hot, width * wide * over)
        return out, (1 - np.clip(solid, 0, 1)) * (1 - self.shadow * dark)

    def _air(self, camera: np.ndarray, wide: int, high: int):
        """Beams of light, brightest along their middle. Nothing may stand in front of them."""
        total = 0.0
        for a, b, wa, wb, colour, strength in self.beams:
            spots = []
            for p in (a, b):
                d = np.asarray(p, dtype=float) - camera[0]
                far = d @ camera[3]
                spots.append([(d @ camera[1] / (camera[1] @ camera[1]) / far + 1) * wide / 2, (1 - d @ camera[2] / (camera[2] @ camera[2]) / far) * high / 2, high / 2 / np.linalg.norm(camera[2]) / far])
            (ax, ay, sa), (bx, by, sb) = spots
            y, x = np.mgrid[0:high, 0:wide]
            length = np.hypot(bx - ax, by - ay)
            ux, uy = (bx - ax) / length, (by - ay) / length
            along = ((x - ax) * ux + (y - ay) * uy) / length
            off = (x - ax) * uy - (y - ay) * ux
            wide_here = wa * sa + (wb * sb - wa * sa) * np.clip(along, 0, 1)
            end = np.exp(-((np.maximum(along - 1, 0) * length / (0.6 * wb * sb)) ** 2)) * (along > 0)
            total = total + (strength * wb * sb / wide_here * np.exp(-((off / wide_here) ** 2)) * end)[..., None] * linear(colour)
        return total

    def picture(self, wide: int, high: int, samples: int = 24, over: int = 2, seed: int = 1, clean: int = 4) -> np.ndarray:
        """Red, green, blue (already weighted) and cover, all 0...1."""
        out, seen = self.layers(wide, high, samples, over, seed, clean)
        cover = 1 - seen
        paint = develop(out)
        cover = np.maximum(cover, paint.max(axis=2))  # light needs something to stand on
        both = np.dstack([paint, cover])
        return both.reshape(high, over, wide, over, 4).mean(axis=(1, 3))

    # ---------------------------------------------------------------------------------------- files

    def still(self, name: str, wide: int = 1600, high: int = 1000, samples: int = 24, over: int = 2, quality: int = 90, folder: Path | None = None) -> Path:
        start = time.time()
        if draft := os.environ.get("STUDIO_DRAFT") == "0":
            wide, high, folder = wide // 2, high // 2, Path(os.environ["STUDIO_CACHE"])
        p = self.picture(wide, high, samples, over)
        if draft:  # half on the light page, half on the dark one
            back = np.where(np.arange(wide)[None, :, None] < wide // 2, 1.0, 0.09)
            p = np.dstack([p[..., :3] + (1 - p[..., 3:]) * back, np.ones((high, wide))])
        y, x = np.mgrid[0:high, 0:wide]
        rim = np.minimum(np.minimum(x, wide - 1 - x) / wide, np.minimum(y, high - 1 - y) / high) / 0.12
        rim = np.where(p[..., :3].max(axis=2) < 0.004, np.clip(rim, 0, 1), 1)  # the shadow ends before the picture does
        p = p * (rim * rim * (3 - 2 * rim))[..., None]
        a = p[..., 3:]
        rgba = np.dstack([np.where(a > 1e-4, p[..., :3] / np.maximum(a, 1e-4), 0), a])
        path = (folder or OUT) / f"{name}.webp"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.uint8(np.clip(rgba, 0, 1) * 255 + 0.5), "RGBA").save(path, quality=quality, method=6, alpha_quality=95)
        print(f"  {path.name} {path.stat().st_size / 1024:.0f} kB, {time.time() - start:.0f} s", flush=True)
        return path

    def on_stage(self, wide: int, high: int, samples: int = 8, over: int = 2, edge: str = DARK, spot: str = NIGHT, clean: int = 4) -> np.ndarray:
        """The picture on the dark stage, 8 bits, with a trace of grain so that the soft background shows no bands."""
        if os.environ.get("STUDIO_DRAFT") == "0":
            wide, high = wide // 2, high // 2
        elif size := float(os.environ.get("STUDIO_SIZE", 0)):  # smaller films, for a busy computer
            wide, high = (2 * round(size * n / 2) for n in (wide, high))
            samples = min(samples, int(os.environ.get("STUDIO_SAMPLES", 3)))
        if os.environ.get("STUDIO_STILL"):
            samples = max(samples, 12)
        p = self.picture(wide, high, samples, over, clean=clean)
        y, x = np.mgrid[0:high, 0:wide]
        r = np.hypot((x / wide - 0.5) * 1.15, (y / high - 0.46) * 1.0)
        w = np.clip(1 - r / 0.68, 0, 1)[..., None]
        w = w * w * (3 - 2 * w)
        back = np.array(matplotlib.colors.to_rgb(edge)) * (1 - w) + np.array(matplotlib.colors.to_rgb(spot)) * w
        flat = back * (1 - p[..., 3:]) + p[..., :3]
        grain = np.random.default_rng(3).normal(0, 0.7, (high, wide, 1))
        return np.uint8(np.clip(flat * 255 + grain + 0.5, 0, 255))


def _soft(picture: np.ndarray, width: float) -> np.ndarray:
    """A wide blur, made on a smaller copy: the same to the eye and many times faster."""
    high, wide = picture.shape[:2]
    small = max(int(width / 3.5), 1)
    size = (max(wide // small, 1), max(high // small, 1))
    out = np.empty_like(picture)
    for c in range(3):
        less = np.asarray(Image.fromarray(picture[..., c].astype(np.float32)).resize(size, Image.Resampling.BOX))
        less = gaussian_filter(less, (width * size[1] / high, width * size[0] / wide))
        out[..., c] = np.asarray(Image.fromarray(less).resize((wide, high), Image.Resampling.BICUBIC))
    return out


def develop(light: np.ndarray) -> np.ndarray:
    """Light to screen values: true up to a bright tone, then a soft shoulder instead of burnt patches."""
    knee = 0.72
    over = np.maximum(light - knee, 0)
    soft = np.where(light > knee, knee + (1 - knee) * (1 - np.exp(-over / (1 - knee) * 0.9)), light)
    return np.clip(screen(soft), 0, 1)


def legend(name: str, *bars: tuple[str, LinearSegmentedColormap, dict[float, str]]) -> None:
    """What the colours of a picture mean: (quantity and unit, colours, {place from 0 to 1: number there}).
    The page writes it below the picture (docs/lib/media.js), so that it stays readable at every size."""
    path = Path(__file__).parents[1] / "ui/legends.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    known[name] = [
        {"label": label, "colours": [matplotlib.colors.to_hex(cmap(w)) for w in np.linspace(0, 1, 9)], "ticks": sorted(ticks.items())}
        for label, cmap, ticks in bars
    ]
    path.write_text(json.dumps(dict(sorted(known.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def kept(name: str, make: Callable[[], dict]) -> dict:
    """The values of a solution, from the folder STUDIO_CACHE if they were computed before. For trying out views only."""
    folder = os.environ.get("STUDIO_CACHE")
    if not folder:
        return make()
    path = Path(folder) / f"{name}.npz"
    if not path.exists():
        np.savez(path, **make())
    with np.load(path) as found:
        return {k: found[k] for k in found.files}


class Film:
    """Frames that go straight to the encoder. Every film loops, so the last frame leads to the first."""

    def __init__(self, name: str, wide: int, high: int, fps: int = 30, crf: int = 21, folder: Path | None = None) -> None:
        self.path = (folder or OUT) / f"{name}.mp4"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{wide}x{high}", "-r", str(fps), "-i", "-",
                   "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-crf", str(crf), "-preset", "slow", "-tune", "animation",
                   "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                   "-threads", "4", "-movflags", "+faststart", "-map_metadata", "-1", str(self.path)]  # fmt: skip
        if keep := os.environ.get("STUDIO_KEEP"):  # a copy without loss in this folder, to encode again without drawing again
            command += ["-c:v", "libx264rgb", "-crf", "0", "-preset", "veryfast", str(Path(keep) / f"{name}.mkv")]
        self.pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
        self.start = time.time()

    def __enter__(self) -> Film:
        return self

    def add(self, frame: np.ndarray) -> None:
        self.pipe.stdin.write(frame.tobytes())

    def __exit__(self, *problem) -> None:
        self.pipe.stdin.close()
        if self.pipe.wait():
            raise RuntimeError(f"ffmpeg failed for {self.path.name}")
        print(f"  {self.path.name} {self.path.stat().st_size / 1024:.0f} kB, {time.time() - self.start:.0f} s", flush=True)


def there_and_back(draw: Callable[[int], np.ndarray], frames: int) -> Callable[[int], np.ndarray]:
    """For motions whose way back looks like the way there: every picture is drawn only once."""
    done: dict[int, np.ndarray] = {}

    def frame(k: int) -> np.ndarray:
        k = min(k % frames, frames - k % frames)
        if k not in done:
            done[k] = draw(k)
        return done[k]

    return frame


def lines(values: np.ndarray, levels, width: float = 1.6) -> np.ndarray:
    """How much of every pixel lies on a line of equal values: smooth lines of the given width in pixels, 0...1."""
    slope = np.maximum(np.hypot(*np.gradient(values)), 1e-12)
    away = np.min([np.abs(values - level) for level in levels], axis=0) / slope
    return np.clip(0.5 * width + 0.5 - away, 0, 1)


def film(name: str, draw: Callable[[int], np.ndarray], frames: int, still: int = 0, **options) -> None:
    """Draw and encode all frames, and keep one as the poster `name-still.webp`.
    STUDIO_DRAFT=n draws every n-th only; 0 draws one small picture into the folder STUDIO_CACHE, to try out a view.
    STUDIO_STILL=1 draws only the poster. STUDIO_SIZE=0.8 makes a smaller film with 3 samples of light, or as many as STUDIO_SAMPLES says."""
    step = int(os.environ.get("STUDIO_DRAFT", "1"))
    first = draw(still)
    if not step:
        Image.fromarray(first).save(Path(os.environ["STUDIO_CACHE"]) / f"{name}.png")
        return
    folder = options.get("folder") or OUT
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(first).save(folder / f"{name}-still.webp", quality=88, method=6)
    if os.environ.get("STUDIO_STILL"):
        print(f"  {name}-still.webp {(folder / f'{name}-still.webp').stat().st_size / 1024:.0f} kB", flush=True)
        return
    with Film(name, first.shape[1], first.shape[0], fps=max(options.pop("fps", 30) // step, 1), **options) as out:
        for k in range(0, frames, step):
            out.add(draw(k))
