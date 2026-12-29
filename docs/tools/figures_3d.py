"""Animations of the 3D and transient tutorials; the same conventions as figures.py.

    pip install pyvista
    python docs/tools/figures_3d.py            # everything
    python docs/tools/figures_3d.py pool room  # only these

PyVista only draws. Every value comes from the polynomials of the solution, evaluated at the points of the picture.
"""

from __future__ import annotations

import subprocess
import sys

from studio import EMBER, HEAT, OUT, SIGNED as SHOWN, TIDE, Lamp, Stage, Thing, ball, film, kept, legend, linear, relief, screen, there_and_back, tube
from scipy.ndimage import gaussian_filter, map_coordinates
from figures import DOCS, at, guitar_modes, load, outline
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

pv.OFF_SCREEN = True
def small_gif(name: str) -> None:
    """The film for the README on GitHub, which shows no MP4."""
    look = "fps=15,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT / f"{name}.mp4"), "-vf", look, str(OUT / f"{name}.gif")], check=True)


def over_time(solution, field: str, points: dict, times: np.ndarray, clock: str = "t") -> np.ndarray:
    """Values with one row per point and one column per time: the powers of time are factored out of the polynomial."""
    fit = solution.raw.evaluate.__self__
    s, rows = fit.ansatz.s, fit.ansatz.members(field)
    powers, c, k = fit.ansatz.exps[rows], fit.c[rows], s.names.index(clock)
    out = []
    size = len(next(iter(points.values())))
    for start in range(0, size, 2000):
        basis = np.ones((min(2000, size - start), len(rows)))
        for j, name in enumerate(s.names):
            if j != k:
                xi = (points[name][start : start + 2000] - s.centre[j]) / s.half[j]
                basis *= np.vander(xi, powers.max() + 1, increasing=True)[:, powers[:, j]]
        basis *= c
        out.append(np.stack([basis[:, powers[:, k] == n].sum(axis=1) for n in range(powers.max() + 1)], axis=1))
    tau = (np.asarray(times) - s.centre[k]) / s.half[k]
    return np.vstack(out) @ np.vander(tau, powers.max() + 1, increasing=True).T


def sheet(path, step: float) -> pv.PolyData:
    """A flat surface that ends exactly on the outline of a part."""
    edge = path.vertices[:-1]
    length = np.r_[0, np.cumsum(np.hypot(*np.diff(edge, axis=0).T))]
    even = np.linspace(0, length[-1], int(2 * length[-1] / step), endpoint=False)
    edge = np.column_stack([np.interp(even, length, c) for c in edge.T])
    along = np.roll(edge, -1, axis=0) - np.roll(edge, 1, axis=0)
    inward = np.column_stack([-along[:, 1], along[:, 0]]) / np.hypot(*along.T)[:, None]
    rows = [edge + 0.5 * step * k * inward for k in (1, 2, 3, 4)]  # regular rows beside the edge, so that it looks even
    lo, hi = edge.min(0), edge.max(0)
    x, y = (v.ravel() for v in np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step)))
    inner = np.column_stack([x, y])[path.contains_points(np.column_stack([x, y]), radius=0)]
    inner = inner[cKDTree(edge).query(inner)[0] > 2.6 * step]
    points = np.vstack([edge, *rows, inner])
    n = len(edge)
    loop = pv.PolyData(np.column_stack([edge, 0 * edge[:, 0]]), faces=[n, *range(n)])
    cloud = pv.PolyData(np.column_stack([points, 0 * points[:, 0]]))
    return cloud.delaunay_2d(edge_source=loop)


def guitar() -> None:
    def values() -> dict:
        s, part, names, found = guitar_modes()
        flat = sheet(outline(part), 0.009)
        x, y = flat.points[:, 0].astype(float), flat.points[:, 1].astype(float)
        out = at(s, x, y)
        faces = flat.faces.reshape(-1, 4)[:, 1:]
        return {"x": x, "y": y, "faces": faces, "edge": outline(part).vertices, "k2": np.array(found[:3]), "w": np.array([out[n].real for n in names[:3]])}

    v = kept("guitar", values)
    x, y, faces = v["x"], v["y"], v["faces"]
    p = np.column_stack([x, y])
    a, b = p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    if np.median(area) < 0:
        faces, a, b, area = faces[:, [0, 2, 1]], b, a, -area
    skins = []
    for w in v["w"]:  # height and slope of each mode
        w = w / np.abs(w).max()
        da, db = w[faces[:, 1]] - w[faces[:, 0]], w[faces[:, 2]] - w[faces[:, 0]]
        slope = np.column_stack([da * b[:, 1] - db * a[:, 1], db * a[:, 0] - da * b[:, 0]])  # times the area
        total, weight = np.zeros((len(p), 2)), np.zeros(len(p))
        for c in range(3):
            np.add.at(total, faces[:, c], slope)
            np.add.at(weight, faces[:, c], area)
        skins.append((w, total / weight[:, None]))
    print("  tones relative to the first:", " ".join(f"{t:.3f}" for t in np.sqrt(v["k2"] / v["k2"][0])))
    turn, gap = np.radians(-90), 1.12 * np.ptp(p, axis=0).min()
    middle = 0.5 * (p.min(0) + p.max(0))
    rim = np.column_stack([v["edge"][:-1] - middle, np.zeros(len(v["edge"]) - 1)])
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([rim, rim[:1]]), axis=0), axis=1))]
    even = np.linspace(0, length[-1], 900, endpoint=False)
    rim = np.column_stack([np.interp(even, length, np.r_[c, c[0]]) for c in rim.T])
    size = np.ptp(p, axis=0)
    stage = Stage(eye=(0, -4.2 * gap, 4.0 * gap), at=(0, 0, -0.03), view=20.5, ground=-0.32, mirror=0.4)
    frames = 180

    def frame(k: int) -> np.ndarray:
        stage.clear()
        for n, ((w, slope), swings) in enumerate(zip(skins, (3, 4, 5))):  # 1 : 1.33 : 1.67, close to the true tones
            now = np.cos(2 * np.pi * swings * k / frames)
            high = 0.2 * now
            normals = np.column_stack([-high * slope, np.ones(len(w))])
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            skin = Thing(np.column_stack([p - middle, high * w]), faces, normals, linear(SHOWN(0.5 + 0.5 * now * w)[:, :3]))
            place = (gap * (n - 1), 0, 0)
            stage.add(skin.moved(place, turn if size[0] > size[1] else 0), "gloss")
            stage.add(tube(rim, 0.032, "#e2b27c", closed=True).moved(place, turn if size[0] > size[1] else 0), "metal", rough=0.24)
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("guitar", there_and_back(frame, frames), frames)
    small_gif("guitar")


def disk(a: float, b: float, rings: int = 70, spokes: int = 220):
    """Points of an ellipse on rings, for drawing a surface over it."""
    r, phi = np.meshgrid(np.linspace(0, 1, rings), np.linspace(0, 2 * np.pi, spokes))
    return a * r * np.cos(phi), b * r * np.sin(phi)


def pool() -> None:
    """The film runs to the end of the solution and back again. The equation allows both directions."""
    frames = 240
    x, y = disk(1.0, 0.8, 150, 481)
    x, y = x.T, y.T  # from the middle to the edge, then around

    def values() -> dict:
        s = load(DOCS / "pool.pmo", tol=2e-2)
        t = 1.05 * (1 - np.cos(np.linspace(0, np.pi, frames // 2 + 1)))
        return {"h": over_time(s, "h", {"x": x.ravel(), "y": y.ravel()}, t).T.reshape(-1, *x.shape)}

    h = kept("pool", values)["h"]
    print(f"  height from {h.min():.2f} to {h.max():.2f}")
    low, high = -0.35, 0.62
    phi = np.linspace(0, 2 * np.pi, 901)
    rim = tube(np.column_stack([1.03 * np.cos(phi), 0.83 * np.sin(phi), 0 * phi - 0.3])[:-1], 0.03, "#e2b27c", closed=True)
    stage = Stage(eye=(1.25, -2.75, 1.75), at=(0, 0.0, -0.03), view=28.5, ground=-0.33, mirror=0.6)

    def frame(k: int) -> np.ndarray:
        z, colour = 0.5 * h[k], TIDE(np.clip((h[k] - low) / (high - low), 0, 1))
        stage.clear().add(relief(x, y, z, colour), "water")
        side = np.linspace(0, 1, 12)[:, None]
        deep = colour[-1:, :, :3] * (0.45 + 0.55 * side[..., None])
        stage.add(relief(np.repeat(x[-1:], 12, 0), np.repeat(y[-1:], 12, 0), -0.32 + side * (z[-1:] + 0.32), deep), "gloss").add(rim, "metal")
        for focus, tint in ((-0.6, "#ff9d4d"), (0.6, "#8fd3ff")):
            stage.add(tube(np.column_stack([np.full(30, focus), np.zeros(30), np.linspace(-0.3, 0.5, 30)]), 0.007, "#d8dde6", 16), "metal")
            stage.add(ball((focus, 0, 0.5), 0.032, tint, 60), "gloss")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("pool", there_and_back(frame, frames), frames, still=26)
    legend("pool", ("height of the water", TIDE, {(v - low) / (high - low): f"{v:g}" for v in (-0.3, 0, 0.3, 0.6)}))


def artery() -> None:
    """The velocity across the vessel as a surface that moves to and fro inside a clear pipe."""
    x, y = disk(1.0, 0.7, 90, 361)
    x, y = x.T, y.T
    frames = 150
    t = np.linspace(0, 2 * np.pi, frames, endpoint=False)

    def values() -> dict:
        s = load(DOCS / "artery.pmo", tol=1e-3)
        g, weight = np.polynomial.legendre.leggauss(40)
        r, phi = np.meshgrid((g + 1) / 2, np.pi * (g + 1))
        flow = over_time(s, "w", {"x": (r * np.cos(phi)).ravel(), "y": (0.7 * r * np.sin(phi)).ravel()}, t)
        flow = ((np.outer(weight, weight) * r).ravel() * 0.7 * np.pi / 2) @ flow / (0.7 * np.pi)
        return {"w": over_time(s, "w", {"x": x.ravel(), "y": y.ravel()}, t).T.reshape(-1, *x.shape), "flow": flow}

    v = kept("artery", values)
    w, flow = v["w"], v["flow"]
    back = (w.min(axis=(1, 2)) < -0.02).mean()
    print(f"  largest mean velocity {flow.max():.3f}, smallest {flow.min():.3f}; backflow somewhere during {100 * back:.0f} % of the cycle")
    print(f"  the flow follows the pressure by {np.degrees(t[flow.argmax()]):.0f} degrees; velocity from {w.min():.2f} to {w.max():.2f}")
    top = 3.0
    half = np.linspace(-0.72 * np.pi, 0.28 * np.pi, 181)  # the vessel is cut open towards the viewer
    along = np.linspace(-2.2, 2.6, 40)[:, None]
    inner, outer = ((along + 0 * half, q * np.cos(half) + 0 * along, (q - 0.3) * np.sin(half) + 0 * along) for q in (1.02, 1.12))
    stage = Stage(eye=(4.4, -7.4, 3.0), at=(0.28, 0, -0.1), view=23, ground=-0.84, mirror=0.4)

    def frame(k: int) -> np.ndarray:
        stage.clear().add(relief(0.62 * w[k], x, y, SHOWN(np.clip(0.5 + 0.5 * w[k] / top, 0, 1))), "gloss")
        for skin in (inner, outer):
            stage.add(relief(*skin, "#a8564f"), "satin")
        for end in (0, -1):  # the cut edges along the vessel
            middle = [0.5 * (a[:, end] + b[:, end]) for a, b in zip(inner, outer)]
            stage.add(tube(np.column_stack(middle), 0.052, "#c9736a"), "satin")
        for place in (-2.2, 2.6):
            stage.add(tube(np.column_stack([0 * half + place, 1.07 * np.cos(half), 0.77 * np.sin(half)]), 0.052, "#c9736a"), "satin")
            for k in (0, -1):
                stage.add(ball((place, 1.07 * np.cos(half[k]), 0.77 * np.sin(half[k])), 0.052, "#c9736a", 40), "satin")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("artery", frame, frames, still=12)
    legend("artery", ("velocity along the vessel", SHOWN, {0.5 + 0.5 * u / top: f"{u:g}" for u in (-2, -1, 0, 1, 2)}))


def room() -> None:
    size, n = np.array([3.0, 2.4, 2.0]), (121, 97, 81)
    axes = [np.linspace(0, a, m) for a, m in zip(size, n)]

    def values() -> dict:
        s = load(DOCS / "room.pmo", tol=4e-2)
        x, y, z = np.meshgrid(*axes, indexing="ij")
        v = s(x=x.ravel(), y=y.ravel(), z=z.ravel())
        return {k: v[k].reshape(n) for k in "pq"}

    v = kept("room", values)
    print(f"  loudest {np.hypot(v['p'], v['q']).max():.3f}")
    from skimage.measure import marching_cubes

    frames, top = 90, 1.15
    step = size / (np.array(n) - 1)
    stage = Stage(eye=(6.3, -5.3, 3.9), at=(1.45, 1.2, 0.80), view=30, ground=-0.05, mirror=0.4)
    corners = [np.array(c) * size for c in np.ndindex(2, 2, 2)]
    edges = [(a, b) for a in corners for b in corners if np.sum(a != b) == 1 and tuple(a) < tuple(b)]
    bars = [tube(np.linspace(a, b, 8), 0.012, "#cfd6e2", 14) for a, b in edges]
    x, y = np.meshgrid(axes[0], axes[1], indexing="ij")
    u, h = np.meshgrid(axes[0], axes[2], indexing="ij")
    r, phi = np.meshgrid(np.linspace(0, 1, 30), np.linspace(0, 2 * np.pi, 121), indexing="ij")
    cone = relief(0.03 - 0.05 * r**0.5 + 0.03, 0.8 + 0.26 * r * np.cos(phi), 0.8 + 0.26 * r * np.sin(phi), "#2a2d34")
    collar = tube(np.column_stack([0 * phi[0] + 0.03, 0.8 + 0.27 * np.cos(phi[0]), 0.8 + 0.27 * np.sin(phi[0])])[:-1], 0.025, "#e2b27c", closed=True)

    def frame(k: int) -> np.ndarray:
        phase = 2 * np.pi * k / frames
        sound = v["p"] * np.cos(phase) - v["q"] * np.sin(phase)
        slope = np.stack(np.gradient(sound, *step), axis=-1)
        stage.clear()
        stage.add(relief(x, y, 0 * x, SHOWN(np.clip(0.5 + 0.5 * sound[:, :, 0] / top, 0, 1))), "satin")
        stage.add(relief(u, 0 * u + size[1], h, SHOWN(np.clip(0.5 + 0.5 * sound[:, -1, :] / top, 0, 1))), "satin")
        for level in (-0.75, -0.45, 0.45, 0.75):
            if not sound.min() < level < sound.max():
                continue
            points, faces, _, _ = marching_cubes(sound, level, spacing=tuple(step))
            normals = np.column_stack([map_coordinates(slope[..., c], (points / step).T, order=1) for c in range(3)])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
            stage.add(Thing(points, faces, normals, linear(SHOWN(0.5 + 0.5 * level / top)[:3])), "veil", hides=0.5)
        stage.add(bars, "metal").add(cone, "satin").add(collar, "metal")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("room", frame, frames)
    legend("room", ("sound pressure", SHOWN, {0.5 + 0.5 * p / top: f"{p:g}" for p in (-1, -0.5, 0, 0.5, 1)}))


def laser() -> None:
    """The plate is cut open along the track. Where the steel is cool it looks like steel, where it is hot it glows."""
    melt = 0.6
    along, across, down = (np.linspace(*v) for v in ((-1.6, 0.8, 1001), (0, 1, 301), (-0.3, 0, 161)))
    across = across**1.5  # finer near the track
    ends = np.linspace(0, 1, 60), down[::8]

    def values() -> dict:
        s = load(DOCS / "laser.pmo", tol=5e-3)
        a, b = np.meshgrid(along, across, indexing="ij")
        c, d = np.meshgrid(along, down, indexing="ij")
        top = s(x=a.ravel(), y=b.ravel(), z=0 * a.ravel())["T"].reshape(a.shape)
        cut = s(x=c.ravel(), y=0 * c.ravel(), z=d.ravel())["T"].reshape(c.shape)
        e, f = np.meshgrid(ends[0], ends[1], indexing="ij")
        back = s(x=0 * e.ravel() + along[0], y=e.ravel(), z=f.ravel())["T"].reshape(e.shape)
        rng = np.random.default_rng(4)
        p = {n: rng.uniform(lo, hi, 2000) for n, lo, hi in (("x", -1.6, 0.8), ("y", 0, 1), ("z", -0.3, 0))}
        rest = np.abs(s.evaluate("-Pe*pder(T, x) - pder(T, x, 2) - pder(T, y, 2) - pder(T, z, 2)", **p)).max()
        spot = np.exp(-(a**2 + b**2) / 0.25**2) / (np.pi * 0.25**2)
        at_top = np.abs(s.evaluate("pder(T, z)", x=a.ravel(), y=b.ravel(), z=0 * a.ravel()).reshape(a.shape) - spot).max() / spot.max()
        print(f"  the equation is missed by {rest:.1e}, the heat of the laser by {100 * at_top:.2f} % of its largest value")
        return {"top": top, "cut": cut, "back": back}

    v = kept("laser", values)
    top, cut = v["top"], v["cut"]
    hot = max(top.max(), cut.max())
    pool = top > melt
    a, b = np.meshgrid(along, across, indexing="ij")
    c, d = np.meshgrid(along, down, indexing="ij")
    print(f"  hottest {hot:.3f}; molten zone: length {np.ptp(a[pool]):.3f}, half width {b[pool].max():.3f}, depth {-d[cut > melt].min():.3f}")
    rng = np.random.default_rng(7)
    period = 401  # columns of the pattern of the rolled steel, which runs through under the laser and then repeats
    grain = gaussian_filter(rng.normal(size=(period, 301)), (1.2, 14), mode="wrap")
    grain = np.clip(1 + 0.22 * grain / grain.std(), 0.4, 1.6)
    frames = 90

    def skin(t: np.ndarray, x: np.ndarray, y: np.ndarray, steel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Colour and glow: steel, then temper colours, then light of its own; a white line where it melts."""
        w = np.clip(t / hot, 0, 1)
        warm = np.clip((w - 0.04) / 0.22, 0, 1)[..., None]
        warm = warm * warm * (3 - 2 * warm)
        colour = screen(linear("#8f97a3") * steel[..., None]) * (1 - warm) + EMBER(0.12 + 0.88 * w)[..., :3] * warm
        glow = 1.9 * np.clip((w - 0.1) / 0.9, 0, 1) ** 1.1
        slope = np.hypot(np.gradient(t, x[:, 0], axis=0), np.gradient(t, y[0], axis=1))
        line = np.clip(1.6 - np.abs(t - melt) / np.maximum(slope, 1e-9) / 0.0035, 0, 1)
        return colour * (1 - line[..., None]) + line[..., None], glow * (1 - line) + 2.2 * line

    stage = Stage(eye=(-1.95, -2.75, 1.45), at=(-0.36, 0.22, 0.02), view=27.5, ground=-0.3, mirror=0.6, bloom=0.5, shadow=0.9)
    stage.lamps = [Lamp((-2.5, 2.5, 2.2), 3, 1.2, 0.5, "#bcd3ff"), Lamp((2.5, -1.5, 2.5), 2, 2, 0.22, "#dfe8ff"), Lamp((-2.5, -3, 1.0), 2, 2, 0.1, "#9fb8e8")]
    stage.beams = [((0, 0, 2.6), (0, 0, 0), 0.05, 0.016, "#ffd2a6", 2.0), ((0, 0, 2.6), (0, 0, 0), 0.11, 0.05, "#ff7a3c", 0.35)]
    face_colour, face_glow = skin(cut, c, d, np.full(cut.shape, 0.62))
    e, f = np.meshgrid(*ends, indexing="ij")
    back_colour, back_glow = skin(v["back"], e, f, np.full(e.shape, 0.62))

    def frame(k: int) -> np.ndarray:
        moved = np.arange(len(along)) + round(period * k / frames)
        colour, glow = skin(top, a, b, grain[moved % period])
        stage.clear()
        stage.add(relief(a, b, 0 * a, colour, glow), "metal", rough=0.42)
        stage.add(relief(c, 0 * c, d, face_colour, face_glow), "satin", coat=0.5)
        stage.add(relief(0 * e + along[0], e, f, back_colour, back_glow), "satin", coat=0.5)
        stage.add(relief(0 * e + along[-1], e, f, "#4a4f58"), "satin")
        stage.add(relief(c[::50, ::8], 0 * c[::50, ::8] + 1, d[::50, ::8], "#4a4f58"), "satin")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("laser", frame, frames, still=0)


def busbar() -> None:
    s = load(DOCS / "busbar.pmo", tol=2e-2, degree=12)

    def face(u: np.ndarray, v: np.ndarray, place, out) -> dict:
        a, b = np.meshgrid(u, v)
        at = place(a, b)
        first, second = (np.stack([np.gradient(c, axis=k) for c in at], axis=-1) for k in (0, 1))
        if np.sum(np.cross(first, second) * np.stack(np.broadcast_arrays(*out(a, b), a)[:3], axis=-1)) > 0:
            at = tuple(c[::-1] for c in at)  # so that the light falls on the outside
        values = s(**{n: np.clip(c.ravel(), 0, None) for n, c in zip("xyz", at)})
        return {"at": at, **{n: values[n].reshape(a.shape) for n in values}}

    r, phi, z = np.linspace(15, 25, 40), np.linspace(0, np.pi / 2, 400), np.linspace(0, 6, 24)
    parts = [face(r, phi, lambda a, b, h=h: (a * np.cos(b), a * np.sin(b), 0 * a + h), lambda a, b, h=h: (0, 0, h - 3)) for h in (0.0, 6.0)]
    parts += [face(phi, z, lambda a, b, q=q: (q * np.cos(a), q * np.sin(a), b), lambda a, b, q=q: ((q - 20) * np.cos(a), (q - 20) * np.sin(a), 0)) for q in (15.0, 25.0)]
    parts += [face(r, z, lambda a, b, f=f: (a * np.cos(f), a * np.sin(f), b), lambda a, b, f=f: (-np.sin(f), -np.cos(f), 0)) for f in (0.0, np.pi / 2)]
    hot = max(p["T"].max() for p in parts)
    rise = 58e6 * 0.1**2 / (8 * 390)
    move = 17e-6 * rise * max(np.sqrt(p["u"] ** 2 + p["v"] ** 2 + p["w"] ** 2).max() for p in parts)
    print(f"  hottest {hot:.4f} (exact 0.7797), {hot * rise:.0f} K above the terminals; largest displacement {move:.3f} mm")
    frames, enlarge = 120, 60 * 17e-6 * rise
    stage = Stage(eye=(56, 44, 40), at=(13.2, 13.2, 1.5), view=24, ground=-0.02, mirror=0.5)

    def frame(k: int) -> np.ndarray:
        share = 0.5 - 0.5 * np.cos(2 * np.pi * k / frames)
        stage.clear()
        for p in parts:
            moved = [c + enlarge * share * p[n] for c, n in zip(p["at"], "uvw")]
            stage.add(relief(*moved, HEAT(0.04 + 0.84 * np.clip(share * p["T"] / hot, 0, 1)), glow=0.35), "gloss")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("busbar", there_and_back(frame, frames), frames, still=frames // 2)
    top = hot * rise
    legend("busbar", ("warmer than the terminals, K", HEAT, {0.04 + 0.84 * v / top: f"{v}" for v in (0, 50, 100, 150) if v <= top}))


def cube() -> None:
    """Drops that swim with the air. Each one swells, travels and shrinks again, so that the film can repeat."""
    n = 41
    g = np.linspace(0, 1, n)

    def values() -> dict:
        s = load(DOCS / "cube_convection.pmo", tol=3e-2, degree=12, max_seconds=1800)
        x, y, z = np.meshgrid(g, np.linspace(0, 0.5, n // 2 + 1), g, indexing="ij")
        v = {k: a.reshape(x.shape) for k, a in s(x=x.ravel(), y=y.ravel(), z=z.ravel()).items()}
        return {k: np.concatenate([a, (-1 if k == "v" else 1) * a[:, -2::-1]], axis=1) for k, a in v.items() if k in "uvwT"}

    v = kept("cube", values)
    from scipy.interpolate import RegularGridInterpolator

    speed = RegularGridInterpolator((g, g, g), np.stack([v["u"], v["v"], v["w"]], axis=-1))
    warmth = RegularGridInterpolator((g, g, g), v["T"])
    frames, trail, count = 180, 26, 340
    rng = np.random.default_rng(5)
    q = 0.05 + 0.9 * rng.random((count, 3))
    history = [q]
    for _ in range(frames + trail):  # the paths, with the midpoint rule
        mid = np.clip(q + 0.5 * 0.0013 * speed(q), 0, 1)
        q = np.clip(q + 0.0013 * speed(mid), 0.012, 0.988)
        history.append(q)
    history, born = np.array(history), rng.integers(0, frames, count)
    stage = Stage(eye=(2.45, -2.75, 1.75), at=(0.5, 0.5, 0.43), view=25, ground=-0.03, mirror=0.5)
    corners = [np.array(c, dtype=float) for c in np.ndindex(2, 2, 2)]
    bars = [tube(np.linspace(a, b, 8), 0.006, "#cfd6e2", 14) for a in corners for b in corners if np.sum(a != b) == 1 and tuple(a) < tuple(b)]
    a, b = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 12), indexing="ij")
    warm, cold = relief(0 * a, a, b, SHOWN(0.88)[:3]), relief(0 * a + 1, a, b, SHOWN(0.12)[:3])
    shape = np.sqrt(np.clip(1 - np.linspace(-1, 1, trail) ** 2, 0, 1)) * np.linspace(0.35, 1, trail)

    def frame(k: int) -> np.ndarray:
        stage.clear().add(warm, "satin").add(cold, "glass", hides=0.2).add(bars, "metal")
        for j in range(count):
            age = (k + born[j]) % frames
            size = np.sin(np.pi * age / frames) ** 0.6
            if size > 0.05:
                line = history[age : age + trail, j]
                stage.add(tube(line, 0.0145 * size * shape + 1e-5, SHOWN(0.12 + 0.76 * warmth(line))[:, :3], 14), "gloss")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("cube-convection", frame, frames)
    legend("cube-convection", ("temperature", SHOWN, {0.12: "0", 0.5: "0.5", 0.88: "1"}))


ALL = {f.__name__: f for f in (guitar, pool, artery, room, laser, busbar, cube)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
