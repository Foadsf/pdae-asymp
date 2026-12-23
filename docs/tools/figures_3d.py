"""Animations of the 3D and transient tutorials; the same conventions as figures.py.

    pip install pyvista
    python docs/tools/figures_3d.py            # everything
    python docs/tools/figures_3d.py pool room  # only these

PyVista only draws. Every value comes from the polynomials of the solution, evaluated at the points of the picture.
"""

from __future__ import annotations

import sys

from figures import BLUE, WATER, SIGNED, DOCS, HEAT, INK, MUTED, ORANGE, PAPER, animate, at, guitar_modes, load, outline, plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

pv.OFF_SCREEN = True
NIGHT = "#0b1220"
FIRE = LinearSegmentedColormap.from_list("f", ["#1b2438", "#3a2a4d", "#8c2f39", "#e2571e", "#ffb347", "#fff6d8"], N=1024)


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


class Scene:
    """A PyVista picture inside a matplotlib figure, so that titles and plots look like those of the other pages."""

    def __init__(self, size=(9, 5.6), box=(0, 0, 1, 0.92), color: str = PAPER) -> None:
        self.fig = plt.figure(figsize=size, facecolor=color)
        self.ax = self.fig.add_axes(box)
        self.ax.axis("off")
        pixels = [int(220 * size[0] * box[2]), int(220 * size[1] * box[3])]
        self.plot = pv.Plotter(off_screen=True, window_size=pixels, lighting="light kit")
        self.plot.set_background(color)
        self.plot.enable_anti_aliasing("ssaa")
        self.image = None

    def show(self) -> None:
        self.plot.render()
        picture = self.plot.screenshot(return_img=True)
        if self.image is None:
            self.image = self.ax.imshow(picture, interpolation="antialiased", aspect="equal")
        else:
            self.image.set_data(picture)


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
    s, part, names, values = guitar_modes()
    path = outline(part)
    flat = sheet(path, 0.012)
    x, y = flat.points[:, 0], flat.points[:, 1]
    found = at(s, x, y)
    scene = Scene(size=(10, 4.2), box=(0, 0, 1, 0.9))
    scene.fig.text(0.02, 0.92, "The first three modes of a guitar-shaped membrane, from its STEP file", fontsize=13, fontweight="bold")
    turn = np.radians(-28)
    skins, gap = [], 2.6
    edge = path.vertices
    along = np.gradient(edge[:-1], axis=0)
    out = np.column_stack([along[:, 1], -along[:, 0]]) / np.maximum(np.hypot(*along.T), 1e-12)[:, None]
    edge = edge + 0.034 * np.vstack([out, out[:1]])  # beside the surface, whose edge moves a little and would hide the line
    middle = 0.5 * (y.min() + y.max())
    for k, n in enumerate(names[:3]):
        across = np.cos(turn) * x - np.sin(turn) * (y - middle) + gap * (k - 1)
        along = np.sin(turn) * x + np.cos(turn) * (y - middle)
        skin = pv.PolyData(np.column_stack([across, along, 0 * x]), faces=flat.faces)
        shape = found[n].real / np.max(np.abs(found[n].real))
        skin["w"] = shape
        scene.plot.add_mesh(
            skin, scalars="w", cmap=SIGNED, clim=(-1, 1), smooth_shading=True, ambient=0.5, diffuse=0.55, specular=0.15, n_colors=1024, show_scalar_bar=False
        )
        ring = np.column_stack([
            np.cos(turn) * edge[:, 0] - np.sin(turn) * (edge[:, 1] - middle) + gap * (k - 1),
            np.sin(turn) * edge[:, 0] + np.cos(turn) * (edge[:, 1] - middle), 0 * edge[:, 0]])  # fmt: skip
        scene.plot.add_mesh(pv.lines_from_points(ring).tube(radius=0.018), color=INK, smooth_shading=True)
        skins.append((skin, shape))
        scene.fig.text(0.5 + 0.318 * (k - 1), 0.05, f"{np.sqrt(values[k] / values[0]):.2f} f₁", ha="center", fontsize=12)
    scene.plot.camera_position = [(0, -9.8, 9.6), (0, 0, 0), (0, 0, 1)]
    scene.plot.camera.view_angle = 14

    def draw(k: int) -> None:
        for (skin, shape), speed in zip(skins, (1, 1, 2)):
            w = shape * np.cos(speed * 2 * np.pi * k / 120)
            points = skin.points.copy()
            points[:, 2] = 0.45 * w
            skin.points = points
            skin["w"] = w
        scene.show()

    animate(scene.fig, draw, 120, "guitar", gif=True)


def disk(a: float, b: float, rings: int = 70, spokes: int = 220):
    """Points of an ellipse on rings, for drawing a surface over it."""
    r, phi = np.meshgrid(np.linspace(0, 1, rings), np.linspace(0, 2 * np.pi, spokes))
    return a * r * np.cos(phi), b * r * np.sin(phi)


def pool() -> None:
    s = load(DOCS / "pool.pmo", tol=2e-2)
    x, y = disk(1.0, 0.8)
    frames = 252
    t = np.linspace(0, 2.1, frames)
    h = over_time(s, "h", {"x": x.ravel(), "y": y.ravel()}, t)
    scene = Scene()
    scene.fig.text(0.04, 0.93, "A drop at one focus of an ellipse comes back together at the other", fontsize=13, fontweight="bold")
    label = scene.fig.text(0.04, 0.88, "", color=MUTED)
    water = pv.StructuredGrid(x, y, 0 * x)
    water["h"] = h[:, 0].reshape(x.shape).ravel(order="F")
    look = {"smooth_shading": True, "specular": 0.7, "specular_power": 25, "ambient": 0.15, "n_colors": 1024, "show_scalar_bar": False}
    scene.plot.add_mesh(water, scalars="h", cmap=WATER, clim=(-0.35, 0.6), **look)
    phi = np.linspace(0, 2 * np.pi, 300)
    rim = np.column_stack([1.012 * np.cos(phi), 0.812 * np.sin(phi), 0 * phi - 0.34])
    scene.plot.add_mesh(pv.Spline(rim, 600).tube(radius=0.022), color="#d8d2c4", smooth_shading=True)
    edge = np.column_stack([x[:, -1], y[:, -1]])
    side = pv.StructuredGrid(np.stack([edge[:, 0]] * 2), np.stack([edge[:, 1]] * 2), np.zeros((2, len(edge))))
    scene.plot.add_mesh(side, color="#1b4b7f", ambient=0.55, diffuse=0.45, smooth_shading=True)
    for focus, color in ((-0.6, ORANGE), (0.6, BLUE)):
        scene.plot.add_mesh(pv.Line((focus, 0, -0.3), (focus, 0, 0.75)), color=color, line_width=4)
        scene.plot.add_mesh(pv.Sphere(radius=0.022, center=(focus, 0, 0.75)), color=color, smooth_shading=True)

    def draw(k: int) -> None:
        z = 0.45 * h[:, k].reshape(x.shape)
        side.points = np.column_stack([np.repeat(edge, 2, axis=0), np.column_stack([0 * z[:, -1] - 0.34, z[:, -1]]).ravel()])
        water.points = np.column_stack([v.ravel(order="F") for v in (x, y, z)])
        water["h"] = h[:, k].reshape(x.shape).ravel(order="F")
        turn = np.radians(-70 + 22 * k / frames)
        scene.plot.camera_position = [(3.0 * np.cos(turn), 3.0 * np.sin(turn), 1.75), (0, 0, 0.06), (0, 0, 1)]
        scene.plot.camera.view_angle = 32
        label.set_text(f"t = {t[k]:.2f}")
        scene.show()

    animate(scene.fig, draw, frames, "pool", gif=True)


def artery() -> None:
    s = load(DOCS / "artery.pmo", tol=1e-3)
    x, y = disk(1.0, 0.7, 60, 180)
    frames = 180
    t = np.linspace(0, 2 * np.pi, frames, endpoint=False)
    w = over_time(s, "w", {"x": x.ravel(), "y": y.ravel()}, t)
    g, weight = np.polynomial.legendre.leggauss(40)
    r, phi = np.meshgrid((g + 1) / 2, np.pi * (g + 1))
    flow = over_time(s, "w", {"x": (r * np.cos(phi)).ravel(), "y": (0.7 * r * np.sin(phi)).ravel()}, t)
    flow = ((np.outer(weight, weight) * r).ravel() * 0.7 * np.pi / 2) @ flow / (0.7 * np.pi)
    back = (w.min(axis=0) < -0.02).mean()
    print(f"  largest mean velocity {flow.max():.3f}, smallest {flow.min():.3f}; backflow somewhere during {100 * back:.0f} % of the cycle")
    print(f"  the flow follows the pressure by {np.degrees(t[flow.argmax()]):.0f} degrees")
    scene = Scene(size=(9.6, 5.2), box=(0, 0, 0.62, 0.9))
    scene.fig.text(0.04, 0.925, "Pulsating flow in an elliptical vessel, W = 6", fontsize=13, fontweight="bold")
    side = scene.fig.add_axes((0.69, 0.2, 0.28, 0.58))
    side.plot(t / (2 * np.pi), 0.3 + np.cos(t), color=ORANGE)
    side.plot(t / (2 * np.pi), flow, color=BLUE)
    dots = side.plot([0], [0], "o", color=ORANGE, markeredgecolor=PAPER, markersize=9), side.plot([0], [0], "o", color=BLUE, markeredgecolor=PAPER, markersize=9)
    side.text(0.02, -0.62, "pressure\ngradient", color=INK)
    side.text(0.4, 1.3, "mean\nvelocity", color=INK)
    side.set(xlabel="part of the heartbeat", xlim=(0, 1))
    side.axhline(0, color=MUTED, linewidth=0.8)
    front = pv.StructuredGrid(0 * x, x, y)
    front["w"] = w[:, 0].reshape(x.shape).ravel(order="F")
    scene.plot.add_mesh(
        front, scalars="w", cmap=SIGNED, clim=(-3, 3), smooth_shading=True, specular=0.4, specular_power=15, n_colors=1024, show_scalar_bar=False
    )
    angle, along = np.meshgrid(np.linspace(0, 2 * np.pi, 160), np.linspace(-2.0, 3.0, 2))
    wall = pv.StructuredGrid(along, 1.03 * np.cos(angle), 0.73 * np.sin(angle))
    scene.plot.add_mesh(wall, color="#d7685a", opacity=0.16, smooth_shading=True)
    for place in (-2.0, 3.0):
        ring = np.column_stack([0 * angle[0] + place, 1.03 * np.cos(angle[0]), 0.73 * np.sin(angle[0])])
        scene.plot.add_mesh(pv.Spline(ring, 400).tube(radius=0.03), color="#c9584a", smooth_shading=True)
    scene.plot.camera_position = [(5.6, -7.2, 3.4), (0.5, 0, -0.1), (0, 0, 1)]
    scene.plot.camera.view_angle = 27

    def draw(k: int) -> None:
        values = w[:, k].reshape(x.shape)
        front.points = np.column_stack([v.ravel(order="F") for v in (0.62 * values, x, y)])
        front["w"] = values.ravel(order="F")
        for (dot,), value in zip(dots, (0.3 + np.cos(t[k]), flow[k])):
            dot.set_data([t[k] / (2 * np.pi)], [value])
        scene.show()

    animate(scene.fig, draw, frames, "artery")


def room() -> None:
    s = load(DOCS / "room.pmo", tol=4e-2)
    size = np.array([3.0, 2.4, 2.0])
    n = (181, 145, 121)
    axes = [np.linspace(0, a, m) for a, m in zip(size, n)]
    grid = pv.RectilinearGrid(*axes)
    v = s(x=grid.points[:, 0], y=grid.points[:, 1], z=grid.points[:, 2])
    frames = 90
    scene = Scene()
    scene.fig.text(0.04, 0.93, "Sound pressure of a 150 Hz tone in a room", fontsize=13, fontweight="bold")
    frame = (0, 3, 0, 2.388, 0.012, 2)  # its lines run in front of the coloured walls, which would hide pieces of them
    scene.plot.add_mesh(pv.Box(frame), style="wireframe", color=MUTED, line_width=2)
    speaker = pv.Disc(center=(0.004, 0.8, 0.8), inner=0, outer=0.28, normal=(1, 0, 0), c_res=80)
    scene.plot.add_mesh(speaker, color=INK)
    scene.plot.add_mesh(pv.Disc(center=(0.008, 0.8, 0.8), inner=0.05, outer=0.24, normal=(1, 0, 0), c_res=80), color="#8d877b")
    look = {"cmap": SIGNED, "clim": (-1.15, 1.15), "n_colors": 1024, "show_scalar_bar": False}

    def draw(k: int) -> None:
        phase = 2 * np.pi * k / frames
        grid["sound"] = v["p"] * np.cos(phase) - v["q"] * np.sin(phase)
        for name, normal, place in (("floor", "z", 0.002), ("back", "y", 2.398)):
            cut = grid.slice(normal=normal, origin=(1.5, place if normal == "y" else 1.2, place if normal == "z" else 1))
            scene.plot.add_mesh(cut, scalars="sound", name=name, lighting=False, **look)
        shells = grid.contour([-0.75, -0.45, 0.45, 0.75], scalars="sound")
        if shells.n_points:
            scene.plot.add_mesh(shells, scalars="sound", name="shells", opacity=0.55, smooth_shading=True, specular=0.5, **look)
        else:
            scene.plot.remove_actor("shells")
        scene.plot.camera_position = [(5.6, -4.7, 3.7), (1.5, 1.2, 0.86), (0, 0, 1)]
        scene.plot.camera.view_angle = 32
        scene.show()

    animate(scene.fig, draw, frames, "room")


def laser() -> None:
    s = load(DOCS / "laser.pmo", tol=5e-3)
    scene = Scene(color=NIGHT)
    pale = "#c9d4e8"
    scene.fig.text(0.04, 0.93, "A laser moves over steel; the front half is cut away", fontsize=13, fontweight="bold", color="white")
    note = "White line: where the steel melts\nArrows: how the steel moves"
    scene.fig.text(0.04, 0.905, note, color=pale, va="top", linespacing=1.5)

    def face(u: np.ndarray, v: np.ndarray, place) -> pv.StructuredGrid:
        a, b = np.meshgrid(u, v)
        x, y, z = place(a, b)
        out = pv.StructuredGrid(x, y, z)
        out["T"] = s(x=out.points[:, 0], y=out.points[:, 1], z=out.points[:, 2])["T"]
        return out

    along, across, down = np.linspace(-1.6, 0.8, 300), np.linspace(0, 1, 120), np.linspace(-0.3, 0, 60)
    top = face(along, across, lambda a, b: (a, b, 0 * a))
    cut = face(along, down, lambda a, b: (a, 0 * a, b))
    end = face(across, down, lambda a, b: (0 * a + 0.8, a, b))
    hot = max(top["T"].max(), cut["T"].max())
    melt = 0.6
    for part in (top, cut, end):
        scene.plot.add_mesh(part, scalars="T", cmap=FIRE, clim=(0, 0.92 * hot), lighting=False, n_colors=1024, show_scalar_bar=False)
        line = part.contour([melt], scalars="T")
        if line.n_points:
            lift = np.array([0, -0.002, 0.002])
            line.points = line.points + lift
            scene.plot.add_mesh(line, color="white", line_width=5)
    pool_top, pool_cut = top.contour([melt], scalars="T").points, cut.contour([melt], scalars="T").points
    length, depth = np.ptp(pool_top[:, 0]), -pool_cut[:, 2].min()
    print(f"  hottest {hot:.3f}; molten zone: length {length:.3f}, half width {pool_top[:, 1].max():.3f}, depth {depth:.3f}")
    beam = pv.Cone(center=(0, 0, 0.55), direction=(0, 0, -1), height=1.1, radius=0.16, resolution=80)
    scene.plot.add_mesh(beam, color="#ff9a5c", opacity=0.22, lighting=False)
    scene.plot.add_mesh(pv.Line((0, 0, 0), (0, 0, 1.1)), color="#ffe1c4", line_width=5)
    frames, gap = 180, 1.2
    scene.plot.camera_position = [(-1.45, -3.0, 1.75), (-0.42, 0.35, 0.1), (0, 0, 1)]
    scene.plot.camera.view_angle = 27

    def draw(k: int) -> None:
        for j in range(2):  # arrows on the plate, which runs backwards under the laser
            place = 0.8 - gap * j - gap * k / frames
            shape = np.array([[-0.14, 0], [-0.04, 0.06], [-0.04, 0.018], [0.12, 0.018], [0.12, -0.018], [-0.04, -0.018], [-0.04, -0.06]])
            spots = np.column_stack([shape[:, 0] + place, shape[:, 1] + 0.8, 0 * shape[:, 0] + 0.004])
            seen = 0.5 * np.clip(min((place + 1.44) / 0.15, (0.66 - place) / 0.15), 0, 1)  # it fades at both ends
            arrow = pv.PolyData(spots, faces=[7, *range(7)]).triangulate()
            scene.plot.add_mesh(arrow, color="#ffffff", opacity=float(seen), lighting=False, name=f"arrow{j}")
        scene.show()

    with plt.rc_context({"savefig.facecolor": NIGHT}):
        animate(scene.fig, draw, frames, "laser")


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
    scene = Scene(box=(0, 0, 0.86, 0.9))
    scene.fig.text(0.04, 0.93, "A copper elbow at 0.1 V: temperature and expansion, 60 times enlarged", fontsize=13, fontweight="bold")
    meshes = []
    for p in parts:
        mesh = pv.StructuredGrid(*p["at"])
        mesh["T"] = (p["T"] * rise).ravel(order="F")
        meshes.append(mesh)
        scene.plot.add_mesh(
            mesh, scalars="T", cmap=HEAT, clim=(0, hot * rise), smooth_shading=True, ambient=0.45, diffuse=0.6, n_colors=1024, show_scalar_bar=False
        )
    ghost = pv.merge([m.copy() for m in meshes]).extract_feature_edges(35, manifold_edges=False)
    scene.plot.add_mesh(ghost, color=MUTED, line_width=2)
    scale = plt.cm.ScalarMappable(cmap=HEAT, norm=plt.Normalize(0, hot * rise))
    bar = scene.fig.colorbar(scale, cax=scene.fig.add_axes((0.885, 0.2, 0.018, 0.55)))
    bar.outline.set_visible(False)
    bar.set_label("K above the terminals")
    scene.plot.camera_position = [(62, 48, 46), (11.5, 11.5, 1.5), (0, 0, 1)]
    scene.plot.camera.view_angle = 21
    frames = 120
    enlarge = 60 * 17e-6 * rise

    def draw(k: int) -> None:
        share = 0.5 - 0.5 * np.cos(2 * np.pi * k / frames)
        for mesh, p in zip(meshes, parts):
            moved = [c + enlarge * share * p[n] for c, n in zip(p["at"], "uvw")]
            mesh.points = np.column_stack([c.ravel(order="F") for c in moved])
            mesh["T"] = (share * p["T"] * rise).ravel(order="F")
        turn = np.radians(37 + 8 * np.sin(2 * np.pi * k / frames))
        scene.plot.camera_position = [(11.5 + 62 * np.cos(turn), 11.5 + 62 * np.sin(turn), 46), (11.5, 11.5, 1.5), (0, 0, 1)]
        scene.show()

    animate(scene.fig, draw, frames, "busbar")


def cube() -> None:
    s = load(DOCS / "cube_convection.pmo", tol=3e-2, degree=12, max_seconds=1800)
    n = 41
    g = np.linspace(0, 1, n)
    half = np.linspace(0, 0.5, n // 2 + 1)
    x, y, z = np.meshgrid(g, half, g, indexing="ij")
    v = {k: a.reshape(x.shape) for k, a in s(x=x.ravel(), y=y.ravel(), z=z.ravel()).items()}
    whole = {k: np.concatenate([a, (-1 if k == "v" else 1) * a[:, -2::-1]], axis=1) for k, a in v.items()}
    from scipy.interpolate import RegularGridInterpolator

    speed = RegularGridInterpolator((g, g, g), np.stack([whole["u"], whole["v"], whole["w"]], axis=-1))
    grid = pv.RectilinearGrid(g, g, g)
    grid["T"] = whole["T"].ravel(order="F")
    frames, trail = 200, 16
    rng = np.random.default_rng(5)
    dots = 0.04 + 0.92 * rng.random((420, 3))
    history = [dots]
    for _ in range(frames + trail):  # tracer dots, midpoint rule
        q = history[-1]
        for _ in range(2):
            mid = q + 0.5 * 0.0013 * speed(q)
            q = np.clip(q + 0.0013 * speed(np.clip(mid, 0, 1)), 0.004, 0.996)
        history.append(q)
    history = np.array(history)
    scene = Scene()
    scene.fig.text(0.04, 0.93, "Air in a cube between a warm and a cold wall, Ra = 1000", fontsize=13, fontweight="bold")
    scene.plot.add_mesh(pv.Box((0, 1, 0, 1, 0, 1)), style="wireframe", color=MUTED, line_width=2)
    look = {"cmap": SIGNED, "clim": (0, 1), "n_colors": 1024, "show_scalar_bar": False}
    scene.plot.add_mesh(pv.Plane((0, 0.5, 0.5), (1, 0, 0), 1, 1), color=SIGNED(1.0), opacity=0.55)
    scene.plot.add_mesh(pv.Plane((1, 0.5, 0.5), (1, 0, 0), 1, 1), color=SIGNED(0.0), opacity=0.3)
    shells = grid.contour([0.25, 0.5, 0.75], scalars="T")
    scene.plot.add_mesh(shells, scalars="T", opacity=0.3, smooth_shading=True, **look)
    temperature = RegularGridInterpolator((g, g, g), whole["T"])

    def draw(k: int) -> None:
        part = history[k : k + trail]
        tails = pv.PolyData(part.transpose(1, 0, 2).reshape(-1, 3))
        count = part.shape[1]
        tails.lines = np.column_stack([np.full(count, trail), np.arange(count * trail).reshape(count, trail)]).ravel()
        tails["T"] = temperature(tails.points)
        scene.plot.add_mesh(tails, scalars="T", line_width=3, name="tails", lighting=False, **look)
        heads = pv.PolyData(part[-1])
        heads["T"] = temperature(part[-1])
        scene.plot.add_mesh(
            heads, scalars="T", point_size=11, render_points_as_spheres=True, name="heads", ambient=0.4, **look
        )
        turn = np.radians(-62 + 14 * np.sin(2 * np.pi * k / frames))
        scene.plot.camera_position = [(0.5 + 3.1 * np.cos(turn), 0.5 + 3.1 * np.sin(turn), 1.55), (0.5, 0.5, 0.47), (0, 0, 1)]
        scene.plot.camera.view_angle = 31
        scene.show()

    animate(scene.fig, draw, frames, "cube-convection")


ALL = {f.__name__: f for f in (guitar, pool, artery, room, laser, busbar, cube)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
