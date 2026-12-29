"""Films of the first tutorials. What exists in space stands on the stage (studio.py), curves are moving charts (charts.py).

    python docs/tools/figures_films.py                 # everything, about an hour
    python docs/tools/figures_films.py crane sloshing  # only these

Each function solves its model and prints the numbers quoted in the text, with the true error where the exact solution is known.
"""

from __future__ import annotations

from functools import cache
import sys

from charts import moving, narrow, panels
from comsol_cases import MODELS as COMSOL
from elmer_cases import MODELS as ELMER
from figures import DOCS, EXAMPLES, at, field, load, outline, part
from figures_advanced import compiled
from figures_language import room_exact, solved
from figures_parts import coloured
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.path import Path as Outline
import numpy as np
from studio import HEAT, SIGNED, TIDE, WATER, Lamp, Stage, ball, film, kept, legend, plate, relief, there_and_back, tube

BRASS, STEEL = "#e2b27c", "#cfd6e2"

# ------------------------------------------------------------------------------------ moving charts


def bounce() -> None:
    s = solved(EXAMPLES / "bouncing_ball.mo")
    g, e, first = 9.81, 0.8, np.sqrt(2 / 9.81)
    hits = first + 2 * first * np.concatenate([[0], np.cumsum(e ** np.arange(1, 30))])
    t = np.linspace(0, 3, 3001)
    k = np.searchsorted(hits, t)
    since, speed = t - np.append([0], hits)[k], g * first * e**k
    exact = np.where(k == 0, 1 - g * t**2 / 2, speed * since - g * since**2 / 2)
    height = s(time=t)["h"]
    print(f"  bounces at {np.round(hits[:6], 5)}, none after {first * (1 + e) / (1 - e):.4f}; largest error {np.abs(height - exact).max():.1e}")
    print(f"  way {s.integral('abs(v)'):.6f}")
    frames, stay = 200, 20
    seen = hits[hits < 3]

    def build(fig, c):
        ax = fig.subplots()
        ax.plot(t, height, color=c.grid, linewidth=1.6)
        ax.plot(seen, 0 * seen, "o", color=c.blue, markersize=7, clip_on=False, zorder=4)
        (way,) = ax.plot([], [], color=c.orange, linewidth=2.6)
        glow = [ax.plot([], [], "o", color=c.orange, markersize=size, markeredgewidth=0, alpha=a, zorder=5, clip_on=False)[0] for size, a in ((34, 0.10), (27, 0.14), (18, 1))]
        ax.set(xlim=(0, 3.03), ylim=(0, 1.1), xlabel="time in s", ylabel="height in m", xticks=(0, 1, 2, 3), yticks=(0, 0.5, 1))

        def draw(i: int) -> None:
            now = min(i / (frames - 1 - stay), 1) * 3000
            j = int(now)
            way.set_data(t[: j + 1], height[: j + 1])
            for dot in glow:
                dot.set_data([t[j]], [height[j]])

        return draw

    moving("bouncing-ball", build, frames, 3.7, 3.4, still=104, fps=40)


def crane() -> None:
    s = load(DOCS / "crane.mo", tol=1e-9)
    t = np.linspace(0, 6, 181)
    v = s(time=t)
    print(f"  F {v['F'].min():.1f} ... {v['F'].max():.1f} N, M {v['M'].min():.1f} ... {v['M'].max():.1f} Nm")

    def build(fig, c):
        if narrow(fig):
            grid = fig.add_gridspec(3, 1, height_ratios=(2.5, 1, 1))
            ax, force, torque = (fig.add_subplot(grid[k]) for k in range(3))
        else:
            grid = fig.add_gridspec(2, 2, width_ratios=(1.75, 1))
            ax, force, torque = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
        ax.add_patch(Rectangle((1.95, 3.0), 1.1, 2.0, facecolor="#2b3340", edgecolor="none"))
        ax.plot([-0.9, 5.9], [5.0, 5.0], color="#2b3340", linewidth=3)
        ax.plot([-0.9, 5.9], [0, 0], color="#8b96a8", linewidth=4, solid_capstyle="butt")
        ax.plot(v["x"], v["y"], color="#4a5363", linewidth=1.6, linestyle=(0, (4, 3)))
        (way,) = ax.plot([], [], color=c.orange, linewidth=2.6)
        (rope,) = ax.plot([], [], color=c.ink, linewidth=1.4)
        boxes = [ax.add_patch(FancyBboxPatch((0, 0), 0.56, h, boxstyle="round,pad=0.02", facecolor=color, edgecolor="none", zorder=4)) for h, color in ((0.32, c.blue), (0.5, c.orange))]
        ax.set(xlim=(-0.9, 5.9), ylim=(5.1, -0.4), aspect="equal")
        ax.axis("off")
        curves = []
        for panel, name, title, color in ((force, "F", "Force on the trolley, N", c.blue), (torque, "M", "Torque of the winch, Nm", c.green)):
            panel.plot(t, v[name], color=c.grid, linewidth=1.6)
            curves.append((name, *panel.plot([], [], color=color), *panel.plot([], [], "o", color=color, markersize=9)))
            panel.set(xlim=(0, 6.15), title=title, xticks=(0, 2, 4, 6))
        force.set_xticklabels([])
        torque.set_xlabel("time in s")

        def draw(k: int) -> None:
            i = min(k, 180)
            x, y, trolley = v["x"][i], v["y"][i], v["s"][i]
            way.set_data(v["x"][: i + 1], v["y"][: i + 1])
            rope.set_data([trolley, x], [0, y])
            for box, corner in zip(boxes, ((trolley - 0.28, -0.16), (x - 0.28, y - 0.02))):
                box.set_x(corner[0])
                box.set_y(corner[1])
            for name, line, dot in curves:
                line.set_data(t[: i + 1], v[name][: i + 1])
                dot.set_data([t[i]], [v[name][i]])

        return draw

    moving("crane", build, 200, 4.3, 6.2, still=75)


def convection() -> None:
    s = load(DOCS / "convection.pmo", tol=2e-3)
    p = s.polynomials()
    x, y = (s.model.domains[n].symbol for n in "xy")
    u, w = compiled(s, p["psi"].diff(y)), compiled(s, -p["psi"].diff(x))
    slope = compiled(s, p["T"].diff(x))
    g = np.linspace(0, 1, 1001)
    print(f"  u_max {u(0 * g + 0.5, g).max():.4f}, v_max {w(g, 0 * g + 0.5).max():.4f}")
    print(f"  Nusselt number {np.trapezoid(-slope(0 * g, g), g):.4f}")
    gx, gy = np.meshgrid(np.linspace(0, 1, 240), np.linspace(0, 1, 240))
    inside = s(x=gx, y=gy)
    # Every dot lives for `life` pictures and starts again at its place, so that the film closes.
    life, frames, h, trail = 200, 200, 0.0011, 16
    rng = np.random.default_rng(3)
    way, born = [rng.random((2, 380)) * 0.98 + 0.01], rng.integers(0, life, 380)
    for _ in range(life):  # midpoint rule for the dots only
        q = way[-1]
        for _ in range(2):
            mid = q + 0.5 * h * np.array([u(*q), w(*q)])
            q = np.clip(q + h * np.array([u(*mid), w(*mid)]), 0.004, 0.996)
        way.append(q)
    way = np.array(way)

    def build(fig, c):
        ax, side = panels(fig, 2, (1.25, 1))
        if narrow(fig):
            side.set_box_aspect(0.55)
        ax.imshow(inside["T"], extent=(0, 1, 0, 1), origin="lower", cmap=SIGNED, vmin=-0.08, vmax=1.08, interpolation="bicubic")
        ax.add_patch(Rectangle((-0.035, 0), 0.028, 1, facecolor=SIGNED(0.9), linewidth=0))
        ax.add_patch(Rectangle((1.007, 0), 0.028, 1, facecolor=SIGNED(0.1), linewidth=0))
        tails = ax.add_collection(LineCollection([], linewidths=1.3, capstyle="round", zorder=3))
        heads = ax.scatter(*way[0], s=9, linewidths=0, zorder=4)
        ax.set(xlim=(-0.035, 1.035), ylim=(0, 1), aspect="equal")
        ax.axis("off")
        side.plot(-slope(0 * g, g), g, color=c.orange, label="warm wall")
        side.plot(-slope(0 * g + 1, g), g, color=c.blue, label="cold wall")
        side.set(xlabel="heat flux, 1 = still air", ylabel="height", ylim=(0, 1), xlim=(0.6, 1.6), yticks=(0, 0.5, 1))
        side.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)

        def draw(k: int) -> None:
            age = (born + k) % life
            fade = np.minimum(1, np.minimum(age, life - age) / 20)
            row = np.arange(len(age))
            ink = np.tile([0.05, 0.07, 0.12, 1.0], (len(age), 1))
            ink[:, 3] = 0.6 * fade
            tails.set_segments(np.stack([way[np.maximum(age - j, 0), :, row] for j in range(trail)], axis=1))
            tails.set_color(ink)
            ink[:, 3] = 0.95 * fade
            heads.set_offsets(way[age, :, row])
            heads.set_color(ink)

        return draw

    moving("convection", build, frames, 4.4, 5.9, crf=27)
    legend("convection", ("temperature", SIGNED, {(v + 0.08) / 1.16: f"{v:g}" for v in (0, 0.25, 0.5, 0.75, 1)}))


def tunnel() -> None:
    s = load(DOCS / "double_well.pmo")
    e = [v.real for v in s.eigenvalues]
    period = 2 * np.pi / (e[1] - e[0])
    print(f"  E = {e[0]:.6f}, {e[1]:.6f}; splitting {e[1] - e[0]:.6f}, period {period:.1f}")
    x = np.linspace(-4, 4, 801)
    v = s(x=x)
    modes = [v[f"psi#{k}"].real for k in (1, 2)]
    modes = [m / np.sqrt(np.trapezoid(m**2, x)) for m in modes]
    modes = [m * np.sign(m[np.argmin(np.abs(x + 2))]) for m in modes]
    wall, level, frames = 0.25 * (x**2 - 4) ** 2, 0.5 * (e[0] + e[1]), 210

    def build(fig, c):
        ax = fig.subplots()
        ax.fill_between(x, 0, wall, color="#232a35", linewidth=0)
        ax.plot(x, wall, color="#8b96a8", linewidth=1.8)
        ax.axhline(level, color=c.soft, linewidth=1.1, linestyle=(0, (4, 3)))
        ax.text(0, level - 0.36, "energy of the particle", ha="center", color=c.soft)
        ax.text(0, 4.2, "barrier", ha="center", color=c.soft)
        ax.set(xlim=(-3.4, 3.4), ylim=(0, 5.4), xlabel="position", ylabel="energy", yticks=range(6))
        clock = ax.set_title(" ")
        fills = []

        def draw(k: int) -> None:
            density = 0.5 * (modes[0] ** 2 + modes[1] ** 2) + modes[0] * modes[1] * np.cos(2 * np.pi * k / frames)
            while fills:
                fills.pop().remove()
            fills.append(ax.fill_between(x, level, level + 3.2 * density, color=c.violet, alpha=0.5, linewidth=0, zorder=3))
            for wide, a in ((9, 0.10), (5, 0.18), (2, 1)):
                fills.append(ax.plot(x, level + 3.2 * density, color=c.violet, linewidth=wide, alpha=a, zorder=4)[0])
            left = np.trapezoid(density[x < 0], x[x < 0])
            clock.set_text(f"on the left with {100 * left:.0f} %, on the right with {100 - 100 * left:.0f} %")

        return draw

    moving("tunnelling", build, frames, 4.0, 3.8, still=24)


def house() -> None:
    t = np.linspace(0, 24, 481)
    clock = np.linspace(0, 24, 144, endpoint=False)
    wool, concrete = np.linspace(0, 0.1, 40), np.linspace(0, 0.2, 60)
    data = {}
    for order in ("WoolInside", "WoolOutside"):
        s = solved(DOCS / "house_wall.pmo", model=order)
        v = s(t=t, **{"wool.x": 0 * t, "concrete.x": 0 * t})
        mean, swing = room_exact(order)
        exact = mean + np.real(swing * np.exp(2j * np.pi * t / 24))
        room = v["room.p.T"]
        print(f"  room {room.min():.3f} at {t[room.argmin()]:.2f} h to {room.max():.3f} at {t[room.argmax()]:.2f} h; exact {mean:.3f} +- {abs(swing):.3f}")
        print(f"  largest error {np.abs(room - exact).max():.1e}")
        grid = {n: np.meshgrid(clock, q, indexing="ij") for n, q in (("wool", wool), ("concrete", concrete))}
        size = (len(clock), -1)
        a = s(t=grid["wool"][0].ravel(), **{"wool.x": grid["wool"][1].ravel(), "concrete.x": 0 * grid["wool"][0].ravel()})
        b = s(t=grid["concrete"][0].ravel(), **{"wool.x": 0 * grid["concrete"][0].ravel(), "concrete.x": grid["concrete"][1].ravel()})
        data[order] = (room, a["wool.u"].reshape(size), b["concrete.u"].reshape(size), v["weather.p.T"])

    def build(fig, c):
        names = {"WoolInside": ("Wool inside", c.orange), "WoolOutside": ("Wool outside", c.blue)}
        if narrow(fig):
            grid = fig.add_gridspec(3, 1, height_ratios=(1, 1, 1.5))
            walls, graph = [fig.add_subplot(grid[k]) for k in range(2)], fig.add_subplot(grid[2])
        else:
            grid = fig.add_gridspec(2, 2, width_ratios=(1.15, 1))
            walls, graph = [fig.add_subplot(grid[k, 0]) for k in range(2)], fig.add_subplot(grid[:, 1])
        graph.plot(t, data["WoolInside"][3], color=c.soft, linewidth=1.5, linestyle=(0, (4, 3)), label="outside")
        dots, lines = {}, {}
        for order, (label, color) in names.items():
            graph.plot(t, data[order][0], color=color, label=f"room, {label.lower()}")
            (dots[order],) = graph.plot([], [], "o", color=color, markersize=10)
        graph.set(xlim=(0, 24), ylim=(0, 52 if narrow(fig) else 40), yticks=range(0, 41, 10), xticks=range(0, 25, 6), xlabel="hour of the day", ylabel="temperature in °C")
        graph.legend(loc="upper left")
        for ax, order in zip(walls, names):
            at_ = 0.0
            for name, width in (("concrete", 0.2), ("wool", 0.1))[:: 1 if order == "WoolInside" else -1]:
                ax.add_patch(Rectangle((at_, 0), width, 36, color="#4a4130" if name == "wool" else "#2c333f", linewidth=0, zorder=0.5))
                ax.text(at_ + width / 2, 1.6, name, ha="center", color=c.soft)
                at_ += width
            ax.text(-0.006, 1.6, "outside", ha="right", color=c.soft)
            ax.text(0.306, 1.6, "room", color=c.soft)
            ax.set(xlim=(-0.075, 0.375), ylim=(0, 36), xticks=[], yticks=(0, 10, 20, 30), ylabel="°C")
            ax.set_title(names[order][0])
            ax.grid(False, axis="x")
            (lines[order],) = ax.plot([], [], color=names[order][1], linewidth=2.4, zorder=3)

        def draw(k: int) -> None:
            for order in names:
                room, a, b, weather = data[order]
                now = float(np.interp(clock[k], t, room))
                dots[order].set_data([clock[k]], [now])
                if order == "WoolInside":
                    q, high = np.concatenate([concrete, 0.2 + wool]), np.concatenate([b[k], a[k]])
                else:
                    q, high = np.concatenate([wool, 0.1 + concrete]), np.concatenate([a[k], b[k]])
                out = float(np.interp(clock[k], t, weather))
                lines[order].set_data([-0.075, -0.02, *q, 0.32, 0.375], [out, out, *high, now, now])

        return draw

    moving("house-wall", build, len(clock), 4.7, 6.8, still=84)


# ------------------------------------------------------------------------------------ on the stage


def sloshing() -> None:
    """The basin is a slice of a long one: nothing depends on the direction from the viewer to the back."""
    x, times = np.linspace(-1, 1, 500), np.linspace(0, 3, 121)

    def values() -> dict:
        s = load(COMSOL / "shallow_water.pmo", tol=1e-3)
        return {"h": np.array([s(x=x, t=np.full_like(x, now))["h"] for now in times])}

    h = kept("sloshing", values)["h"]
    print(f"  surface from {h.min():.3f} to {h.max():.3f}; change of the volume {np.ptp(np.trapezoid(h, x, axis=1)):.1e}")
    bed, deep = -(1 - 0.6 * x), 1.4
    stage = Stage(eye=(-1.7, -5.0, 2.5), at=(0.04, 0.36, -0.68), view=25.5, ground=-1.72, mirror=0.4)
    y = np.linspace(0, deep, 30)
    low, high = h.min(), h.max()

    def frame(k: int) -> np.ndarray:
        z = h[k]
        stage.clear()
        colour = TIDE(0.42 + 0.5 * (h[k] - low) / (high - low))[:, None, :3]
        stage.add(relief(x[:, None], y[None], z[:, None], np.broadcast_to(colour, (len(x), len(y), 3))), "gloss", coat=0.5)
        down = np.linspace(0, 1, 40)
        body = bed[:, None] + (z - bed)[:, None] * down[None]
        shade = TIDE(0.30 + 0.36 * down[None] ** 1.5 * np.ones((len(x), 1)))[..., :3]
        stage.add(relief(x[:, None], 0.0, body, shade), "gloss")
        sand = np.linspace(0, 1, 12)
        stage.add(relief(x[:, None], 0.0, -1.7 + (bed + 1.7)[:, None] * sand[None], "#e6c48c"), "dull")
        stage.add(relief(x[:, None], y[None], (bed + 0 * x)[:, None], "#c9ab7a"), "dull")
        for end in (0, -1):  # the ends of the slice
            a = np.broadcast_to(y[:, None], (len(y), 40))
            stage.add(relief(0 * a + x[end], a, np.broadcast_to(body[end], a.shape), np.broadcast_to(shade[end], (*a.shape, 3))), "dull")
            stage.add(relief(0 * a + x[end], a, -1.7 + (bed[end] + 1.7) * down[None] + 0 * a, "#e6c48c"), "dull")
        stage.add(tube(np.column_stack([x, 0 * x - 0.004, z]), 0.008, "#f2fbff", 16), "gloss")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("sloshing", there_and_back(frame, 2 * len(times) - 2), 2 * len(times) - 2, still=63, fps=24)


def solitons() -> None:
    """Place to the right, time to the back: the landscape is the whole solution, the bright line is the wave now."""
    x, times = np.linspace(-2, 2, 900), np.linspace(-0.12, 0.12, 421)

    def values() -> dict:
        s = load(COMSOL / "soliton.pmo", tol=1e-3)
        print(f"  {len(s.raw.chain)} polynomials one after the other in time")
        return {"u": np.array([s(x=x, t=np.full_like(x, now))["u"] for now in times])}

    u = kept("solitons", values)["u"]
    middle = u[len(times) // 2]
    print(f"  highest at the start {u[0].max():.3f}, when they meet {middle.max():.3f}")
    frames, high = 130, 0.105
    y = np.linspace(-1.35, 1.35, len(times))
    colour = WATER(0.06 + 0.9 * np.clip(u / 8, 0, 1))[..., :3]
    stage = Stage(eye=(-2.5, -5.9, 4.5), at=(0.1, -0.02, 0.1), view=27.5, ground=-0.12, mirror=0.4)

    @cache
    def at_time(i: int) -> np.ndarray:
        ahead = 1 / (1 + np.exp(-(np.arange(len(times)) - i) / 3))[:, None, None]  # what is still to come is darker
        stage.clear().add(relief(x[None], y[:, None], high * u, colour * (1 - 0.72 * ahead)), "gloss", coat=0.45)
        for row, edge in ((0, slice(None)), (-1, slice(None))):
            side = np.linspace(0, 1, 8)[:, None]
            stage.add(relief(x[None, edge], np.full((8, 1), y[row]), -0.11 + side * (high * u[row] + 0.11), colour[row] * (0.35 + 0.5 * side[..., None])), "satin")
        stage.add(tube(np.column_stack([x, np.full_like(x, y[i]), high * u[i] + 0.008]), 0.013, "#ffffff", 16), "dull")
        stage.things[-1][0].glow = np.full(len(stage.things[-1][0].points), 1.4)
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("solitons", lambda k: at_time(round((len(times) - 1) * min(k / (frames - 25), 1))), frames, still=65, fps=24)
    legend("solitons", ("height of the wave", WATER, {0.06 + 0.9 * v / 8: str(v) for v in (0, 2, 4, 6, 8)}))


def muffler() -> None:
    """A cut through two flat walls: the pressure between them as height and colour."""

    def values() -> dict:
        s = load(COMSOL / "muffler.pmo", tol=1e-3)
        out = {}
        for name, a, b, box in (("In", "a1", "b1", (-2, 0, 0.4)), ("Box", "a2", "b2", (0, 3, 1.0)), ("Out", "a3", "b3", (3, 5, 0.4))):
            u, v = np.meshgrid(np.linspace(*box[:2], 361), np.linspace(-box[2], box[2], 161), indexing="ij")
            found = field(s, lambda q, a=a, b=b: q[a] + 1j * q[b])(u, np.abs(v))  # the lower half mirrors the upper one
            out |= {f"x{name}": u, f"y{name}": v, name: found}
        return out

    v = kept("muffler", values)
    size = max(np.abs(v[n]).max() for n in ("In", "Box", "Out"))
    print(f"  largest pressure {size:.3f}")
    frames, high = 48, 0.13
    stage = Stage(eye=(-1.4, -8.8, 6.4), at=(1.47, -0.1, 0), view=25, ground=-0.42, mirror=0.4)
    corners = np.array([(-2, 0.4), (0, 0.4), (0, 1), (3, 1), (3, 0.4), (5, 0.4)])
    thick = 0.12
    outer = np.array([(5, 0.4 + thick), (3 + thick, 0.4 + thick), (3 + thick, 1 + thick), (-thick, 1 + thick), (-thick, 0.4 + thick), (-2, 0.4 + thick)])
    ring = np.vstack([corners, outer, corners[:1]])
    walls = []
    for sign in (1, -1):
        walls += plate(Outline(ring * [1, sign], closed=True), np.ones((2, 2, 3)) * 0.8, (-2.2, 5.2, -1.2, 1.2), 0.66, 0.02, side="#c3cad6", z=-0.36)

    def frame(k: int) -> np.ndarray:
        turn = np.exp(-2j * np.pi * k / frames)
        stage.clear()
        for name in ("In", "Box", "Out"):
            p = np.real(v[name] * turn)
            stage.add(relief(v[f"x{name}"], v[f"y{name}"], high * p, SIGNED(np.clip(0.5 + 0.5 * p / 1.6, 0, 1))), "gloss", rough=0.14)
        stage.add(walls, "metal", rough=0.3)
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("muffler", frame, frames, still=5, fps=24)
    legend("muffler", ("sound pressure / pressure of the wave that comes in", SIGNED, {0.5 + 0.5 * p / 1.6: f"{p:g}" for p in (-1.5, -1, 0, 1, 1.5)}))


def waveguide() -> None:
    """The guide without its lid; height and colour are the electric field, which points up."""
    across, along, turn = np.linspace(0.2, 1.2, 201), np.linspace(-1, 0, 201), np.linspace(0, np.pi / 2, 301)
    q, w = np.meshgrid(across, along, indexing="ij")
    r, phi = np.meshgrid(across, turn, indexing="ij")
    places = {"In": (q, w), "Bend": (r * np.cos(phi), r * np.sin(phi)), "Out": (w, q)}

    def values() -> dict:
        s = load(ELMER / "waveguide.pmo", tol=1e-3)
        return {g: field(s, lambda v, a=f"u{n}", b=f"v{n}": v[a] + 1j * v[b])(*places[g]) for n, g in enumerate(places, 1)}

    v = kept("waveguide", values)
    print(f"  largest field {max(np.abs(p).max() for p in v.values()):.3f}")
    frames, high, thick = 48, 0.17, 0.05
    stage = Stage(eye=(-2.6, -4.3, 3.7), at=(0.13, 0.06, -0.02), view=24, ground=-0.32, mirror=0.4)
    walls = []
    for radius, side in ((0.2, -1), (1.2, 1)):
        lines = [np.vstack([[(q, -1)], np.column_stack([q * np.cos(turn), q * np.sin(turn)]), [(-1, q)]]) for q in (radius, radius + side * thick)]
        ring = np.vstack([lines[0], lines[1][::-1], lines[0][:1]])
        walls += plate(Outline(ring, closed=True), np.ones((2, 2, 3)) * 0.8, (-1.2, 1.4, -1.2, 1.4), 0.56, 0.01, side="#e0b078", z=-0.3)

    def frame(k: int) -> np.ndarray:
        swing = np.exp(2j * np.pi * k / frames)
        stage.clear()
        for g, (x, y) in places.items():
            p = np.real(v[g] * swing)
            thing = relief(x, y, high * p, SIGNED(np.clip(0.5 + 0.5 * p / 1.1, 0, 1)))
            if g == "Out":  # its table runs the other way round
                thing.normals = -thing.normals
            stage.add(thing, "gloss", rough=0.14)
        stage.add(walls, "metal", rough=0.26)
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("waveguide", frame, frames, fps=24)
    legend("waveguide", ("electric field / field of the wave that comes in", SIGNED, {0.5 + 0.5 * p / 1.1: f"{p:g}" for p in (-1, -0.5, 0, 0.5, 1)}))

def step() -> None:
    """The channel laid flat. The streaks are drops that drift with the computed velocity, drawn into the coloured surface."""
    from pdae_asymp.jets import Jet
    from PIL import Image, ImageDraw
    from scipy.interpolate import RegularGridInterpolator

    gx, gy = np.linspace(-2, 10, 1201), np.linspace(0, 2, 201)

    def values() -> dict:
        s = load(ELMER / "step.pmo", degree=30)
        fit = s.raw.fit
        axes = fit.ansatz.s.space.field_axes("f")
        jets = Jet("f", (0, 1), axes), Jet("f", (1, 0), axes)
        geometry = part(s, "Channel")
        # The velocity on a fine lattice is only for the picture: thousands of drops need it in every frame.
        spots = np.array(np.meshgrid(gx, gy, indexing="ij")).reshape(2, -1).T
        inside = geometry.contains_points(spots)
        v = np.zeros((len(spots), 2))
        for start in range(0, len(spots), 20000):
            k = np.flatnonzero(inside[start : start + 20000]) + start
            v[k] = np.column_stack([sign * (fit.ansatz.jet_matrix(j, spots[k]) @ fit.c + fit.extra.matrix(j, spots[k]) @ fit.q) for sign, j in zip((1, -1), jets)])
        return {"v": v.reshape(len(gx), len(gy), 2), "inside": inside.reshape(len(gx), len(gy)), "edge": outline(geometry).vertices}

    known = kept("step", values)
    v, inside, path = known["v"], known["inside"], Outline(known["edge"], closed=True)
    speed = np.hypot(v[..., 0], v[..., 1])
    print(f"  fastest {speed.max():.3f}, fastest backwards {v[..., 0].min():.3f}")
    look = RegularGridInterpolator((gx, gy), v, bounds_error=False, fill_value=0.0)
    rng = np.random.default_rng(4)
    life, dt, trail = 80, 0.044, 7
    spots = rng.uniform((-2, 0), (10, 2), (9000, 2))
    spots = spots[path.contains_points(spots)][:900]
    born = rng.integers(0, life, len(spots))
    way = [spots]  # every drop lives for `life` pictures and starts again at its place, so that the film closes
    for _ in range(life):
        p = way[-1]
        way.append(p + dt * look(p + 0.5 * dt * look(p)))
    way = np.array(way)
    fine, over = 260, 2  # pixels per step height
    base = coloured(np.where(inside, speed, np.nan).T[::2, ::2], WATER, 0, 1.9)
    base = np.asarray(Image.fromarray(np.uint8(base * 255)).resize((12 * fine, 2 * fine), Image.Resampling.BICUBIC)) / 255.0
    stage = Stage(eye=(3.3, -9.0, 14.0), at=(4.0, 0.93, 0), view=15.0, ground=-0.02, mirror=0.3)
    wall = np.array([(-2, 0.88), (-0.12, 0.88), (-0.12, -0.12), (10, -0.12), (10, 0), (0, 0), (0, 1), (-2, 1), (-2, 0.88)])
    lid = np.array([(-2, 2), (10, 2), (10, 2.12), (-2, 2.12), (-2, 2)])
    walls = [t for line in (wall, lid) for t in plate(Outline(line, closed=True), np.ones((2, 2, 3)) * 0.8, (-3, 11, -1, 3), 0.42, 0.02, side="#c3cad6")]
    foot = 4.94  # printed by the case in the list of Elmer tutorials

    def frame(k: int) -> np.ndarray:
        age = (born + k) % life
        fade = np.minimum(1, np.minimum(age, life - age) / 14)
        mask = Image.new("L", (12 * fine * over, 2 * fine * over))
        pen = ImageDraw.Draw(mask)
        rows = np.arange(len(age))
        line = np.stack([way[np.maximum(age - j, 0), rows] for j in range(trail)], axis=1)
        line = (line + (2, 0)) * fine * over
        for n in np.argsort(fade):
            bright = int(235 * fade[n])
            pen.line([tuple(q) for q in line[n]], fill=bright, width=6 * over, joint="curve")
            x, y = line[n, 0]
            pen.ellipse((x - 6 * over, y - 6 * over, x + 6 * over, y + 6 * over), fill=bright)
        w = np.asarray(mask.resize((12 * fine, 2 * fine), Image.Resampling.BOX))[..., None] / 255.0
        picture = base * (1 - w) + w * np.array([1.0, 1.0, 0.98])
        stage.clear().add(plate(path, picture, (-2, 10, 0, 2), 0.16, 0.004, plain=base), "satin", rough=0.3).add(walls, "metal", rough=0.32)
        stage.add(ball((foot, -0.06, 0.52), 0.11, "#f0803c", 60), "gloss")
        return stage.on_stage(1280, 440, samples=4, over=2)

    film("step-flow", frame, life, fps=24)
    legend("step-flow", ("speed / mean speed at the inlet", WATER, {q / 1.9: f"{q:g}" for q in (0, 0.5, 1, 1.5)}))

def breathing() -> None:
    s = load(EXAMPLES / "breathing_disk.pmo")
    rng = np.random.default_rng(2)
    t, r, a = rng.random(5000), np.sqrt(rng.random(5000)), rng.random(5000) * 2 * np.pi
    r = r * (1 + 0.3 * np.sin(2 * t))
    x, y = r * np.cos(a), r * np.sin(a)
    print(f"  true error {np.max(np.abs(s(x=x, y=y, t=t)['u'] - np.exp(-2 * t) * np.cos(x) * np.cos(y))):.1e}")
    r, phi = np.meshgrid(np.linspace(0, 1, 120), np.linspace(0, 2 * np.pi, 481), indexing="ij")
    frames = 144
    stage = Stage(eye=(0, -5.6, 3.5), at=(0, 0, 0.14), view=24.5, ground=-0.12, mirror=0.5)
    turn = phi[0]

    def frame(k: int) -> np.ndarray:
        now = 0.5 - 0.5 * np.cos(2 * np.pi * k / frames)
        radius = 1 + 0.3 * np.sin(2 * now)
        x, y = radius * r * np.cos(phi), radius * r * np.sin(phi)
        u = at(s, x, y, t=now)["u"].real
        colour = HEAT(0.04 + 0.9 * np.clip(u, 0, 1))[..., :3]
        side = np.linspace(0, 1, 16)[:, None]
        stage.clear().add(relief(x, y, 0.75 * u, colour, glow=0.15), "gloss", rough=0.12)
        stage.add(relief(np.repeat(x[-1:], 16, 0), np.repeat(y[-1:], 16, 0), -0.1 + side * (0.75 * u[-1:] + 0.1), colour[-1:] * (0.45 + 0.5 * side[..., None])), "satin")
        for q, look in ((radius + 0.035, "metal"),):
            stage.add(tube(np.column_stack([q * np.cos(turn), q * np.sin(turn), 0 * turn - 0.07])[:-1], 0.035, BRASS, closed=True), look)
        stage.add(tube(np.column_stack([np.cos(turn), np.sin(turn), 0 * turn - 0.115])[:-1], 0.008, "#8b96a8", 12, closed=True), "dull")  # the mean size, on the ground
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("breathing-disk", there_and_back(frame, frames), frames, still=22, fps=24)
    legend("breathing-disk", ("u", HEAT, {0.04 + 0.9 * q: f"{q:g}" for q in (0, 0.25, 0.5, 0.75, 1)}))


def pendulum() -> None:
    s = solved(DOCS / "triple_pendulum.mo")
    t = np.linspace(0, 8, 4001)
    v = s(time=t)
    px = np.stack([0 * t, *(v[f"x[{k}]"] for k in (1, 2, 3))])
    py = np.stack([0 * t, *(v[f"y[{k}]"] for k in (1, 2, 3))])
    rods = np.max(np.abs(np.hypot(np.diff(px, axis=0), np.diff(py, axis=0)) - 1))
    energy = sum(0.5 * (v[f"vx[{k}]"] ** 2 + v[f"vy[{k}]"] ** 2) + 9.81 * v[f"y[{k}]"] for k in (1, 2, 3))
    print(f"  largest change of a rod length {rods:.1e}, of the energy {np.max(np.abs(energy)):.1e}")
    print(f"  highest point {py.max():.2f}, widest {np.abs(px).max():.2f}")
    frames, tail = 192, 460
    glow = LinearSegmentedColormap.from_list("trail", ["#3a1206", "#c8441a", "#ffb04a"])
    stage = Stage(eye=(2.2, -12.5, -0.2), at=(0, 0, -1.35), view=24.5, ground=-3.45, mirror=0.5, glows=True, bloom=0.35)

    def frame(k: int) -> np.ndarray:
        i = int(k * 4000 / (frames - 1))
        stage.clear()
        for j in range(3):  # each rod in a plane of its own, as in a real mechanism
            line = np.linspace([px[j, i], 0.1 * j, py[j, i]], [px[j + 1, i], 0.1 * j, py[j + 1, i]], 8)
            stage.add(tube(line, 0.06, STEEL, 24), "metal", rough=0.25)
        for j in range(1, 4):
            stage.add(ball((px[j, i], 0.1 * j - 0.05, py[j, i]), 0.23, "#2f86e8" if j < 3 else "#f0803c", 70), "gloss")
        stage.add(ball((0, 0, 0), 0.10, BRASS, 60), "metal").add(tube(np.array([[0, q, 0] for q in np.linspace(-0.05, 1.2, 8)]), 0.06, BRASS), "metal")
        lo = max(0, i - tail)
        if i - lo > 12:
            line = np.column_stack([px[3, lo : i + 1], np.full(i + 1 - lo, 0.25), py[3, lo : i + 1]])[::3]
            fade = np.linspace(0, 1, len(line)) if lo else np.linspace(1 - len(line) * 3 / tail, 1, len(line))
            trail = tube(line, 0.004 + 0.034 * fade, glow(fade)[:, :3], 12)
            trail.glow = np.tile(0.3 + 1.5 * fade**1.5, (13, 1)).ravel()
            stage.add(trail, "dull")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("triple-pendulum", frame, frames, still=56, fps=24)


def orbit() -> None:
    s = load(DOCS / "moon_orbit.mo", tol=1e-10)
    end = s.model.domains["time"].end
    last = s(time=end)
    print(f"  distance from the starting point after one period {np.hypot(last['x'] - 0.994, last['y']):.1e}")
    t = np.linspace(0, end, 6001)
    v = s(time=t)
    mu = 0.012277471
    energy = v["vx"] ** 2 + v["vy"] ** 2 - v["x"] ** 2 - v["y"] ** 2 - 2 * (1 - mu) / v["earth"] - 2 * mu / v["moon"]
    print(f"  change of the Jacobi constant {np.ptp(energy) / abs(energy[0]):.1e}")
    print(f"  closest to the centre of the Moon {v['moon'].min() * 384400:.0f} km")
    frames = 200
    # Equal steps of arc length in part, so that the fast swing past the Moon can be followed.
    path = np.r_[0, np.cumsum(np.hypot(np.diff(v["x"]), np.diff(v["y"])))]
    clock = 0.5 * path / path[-1] + 0.5 * t / end
    where = np.interp(np.linspace(0, 1, frames, endpoint=False), clock, path)
    even = np.linspace(0, path[-1], 3001)
    line = np.column_stack([np.interp(even, path, v["x"]), np.interp(even, path, v["y"]), 0 * even])
    fast = np.log(np.interp(even, path, np.hypot(v["vx"], v["vy"])))
    fast = np.clip((fast - fast.min()) / (1.2 - fast.min()), 0, 1)
    glow = LinearSegmentedColormap.from_list("g", ["#3d6bd6", "#5fd0e6", "#ffe9a8", "#ff9a5c"])
    colour = glow(fast)[:, :3]
    stage = Stage(eye=(-0.9, -3.35, 2.75), at=(-0.09, -0.07, 0), view=26.5, ground=-0.42, mirror=0.55, glows=True, bloom=0.35)
    stage.lamps = [Lamp((-4, -2.5, 3.0), 2.5, 2.5, 0.9, "#fff4e2"), Lamp((3, 3, 2), 2, 2, 0.2, "#9fb8e8")]

    def frame(k: int) -> np.ndarray:
        i = int(where[k] / path[-1] * 3000)
        stage.clear().add(tube(line[:-1], 0.0022, "#5d6a80", 8, closed=True), "dull")
        stage.add(ball((-mu, 0, 0), 0.075, "#2f7fe0", 90), "gloss", rough=0.2).add(ball((1 - mu, 0, 0), 0.034, "#cfd0cc", 70), "dull")
        if i > 6:
            done = line[: i + 1]
            age = np.linspace(-i / 900, 0, i + 1)
            bright = 0.35 + 1.3 * np.exp(2.2 * age)
            trail = tube(done, 0.0055 + 0.004 * np.exp(3 * age), colour[: i + 1], 10)
            trail.glow = np.tile(bright, (11, 1)).ravel()
            stage.add(trail, "dull")
        craft = ball(line[i], 0.02, "#ffffff", 40)
        craft.glow = np.full(len(craft.points), 1.6)
        stage.add(craft, "dull")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("moon-orbit", frame, frames, still=137, fps=24)
    lo = float(np.log(np.hypot(v["vx"], v["vy"])).min())
    legend("moon-orbit", ("speed in this turning view, km/s", glow, {(np.log(q / 1.0245) - lo) / (1.2 - lo): f"{q:g}" for q in (0.5, 1, 2) if 0 <= (np.log(q / 1.0245) - lo) / (1.2 - lo) <= 1}))


ALL = {f.__name__: f for f in (bounce, crane, convection, tunnel, house, sloshing, solitons, muffler, waveguide, step, breathing, pendulum, orbit)}

if __name__ == "__main__":
    for chosen in sys.argv[1:] or ALL:
        print(chosen)
        ALL[chosen]()
