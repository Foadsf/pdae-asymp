"""Figures and animations of the tutorials about components, events, assignments and dimensions of a drawing.

    python docs/tools/figures_language.py               # everything
    python docs/tools/figures_language.py house events  # only these

The same conventions as figures.py. Each function also prints the numbers quoted in the text, next to an exact
or independent value.
"""

from __future__ import annotations

import sys
import time

from figures import AQUA, BLUE, DOCS, EXAMPLES, GRID, HEAT, INK, MUTED, ORANGE, PAPER, VIOLET, animate, bar, field_on, paint, plt, save
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy.interpolate import CubicSpline

from pdae_asymp import TaylorConfig, parse_modelica_file, solve


def solved(path, model: str | None = None, params: dict | None = None, **options):
    start = time.time()
    s = solve(parse_modelica_file(path, param_overrides=params, model_name=model), taylor=TaylorConfig(**options))
    print(f"{s.model.name} {params or ''}: {s.status}, est. {s.estimated_error:.1e}, {time.time() - start:.1f} s, {getattr(s.raw, 'info', '')}")
    return s


# ---------------------------------------------------------------------------------------- circuit


def box(ax, x: float, y: float, text: str, color: str) -> None:
    ax.add_patch(Rectangle((x - 0.62, y - 0.3), 1.24, 0.6, facecolor=PAPER, edgecolor=color, linewidth=2, zorder=3))
    ax.text(x, y, text, ha="center", va="center", color=INK, fontsize=10, zorder=4)


def circuit() -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), width_ratios=(1, 1.5), layout="constrained")
    left.plot([0, 3, 3, 0, 0], [0, 0, 2.6, 2.6, 0], color=INK, linewidth=1.6, zorder=1)
    box(left, 0, 1.3, "source", MUTED)
    box(left, 1.5, 2.6, "r", ORANGE)
    box(left, 3, 1.3, "l", AQUA)
    box(left, 1.5, 0, "c", BLUE)
    left.plot([0, 0], [0, -0.42], color=INK, linewidth=1.6)
    for k in range(3):
        left.plot([-0.3 + 0.09 * k, 0.3 - 0.09 * k], [-0.42 - 0.11 * k] * 2, color=INK, linewidth=1.6)
    left.text(0.42, -0.58, "ground", color=INK, fontsize=10, va="center")
    left.set(xlim=(-0.8, 3.8), ylim=(-0.95, 3.1), aspect="equal")
    left.axis("off")
    left.set_title("Five components and five connections")
    t = np.linspace(0, 10, 1200)
    for r, color in ((0.4, BLUE), (1.0, AQUA), (4.0, ORANGE)):
        s = solved(EXAMPLES / "circuit.mo", params={"r.R": r})
        v = s(time=t)["c.v"]
        right.plot(t, v, color=color, label=f"R = {r:g}")
        d = r / 2
        if d < 2:
            w = np.sqrt(4 - d * d)
            exact = 1 - np.exp(-d * t) * (np.cos(w * t) + d / w * np.sin(w * t))
            (_, _), (top, place) = s.extremes("c.v")
            print(f"  largest {top:.10f} at {place['time']:.5f}, exact {1 + np.exp(-d * np.pi / w):.10f} at {np.pi / w:.5f}")
            right.plot(place["time"], top, "o", color=color, markersize=8, markeredgecolor=PAPER)
        else:
            exact = 1 - (1 + 2 * t) * np.exp(-2 * t)
        print(f"  largest error of the voltage {np.abs(v - exact).max():.1e}")
        end = {k: float(x) for k, x in s(time=10.0).items()}
        stored = 0.5 * end["l.i"] ** 2 + 0.125 * end["c.v"] ** 2
        print(f"  delivered {s.integral('source.V*r.i'):.9f}, heat {s.integral('r.R*r.i^2'):.9f}, stored {stored:.9f}")
    right.axhline(1, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    right.set(xlabel="time", ylabel="voltage of the capacitor, c.v", xlim=(0, 10), ylim=(0, 1.85))
    right.set_title("The same circuit with three resistors")
    right.legend()
    save(fig, "circuit")


# ----------------------------------------------------------------------------------------- events


def bounce() -> None:
    s = solved(EXAMPLES / "bouncing_ball.mo")
    g, e, first = 9.81, 0.8, np.sqrt(2 / 9.81)
    hits = first + 2 * first * np.concatenate([[0], np.cumsum(e ** np.arange(1, 30))])
    t = np.linspace(0, 3, 3001)
    k = np.searchsorted(hits, t)
    since, speed = t - np.append([0], hits)[k], g * first * e**k
    exact = np.where(k == 0, 1 - g * t**2 / 2, speed * since - g * since**2 / 2)
    height_at = s(time=t)["h"]
    print(f"  bounces at {np.round(hits[:6], 5)}, none after {first * (1 + e) / (1 - e):.4f}; largest error {np.abs(height_at - exact).max():.1e}")
    print(f"  way {s.integral('abs(v)'):.6f}")
    fig = plt.figure(figsize=(9, 4.4))
    room, graph = fig.add_axes((0.03, 0.1, 0.24, 0.76)), fig.add_axes((0.37, 0.16, 0.6, 0.7))
    fig.text(0.03, 0.92, "Every bounce is a root of a polynomial", fontsize=13, fontweight="bold")
    room.add_patch(Rectangle((-1, -0.09), 2, 0.03, color=INK))
    room.set(xlim=(-0.6, 0.6), ylim=(-0.1, 1.12), aspect="equal")
    room.axis("off")
    ball = Circle((0, 1), 0.06, facecolor=ORANGE, edgecolor=INK, linewidth=1.2, zorder=4)
    room.add_patch(ball)
    frames = 180
    clock = np.linspace(0, 3, frames)
    height = s(time=clock)["h"]
    graph.set(xlim=(0, 3), ylim=(0, 1.08), xlabel="time in s", ylabel="height in m")
    graph.grid(False)
    now = hits[hits < 3]
    graph.plot(now, 0 * now, "^", color=MUTED, markersize=6, clip_on=False, zorder=5)
    (path,) = graph.plot([], [], color=ORANGE)
    (dot,) = graph.plot([], [], "o", color=ORANGE, markeredgecolor=PAPER, markersize=10)

    def draw(i: int) -> None:
        ball.center = (0, height[i])
        now = t <= clock[i]
        path.set_data(t[now], height_at[now])
        dot.set_data([clock[i]], [height[i]])

    animate(fig, draw, frames, "bouncing-ball", fps=45)


def thermostat_exact(t: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Between two events the temperature approaches 5 + 2/0.06 or 5 degrees with the time constant 0.5/0.06 hours."""
    tau, at, temperature, on, pieces = 0.5 / 0.06, 0.0, 15.0, True, []
    while at < t.max():
        limit, goal = (5 + 2 / 0.06, 21.0) if on else (5.0, 19.0)
        pieces.append((at, temperature, limit))
        at += tau * np.log((temperature - limit) / (goal - limit))
        temperature, on = goal, not on
    k = np.searchsorted([p[0] for p in pieces], t, side="right") - 1
    start, value, limit = np.array(pieces)[k].T
    return limit + (value - limit) * np.exp(-(t - start) / tau), [p[0] for p in pieces]


def held(h: float, t: np.ndarray) -> np.ndarray:
    """Position of the cart by hand: a parabola between two looks."""
    out, x, v, k = np.empty_like(t), 1.0, 0.0, 0
    while k * h <= t.max():
        u, d = -x - v, t - k * h
        now = (d >= 0) & (d <= h * (1 + 1e-12))
        out[now] = x + v * d[now] + u * d[now] ** 2 / 2
        x, v, k = x + v * h + u * h * h / 2, v + u * h, k + 1
    return out


def events() -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    t = np.linspace(0, 12, 2401)
    s = solved(DOCS / "thermostat.mo")
    v, (exact, switches) = s(time=t), thermostat_exact(t)
    print(f"  switches at {np.round(switches, 4)}; largest error {np.abs(v['T'] - exact).max():.1e}")
    ends = [*switches[1:], 12.0][: len(switches)]
    hours = sum(b - a for a, b in list(zip(switches, ends))[::2])
    print(f"  energy {s.integral('if heating then power else 0'):.6f} kWh, exact {2 * hours:.6f}")
    left.axhspan(19, 21, color=GRID, alpha=0.6, linewidth=0)
    left.fill_between(t, 14, 14 + 0.7 * v["heating"], color=ORANGE, alpha=0.35, linewidth=0, step="mid")
    left.text(0.15, 14.18, "heater on", color=INK, fontsize=9)
    left.plot(t, v["T"], color=ORANGE)
    left.set(xlabel="time in hours", ylabel="temperature in °C", xlim=(0, 12), ylim=(14, 22))
    left.set_title("The thermostat switches at 19 and 21 degrees")
    t = np.linspace(0, 20, 4001)
    for h, color in ((0.5, BLUE), (1.5, AQUA), (2.1, VIOLET)):
        s = solved(DOCS / "sampled.mo", params={"h": h})
        x = s(time=t)["x"]
        print(f"  h = {h}: largest error {np.abs(x - held(h, t)).max():.1e}, smallest x {x.min():.4f}, at the end {x[-1]:.4g}")
        gone = np.argmax(np.abs(x) > 3) or len(t)  # the drawing ends where the cart leaves it
        right.plot(t[:gone], x[:gone], color=color, label=f"every {h:g} s")
    right.set(xlabel="time in s", ylabel="position of the cart", xlim=(0, 20), ylim=(-3, 3))
    right.set_title("A computer that looks too seldom")
    right.legend(loc="lower right")
    save(fig, "events")


# ------------------------------------------------------------------------------------------ house


def room_exact(order: str) -> tuple[float, complex]:
    """Mean and swing of the room by heat transfer matrices, one frequency at a time."""
    out = []
    for w, weather, sun in ((0, 10, 30), (2 * np.pi / 24, 6 * np.exp(-2j * np.pi * 15 / 24), 30 * np.exp(-2j * np.pi * 13 / 24))):

        def layer(size: float, k: float, c: float, w: float = w) -> np.ndarray:
            if w == 0:
                return np.array([[1, size / k], [0, 1]], complex)
            g = np.sqrt(1j * w * c / k)
            return np.array([[np.cosh(g * size), np.sinh(g * size) / (k * g)], [k * g * np.sinh(g * size), np.cosh(g * size)]])

        wool, concrete = layer(0.1, 0.04, 15), layer(0.2, 2, 600)
        wall = wool @ concrete if order == "WoolOutside" else concrete @ wool
        a, b = (np.array([[1, 0.04], [0, 1]]) @ wall @ np.array([[1, 0.13], [0, 1]]))[0]
        out.append((weather / b + weather / 0.3 + sun) / (1j * w * 8 + a / b + 1 / 0.3))
    return float(np.real(out[0])), out[1]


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
        grid = {n: np.meshgrid(clock, x, indexing="ij") for n, x in (("wool", wool), ("concrete", concrete))}
        size = (len(clock), -1)
        a = s(t=grid["wool"][0].ravel(), **{"wool.x": grid["wool"][1].ravel(), "concrete.x": 0 * grid["wool"][0].ravel()})
        b = s(t=grid["concrete"][0].ravel(), **{"wool.x": 0 * grid["concrete"][0].ravel(), "concrete.x": grid["concrete"][1].ravel()})
        data[order] = (room, a["wool.u"].reshape(size), b["concrete.u"].reshape(size), v["weather.p.T"])
    fig = plt.figure(figsize=(9.6, 5.4))
    fig.text(0.035, 0.94, "The same wall twice: only the order of the layers differs", fontsize=13, fontweight="bold")
    graph = fig.add_axes((0.6, 0.13, 0.38, 0.72))
    walls = [fig.add_axes((0.07, y, 0.44, 0.33)) for y in (0.53, 0.13)]
    graph.plot(t, data["WoolInside"][3], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    graph.text(18.6, 14.2, "outside", color=MUTED)
    names = {"WoolInside": ("wool inside", ORANGE), "WoolOutside": ("wool outside", BLUE)}
    dots = {}
    for order, (label, color) in names.items():
        graph.plot(t, data[order][0], color=color, label=f"room, {label}")
        (dots[order],) = graph.plot([], [], "o", color=color, markeredgecolor=PAPER, markersize=9)
    graph.set(xlim=(0, 24), ylim=(0, 34), xticks=range(0, 25, 6), xlabel="hour of the day", ylabel="temperature in °C")
    graph.legend(loc="upper left")
    lines = {}
    for ax, order in zip(walls, names):
        first, second = (("concrete", 0.2), ("wool", 0.1)) if order == "WoolInside" else (("wool", 0.1), ("concrete", 0.2))
        at = 0.0
        for name, width in (first, second):
            ax.add_patch(Rectangle((at, 0), width, 34, color="#f3dfa8" if name == "wool" else "#d5d1c8", linewidth=0, zorder=0.5))
            ax.text(at + width / 2, 1.2, name, ha="center", color=INK, fontsize=9)
            at += width
        ax.text(-0.004, 1.2, "outside", ha="right", color=MUTED, fontsize=9)
        ax.text(0.304, 1.2, "room", color=MUTED, fontsize=9)
        ax.set(xlim=(-0.06, 0.36), ylim=(0, 34), xticks=[])
        ax.set_title(names[order][0].capitalize(), fontsize=11)
        ax.grid(False, axis="x")
        (lines[order],) = ax.plot([], [], color=names[order][1], zorder=3)

    def draw(k: int) -> None:
        for order in names:
            room, a, b, weather = data[order]
            now = float(np.interp(clock[k], t, room))
            dots[order].set_data([clock[k]], [now])
            if order == "WoolInside":
                x, y = np.concatenate([concrete, 0.2 + wool]), np.concatenate([b[k], a[k]])
            else:
                x, y = np.concatenate([wool, 0.1 + concrete]), np.concatenate([a[k], b[k]])
            out = float(np.interp(clock[k], t, weather))
            lines[order].set_data([-0.06, -0.015, *x, 0.315, 0.36], [out, out, *y, now, now])

    animate(fig, draw, len(clock), "house-wall")


# ------------------------------------------------------------------------- dimensions of a drawing


def stress(s):
    """Stress in the direction of the pull, relative to the pull."""
    names = [d.symbol for d in s.model.domains.values()]
    p = s.polynomials()
    import sympy as sp

    x, y = (s.model.domains[n].symbol for n in "xy")
    return sp.lambdify(names, (p["v"].diff(y) + 0.3 * p["u"].diff(x)) / (1 - 0.09), cse=True)


def sizes() -> None:
    fig = plt.figure(figsize=(10.5, 4.6), layout="constrained")
    grid = fig.add_gridspec(1, 4, width_ratios=(1, 1, 1, 1.75))
    for k, r in enumerate((0.6, 1.0, 1.4)):
        s = solved(DOCS / "plate_sizes.pmo", params={"R": r}, tol=2e-3)
        f = stress(s)
        print(f"  R = {r}: largest stress {f(r, 0.0):.3f}")
        gx, gy = np.meshgrid(np.linspace(-2, 2, 480), np.linspace(-3, 3, 720))
        z = f(np.abs(gx), np.abs(gy))
        z[gx**2 + gy**2 < (0.985 * r) ** 2] = np.nan
        ax = fig.add_subplot(grid[k])
        image = ax.imshow(z, extent=(-2, 2, -3, 3), origin="lower", cmap=HEAT, vmin=0, vmax=7.8, interpolation="bilinear")
        ax.add_patch(Circle((0, 0), r, facecolor=PAPER, edgecolor=INK, linewidth=1.4, zorder=4))
        ax.add_patch(Rectangle((-2, -3), 4, 6, facecolor="none", edgecolor=INK, linewidth=1.4, zorder=5))
        ax.text(0, 0, f"{f(r, 0.0):.2f}", ha="center", va="center", color=INK, zorder=6, fontsize=12, fontweight="bold")
        ax.set(xlim=(-2.05, 2.05), ylim=(-3.05, 3.05), aspect="equal")
        ax.set_title(f"R = {r:g}")
        ax.axis("off")
    bar(fig, image, ax, "stress / pull; dark is 0 or compression")
    # Howland (1930) solved the endless strip; here the plate is only made longer.
    known = {0.3: 3.36, 0.4: 3.74, 0.5: 4.32}
    share = np.linspace(0.3, 0.5, 9)
    found = []
    for q in share:
        s = solved(DOCS / "plate_sizes.pmo", params={"R": 2 * q, "H": 5}, degree=50, tol=1e-2)
        found.append(float(stress(s)(2 * q, 0.0)))
        print(f"  hole / width = {q}: {found[-1]:.3f}, Howland {known.get(round(float(q), 3), '')}")
    ax = fig.add_subplot(grid[3])
    dense = np.linspace(share[0], share[-1], 400)  # a smooth line through the nine solved cases
    ax.plot(dense, CubicSpline(share, found)(dense), color=BLUE, label="this drawing, H = 5")
    ax.plot(list(known), list(known.values()), "o", color=ORANGE, markersize=9, markeredgecolor=PAPER, label="Howland, endless strip")
    ax.set(xlabel="diameter of the hole / width of the plate", xlim=(0.28, 0.52), ylim=(3, 4.6))
    ax.set_title("Largest stress / pull")
    ax.legend(loc="upper left")
    save(fig, "plate-sizes")


# ------------------------------------------------------------------------------------ assignments


def assignments() -> None:
    s = solved(EXAMPLES / "causal_conditions.pmo")
    x, t = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 101))
    exact = 20 + 60 * np.sin(np.pi * x) * np.exp(-0.2 * np.pi**2 * t)
    print(f"  largest error {np.abs(s(x=x, t=t)['T'] - exact).max():.1e} degrees")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.3), width_ratios=(1.15, 1), layout="constrained")
    line = np.linspace(0, 1, 300)
    for k, now in enumerate((0, 0.1, 0.25, 0.5, 1)):
        left.plot(line, s(x=line, t=0 * line + now)["T"], color=HEAT(0.85 - 0.17 * k), label=f"t = {now:g}")
    left.set(xlabel="position along the rod", ylabel="temperature in °C", xlim=(0, 1), ylim=(15, 85))
    left.set_title("A warm middle, given by a function")
    left.legend()
    s = solved(DOCS / "warm_edge.pmo")
    part = s.model.geometries["Omega"].geometry
    image = paint(right, field_on(part, lambda a, b: s(x=np.clip(a, 0, 2), y=np.clip(b, 0, 2))["T"]), HEAT, 20, 100, levels=np.arange(30, 100, 10))
    right.set_title("All edges at 20 °C, then one at 100 °C")
    bar(fig, image, right, "temperature in °C")
    save(fig, "assignments")


ALL = {f.__name__: f for f in (circuit, bounce, events, house, sizes, assignments)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
