"""Figures, animations and data of the advanced tutorials; the same conventions as figures.py.

    python docs/tools/figures_advanced.py              # everything
    python docs/tools/figures_advanced.py crane orbit  # only these
"""

from __future__ import annotations

import json
import sys

from figures import (
    AQUA,
    BLUE,
    WATER,
    SIGNED,
    DOCS,
    GRID,
    HEAT,
    INK,
    MUTED,
    ORANGE,
    PAPER,
    VIOLET,
    animate,
    bar,
    beside_hole,
    load,
    plt,
    save,
)
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np
import sympy as sp

from pdae_asymp import TaylorConfig, parse_modelica_file, solve


def compiled(solution, expr):
    """Fast function of the coordinates for an expression made from a solution."""
    return sp.lambdify([d.symbol for d in solution.model.domains.values()], expr, cse=True)


def crane() -> None:
    s = load(DOCS / "crane.mo", tol=1e-9)
    frames = 200
    t = np.linspace(0, 6, 181)
    v = s(time=t)
    print(f"  F {v['F'].min():.1f} ... {v['F'].max():.1f} N, M {v['M'].min():.1f} ... {v['M'].max():.1f} Nm")
    fig = plt.figure(figsize=(9, 4.8))
    ax = fig.add_axes((0.02, 0.03, 0.6, 0.84))
    force, torque = fig.add_axes((0.7, 0.56, 0.27, 0.27)), fig.add_axes((0.7, 0.14, 0.27, 0.27))
    fig.text(0.02, 0.92, "The path is given, the forces are the result", fontsize=13, fontweight="bold")

    def draw(k: int) -> None:
        i = min(k, 180)
        x, y, trolley = v["x"][i], v["y"][i], v["s"][i]
        ax.clear()
        ax.add_patch(Rectangle((1.95, 3.0), 1.1, 1.95, facecolor="#e9e4d8", edgecolor="none"))
        ax.plot([-1, 6], [0, 0], color=INK, linewidth=4, solid_capstyle="butt")
        ax.plot([-1, 6], [4.95, 4.95], color=GRID, linewidth=3)
        ax.plot(v["x"], v["y"], color=GRID, linewidth=2)
        ax.plot(v["x"][: i + 1], v["y"][: i + 1], color=ORANGE, linewidth=2.6)
        ax.plot([trolley, x], [0, y], color=INK, linewidth=1.6)
        for corner, height, color in (((trolley - 0.28, -0.16), 0.32, BLUE), ((x - 0.28, y - 0.02), 0.5, ORANGE)):
            ax.add_patch(FancyBboxPatch(corner, 0.56, height, boxstyle="round,pad=0.02", facecolor=color, edgecolor=PAPER))
        ax.set(xlim=(-0.9, 5.9), ylim=(5.1, -0.45), aspect="equal")
        ax.axis("off")
        for panel, name, title, color in ((force, "F", "Trolley force (N)", BLUE), (torque, "M", "Winch torque (Nm)", AQUA)):
            panel.clear()
            panel.plot(t, v[name], color=GRID, linewidth=1.6)
            panel.plot(t[: i + 1], v[name][: i + 1], color=color)
            panel.plot(t[i], v[name][i], "o", color=color, markersize=7, markeredgecolor=PAPER)
            panel.set(xlim=(0, 6.1))
            panel.set_title(title, fontsize=11, fontweight="normal")
        torque.set_xlabel("time (s)")

    animate(fig, draw, frames, "crane")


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
    night, pale = "#0b1220", "#c9d4e8"
    speed = np.log(np.hypot(v["vx"], v["vy"]))
    glow = LinearSegmentedColormap.from_list("g", ["#3d6bd6", "#5fd0e6", "#ffe9a8", "#ff9a5c"])
    segments = np.stack([np.column_stack([v["x"], v["y"]])[:-1], np.column_stack([v["x"], v["y"]])[1:]], axis=1)
    fig = plt.figure(figsize=(8, 6), facecolor=night)
    ax = fig.add_axes((0, 0, 1, 1), facecolor=night)
    stars = np.random.default_rng(4).random((160, 3))
    frames = 300
    # Equal steps of arc length in part, so that the fast swing past the Moon can be followed.
    path = np.concatenate([[0], np.cumsum(np.hypot(np.diff(v["x"]), np.diff(v["y"])))])
    clock = 0.5 * path / path[-1] + 0.5 * t / end
    where = np.searchsorted(clock, np.linspace(0, 1, frames)).clip(0, 6000)

    def draw(k: int) -> None:
        i = max(int(where[k]), 1)
        ax.clear()
        ax.scatter(3.6 * stars[:, 0] - 1.85, 2.7 * stars[:, 1] - 1.25, s=3 * stars[:, 2], color="white", alpha=0.45, linewidths=0)
        ax.plot(v["x"], v["y"], color="#ffffff18", linewidth=1)
        tail = LineCollection(segments[:i], cmap=glow, linewidths=1.9, capstyle="round")
        tail.set_array(speed[:i])
        tail.set_clim(speed.min(), 1.2)
        ax.add_collection(tail)
        for r, a in ((0.1, 0.08), (0.075, 0.15)):
            ax.add_patch(Circle((-mu, 0), r, color="#6fb2ff", alpha=a, linewidth=0))
        ax.add_patch(Circle((-mu, 0), 0.052, color="#4d9cf5", linewidth=0))
        ax.add_patch(Circle((1 - mu, 0), 0.02, color="#d9d9d4", linewidth=0))
        ax.plot(v["x"][i], v["y"][i], "o", color="white", markersize=5)
        ax.text(-mu, -0.15, "Earth", color=pale, ha="center", fontsize=11)
        ax.text(1.05, 0, "Moon", color=pale, va="center", fontsize=11)
        ax.text(-1.75, 1.31, "Seen from a frame that turns with the Moon", color="white", fontsize=13, fontweight="bold")
        ax.text(-1.75, 1.18, f"day {t[i] / (2 * np.pi) * 27.32:4.1f}", color=pale, fontsize=12)
        ax.set(xlim=(-1.85, 1.75), ylim=(-1.25, 1.45), aspect="equal")
        ax.axis("off")

    with plt.rc_context({"savefig.facecolor": night}):
        animate(fig, draw, frames, "moon-orbit", gif=True)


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
    field = s(x=gx, y=gy)
    rng = np.random.default_rng(3)
    dots = rng.random((2, 420)) * 0.98 + 0.01
    h, trail = 0.0011, 14
    history = [dots]
    frames = 200
    for _ in range(frames + trail):
        q = history[-1]
        for _ in range(2):  # midpoint rule for the tracer dots only
            mid = q + 0.5 * h * np.array([u(*q), w(*q)])
            q = np.clip(q + h * np.array([u(*mid), w(*mid)]), 0.002, 0.998)
        history.append(q)
    history = np.array(history)
    fig = plt.figure(figsize=(8.4, 4.8))
    ax, side = fig.add_axes((0.03, 0.06, 0.5, 0.8)), fig.add_axes((0.63, 0.15, 0.33, 0.65))
    fig.text(0.03, 0.92, "Air between a warm and a cold wall, Ra = 1000", fontsize=13, fontweight="bold")
    side.plot(-slope(0 * g, g), g, color=ORANGE, label="warm wall")
    side.plot(-slope(0 * g + 1, g), g, color=BLUE, label="cold wall")
    side.set(xlabel="heat flux, 1 = without flow", ylabel="height", ylim=(0, 1), xlim=(0.6, 1.6))
    side.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)

    def draw(k: int) -> None:
        ax.clear()
        ax.imshow(field["T"], extent=(0, 1, 0, 1), origin="lower", cmap=SIGNED, vmin=0, vmax=1, interpolation="bilinear")
        ax.contour(gx, gy, field["psi"], levels=7, colors="#1d1c1a30", linewidths=0.8, linestyles="solid")
        part = history[k : k + trail].transpose(2, 0, 1)
        ax.add_collection(LineCollection(part, colors="#1d1c1a90", linewidths=1.0))
        ax.plot(*history[k + trail - 1], "o", color=INK, markersize=2.6)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.axis("off")

    animate(fig, draw, frames, "convection")


def plate() -> None:
    s = load(DOCS / "plate_with_hole.pmo", tol=1e-4)
    fx = beside_hole(s, "(pder(u,x) + nu*pder(v,y))/(1 - nu^2)", 1)
    fy = beside_hole(s, "(pder(v,y) + nu*pder(u,x))/(1 - nu^2)", 1)
    ft = beside_hole(s, "(pder(u,y) + pder(v,x))/(2*(1 + nu))", 1)
    print(f"  largest stress {fy(1.0, 0.0):.4f}, smallest at the top of the hole {fx(0.0, 1.0):.4f}")
    r = np.linspace(1, 2, 400)
    print(f"  force through the middle section {np.trapezoid(fy(r, 0 * r), r):.6f} (applied: 2)")
    gx, gy = np.meshgrid(np.linspace(-2, 2, 700), np.linspace(-3, 3, 1050))
    ax_, ay_ = np.abs(gx), np.abs(gy)
    a, b, c = fx(ax_, ay_), fy(ax_, ay_), ft(ax_, ay_)
    mises = np.sqrt(a**2 - a * b + b**2 + 3 * c**2)
    mises[ax_**2 + ay_**2 < 0.985] = np.nan
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5.6), width_ratios=(1, 1.25), layout="constrained")
    image = left.imshow(mises, extent=(-2, 2, -3, 3), origin="lower", cmap=HEAT, vmin=0, vmax=4.62, interpolation="bilinear")
    left.contour(gx, gy, mises, levels=np.arange(0.5, 4.6, 0.5), colors="#ffffffa0", linewidths=0.8)
    left.add_patch(Circle((0, 0), 1, facecolor=PAPER, edgecolor=INK, linewidth=1.4, zorder=4))
    left.add_patch(Rectangle((-2, -3), 4, 6, facecolor="none", edgecolor=INK, linewidth=1.4, zorder=5))
    for k in np.linspace(-1.7, 1.7, 7):
        for sign in (1, -1):
            arrow = {"arrowstyle": "-|>", "color": MUTED, "linewidth": 1.2}
            left.annotate("", (k, sign * 3.5), (k, sign * 3.05), arrowprops=arrow)
    left.set(xlim=(-2.1, 2.1), ylim=(-3.55, 3.55), aspect="equal")
    left.axis("off")
    bar(fig, image, left, "von Mises stress / applied stress")
    right.plot(r, fy(r, 0 * r), color=ORANGE)
    right.fill_between(r, 0, fy(r, 0 * r), color=ORANGE, alpha=0.12, linewidth=0)
    right.axhline(1, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    right.text(1.02, 1.07, "applied stress", color=MUTED)
    right.plot(1, fy(1.0, 0.0), "o", color=ORANGE, markersize=9, markeredgecolor=PAPER)
    right.annotate(f"{fy(1.0, 0.0):.3f} at the edge of the hole", (1, fy(1.0, 0.0)), xytext=(14, -4), textcoords="offset points")
    right.set(xlim=(0.98, 2), ylim=(0, 5), xlabel="distance from the centre / radius of the hole")
    right.set_title("Stress across the narrowest section")
    save(fig, "plate-with-hole")


def spreader() -> None:
    """Peak temperature over all designs, and the coefficients for the page that evaluates them live."""
    s = solve(parse_modelica_file(DOCS / "heat_spreader.pmo"), taylor=TaylorConfig(degree=13))
    names = list(s.model.domains)
    rng = np.random.default_rng(0)
    v = {n: d.start + (d.end - d.start) * rng.random(4000) for n, d in s.model.domains.items()}
    k = np.pi

    def exact(x, z, H, R):
        top = np.sinh(k * H * (1 - z)) + k * R * np.cosh(k * H * (1 - z))
        return R + H * (1 - z) + np.cos(k * x) / k * top / (np.cosh(k * H) + k * R * np.sinh(k * H))

    print(f"  degree 13: true error {np.max(np.abs(s(**v)['T'] - exact(**v))) / exact(**v).max():.1e}")
    fit = s.raw.evaluate.__self__
    keep = np.abs(fit.c) > 1e-7
    data = {
        "names": names,
        "centre": fit.ansatz.s.centre.tolist(),
        "half": fit.ansatz.s.half.tolist(),
        "powers": "".join(format(e, "x") for row in fit.ansatz.exps[keep] for e in row),
        "values": [float(f"{c:.6g}") for c in fit.c[keep]],
    }
    text = json.dumps(data, separators=(",", ":"))
    (DOCS / "heat_spreader.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"  heat_spreader.json {len(text) / 1024:.0f} kB, {keep.sum()} numbers")
    h = np.linspace(0.1, 0.6, 300)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.3), width_ratios=(1.15, 1), layout="constrained")
    for r, color in ((0.7, AQUA), (1.2, BLUE), (1.8, ORANGE)):
        peak = s(x=0 * h, z=0 * h, H=h, R=0 * h + r)["T"]
        a.plot(h, peak, color=color)
        a.text(0.605, peak[-1], f"R = {r}", va="center", color=INK)
        best = h[np.argmin(peak)]
        a.plot(best, peak.min(), "o", color=color, markersize=9, markeredgecolor=PAPER)
        print(f"  R = {r}: best thickness {best:.3f}, peak {peak.min():.4f}")
    a.set(xlabel="thickness of the plate, H", xlim=(0.1, 0.68))
    a.set_title("Temperature under the chip")
    gh, gr = np.meshgrid(np.linspace(0.1, 0.6, 160), np.linspace(0.4, 2, 160))
    peak = s(x=0 * gh, z=0 * gh, H=gh, R=gr)["T"]
    image = b.imshow(peak, extent=(0.1, 0.6, 0.4, 2), origin="lower", aspect="auto", cmap=HEAT, interpolation="bilinear")
    b.contour(gh, gr, peak, levels=12, colors="#ffffff80", linewidths=0.8)
    b.contour(gh, gr, np.gradient(peak, gh[0], axis=1), levels=[0], colors=INK, linewidths=2)
    b.text(0.235, 1.72, "best thickness", color=INK)
    b.set(xlabel="thickness H", ylabel="cooler resistance R")
    b.grid(False)
    b.set_title("The same polynomial over all designs")
    bar(fig, image, b, "temperature under the chip")
    save(fig, "heat-spreader")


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
    wall = 0.25 * (x**2 - 4) ** 2
    fig = plt.figure(figsize=(8, 4.6))
    ax = fig.add_axes((0.08, 0.14, 0.88, 0.72))
    title = fig.text(0.08, 0.92, "", fontsize=13, fontweight="bold")
    frames = 210

    def draw(k: int) -> None:
        phase = 2 * np.pi * k / frames
        density = 0.5 * (modes[0] ** 2 + modes[1] ** 2) + modes[0] * modes[1] * np.cos(phase)
        ax.clear()
        ax.fill_between(x, 0, wall, color="#e9e4d8", linewidth=0)
        ax.plot(x, wall, color=INK, linewidth=1.8)
        level = 0.5 * (e[0] + e[1])
        ax.axhline(level, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.fill_between(x, level, level + 3.2 * density, color=VIOLET, alpha=0.75, linewidth=0)
        ax.plot(x, level + 3.2 * density, color=VIOLET)
        ax.set(xlim=(-3.4, 3.4), ylim=(0, 5.4), xlabel="position", yticks=[0, 1, 2, 3, 4, 5])
        ax.text(0, level - 0.33, "energy of the particle", ha="center", color=MUTED)
        ax.text(0, 4.18, "barrier", ha="center", color=MUTED)
        left = np.trapezoid(density[x < 0], x[x < 0])
        title.set_text(f"t = {period * k / frames:5.1f}     probability on the left: {100 * left:3.0f} %")

    animate(fig, draw, frames, "tunnelling")


def onset() -> None:
    model = DOCS / "onset.pmo"
    a = np.geomspace(1.2, 6.5, 170)
    ra = []
    for k in a:
        m = parse_modelica_file(model, param_overrides={"a": sp.Float(k)})
        ra.append(solve(m, taylor=TaylorConfig(n_eigenvalues=1)).eigenvalues[0].real)
    ra = np.array(ra)
    from scipy.optimize import minimize_scalar

    def lowest(k: float) -> float:
        m = parse_modelica_file(model, param_overrides={"a": sp.Float(float(k))})
        return solve(m, taylor=TaylorConfig(n_eigenvalues=1, tol=1e-9)).eigenvalues[0].real

    best = minimize_scalar(lowest, bounds=(2.8, 3.4), method="bounded", options={"xatol": 1e-5})
    print(f"  minimum Ra = {best.fun:.6f} at a = {best.x:.4f} (Chandrasekhar: 1707.762 at 3.117)")
    s = load(model, n_eigenvalues=1)
    z = np.linspace(0, 1, 160)
    v = s(z=z)
    w, q = v["W#1"].real, v["Q#1"].real
    w, q = w / np.abs(w).max() * np.sign(w[80]), q / np.abs(q).max() * np.sign(q[80])
    wave = 3.117
    x = np.linspace(0, 4 * np.pi / wave, 420)
    gx, gz = np.meshgrid(x, z)
    warm = 1 - gz + 0.32 * q[:, None] * np.cos(wave * gx)
    stream = w[:, None] * np.sin(wave * gx)
    fig, (left, right) = plt.subplots(2, 1, figsize=(9, 6.6), height_ratios=(1.25, 1), layout="constrained")
    left.plot(a, ra, color=BLUE)
    left.fill_between(a, ra, 4000, color=BLUE, alpha=0.1, linewidth=0)
    left.plot(best.x, best.fun, "o", color=ORANGE, markersize=10, markeredgecolor=PAPER)
    left.annotate(f"Ra = {best.fun:.3f}", (best.x, best.fun), xytext=(0, -20), textcoords="offset points", ha="center")
    left.text(3.4, 3100, "the layer moves", color=INK, ha="center")
    left.text(1.35, 1650, "the layer stays at rest", color=INK)
    left.set(xlim=(1.2, 6.5), ylim=(1300, 4000), xlabel="wave number of the rolls", ylabel="Rayleigh number")
    left.set_title("When does a layer that is heated from below start to move?")
    right.imshow(warm, extent=(0, x[-1], 0, 1), origin="lower", cmap=SIGNED, vmin=0, vmax=1, interpolation="bilinear")
    right.contour(gx, gz, stream, levels=np.linspace(-0.95, 0.95, 12), colors="#1d1c1a80", linewidths=1, linestyles="solid")
    right.set(aspect="equal", yticks=[])
    right.grid(False)
    right.set_title("The first motion: rolls between the warm and the cold plate")
    save(fig, "onset")


def rod() -> None:
    s = load(DOCS / "hot_and_cold.pmo")
    coarse = np.arange(1, 10) / 10
    from scipy.integrate import solve_ivp

    matrix = (np.diag(np.ones(8), 1) - 2 * np.eye(9) + np.diag(np.ones(8), -1)) * 100
    source = np.zeros(9)
    source[0] = 100 * 100
    times = (0.0002, 0.002, 0.01, 0.04, 0.5)
    lines = solve_ivp(lambda _, y: matrix @ y + source, (0, 0.5), np.full(9, 30.0), t_eval=times, rtol=1e-9, atol=1e-9).y
    x = np.linspace(0, 1, 1201)
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    shades = WATER(np.linspace(0.0, 0.75, 5))
    for k, t in enumerate(times):
        ax.plot(x, s(x=x, t=0 * x + t)["T"], color=shades[k], label=f"t = {t:g}")
        ax.plot(coarse, lines[:, k], "o", color=shades[k], markersize=7, markeredgecolor=PAPER)
        gap = np.max(np.abs(lines[:, k] - s(x=coarse, t=0 * coarse + t)["T"]))
        print(f"  t = {t}: ten segments differ by {gap:.2f} degrees")
    ax.set(xlim=(0, 1), ylim=(-3, 105), xlabel="position", ylabel="temperature")
    ax.legend(loc="upper right")
    ax.set_title("Lines: one formula. Dots: the rod divided into ten segments.")
    save(fig, "hot-and-cold")


def slot() -> None:
    s = load(DOCS / "slot_convection.pmo", degree=24)
    far = np.arccosh(4)
    xi, eta = np.meshgrid(np.linspace(-far, far, 401), np.linspace(-np.pi / 2, np.pi / 2, 201))
    v = s(xi=xi, eta=eta)
    x, y = np.sinh(xi) * np.cos(eta) / 2, np.cosh(xi) * np.sin(eta) / 2
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    line = {"colors": "#1d1c1a90", "linewidths": 1, "linestyles": "solid"}
    for half in (np.s_[:, :201], np.s_[:, 200:]):  # the wall lies between the two halves
        ax.contourf(x[half], y[half], v["T"][half], levels=np.linspace(-0.001, 1.001, 41), cmap=SIGNED)
        ax.contour(x[half], y[half], v["psi"][half], levels=np.linspace(-0.68, -0.02, 12), **line)
    for side in (-1, 1):
        ax.plot((0, 0), (side * 0.5, side * 2), color=INK, linewidth=4, solid_capstyle="butt")
    ax.text(-1.95, -1.9, "warm", color=ORANGE)
    ax.text(1.95, -1.9, "cold", color=BLUE, ha="right")
    ax.set(aspect="equal", xticks=[], yticks=[], xlim=(-2.05, 2.05), ylim=(-2.05, 2.05))
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.set_title("Air passes the slot in both directions: warm above, cold below")
    save(fig, "slot-convection")


ALL = {f.__name__: f for f in (crane, orbit, convection, plate, spreader, tunnel, onset, rod, slot)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
