"""Figures and animations of the page about the COMSOL examples and its tutorials; the same conventions as figures.py.

    python docs/tools/figures_comsol.py              # everything
    python docs/tools/figures_comsol.py sphere       # only these
"""

from __future__ import annotations

import sys

from comsol_cases import MODELS
from figures import AQUA, BLUE, HEAT, INK, MUTED, ORANGE, SIGNED, WATER, animate, field_on, field_on_all, load, outline, paint, plt, save
from figures_elmer import field, frame, part
from studio import SIGNED as SHOWN, Stage, ball, film, kept, legend, relief, tube
from matplotlib.patches import Circle, Polygon
import numpy as np
from scipy.interpolate import CubicSpline


def sound(solution, x, y, ka: float):
    """Complex pressure of the plane wave and of the wave that the sphere sends back."""
    r = np.hypot(x, y)
    s = np.clip(1 / np.maximum(r, 1), 0, 1)
    v = solution(s=s, m=np.clip(x / np.maximum(r, 1e-9), -1, 1))
    return np.exp(1j * ka * x), s * np.exp(1j * ka * (np.maximum(r, 1) - 1)) * (v["a"] + 1j * v["b"])


def sphere() -> None:
    """Pressure in a plane through the middle of the ball, drawn as height and colour."""
    ka = 5.0
    r, phi = np.meshgrid(np.linspace(1, 6, 401), np.linspace(0, 2 * np.pi, 901), indexing="ij")
    x, y = r * np.cos(phi), r * np.sin(phi)

    def values() -> dict:
        text = (MODELS / "sphere_scatter.pmo").read_text(encoding="utf-8").replace("ka = 2 ", "ka = 5 ")
        from pdae_asymp import TaylorConfig, parse_modelica_source, solve

        s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-6))
        print("sphere", s.status, f"{s.estimated_error:.1e}", s.raw.info)
        wave, echo = sound(s, x, y, ka)
        # the exact answer: a sum over spherical waves
        from scipy.special import eval_legendre, spherical_jn, spherical_yn

        exact = np.zeros(echo[:, :451].shape, complex)
        for n in range(40):
            j, dj = spherical_jn(n, ka * r[:, :1]), spherical_jn(n, ka, True)
            h, dh = j + 1j * spherical_yn(n, ka * r[:, :1]), dj + 1j * spherical_yn(n, ka, True)
            exact -= (2 * n + 1) * 1j**n * dj / dh * h * eval_legendre(n, np.cos(phi[:, :451]))
        print(f"  largest difference from the exact echo {np.abs(echo[:, :451] - exact).max():.1e}")
        return {"total": wave + echo}

    total = kept("sphere", values)["total"]
    frames, top = 60, 1.7
    print(f"  largest pressure {np.abs(total).max():.3f} times that of the wave")
    stage = Stage(eye=(-5.2, -10.8, 7.6), at=(0.1, -0.35, 0), view=30, ground=-0.62, mirror=0.4)
    rim = np.linspace(0, 2 * np.pi, 901)[:-1]
    ring = tube(np.column_stack([6.06 * np.cos(rim), 6.06 * np.sin(rim), 0 * rim - 0.42]), 0.13, "#e2b27c", closed=True)

    def frame(k: int) -> np.ndarray:
        p = np.real(total * np.exp(-2j * np.pi * k / frames))
        z, colour = 0.2 * p, SHOWN(np.clip(0.5 + 0.5 * p / top, 0, 1))
        side = np.linspace(0, 1, 12)[:, None]
        stage.clear().add(relief(x, y, z, colour), "gloss", rough=0.12)
        stage.add(relief(np.repeat(x[-1:], 12, 0), np.repeat(y[-1:], 12, 0), -0.6 + side * (z[-1:] + 0.6), colour[-1:, :, :3] * (0.5 + 0.5 * side[..., None])), "satin")
        stage.add(ball((0, 0, 0), 1.0, "#f3d9b0"), "polished").add(ring, "metal")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("sphere-scatter", frame, frames)
    legend("sphere-scatter", ("pressure / pressure of the wave", SHOWN, {0.5 + 0.5 * v / top: f"{v:g}" for v in (-1.5, -1, 0, 1, 1.5)}))


def direction() -> None:
    """How loud the echo is in every direction, infinitely far away."""
    from pdae_asymp import TaylorConfig, parse_modelica_source, solve

    text = (MODELS / "sphere_scatter.pmo").read_text(encoding="utf-8")
    fig, ax = plt.subplots(figsize=(5.4, 5.8), subplot_kw={"projection": "polar"}, layout="constrained")
    angle = np.linspace(0, 2 * np.pi, 721)
    for ka, color in ((1, BLUE), (2, ORANGE), (5, AQUA)):
        s = solve(parse_modelica_source(text.replace("ka = 2 ", f"ka = {ka} ")), taylor=TaylorConfig(tol=1e-6))
        v = s(s=np.zeros_like(angle), m=np.cos(angle))
        size = np.hypot(v["a"], v["b"])
        print(f"ka = {ka}: back {size[360]:.4f}, forward {size[0]:.4f}")
        ax.plot(angle, size, color=color, label=f"wave number x radius = {ka}")
    ax.set(ylim=(0, 2), yticks=[0.5, 1, 1.5, 2])
    fig.legend(loc="outside lower center", fontsize=9)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.97))  # room for the label at the top
    save(fig, "sphere-direction")


def soliton() -> None:
    s = load(MODELS / "soliton.pmo", tol=1e-3)
    x = np.linspace(-2, 2, 500)
    times = np.linspace(-0.12, 0.12, 150)
    u = np.array([s(x=x, t=np.full_like(x, t))["u"] for t in times])
    fig, (top, low) = plt.subplots(2, 1, figsize=(7.4, 6.2), layout="constrained", height_ratios=(1.25, 1))
    fill = [top.fill_between(x, 0, u[0], color=BLUE, alpha=0.25, linewidth=0)]
    (line,) = top.plot(x, u[0], color=BLUE)
    top.set(xlim=(-2, 2), ylim=(0, 8.6), ylabel="height of the wave")
    low.imshow(u, extent=(-2, 2, -0.12, 0.12), origin="lower", aspect="auto", cmap=WATER, interpolation="bilinear")
    now = low.axhline(times[0], color="white", linewidth=1.5)
    low.set(xlabel="x", ylabel="time")
    low.grid(False)
    for b in s.raw.chain[1:]:
        start = b.ansatz.s.lo[b.ansatz.s.names.index("t")]
        low.plot([-2, -1.94], [start, start], color="white", linewidth=1)

    def draw(k: int) -> None:
        line.set_ydata(u[k])
        fill.pop().remove()
        fill.append(top.fill_between(x, 0, u[k], color=BLUE, alpha=0.25, linewidth=0))
        now.set_ydata([times[k]] * 2)

    animate(fig, draw, len(times), "solitons")


def muffler() -> None:
    s = load(MODELS / "muffler.pmo", tol=1e-3)
    parts = [
        (part(s, name), field(s, lambda v, a=a, b=b: v[a] + 1j * v[b]))
        for name, a, b in (("In", "a1", "b1"), ("Box", "a2", "b2"), ("Out", "a3", "b3"))
    ]
    x, y, z, inside, path = field_on_all(parts, n=700)
    y_all = np.arange(-y[-1, 0], y[-1, 0], y[1, 0] - y[0, 0])  # the lower half mirrors the upper one
    rows = np.abs(np.abs(y_all)[:, None] - y[:, 0]).argmin(axis=1)
    z = z[rows]
    fig, ax = plt.subplots(figsize=(9, 3.3), layout="constrained")
    box = (x[0, 0], x[0, -1], y_all[0], y_all[-1])
    image = ax.imshow(np.real(z), extent=box, origin="lower", cmap=SIGNED, vmin=-1.6, vmax=1.6, interpolation="bilinear")
    wall = np.array([(-2, 0.4), (0, 0.4), (0, 1), (3, 1), (3, 0.4), (5, 0.4)])
    shape = Polygon(np.vstack([wall, wall[::-1] * [1, -1]]), transform=ax.transData, facecolor="none", edgecolor="none")
    ax.add_patch(shape)
    image.set_clip_path(shape)
    for sign in (1, -1):
        ax.plot(wall[:, 0], sign * wall[:, 1], color=INK, linewidth=2)
    ax.set(xlim=(-2.05, 5.05), ylim=(-1.08, 1.08), aspect="equal")
    ax.axis("off")

    def draw(k: int) -> None:
        image.set_data(np.ma.masked_invalid(np.real(z * np.exp(-2j * np.pi * k / 60))))

    animate(fig, draw, 60, "muffler")


def losses() -> None:
    """Transmission loss for several wave numbers, and what one-dimensional theory says."""
    from comsol_cases import loss, plane_waves
    from pdae_asymp import TaylorConfig, parse_modelica_source, solve

    text = (MODELS / "muffler.pmo").read_text(encoding="utf-8")
    values = np.linspace(0.05, 3, 60)
    found = []
    for k in map(float, values):
        s = solve(parse_modelica_source(text.replace("k = 1.2", f"k = {k!r}"), base_dir=MODELS), taylor=TaylorConfig(tol=1e-3))
        found.append(loss(s))
        print(f"k = {k:.3f}: {found[-1]:.3f} dB, plane waves {plane_waves(k):.3f} dB, {s.status} {s.estimated_error:.0e}")
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    fine = np.linspace(0.02, 3.05, 400)
    ax.plot(fine, [plane_waves(k) for k in fine], color=MUTED, linestyle="--", label="plane waves (textbook)")
    dense = np.linspace(values[0], values[-1], 1200)  # a smooth line through the 60 solved cases
    ax.plot(dense, CubicSpline(values, found)(dense), color=ORANGE, label="solved in 2D")
    ax.set(xlabel="wave number x half width of the chamber", ylabel="transmission loss (dB)", ylim=(-0.3, None))
    ax.legend()
    save(fig, "muffler-loss")


def sloshing() -> None:
    s = load(MODELS / "shallow_water.pmo", tol=1e-3)
    x = np.linspace(-1, 1, 400)
    times = np.linspace(0, 3, 150)
    h = np.array([s(x=x, t=np.full_like(x, t))["h"] for t in times])
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    bed = -(1 - 0.6 * x)
    ax.fill_between(x, -1.75, bed, color="#c9b793", linewidth=0)
    ax.plot(x, bed, color="#7d6b45")
    fill = [ax.fill_between(x, bed, h[0], color="#5ba3d0", linewidth=0)]
    (line,) = ax.plot(x, h[0], color="#08306b")
    label = ax.text(0.02, 0.94, "", transform=ax.transAxes, color=INK)
    ax.set(xlim=(-1, 1), ylim=(-0.75, 0.2), xlabel="x", ylabel="height")

    def draw(k: int) -> None:
        fill.pop().remove()
        fill.append(ax.fill_between(x, bed, h[k], color="#5ba3d0", linewidth=0))
        line.set_ydata(h[k])
        label.set_text(f"t = {times[k]:.2f}")

    animate(fig, draw, len(times), "sloshing")
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    ax.fill_between(x, -1.75, bed, color="#c9b793", linewidth=0)
    ax.fill_between(x, bed, h[95], color="#5ba3d0", linewidth=0)
    ax.plot(x, h[95], color="#08306b")
    ax.plot(x, h[0], color=INK, linestyle="--", linewidth=1.2)
    ax.set(xlim=(-1, 1), ylim=(-0.75, 0.2), xlabel="x", ylabel="height")
    save(fig, "sloshing-still")


def catalyst() -> None:
    s = load(MODELS / "pellet.pmo", tol=1e-8)
    b = load(MODELS / "packed_bed.pmo", tol=1e-5)
    fig = plt.figure(figsize=(10, 4.3), layout="constrained")
    left, middle, right = fig.subplots(1, 3, width_ratios=(1.15, 1, 1.1))
    # Three spheres, cut open.
    left.set(xlim=(-1.1, 1.1), ylim=(-3.45, 1.1), aspect="equal")
    left.axis("off")
    grid = np.linspace(-1, 1, 260)
    x, y = np.meshgrid(grid, grid)
    r = np.hypot(x, y)
    for k, modulus in enumerate((1.0, 3.0, 9.0)):
        c = s(r=np.clip(r, 0, 1), P=np.full_like(r, modulus))["c"]
        at = -1.17 * k
        image = left.imshow(c, extent=(-0.55, 0.55, at - 0.55, at + 0.55), origin="lower", cmap=WATER, vmin=0, vmax=1, interpolation="bilinear")
        rim = Circle((0, at), 0.55, transform=left.transData, facecolor="none", edgecolor=INK, linewidth=1.2)
        left.add_patch(rim)
        image.set_clip_path(rim)
        left.text(0.66, at, f"modulus {modulus:g}", va="center", fontsize=9)
    left.set_title("Concentration")
    p = np.linspace(0.05, 10, 200)
    t, w = np.polynomial.legendre.leggauss(60)
    t, w = (t + 1) / 2, w / 2
    share = [3 * w @ (s(r=t, P=np.full_like(t, v))["c"] * t**2) for v in p]
    middle.plot(p, share, color=BLUE)
    middle.set(xlabel="Thiele modulus", ylim=(0, 1.02))
    middle.set_title("Share of the sphere that works")
    z = np.linspace(0, 0.12, 300)
    liquid = b(x=z, r=np.ones_like(z))["l"]
    for radius, color, name in ((1.0, ORANGE, "surface of the spheres"), (0.0, AQUA, "centre of the spheres")):
        right.plot(z * 10, b(x=z, r=np.full_like(z, radius))["c"], color=color, label=name)
    right.plot(z * 10, liquid, color=BLUE, label="liquid")
    right.set(xlabel="height in the reactor (mm)", ylim=(0, 1.02))
    right.set_title("Concentration in the bed")
    right.legend(fontsize=9)
    print("effectiveness at 3:", 3 / 9 * (3 / np.tanh(3) - 1), "found", np.interp(3, p, share), "liquid at the top", liquid[-1])
    save(fig, "catalyst")


def layers() -> None:
    s = load(MODELS / "layers.pmo", tol=1e-4)
    j = load(MODELS / "layers_jump.pmo", tol=1e-6)
    fig, (ax, line) = plt.subplots(1, 2, figsize=(9.4, 4.6), layout="constrained", width_ratios=(1, 1.35))
    parts = [(part(s, name), field(s, lambda v, f=f: v[f])) for name, f in (("A", "a"), ("P", "p"), ("Q", "q"), ("B", "b"))]
    paint(ax, field_on_all(parts, n=1600, pad=0.0), HEAT, vmin=0, vmax=1.28, line=0)
    frame(ax, [outline(part(s, n)) for n in "APQB"])
    ax.set_title("Temperature")
    cold = plt.cm.ScalarMappable(cmap=HEAT, norm=plt.Normalize(0, 1.28))
    fig.colorbar(cold, ax=ax, shrink=0.7)
    for f, lo, hi in (("a", 0, 1), ("p", 1, 1.02), ("q", 1.02, 1.04), ("b", 1.04, 2.04)):
        y = np.linspace(lo, hi, 60)
        line.plot(y, s(x=np.zeros_like(y), y=np.clip(y, 0, 2.04))[f], color=ORANGE, label="four parts" if f == "a" else None)
    for f, lo, hi, shift in (("a", 0, 1, 0), ("b", 1, 2, 0.04)):
        y = np.linspace(lo, hi, 60)
        line.plot(y + shift, j(x=np.zeros_like(y), y=y)[f], color=BLUE, linestyle=(0, (2, 3)), linewidth=3, label="two parts and a jump" if f == "a" else None)
    line.set(xlabel="y, at the left side", ylabel="temperature")
    line.legend()
    save(fig, "thin-layers-heated")


def glass() -> None:
    s = load(MODELS / "glass_plate.pmo", tol=1e-6)
    angle = np.linspace(0, 87, 400)
    z = np.linspace(0, 1, 200)
    a, h = np.meshgrid(angle, z)
    v = s(z=h, C=np.cos(np.radians(a)))
    size = np.hypot(v["a"], v["b"])
    fig, (ax, line) = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained")
    image = ax.imshow(size, extent=(0, 87, 0, 1), origin="lower", aspect="auto", cmap=WATER, interpolation="bilinear")
    ax.set(xlabel="angle of incidence (degrees)", ylabel="depth in the glass")
    ax.grid(False)
    ax.set_title("Strength of the field in the glass")
    fig.colorbar(image, ax=ax)
    line.plot(angle, size[-1] ** 2, color=BLUE)
    line.set(xlabel="angle of incidence (degrees)", ylim=(0, 1.02))
    line.set_title("Share of the light that passes")
    save(fig, "glass-plate")


def ring(ax) -> None:
    s = load(MODELS / "pulley.pmo", tol=1e-5)
    r, f = np.meshgrid(np.linspace(0.4, 1, 160), np.linspace(0, np.pi, 300))
    nu, d = 0.3, 1e-4
    lo, hi = np.maximum(r - d, 0.4), np.minimum(r + d, 1)
    west, east = np.maximum(f - d, 0), np.minimum(f + d, np.pi)
    v, a, b, c, e = s(r=r, f=f), s(r=lo, f=f), s(r=hi, f=f), s(r=r, f=west), s(r=r, f=east)
    er = (b["u"] - a["u"]) / (hi - lo)
    et = (v["u"] + (e["v"] - c["v"]) / (east - west)) / r
    shear = ((e["u"] - c["u"]) / (east - west) - v["v"]) / r + (b["v"] - a["v"]) / (hi - lo)
    sr, st, tau = (er + nu * et) / (1 - nu**2), (et + nu * er) / (1 - nu**2), shear / (2 * (1 + nu))
    mises = np.sqrt(sr**2 - sr * st + st**2 + 3 * tau**2)
    r, f, whole = np.vstack([r, r[-2::-1]]), np.vstack([f, 2 * np.pi - f[-2::-1]]), np.vstack([mises, mises[-2::-1]])
    ax.pcolormesh(r * np.sin(f), r * np.cos(f), whole, cmap=HEAT, shading="gouraud", rasterized=True)
    ax.add_patch(Circle((0, 0), 0.4, facecolor="#3a3d42", edgecolor=INK, linewidth=1.2))
    ax.add_patch(Circle((0, 0), 1, facecolor="none", edgecolor=INK, linewidth=1.4))
    for angle in np.radians(np.arange(-40, 41, 20)):
        at, push = np.array([np.sin(angle), np.cos(angle)]), 0.32 * np.exp(-4 * (1 - np.cos(angle)))
        ax.annotate("", at * 1.03, at * (1.03 + push), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.5})
    ax.set(xlim=(-1.08, 1.08), ylim=(-1.08, 1.42), aspect="equal")
    ax.axis("off")
    print("largest von Mises stress / belt pressure", mises.max())


def gallery() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6), layout="constrained")
    p = axes.ravel()
    ring(p[0])
    p[0].set_title("Pulley: stress")

    s = load(MODELS / "diffusivity.pmo", tol=1e-7)
    paint(p[1], field_on(part(s, "C"), field(s, lambda v: v["c"])), WATER, levels=np.linspace(0.1, 0.9, 9))
    p[1].set_title("Diffusion around a grain")
    p[1].axis("off")

    s = load(MODELS / "flux.pmo", tol=1e-8)
    paint(p[2], field_on(part(s, "Square"), field(s, lambda v: v["T"])), HEAT, levels=np.linspace(0.04, 0.36, 9))
    p[2].set_title("Heat through a square")
    p[2].axis("off")

    s = load(MODELS / "tubular_reactor.pmo", tol=1e-3)
    z, r = np.meshgrid(np.linspace(0, 1, 300), np.linspace(-1, 1, 200))
    image = p[3].imshow(s(z=z, r=np.abs(r))["T"], extent=(0, 1, -1, 1), origin="lower", aspect="auto", cmap=HEAT, interpolation="bilinear")
    fig.colorbar(image, ax=p[3], shrink=0.8)
    p[3].set(xlabel="length", ylabel="radius")
    p[3].set_title("Tubular reactor: temperature")

    s = load(MODELS / "coax.pmo", tol=1e-3)
    x, t = np.meshgrid(np.linspace(0, 1, 200), np.linspace(0, 2.4, 300))
    p[4].imshow(s(x=x, t=t)["V"], extent=(0, 1, 0, 2.4), origin="lower", aspect="auto", cmap=WATER, interpolation="bilinear")
    p[4].set(xlabel="place in the cable", ylabel="time")
    p[4].set_title("Pulse in an open cable")

    s = load(MODELS / "residence.pmo", tol=1e-4)
    t = np.linspace(0, 5, 500)
    p[5].plot(t, np.exp(-60 * (t - 0.5) ** 2), color=MUTED, linestyle="--", label="fed in")
    p[5].plot(t, s(x=np.ones_like(t), t=t)["c"], color=BLUE, label="at the outlet")
    p[5].set(xlabel="time", xlim=(0, 4))
    p[5].legend()
    p[5].set_title("Residence time")
    for ax in (p[3], p[4]):
        ax.grid(False)
    save(fig, "comsol-cases")


ALL = [gallery, sphere, direction, soliton, muffler, losses, sloshing, catalyst, layers, glass]

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for job in ALL:
        if not wanted or job.__name__ in wanted:
            job()
