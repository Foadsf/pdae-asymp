"""Figures and animations of the page about the COMSOL examples and its tutorials; the same conventions as figures.py.

    python docs/tools/figures_comsol.py              # everything
    python docs/tools/figures_comsol.py sphere       # only these
"""

from __future__ import annotations

import sys

from charts import chart, narrow, panels
from comsol_cases import MODELS
from figures import SIGNED, WATER, load
from studio import Stage, ball, film, kept, legend, relief, tube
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
    frames, top = 48, 1.9
    print(f"  largest pressure {np.abs(total).max():.3f} times that of the wave")
    stage = Stage(eye=(-5.2, -10.8, 7.6), at=(0, -0.55, 0), view=39.5, ground=-0.62, mirror=0.4)
    rim = np.linspace(0, 2 * np.pi, 901)[:-1]
    ring = tube(np.column_stack([6.06 * np.cos(rim), 6.06 * np.sin(rim), 0 * rim - 0.42]), 0.13, "#e2b27c", closed=True)

    def frame(k: int) -> np.ndarray:
        p = np.real(total * np.exp(-2j * np.pi * k / frames))
        z, colour = 0.2 * p, SIGNED(np.clip(0.5 + 0.5 * p / top, 0, 1))
        side = np.linspace(0, 1, 12)[:, None]
        stage.clear().add(relief(x, y, z, colour), "gloss", rough=0.12)
        stage.add(relief(np.repeat(x[-1:], 12, 0), np.repeat(y[-1:], 12, 0), -0.6 + side * (z[-1:] + 0.6), colour[-1:, :, :3] * (0.5 + 0.5 * side[..., None])), "satin")
        stage.add(ball((0, 0, 0), 1.0, "#f3d9b0"), "polished").add(ring, "metal")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("sphere-scatter", frame, frames, fps=24)
    legend("sphere-scatter", ("pressure / pressure of the wave", SIGNED, {0.5 + 0.5 * v / top: f"{v:g}" for v in (-1.5, -1, 0, 1, 1.5)}))


def direction() -> None:
    """How loud the echo is in every direction, infinitely far away."""
    from pdae_asymp import TaylorConfig, parse_modelica_source, solve

    text = (MODELS / "sphere_scatter.pmo").read_text(encoding="utf-8")
    angle, found = np.linspace(0, 2 * np.pi, 721), []
    for ka in (1, 2, 5):
        s = solve(parse_modelica_source(text.replace("ka = 2 ", f"ka = {ka} ")), taylor=TaylorConfig(tol=1e-6))
        v = s(s=np.zeros_like(angle), m=np.cos(angle))
        size = np.hypot(v["a"], v["b"])
        print(f"ka = {ka}: back {size[360]:.4f}, forward {size[0]:.4f}")
        found.append((ka, size))

    def draw(fig, c) -> None:
        ax = fig.add_subplot(projection="polar")
        for (ka, size), color in zip(found, c.series):
            ax.plot(angle, size, color=color, label=f"wave number × radius = {ka}")
        ax.set(ylim=(0, 2), yticks=[1, 2])
        ax.set_rlabel_position(68)
        ax.spines[:].set_color(c.grid)
        if narrow(fig):
            fig.legend(loc="outside lower center")
        else:
            fig.legend(loc="outside right center")

    chart("sphere-direction", draw, 4.6, 4.7)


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
    fine = np.linspace(0.02, 3.05, 400)
    plane = [plane_waves(k) for k in fine]
    dense = np.linspace(values[0], values[-1], 1200)  # a smooth line through the 60 solved cases

    def draw(fig, c) -> None:
        ax = fig.subplots()
        ax.plot(fine, plane, color=c.soft, linestyle=(0, (4, 3)), linewidth=1.6, label="plane waves (textbook)")
        ax.plot(dense, CubicSpline(values, found)(dense), color=c.orange, label="solved in 2D")
        ax.set(xlabel="wave number × half width of the chamber", ylabel="transmission loss in dB", ylim=(-0.3, None), xlim=(0, 3.05))
        ax.legend(loc="upper left")

    chart("muffler-loss", draw, 3.6, 3.4)


def catalyst() -> None:
    s = load(MODELS / "pellet.pmo", tol=1e-8)
    b = load(MODELS / "packed_bed.pmo", tol=1e-5)
    p = np.linspace(0.05, 10, 200)
    t, w = np.polynomial.legendre.leggauss(60)
    t, w = (t + 1) / 2, w / 2
    share = [3 * w @ (s(r=t, P=np.full_like(t, v))["c"] * t**2) for v in p]
    z = np.linspace(0, 0.12, 300)
    liquid = b(x=z, r=np.ones_like(z))["l"]
    surface, centre = (b(x=z, r=np.full_like(z, radius))["c"] for radius in (1.0, 0.0))
    print("effectiveness at 3:", 3 / 9 * (3 / np.tanh(3) - 1), "found", np.interp(3, p, share), "liquid at the top", liquid[-1])

    def draw(fig, c) -> None:
        left, right = panels(fig)
        left.plot(p, share, color=c.blue)
        left.plot([1, 3, 9], np.interp([1, 3, 9], p, share), "o", color=c.blue, clip_on=False)
        left.set(xlabel="Thiele modulus", xlim=(0, 10), ylim=(0, 1.03), title="Share of the sphere that works")
        for values, color, name, off in ((liquid, c.blue, "liquid", -13), (surface, c.orange, "surface of the spheres", -13), (centre, c.green, "centre of the spheres", 6)):
            right.plot(z * 10, values, color=color)
            right.annotate(name, (1.2, values[-1]), xytext=(0, off), textcoords="offset points", ha="right")
        right.set(xlabel="height in the reactor in mm", xlim=(0, 1.2), ylim=(0, 1.03), title="Concentration in the bed")

    chart("catalyst-curves", draw, 3.5, 5.8)
    stage = Stage(eye=(1.2, -11.5, 4.4), at=(0, 0, 0.02), view=16.5, ground=-1.0)
    for place, modulus in zip((-2.35, 0, 2.35), (1.0, 3.0, 9.0)):
        rim = WATER(1.0)[:3]
        # a quarter is taken out: the cuts face the reader, one upright and one level
        whole = np.meshgrid(np.linspace(0, 1, 121), np.linspace(-np.pi / 2, np.pi / 2, 361), indexing="ij")
        colour = WATER(s(r=whole[0].ravel(), P=np.full(whole[0].size, modulus))["c"].reshape(whole[0].shape))[..., :3]
        stage.add(relief(place + whole[0] * np.sin(whole[1]), 0 * whole[0], whole[0] * np.cos(whole[1]), colour, normals=np.array([0.0, -1.0, 0.0])), "satin", rough=0.35)
        stage.add(relief(place + whole[0] * np.sin(whole[1]), -whole[0] * np.cos(whole[1]), 0 * whole[0], colour, normals=np.array([0.0, 0.0, 1.0])), "satin", rough=0.35)
        for lo, hi, top, low in ((0, np.pi, 0, np.pi), (np.pi, 2 * np.pi, np.pi / 2, np.pi)):
            u, v = np.meshgrid(np.linspace(lo, hi, 241), np.linspace(top, low, 181), indexing="ij")
            n = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)], axis=-1)
            stage.add(relief(place + n[..., 0], n[..., 1], n[..., 2], rim, normals=n), "satin", rough=0.35)
    stage.still("catalyst", 1600, 800)
    legend("catalyst", ("concentration / concentration at the surface", WATER, {k: f"{k:g}" for k in (0, 0.25, 0.5, 0.75, 1)}))


def layers() -> None:
    """Temperature along the left side; the block itself is drawn by figures_parts.py."""
    s = load(MODELS / "layers.pmo", tol=1e-4)
    j = load(MODELS / "layers_jump.pmo", tol=1e-6)
    whole, short = [], []
    for f, lo, hi in (("a", 0, 1), ("p", 1, 1.02), ("q", 1.02, 1.04), ("b", 1.04, 2.04)):
        y = np.linspace(lo, hi, 60)
        whole.append((y, s(x=np.zeros_like(y), y=np.clip(y, 0, 2.04))[f]))
    for f, lo, hi, shift in (("a", 0, 1, 0), ("b", 1, 2, 0.04)):
        y = np.linspace(lo, hi, 60)
        short.append((y + shift, j(x=np.zeros_like(y), y=y)[f]))

    def draw(fig, c) -> None:
        ax = fig.subplots()
        ax.plot(*np.hstack(whole), color=c.orange, label="four parts")
        for k, (y, v) in enumerate(short):
            ax.plot(y, v, color=c.blue, linestyle=(0, (1.2, 2.2)), linewidth=2.6, label=None if k else "two parts and a jump")
        ax.set(xlabel="height at the left side", ylabel="temperature", xlim=(0, 2.04), ylim=(0, None))
        fig.legend(loc="outside upper left", ncols=2)

    chart("thin-layers-line", draw, 3.4, 3.3)


def glass() -> None:
    s = load(MODELS / "glass_plate.pmo", tol=1e-6)
    angle = np.linspace(0, 87, 400)
    a, h = np.meshgrid(angle, np.linspace(0, 1, 200))
    v = s(z=h, C=np.cos(np.radians(a)))
    size = np.hypot(v["a"], v["b"])
    lo, hi = size.min(), size.max()

    def draw(fig, c) -> None:
        ax, line = panels(fig)
        ax.imshow(size, extent=(0, 87, 0, 1), origin="lower", aspect="auto", cmap=WATER, interpolation="bicubic")
        ax.set(xlabel="angle of incidence in degrees", ylabel="depth in the glass", title="Strength of the field in the glass")
        ax.grid(False)
        line.plot(angle, size[-1] ** 2, color=c.blue)
        line.set(xlabel="angle of incidence in degrees", xlim=(0, 90), ylim=(0, 1.03), xticks=range(0, 91, 15), title="Share of the light that passes")

    chart("glass-plate", draw, 3.6, 6.0)
    legend("glass-plate", ("strength of the field / strength of the light that comes in", WATER, {(v - lo) / (hi - lo): f"{v:g}" for v in (0.2, 0.4, 0.6, 0.8, 1) if lo < v < hi}))


ALL = [sphere, direction, losses, catalyst, layers, glass]

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for job in ALL:
        if not wanted or job.__name__ in wanted:
            job()
