"""Figures and data of the advanced tutorials; the same conventions as figures.py.

    python docs/tools/figures_advanced.py              # everything
    python docs/tools/figures_advanced.py plate onset  # only these
"""

from __future__ import annotations

import json
import sys

from charts import chart, narrow, panels
from figures import DOCS, HEAT, SIGNED, beside_hole, load
import numpy as np
import sympy as sp

from pdae_asymp import TaylorConfig, parse_modelica_file, solve
from studio import legend


def compiled(solution, expr):
    """Fast function of the coordinates for an expression made from a solution."""
    return sp.lambdify([d.symbol for d in solution.model.domains.values()], expr, cse=True)


def plate() -> None:
    """Stress across the narrowest section; the plate itself is drawn by figures_parts.py."""
    s = load(DOCS / "plate_with_hole.pmo", tol=1e-4)
    fx = beside_hole(s, "(pder(u,x) + nu*pder(v,y))/(1 - nu^2)", 1)
    fy = beside_hole(s, "(pder(v,y) + nu*pder(u,x))/(1 - nu^2)", 1)
    top = float(fy(1.0, 0.0))
    print(f"  largest stress {top:.4f}, smallest at the top of the hole {fx(0.0, 1.0):.4f}")
    r = np.linspace(1, 2, 400)
    across = fy(r, 0 * r)
    print(f"  force through the middle section {np.trapezoid(across, r):.6f} (applied: 2)")

    def draw(fig, c) -> None:
        ax = fig.subplots()
        ax.fill_between(r, 0, across, color=c.orange, alpha=0.14, linewidth=0)
        ax.plot(r, across, color=c.orange)
        ax.axhline(1, color=c.soft, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.text(1.02, 1.09, "applied stress", color=c.soft)
        ax.plot(1, top, "o", color=c.orange, markersize=9, clip_on=False)
        ax.annotate(f"{top:.3f} at the edge of the hole", (1, top), xytext=(12, -3), textcoords="offset points")
        ax.set(xlim=(1, 2), ylim=(0, 5), xlabel="distance from the centre / radius of the hole", ylabel="stress / applied stress")

    chart("plate-with-hole-section", draw, 3.4, 3.2)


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
    curves = []
    for r in (0.7, 1.2, 1.8):
        peak = s(x=0 * h, z=0 * h, H=h, R=0 * h + r)["T"]
        curves.append((r, peak, h[np.argmin(peak)]))
        print(f"  R = {r}: best thickness {curves[-1][2]:.3f}, peak {peak.min():.4f}")
    gh, gr = np.meshgrid(np.linspace(0.1, 0.6, 160), np.linspace(0.4, 2, 160))
    every = s(x=0 * gh, z=0 * gh, H=gh, R=gr)["T"]
    lo, hi = every.min(), every.max()

    def draw(fig, c) -> None:
        a, b = panels(fig, shares=(1.1, 1))
        for (r, peak, best), color in zip(curves, c.series):
            a.plot(h, peak, color=color)
            a.annotate(f"R = {r}", (h[-1], peak[-1]), xytext=(6, 0), textcoords="offset points", va="center")
            a.plot(best, peak.min(), "o", color=color, markersize=9)
        a.set(xlabel="thickness of the plate, H", xlim=(0.1, 0.71), xticks=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6), title="Temperature under the chip")
        b.imshow(every, extent=(0.1, 0.6, 0.4, 2), origin="lower", aspect="auto", cmap=HEAT, interpolation="bicubic")
        b.contour(gh, gr, every, levels=12, colors="#ffffff70", linewidths=0.7)
        b.contour(gh, gr, np.gradient(every, gh[0], axis=1), levels=[0], colors="white", linewidths=2.4)
        b.text(0.235, 1.42, "best thickness", color="white", fontweight="semibold")
        b.set(xlabel="thickness H", ylabel="resistance of the cooler, R", title="The same polynomial for all designs")
        b.grid(False)

    chart("heat-spreader", draw, 3.7, 6.4)
    legend("heat-spreader", ("temperature under the chip, for all designs", HEAT, {(v - lo) / (hi - lo): f"{v:g}" for v in (1, 1.5, 2, 2.5)}))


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

    def draw(fig, c) -> None:
        ax = fig.subplots()
        ax.fill_between(a, ra, 4000, color=c.orange, alpha=0.13, linewidth=0)
        ax.plot(a, ra, color=c.blue)
        ax.plot(best.x, best.fun, "o", color=c.orange, markersize=9)
        ax.annotate(f"Ra = {best.fun:.3f}", (best.x, best.fun), xytext=(0, -18), textcoords="offset points", ha="center")
        ax.text(3.7, 3000, "the layer moves", ha="center")
        ax.text(6.4, 1500, "it stays at rest", ha="right")
        ax.set(xlim=(1.2, 6.5), ylim=(1300, 4000), xlabel="wave number of the rolls", ylabel="Rayleigh number Ra")

    chart("onset", draw, 3.5, 3.3)

    def rolls(fig, c) -> None:
        ax = fig.add_axes((0, 0, 1, 1))
        fig.set_layout_engine("none")
        ax.imshow(warm, extent=(0, x[-1], 0, 1), origin="lower", cmap=SIGNED, vmin=0, vmax=1, interpolation="bicubic", aspect="auto")
        ax.contour(gx, gz, stream, levels=np.linspace(-0.95, 0.95, 12), colors="#10182880", linewidths=1 if not narrow(fig) else 0.6, linestyles="solid")
        ax.set(xlim=(0, x[-1]), ylim=(0, 1))
        ax.axis("off")

    chart("onset-rolls", rolls, 8 / x[-1], 3.6 / x[-1])
    legend("onset-rolls", ("temperature", SIGNED, {0: "cold plate", 1: "warm plate"}))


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
    exact = [s(x=x, t=0 * x + t)["T"] for t in times]
    for k, t in enumerate(times):
        gap = np.max(np.abs(lines[:, k] - s(x=coarse, t=0 * coarse + t)["T"]))
        print(f"  t = {t}: ten segments differ by {gap:.2f} degrees")

    def draw(fig, c) -> None:
        ax = fig.subplots()
        shades = HEAT(np.linspace(0.88, 0.42, 5) if c.dark else np.linspace(0.74, 0.2, 5))
        for k, t in enumerate(times):
            ax.plot(x, exact[k], color=shades[k], label=f"t = {t:g}")
            ax.plot(coarse, lines[:, k], "o", color=shades[k], markersize=6.5)
        ax.set(xlim=(0, 1), ylim=(-3, 105), xlabel="position", ylabel="temperature")
        ax.legend(loc="upper right")

    chart("hot-and-cold", draw, 4.0, 3.8)


ALL = {f.__name__: f for f in (plate, spreader, onset, rod)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
