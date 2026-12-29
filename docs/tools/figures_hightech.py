"""Films about problems of high-tech industry: ions between rods, a wafer, a spindle in oil.

    python docs/tools/figures_hightech.py                # everything
    python docs/tools/figures_hightech.py filter wafer   # only these

Each function compares the solution with a known answer before it draws. The rules for pictures are in docs/ui/README.md.
"""

from __future__ import annotations

import sys

from figures import DOCS
from figures_language import solved
import numpy as np
from pdae_asymp import TaylorConfig, parse_modelica_file, solve
from scipy.optimize import brentq
from scipy.special import iv, jv
from studio import HEAT, SIGNED, Lamp, Stage, ball, film, kept, legend, relief, there_and_back, tube


def filter() -> None:
    """Ions enter once in every period of the voltage. All that enter at the same phase follow the same path."""
    end, count = 120.0, 6

    def values() -> dict:
        from scipy.integrate import solve_ivp

        t, out = np.linspace(0, end, 4801), []
        for k in range(count):
            phase = 2 * np.pi * k / count
            s = solve(parse_modelica_file(DOCS / "mass_filter.pmo", param_overrides={"s": phase}), taylor=TaylorConfig())
            v = s(time=t)
            out.append([v[n] for n in "xyXY"])
            if k == 0:  # compared with another method, for the ion that passes

                def force(u, w, g=(-1, 1)):
                    f = 0.2333 - 1.4 * np.cos(2 * u)
                    return [w[1], g[0] * f * w[0], w[3], g[1] * f * w[2]]

                other = solve_ivp(force, (0, end), [0.08, 0, 0.08, 0], t_eval=t, rtol=1e-12, atol=1e-14, method="DOP853").y
                print(f"  {s.status}; difference from a Runge-Kutta solution {max(np.abs(v['x'] - other[0]).max(), np.abs(v['y'] - other[2]).max()):.1e}")
        return {"t": t, "p": np.array(out)}

    v = kept("mass_filter", values)
    t, paths = v["t"], v["p"]
    print("  widest path of the light ion:", " ".join(f"{np.abs(p[:2]).max():.2f}" for p in paths))
    shown = 60.0  # the picture ends here
    length, rod, turn = 13.0, 1.1468, np.pi / 4
    c, s = np.cos(turn), np.sin(turn)

    def place(x, y, u):  # the rods stand on the x and y axes; the scene looks along the gap between two of them
        return np.column_stack([length * (u / shown - 0.5), c * x - s * y, s * x + c * y])

    stage = Stage(eye=(-9.5, -15.5, 5.6), at=(-0.35, 0, -0.35), view=31, ground=-3.1, mirror=0.0, bloom=0.5)
    bodies = []
    for a in range(4):
        u, w = (1 + rod) * np.cos(a * np.pi / 2), (1 + rod) * np.sin(a * np.pi / 2)
        ends = place(np.full(2, u), np.full(2, w), np.array([0, shown]))
        line = np.linspace(ends[0], ends[1], 60)
        angle = np.linspace(0, 2 * np.pi, 121)
        shell = tube(line, rod, "#e9c27a", 180)
        if ends[0, 1] < 0:
            for e in ends:
                bodies.append((tube(np.column_stack([0 * angle + e[0], e[1] + rod * np.cos(angle), e[2] + rod * np.sin(angle)])[:-1], 0.035, "#e9c27a", closed=True), "metal", {}))
        else:
            r = np.linspace(0, rod, 6)[:, None]
            cap = relief(0 * r * angle + ends[0, 0], ends[0, 1] + r * np.cos(angle), ends[0, 2] + r * np.sin(angle), "#e9c27a")
            bodies += [(shell, "polished", {"rough": 0.16}), (cap, "metal", {})]
    threads, beads = [], []
    t, streams = t[t <= shown], ((0, 1.0), (3, 1.0), (0, -0.7), (3, -1.6))  # moment of entry, size of the start; the equations are linear
    for k, scale in streams:
        p = paths[k][:, : len(t)]
        for x, y, tint, glow in ((p[0], p[1], "#4fc3ff", 1.0), (p[2], p[3], "#ff8a3d", 1.3)):
            x, y = scale * x, scale * y
            hits = np.flatnonzero(np.maximum(np.abs(x), np.abs(y)) > 0.97)
            stop = hits[0] if len(hits) else len(t)
            line = place(x, y, t)[:stop]
            shape = tube(line[::3], 0.018, tint, 12)
            shape.glow = np.full(len(shape.points), 0.4 * glow)
            threads.append(shape)
            beads.append((line, stop, tint, glow, k * np.pi / count))
    frames = 48
    step = t[1]

    def frame(k: int) -> np.ndarray:
        stage.clear()
        for body, look, changes in bodies:
            stage.add(body, look, **changes)
        stage.add(threads, "dull")
        for line, stop, tint, glow, start in beads:
            for u in np.arange(start + np.pi * k / frames, stop * step, np.pi):
                i = min(int(u / step), stop - 1)
                bead = ball(line[i], 0.095, tint, 18)
                bead.glow = np.full(len(bead.points), 1.7 * glow)
                stage.add(bead, "dull")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("mass-filter", frame, frames)


def free_disk(n: int, nu: float, lo: float, hi: float) -> float:
    """Frequency of a free round plate with n nodal diameters: Kirchhoff's equation for its edge."""

    def edge(k: float) -> float:
        def parts(f, df, sign):  # value, slope and laplacian of a wave at the edge
            w, dw, lap = f, k * df, -sign * k * k * f
            return lap - (1 - nu) * (dw - n * n * w), -sign * k * k * k * df - (1 - nu) * n * n * (dw - w)

        j = parts(jv(n, k), 0.5 * (jv(n - 1, k) - jv(n + 1, k)), 1)
        i = parts(iv(n, k), 0.5 * (iv(n - 1, k) + iv(n + 1, k)), -1)
        return j[0] * i[1] - i[0] * j[1]

    return brentq(edge, np.sqrt(lo), np.sqrt(hi)) ** 2


def wafer() -> None:
    r, phi = np.meshgrid(np.linspace(0, 1, 161), np.linspace(0, 2 * np.pi, 481), indexing="ij")

    def values() -> dict:
        s = solved(DOCS / "wafer_modes.pmo", basis={"phi": "fourier"}, n_eigenvalues=8, tol=1e-5)
        found = np.real(s.eigenvalues)
        v = s(r=r.ravel(), phi=phi.ravel())
        keep = [k for k in range(len(found)) if found[k] > 1]
        return {"tones": np.sqrt(found[keep]), "w": np.array([np.real(v[f"w#{k + 1}"]).reshape(r.shape) for k in keep])}

    v = kept("wafer", values)
    tones, w = v["tones"], v["w"]
    exact = [free_disk(2, 0.28, 4, 7), free_disk(0, 0.28, 7.5, 10), free_disk(3, 0.28, 11, 14)]
    chosen = [int(np.argmin(np.abs(tones - e))) for e in exact]
    print("  tones", " ".join(f"{tones[k]:.5f}" for k in chosen), " exact", " ".join(f"{e:.5f}" for e in exact))
    hertz = np.sqrt(130e9 * 775e-6**2 / (12 * (1 - 0.28**2) * 2329)) / (2 * np.pi * 0.15**2)
    print("  300 mm wafer, 775 micrometres, E = 130 GPa:", " ".join(f"{hertz * tones[k]:.0f} Hz" for k in chosen))
    x, y = r * np.cos(phi), r * np.sin(phi)
    spots = ((-1.13, 0.82), (1.13, 0.82), (0, -1.14))
    # The lamps are much longer than the wafers are wide, so that a reflected line ends only at an edge.
    tints = ("#ffc890", "#ffdcb4", "#fff1de", "#f4f6ff", "#d6e5ff", "#b5d2ff")
    stage = Stage(eye=(0, -8.4, 5.6), at=(0, -0.22, -0.12), view=17.4, ground=-0.62, mirror=0.5, lamps=[
        *(Lamp((0, 7.0, 2.2 + 1.35 * k), 90, 0.38, 0.8, tint) for k, tint in enumerate(tints)),
        Lamp((-6, -4, 7), 4, 4, 0.55, "#eef3ff")], sky=("#0c1018", "#3b4a66"))  # fmt: skip
    frames = 120

    def frame(k: int) -> np.ndarray:
        stage.clear()
        for (left, back), mode, swings in zip(spots, chosen, (3, 5, 7)):  # 1 : 1.67 : 2.33, the tones are 1 : 1.65 : 2.32
            now = w[mode] / np.abs(w[mode]).max() * np.cos(2 * np.pi * swings * k / frames)
            tint = 0.35 * np.array([0.80, 0.84, 0.90]) + 0.65 * SIGNED(0.5 + 0.5 * now)[..., :3]
            stage.add(relief(x + left, y + back, 0.15 * now, tint), "polished", rough=0.07)
            edge = relief(np.stack([x[-1], x[-1]]) + left, np.stack([y[-1], y[-1]]) + back, np.stack([0.15 * now[-1] - 0.022, 0.15 * now[-1]]), "#aeb6c4")
            stage.add(edge, "metal")
        return stage.on_stage(1280, 800, samples=8, over=2)

    film("wafer-modes", there_and_back(frame, frames), frames)
    legend("wafer-modes", ("up or down", SIGNED, {0: "down", 0.5: "0", 1: "up"}))


def bearing() -> None:
    """Pressure of the oil around a spindle, drawn as distance from it. Where it would be negative the film tears."""
    phi, z = np.meshgrid(np.linspace(0, 2 * np.pi, 721), np.linspace(0, 1, 81), indexing="ij")
    e = 0.6

    def values() -> dict:
        s = solved(DOCS / "journal_bearing.pmo", basis={"phi": "fourier"}, tol=1e-6)
        narrow = solved(DOCS / "journal_bearing.pmo", params={"w": 0.02}, basis={"phi": "fourier"}, tol=1e-6)
        p = narrow(phi=phi.ravel(), z=z.ravel())["p"].reshape(phi.shape)
        exact = 0.5 * 0.02**2 * e * np.sin(phi) * (1 - z**2) / (1 + e * np.cos(phi)) ** 3
        print(f"  a very narrow bearing: {100 * np.abs(p - exact).max() / exact.max():.2f} % from the formula of Ocvirk")
        return {"p": s(phi=phi.ravel(), z=z.ravel())["p"].reshape(phi.shape)}

    p = kept("bearing", values)["p"]
    top = p.max()
    print(f"  highest pressure {top:.5f} at {np.degrees(phi[np.unravel_index(p.argmax(), p.shape)]):.1f} degrees behind the widest gap")
    whole = np.concatenate([p[:, :0:-1], p], axis=1)
    along = np.concatenate([-z[:, :0:-1], z], axis=1) * 0.5
    angle = np.repeat(phi[:, :1], along.shape[1], 1) + np.radians(-35)
    high = 1.012 + 0.75 * np.maximum(whole, 0) / top
    stage = Stage(eye=(-3.6, -5.6, 2.3), at=(0.0, 0, 0.16), view=29, ground=-1.45, mirror=0.5)
    shell = relief(along, high * np.cos(angle), high * np.sin(angle), HEAT(0.12 + 0.88 * np.clip(whole / top, 0, 1)))
    shell.normals = -shell.normals
    line, turn = np.linspace(-1.9, 1.9, 381), np.linspace(0, 2 * np.pi, 721)
    a, b = np.meshgrid(line, turn, indexing="ij")
    frames, done = 120, {}

    def frame(k: int) -> np.ndarray:
        k = k % (frames // 6)  # the six marks look alike
        if k in done:
            return done[k]
        marks = 1 - 0.55 * np.exp(-(((np.mod(b - 2 * np.pi * k / frames, 2 * np.pi / 6) - np.pi / 6) / 0.018) ** 2)) * (np.abs(a) > 0.62)
        steel = np.array([0.80, 0.83, 0.88]) * marks[..., None]
        stage.clear().add(relief(a, np.cos(b), np.sin(b), steel), "polished", rough=0.17)
        for x in (-1.9, 1.9):
            r = np.array([[0.0], [1.0]])
            face = relief(0 * r * turn + x, r * np.cos(turn), r * np.sin(turn), "#c3c9d2")
            face.normals = np.tile([np.sign(x), 0.0, 0.0], (len(face.points), 1))
            stage.add(face, "metal", rough=0.3)
        stage.add(shell, "gloss", rough=0.14)
        done[k] = stage.on_stage(1280, 800, samples=4, over=2)
        return done[k]

    film("journal-bearing", frame, frames)
    legend("journal-bearing", ("pressure / highest pressure", HEAT, {0.12: "0", 0.56: "0.5", 1: "1"}))


def coil() -> None:
    """Water in a coiled copper tube, cut open. The velocity along the tube stands out of the cut, coloured by temperature."""
    r, phi = np.meshgrid(np.linspace(0, 1, 121), np.linspace(0, 2 * np.pi, 361), indexing="ij")

    def values() -> dict:
        def flow(d: float, tol: float) -> tuple[dict, float, float]:
            s = solved(DOCS / "coiled_tube.pmo", params={"D": d}, basis={"phi": "fourier"}, tol=tol)
            nodes, weights = np.polynomial.legendre.leggauss(60)
            q, a = np.meshgrid((1 + nodes) / 2, np.arange(96) * np.pi / 48, indexing="ij")
            v, part = s(r=q.ravel(), phi=a.ravel()), np.repeat((weights * (1 + nodes) / 2)[:, None], 96, 1).ravel() / 96
            mean = part @ v["w"]
            return s(r=r.ravel(), phi=phi.ravel()), mean / (d / 8), mean**2 / (part @ (v["w"] * v["T"]))

        _, much, heat = flow(80, 1e-5)
        k = (80 * 80 / 16 / 576) ** 2
        print(f"  D = 80: flow {much:.5f} of that in a straight tube, Dean's series {1 - 0.03058 * k + 0.01195 * k * k:.5f}")
        v, much, heat = flow(500, 1e-3)
        print(f"  D = 500: flow {much:.4f} of that in a straight tube, Nusselt number {heat:.3f} instead of {48 / 11:.3f}")
        return {k: v[k].reshape(r.shape) for k in ("w", "psi", "T")}

    v = kept("coiled_tube", values)
    x, y = r * np.cos(phi), r * np.sin(phi)
    fast, warm = v["w"] / v["w"].max(), 1 - v["T"] / v["T"].max()
    # where the water goes across the tube: closed lines, each with dots at equal times
    from scipy.interpolate import RectBivariateSpline

    dr = np.gradient(v["psi"], r[:, 0], axis=0)
    dp = np.gradient(v["psi"], phi[0], axis=1)
    slope_r, slope_p, out = (RectBivariateSpline(r[:, 0], phi[0], q) for q in (dr, dp, fast))

    def speed(p: np.ndarray) -> np.ndarray:
        q, a = np.hypot(*p.T), np.mod(np.arctan2(p[:, 1], p[:, 0]), 2 * np.pi)
        across, around = slope_p.ev(q, a) / np.maximum(q, 1e-9), -slope_r.ev(q, a)
        return np.column_stack([across * np.cos(a) - around * np.sin(a), across * np.sin(a) + around * np.cos(a)])

    top = np.unravel_index(np.argmax(v["psi"]), v["psi"].shape)
    eye = np.array([x[top], y[top]])
    loops = []
    for share in (0.22, 0.42, 0.62, 0.80, 0.93):
        p, path, dt = (eye + share * (eye / np.hypot(*eye) * 1.0 - eye))[None], [], 2e-4
        start = p.copy()
        for n in range(60000):
            path.append(p[0])
            a = speed(p)
            b = speed(p + dt / 2 * a)
            p = p + dt * b
            if n > 200 and np.hypot(*(p - start)[0]) < 1.5 * dt * np.hypot(*a[0]) + 1e-6:
                break
        path = np.array(path)
        loops += [path, path * (1, -1)]
    big, wall, step, high = 7.2, 1.2, 2.75, 0.8  # radius of the coil, outer radius of the tube, rise per turn, height of the bulge

    def face(u, w, h):  # the cut stands at the side of the coil and looks towards the viewer
        return big + u, -h, w

    stage = Stage(eye=(9.0, -10.4, 2.7), at=(5.9, -0.3, -0.45), view=26, ground=-9.6, bloom=0.2)
    copper = "#e09a6c"
    turn = np.linspace(0, 2 * np.pi * 3.2, 900)
    middle = np.column_stack([big * np.cos(turn), big * np.sin(turn), -step * turn / (2 * np.pi)])
    skin = tube(middle, wall, copper, 72)
    ring = np.linspace(1.0, wall, 3)[:, None]
    cut = relief(*face(ring * np.cos(phi[0]), ring * np.sin(phi[0]), 0 * ring * phi[0]), "#f0b48c", normals=np.array([0.0, -1.0, 0.0]))
    bulge = relief(*face(x, y, high * fast), HEAT(0.04 + 0.92 * warm))
    if bulge.normals[bulge.points[:, 1].argmin()][1] > 0:
        bulge.normals = -bulge.normals

    def lift(p: np.ndarray, by: float) -> np.ndarray:
        return np.column_stack(face(p[:, 0], p[:, 1], high * out.ev(np.hypot(*p.T), np.mod(np.arctan2(p[:, 1], p[:, 0]), 2 * np.pi)) + by))

    threads = [tube(lift(p[:: max(len(p) // 260, 1)], 0.004), 0.006, "#ffffff", 8, closed=True) for p in loops]
    frames, gap = 60, 0.034  # time between two dots of a line

    def frame(k: int) -> np.ndarray:
        stage.clear().add(skin, "polished", rough=0.17).add(cut, "metal", rough=0.3).add(bulge, "satin", rough=0.22).add(threads, "dull")
        for p in loops:
            count = max(round(len(p) * 2e-4 / gap), 2)
            for m in range(count):
                i = int((m + k / frames) / count * len(p)) % len(p)
                bead = ball(lift(p[i : i + 1], 0.02)[0], 0.027, "#ffffff", 14)
                bead.glow = np.full(len(bead.points), 0.35)
                stage.add(bead, "dull")
        return stage.on_stage(1280, 800, samples=4, over=2)

    film("coiled-tube", frame, frames)
    legend("coiled-tube", ("temperature", HEAT, {0.04: "coldest water", 0.96: "wall"}))

ALL = {f.__name__: f for f in (filter, wafer, bearing, coil)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
