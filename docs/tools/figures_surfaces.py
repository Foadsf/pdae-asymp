"""Modes and functions as surfaces: the height is the value.

    python docs/tools/figures_surfaces.py            # everything
    python docs/tools/figures_surfaces.py drum       # only this: drum, guitar, family

Each function compares the solution with a known answer where there is one. The rules for pictures are in docs/ui/README.md.
"""

from __future__ import annotations

import sys

from coordinate_cases import elliptic_modes
from figures import DOCS, at, guitar_modes, outline
from figures_language import solved
import numpy as np
import sympy as sp
from studio import SIGNED, Stage, kept, legend, relief, rings, tube

BRASS = "#e2b27c"


def skins(stage: Stage, x: np.ndarray, y: np.ndarray, modes: np.ndarray, places, high: float, rim: float) -> None:
    """Skins stretched in a frame. The first row of the table is the middle, the last one the rim."""
    edge = np.column_stack([x[-1], y[-1], 0 * x[-1]])[:-1]
    for w, (left, back) in zip(modes, places):
        w = w / np.abs(w).max()
        stage.add(relief(x + left, y + back, high * w, SIGNED(0.5 + 0.5 * w)[..., :3]), "gloss", rough=0.3)
        stage.add(tube(edge + [left, back, 0], rim, BRASS, closed=True), "metal", rough=0.25)


def drum() -> None:
    mu, nu = np.meshgrid(np.linspace(0, 1, 121), np.linspace(0, 2 * np.pi, 481), indexing="ij")

    def values() -> dict:
        s = solved(DOCS / "elliptic_drum.pmo")
        print("  largest error of the eigenvalues", max(abs(np.real(v) - w) for v, w in zip(s.eigenvalues, elliptic_modes(6))))
        v = s(mu=mu.ravel(), nu=nu.ravel())
        return {"k2": np.real(s.eigenvalues[:6]), "w": np.array([np.real(v[f"u#{k + 1}"]).reshape(mu.shape) for k in range(6)])}

    v = kept("drum", values)
    print("  tones relative to the first:", " ".join(f"{t:.3f}" for t in np.sqrt(v["k2"] / v["k2"][0])))
    x, y = 1.5 * np.cosh(mu) * np.cos(nu), 1.5 * np.sinh(mu) * np.sin(nu)
    stage = Stage(eye=(0, -21, 17.5), at=(0, -0.15, 0), view=18.2, ground=-0.75)
    skins(stage, x, y, v["w"], [(5.3 * (k % 3 - 1), 2.35 - 4.7 * (k // 3)) for k in range(6)], 0.55, 0.075)
    stage.still("elliptic-drum", 1600, 800)
    legend("elliptic-drum", ("deflection", SIGNED, {0: "down", 0.5: "0", 1: "up"}))


def guitar() -> None:
    r = np.linspace(0, 1, 141)[:, None]

    def values() -> dict:
        s, part, names, found = guitar_modes()
        edge = rings(outline(part))[0]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([edge, edge[:1]]), axis=0), axis=1))]
        edge = np.column_stack([np.interp(np.linspace(0, length[-1], 721), length, np.r_[c, c[0]]) for c in edge.T])
        lo, hi = edge.min(0), edge.max(0)
        long = int(np.argmax(hi - lo))
        # the point from which the whole edge is seen, so that straight lines from there cover the skin once
        best = max((np.min(np.cross(edge[:-1] - c, np.diff(edge, axis=0)) / np.linalg.norm(np.diff(edge, axis=0), axis=1)), tuple(c))
                   for c in np.stack(np.meshgrid(*(np.linspace(a, b, 60) for a, b in zip(lo, hi))), -1).reshape(-1, 2))  # fmt: skip
        print(f"  the edge turns around the middle {best[1]} without going back: {best[0] > 0}")
        x, y = (c + r * (e - c) for c, e in zip(best[1], edge.T))
        out = at(s, x, y)
        return {"x": x, "y": y, "k2": np.array(found), "w": np.array([out[n].real for n in names]), "long": np.array(long), "ok": np.array(best[0] > 0)}

    v = kept("guitar_modes", values)
    assert v["ok"]
    print("  tones relative to the first:", " ".join(f"{t:.3f}" for t in np.sqrt(v["k2"] / v["k2"][0])))
    p = np.stack([v["x"], v["y"]])
    p = p - 0.5 * (p.min(axis=(1, 2)) + p.max(axis=(1, 2)))[:, None, None]
    x, y = (-p[1], p[0]) if int(v["long"]) == 0 else p
    wide, long = np.ptp(x), np.ptp(y)
    w = v["w"].copy()
    w[:, -1] = 0  # held at the rim
    stage = Stage(eye=(0, -4.7 * long, 3.9 * long), at=(0, -0.05 * long, 0), view=16.5, ground=-0.17 * long)
    skins(stage, x, y, w, [(1.25 * wide * (k % 3 - 1), (0.56 - 1.12 * (k // 3)) * long) for k in range(6)], 0.1 * long, 0.014 * long)
    stage.still("guitar-modes", 1600, 860)
    legend("guitar-modes", ("deflection", SIGNED, {0: "down", 0.5: "0", 1: "up"}))


def family() -> None:
    from pdae_asymp import AsymptoticPdeSolve

    x, y = sp.symbols("x y", real=True)
    u = sp.Function("u")(x, y)
    general = sp.expand(AsymptoticPdeSolve([sp.Eq(u.diff(x, 2) + u.diff(y, 2), 0)], [u], [x, y], (5, 5))[u])
    free = sorted(general.atoms(sp.Indexed), key=lambda a: (sum(a.indices), a.indices))
    print("  general solution:", general)
    members = [general.coeff(a) for a in free if sum(a.indices) >= 1][:8]
    print("  in the picture:", ", ".join(map(str, members)))
    gx, gy = np.meshgrid(np.linspace(-1, 1, 161), np.linspace(-1, 1, 161), indexing="ij")
    stage = Stage(eye=(-2.2, -15.5, 15.5), at=(0.12, -0.2, 0), view=16.6, ground=-0.7)
    for k, p in enumerate(members):
        assert sp.expand(p.diff(x, 2) + p.diff(y, 2)) == 0
        z = sp.lambdify((x, y), p)(gx, gy) * np.ones_like(gx)
        z = z / np.abs(z).max()
        left, back = 2.75 * (k % 4 - 1.5), 1.6 - 3.2 * (k // 4)
        stage.add(relief(gx + left, gy + back, 0.42 * z, SIGNED(0.5 + 0.5 * z)[..., :3]), "gloss", rough=0.16)
        edge = np.concatenate([np.stack([gx, gy, 0.42 * z], -1)[i] for i in (np.s_[:-1, 0], np.s_[-1, :-1], np.s_[:0:-1, -1], np.s_[0, :0:-1])])
        stage.add(tube(edge + [left, back, 0], 0.022, "#eef1f5", 14, closed=True), "satin")
    stage.still("family", 1600, 860)


ALL = {f.__name__: f for f in (drum, guitar, family)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
