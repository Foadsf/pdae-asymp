"""Optimal thickness of a sheet that is held on the left and loaded in the middle of its right edge.

    python docs/tools/topology.py          # all steps, about ten minutes; writes topology_results.json and the last model

The thickness h(x, y) is one series of Chebyshev polynomials, like the displacements that the solver finds for it. In
every step the solver gives the displacements, and the sheet gets thicker where the strain energy per volume is above
average and thinner where it is below (the optimality criterion of Prager and Taylor, 1968). The volume stays the same.
For a sheet this problem has one optimum only (Rossow and Taylor, 1973): there, wherever the thickness is between its
bounds, the energy per volume has the same value everywhere.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import checkout  # noqa: F401
import flat_step
import numpy as np
from numpy.polynomial import chebyshev
from pdae_asymp import TaylorConfig, parse_modelica_file, solve

HERE = Path(__file__).parent
DOCS = HERE.parent / "modules/ROOT/attachments"
NX, NY, POINTS = 16, 12, 96  # degrees of the thickness; points for the integrals
THIN, MEAN = 0.08, 0.38  # smallest and mean thickness / largest thickness
MODEL = """model {name} "A sheet held on the left and loaded on the right; displacement * Young's modulus * largest thickness / load"
  parameter Real nu = 0.3;
  domain geometry P = transclude("sheet.step", coords=(x, y));
  field Real u(P), v(P);
  field Real h(P) = {h} "thickness / largest thickness";
  // forces per length in the plane of the sheet
  field Real nx(P) = h*(pder(u,x) + nu*pder(v,y))/(1 - nu^2);
  field Real ny(P) = h*(pder(v,y) + nu*pder(u,x))/(1 - nu^2);
  field Real nxy(P) = h*(pder(u,y) + pder(v,x))/(2*(1 + nu));
equation
  pder(nx,x) + pder(nxy,y) = 0;
  pder(nxy,x) + pder(ny,y) = 0;
boundary algorithm
  on(P.held): u := 0;     on(P.held): v := 0;
  on(P.loaded): nx := 0;  on(P.loaded): nxy := -exp(-80*y^2)/0.19816636;  // the total load is 1
  on(P.bottom): ny := 0;  on(P.bottom): nxy := 0;
  on(P.top): ny := 0;     on(P.top): nxy := 0;
end {name};
"""

angle = (np.arange(POINTS) + 0.5) * np.pi / POINTS
line = -np.cos(angle)
# Fejer's weights for the mean over a line; the projection onto the polynomials has the weights of Gauss and Chebyshev
even = np.arange(1, POINTS // 2)
weights = np.array([1 - np.sum(2 / (4 * even**2 - 1) * np.cos(2 * even * a)) - np.cos(POINTS * a) / (POINTS**2 - 1) for a in angle]) / POINTS
X, Y = np.meshgrid(line, line, indexing="ij")  # Y is twice the height
W = np.outer(weights, weights)


def smoother(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Values of the polynomials, and the projection onto them. Jackson's factors keep the result within its bounds."""
    k = np.arange(n + 1)
    values = chebyshev.chebvander(line, n)
    factors = ((n + 2 - k) * np.cos(np.pi * k / (n + 2)) + np.sin(np.pi * k / (n + 2)) / np.tan(np.pi / (n + 2))) / (n + 2)
    return values, (factors * np.where(k, 2, 1) / POINTS)[:, None] * values.T


(VX, PX), (VY, PY) = smoother(NX), smoother(NY)


def text(c: np.ndarray) -> str:
    """The series written with powers."""
    rows = np.zeros((NX + 1, NY + 1))
    for i, j in np.ndindex(*c.shape):
        a, b = chebyshev.cheb2poly([0] * i + [1]), chebyshev.cheb2poly([0] * j + [1])
        rows[: len(a), : len(b)] += c[i, j] * np.outer(a, b)
    lines = ["(" + " + ".join(f"({rows[i, j]:.12g})*(2*y)^{j}" for j in range(0, NY + 1, 2)) + f")*x^{i}" for i in range(NX + 1)]
    return "\n    + ".join(lines)


def solution(c: np.ndarray, path: Path):
    path.write_text(MODEL.format(name="OptimalSheet", h=text(c)), encoding="utf-8", newline="\n")
    return solve(parse_modelica_file(path), "polynomial", taylor=TaylorConfig(tol=1e-2, max_seconds=120))


def step(design: np.ndarray, path: Path) -> tuple:
    c = PX @ design @ PY.T
    c[:, 1::2] = 0  # above and below the middle alike
    s = solution(c, path)
    at = {"x": X.ravel(), "y": Y.ravel() / 2}
    a, b, g = (s.evaluate(e, **at).reshape(X.shape) for e in ("pder(u,x)", "pder(v,y)", "pder(u,y) + pder(v,x)"))
    energy = (a * a + b * b + 0.6 * a * b) / (1 - 0.09) + g * g / 2.6  # twice the strain energy per volume
    work = -float(weights @ (np.exp(-20 * line**2) / 0.19816636 * s.evaluate("v", x=0 * line + 1, y=line / 2)))
    thickness = VX @ c @ VY.T
    return c, thickness, energy, work, 2 * float((thickness * energy * W).sum()), s


def main() -> None:
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    flat_step.write("sheet", (-1, -0.5), [("bottom", (1, -0.5)), ("loaded", (1, 0.5)), ("top", (-1, 0.5)), ("held", (-1, -0.5))])
    design, out = np.full_like(X, MEAN), []
    volume = lambda d: float((VX @ (PX @ d @ PY.T) @ VY.T * W).sum())  # noqa: E731
    for n in range(steps + 1):
        start = time.time()
        c, thickness, energy, work, stored, s = step(design, DOCS / "optimal_sheet.pmo")
        # The change of the work with the design contains the smoothing, once on the way there and once back.
        gain = (PX.T @ (VX.T @ (energy * W) @ VY) @ PY) / (PX.T @ (VX.T @ W @ VY) @ PY)
        free = (design > 1.05 * THIN) & (design < 0.98)
        mean = (gain * W)[free].sum() / W[free].sum()
        uneven = float(np.sqrt(((gain / mean - 1) ** 2 * W)[free].sum() / W[free].sum()))
        out.append({"work": work, "stored": stored, "error": s.estimated_error, "status": s.status, "uneven": uneven, "h": np.round(c, 7).tolist()})
        print(f"{n:3d} work {work:.4f}, energy {stored:.4f}, {s.status} {s.estimated_error:.1e}, degree {s.raw.info.get('degree')}, "
              f"thickness {thickness.min():.3f}...{thickness.max():.3f}, energy per volume uneven by {100 * uneven:.0f} %, {time.time() - start:.0f} s", flush=True)  # fmt: skip
        (HERE / "topology_results.json").write_text(json.dumps({"steps": out}) + "\n", encoding="utf-8", newline="\n")
        low, high = 1e-9, 1e9
        for _ in range(100):
            level = np.sqrt(low * high)
            new = np.clip(design * np.sqrt(np.maximum(gain, 0) / level), np.maximum(design - 0.12, THIN), np.minimum(design + 0.12, 1))
            low, high = (level, high) if volume(new) > MEAN else (low, level)
        design = (new + new[:, ::-1]) / 2


if __name__ == "__main__":
    main()
