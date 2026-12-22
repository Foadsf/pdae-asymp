"""Quantities computed from a solution: integrals over faces and parts, smallest and largest values."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .jets import NotApplicable
from .polynomial import _boundary, _Equation, solve_polynomial
from .problem import _classify
from .results import PolynomialResult


def _prepare(solution, text: str):
    """The expression as an equation of the part to which it belongs, and points with weights where it is wanted."""
    if not isinstance(solution.raw, PolynomialResult) and solution.model.domains:  # an exact series was found instead
        solution.raw = solve_polynomial(solution.model)
    fit = getattr(solution.raw, "fit", None)
    reader = solution.model.metadata.get("reader")
    if fit is None or reader is None:
        raise NotApplicable("Integrals and ranges need a solution that is one polynomial per unknown.")
    spec = reader(text)
    whole = fit.ansatz.s
    row = _classify(whole.space, spec)
    home = whole
    if whole.parts:
        fields = {j.field for _, j in whole.space.jets_in(row.expr)}
        name = spec.manifold_ref.geometry_name if spec.manifold_ref else None
        home = next((p for p in whole.parts if (p.gdecl.name == name if name else fields <= set(p.fields))), None)
        if home is None:
            raise NotApplicable(f"{text!r} mixes unknowns of different parts.")
        row = _classify(home.space, spec)
    if spec.manifold_ref is None:  # without a face the quantity belongs to the whole domain
        row.free = frozenset(whole.names) - set(row.fixed)
    eq = _Equation(home, row)
    shared = ("geometry", "names", "clock", "lo", "hi", "centre", "half", "holes", "layers")
    place = SimpleNamespace(**{k: getattr(home, k) for k in shared})
    place.parts, place.conditions, place.poles, place.moment = [], [eq], home.poles, home.moment
    return fit, eq, _boundary(place, max(fit.ansatz.degree, 20))


def _values(fit, eq: _Equation, x: np.ndarray, normals: np.ndarray) -> np.ndarray:
    out = np.empty(len(x))
    for start in range(0, len(x), 3000):
        part = slice(start, start + 3000)
        jets = []
        for jet in eq.jets.values():
            value = fit.ansatz.jet_matrix(jet, x[part]) @ fit.c
            jets.append(value + fit.extra.matrix(jet, x[part]) @ fit.q if fit.extra.n else value)
        out[part] = eq.at(x[part], normals[part], jets)[0]
    return out


def integral(solution, text: str) -> float:
    """Integral of an expression, such as "on(Plate.hole): pder(T, n)" or "0.5*(u^2 + v^2)"."""
    fit, eq, pieces = _prepare(solution, text)
    return float(sum(b.w @ _values(fit, eq, b.x, b.normals) for b in pieces))


def extremes(solution, text: str) -> tuple[tuple[float, dict[str, float]], tuple[float, dict[str, float]]]:
    """Smallest and largest value of an expression, each with its place."""
    from scipy.optimize import minimize

    fit, eq, pieces = _prepare(solution, text)
    s = fit.ansatz.s
    home = next((p for p in s.parts if any(e in p.fields for e in {j.field for j in eq.jets.values()})), s)
    surface = eq.spec.manifold_ref is not None
    x, normals = np.vstack([b.x for b in pieces]), np.vstack([b.normals for b in pieces])
    if not surface:  # the outline as well, where extremes often are
        from .polynomial import _patch_quadrature

        ks = [s.names.index(c) for c in home.geometry.coord_names] if home.geometry and home.clock is None else []
        if len(ks) == len(s.names):
            for patch in home.geometry.patches:
                more = _patch_quadrature(home.geometry, patch, 40)[0]
                x, normals = np.vstack([x, more]), np.vstack([normals, np.zeros((len(more), 3))])
        elif not ks:
            corners = np.array(np.meshgrid(*([a, 0.5 * (a + b), b] for a, b in zip(s.lo, s.hi)))).reshape(len(s.names), -1).T
            x, normals = np.vstack([x, corners]), np.vstack([normals, np.zeros((len(corners), 3))])
    values = _values(fit, eq, x, normals)
    out = []
    for sign in (1.0, -1.0):
        best = int(np.nanargmin(sign * values))
        value, at = float(values[best]), x[best]
        if not surface:

            def cost(z: np.ndarray, sign: float = sign) -> float:
                if np.any(z < home.lo) or np.any(z > home.hi):
                    return np.inf
                if home.geometry:
                    ks = [s.names.index(c) for c in home.geometry.coord_names]
                    if not home.geometry.contains_points(z[None, ks], tol=0.0)[0]:
                        return np.inf
                return sign * float(_values(fit, eq, z[None, :], np.zeros((1, 3)))[0])

            step = 0.02 * home.half
            simplex = np.vstack([at, at + np.diag(np.where(at + step < home.hi, step, -step))])
            found = minimize(cost, at, method="Nelder-Mead", options={"initial_simplex": simplex, "xatol": 1e-9, "fatol": 1e-13})
            if found.fun < sign * value:
                value, at = sign * float(found.fun), found.x
        out.append((value, dict(zip(s.names, map(float, at)))))
    return out[0], out[1]
