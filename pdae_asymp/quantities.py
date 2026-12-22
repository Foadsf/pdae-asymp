"""Quantities computed from a solution: integrals over faces and parts, smallest and largest values."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .jets import NotApplicable
from .polynomial import _boundary, _Equation, solve_polynomial
from .problem import _classify
from .results import PolynomialResult


def _fits(solution) -> list:
    """The polynomials of the solution: one set, or one for every stretch of time."""
    if not isinstance(solution.raw, PolynomialResult) and solution.model.domains:  # an exact series was found instead
        solution.raw = solve_polynomial(solution.model)
    raw = solution.raw
    fits = getattr(raw, "chain", None) or [f for f in (getattr(raw, "fit", None),) if f is not None]
    if not fits or solution.model.metadata.get("reader") is None:
        raise NotApplicable("Integrals and ranges are not available for this solution.")
    return fits


def _pieces(solution, text: str):
    """What `_prepare` returns for every stretch that the expression touches."""
    fits, out = _fits(solution), []
    for k, fit in enumerate(fits):
        found = _prepare(solution, fit, text)
        if len(fits) > 1:
            s, fixed = fit.ansatz.s, found[1].row.fixed
            time = solution.raw.problem.time
            i = s.names.index(time)
            if any(not s.lo[i] <= float(v) <= s.hi[i] or float(v) == s.hi[i] and k + 1 < len(fits) for v in fixed.get(time, [])):
                continue
        out.append(found)
    return out


def _prepare(solution, fit, text: str):
    """The expression as an equation of the part to which it belongs, and points with weights where it is wanted."""
    spec = solution.model.metadata["reader"](text)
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
    return float(sum(b.w @ _values(fit, eq, b.x, b.normals) for fit, eq, pieces in _pieces(solution, text) for b in pieces))


def extremes(solution, text: str) -> tuple[tuple[float, dict[str, float]], tuple[float, dict[str, float]]]:
    """Smallest and largest value of an expression, each with its place."""
    found = [_extremes(*piece) for piece in _pieces(solution, text)]
    return min((low for low, _ in found), key=lambda e: e[0]), max((high for _, high in found), key=lambda e: e[0])


def _extremes(fit, eq: _Equation, pieces: list) -> tuple[tuple[float, dict[str, float]], tuple[float, dict[str, float]]]:
    from scipy.optimize import minimize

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
    spread = float(np.nanmax(values) - np.nanmin(values))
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
            if found.fun < sign * value - 1e-11 * spread:  # rounding must not move an extreme away from its place
                value, at = sign * float(found.fun), found.x
        place = dict(zip(s.names, map(float, at)))
        out.append((value, place | {n: float(v[0]) for n, v in eq.row.fixed.items() if len(v) == 1}))
    return out[0], out[1]
