"""Problems in time as a chain of Taylor polynomials, each about a later moment than the one before.

One polynomial for all times needs a very high degree when a wave runs to and fro. As for ordinary differential
equations, the solution is therefore expanded again: its value at the end of one stretch of time, a polynomial in the
other coordinates, is the initial value of the next one.

Two chains of different degree run side by side. Each continues from its own values, so that their difference
contains everything that errors of early stretches do later on.
"""

from __future__ import annotations

import math
import time as clock
from collections.abc import Mapping
from copy import copy
from dataclasses import replace
from functools import partial
from itertools import pairwise

import numpy as np
import sympy as sp

from .ast_nodes import EquationSpec, ModelSpec
from .jets import Jet, max_orders
from .onset import Onset, diffusion
from .problem import Problem
from .results import PolynomialResult, SolveFailure, TaylorConfig
from .watch import note

DEGREES = {2: (14, 18), 3: (9, 11), 4: (5, 7)}
HIGHEST = {2: 34, 3: 15, 4: 9}  # beyond, rounding errors grow faster than the accuracy
COST = 2  # powers of time count twice, since a stretch can be short but the whole of space must be covered


def _value_at(fit, name: str, k: int, order: int, when: float) -> sp.Expr:
    """The unknown, or a derivative with respect to coordinate number k, at a moment: a polynomial in the others."""
    a, s = fit.ansatz, fit.ansatz.s
    if fit.extra.n:
        return _smooth(fit, name, k, order, when)
    rows = a.members(name)
    powers, c = a.exps[rows], fit.c[rows]
    tau, e = (when - s.centre[k]) / s.half[k], powers[:, k]
    factor = np.array([math.perm(int(n), order) for n in e], dtype=float)
    weight = np.where(e >= order, factor * tau ** np.maximum(e - order, 0), 0.0) / s.half[k] ** order
    rest = np.delete(powers, k, axis=1)
    found, place = np.unique(rest, axis=0, return_inverse=True)
    sums = np.zeros(len(found))
    np.add.at(sums, place.ravel(), weight * c)
    others = [m for m in range(len(s.names)) if m != k]
    scaled = [(s.symbols[m] - sp.Float(s.centre[m])) / sp.Float(s.half[m]) for m in others]
    return sp.Add(*[sp.Float(v) * sp.Mul(*[x ** int(p) for x, p in zip(scaled, q)]) for q, v in zip(found, sums) if v])


def _smooth(fit, name: str, k: int, order: int, when: float) -> sp.Expr:
    """The same where the solution also contains functions for contradicting start values, which are smooth by now."""
    s = fit.ansatz.s
    axes = s.space.field_axes(name)
    x = np.tile(s.centre, (HIGHEST[2] + 1, 1))
    nodes = np.cos(np.pi * (np.arange(len(x)) + 0.5) / len(x))
    x[:, 1 - k], x[:, k] = s.centre[1 - k] + s.half[1 - k] * nodes, when
    jet = Jet(name, tuple(order if m == k else 0 for m in range(2)), axes)
    values = fit.ansatz.jet_matrix(jet, x) @ fit.c + fit.extra.matrix(jet, x) @ fit.q
    powers = np.polynomial.chebyshev.cheb2poly(np.polynomial.chebyshev.chebfit(nodes, values, len(x) - 1))
    scaled = (s.symbols[1 - k] - sp.Float(s.centre[1 - k])) / sp.Float(s.half[1 - k])
    return sp.Add(*[sp.Float(v) * scaled**n for n, v in enumerate(powers) if v])


def _stretch(model: ModelSpec, problem: Problem, orders: dict[str, int], lo: float, hi: float, before) -> ModelSpec:
    """The same model between two moments, with the values at the end of the previous stretch as initial values."""
    out, axis = copy(model), problem.time
    out.domains = dict(model.domains)
    middle = sp.nsimplify(0.5 * (lo + hi), rational=True)
    out.domains[axis] = replace(model.domains[axis], start=lo, end=hi, center=middle)
    if before is None:
        return out
    fixed = {id(r.spec) for r in (*problem.initial, *problem.start_rows)}
    out.equations, out.boundary_equations, out.initial_equations, out.start_equations = (
        [e for e in group if id(e) not in fixed]
        for group in (model.equations, model.boundary_equations, model.initial_equations, model.start_equations)
    )
    t, moment, k = problem.space.axes[axis], sp.Float(lo), before.ansatz.s.names.index(axis)
    out.fields = dict(model.fields)
    for name, order in orders.items():
        decl = model.fields[name]
        axes = problem.space.field_axes(name)
        u = decl.symbol_or_func(*axes)
        for m in range(order):
            value = _value_at(before, name, k, m, lo)
            left = sp.Subs(sp.Derivative(u, (t, m)) if m else u, [t], [moment])
            out.initial_equations.append(EquationSpec(left, value, "initial", raw_text=f"{name} continues at {axis} = {lo:g}"))
    for name, decl in model.fields.items():
        if t in problem.space.field_axes(name):  # the tangent is a good start for Newton's method
            tangent = _value_at(before, name, k, 0, lo) + (t - moment) * _value_at(before, name, k, 1, lo)
            out.fields[name] = replace(decl, start=tangent)
    return out


class _Useless(Exception):
    """Shorter stretches no longer reduce the error; only a higher degree or tighter limits can."""


def march(
    model: ModelSpec, problem: Problem, cfg: TaylorConfig, deadline: float, size: dict[str, float] | None = None
) -> PolynomialResult | None:
    """Follow the solution in time; None if not a single chain was completed.

    Each stretch is made so short that both chains agree up to a share of the tolerance that grows with time.
    `size` holds the largest value of every unknown, as far as it is known already.
    """
    from .polynomial import _fit, _Setup, place_probes

    axis = problem.time
    domain = model.domains[axis]
    orders = {n: o for n, o in max_orders(problem.space, [r.expr for r in problem.interior], axis).items() if o}
    dims = len(model.domains)
    if dims not in DEGREES:
        return None
    start, total = domain.start, domain.end - domain.start
    size = {n: v for n, v in (size or {}).items() if np.isfinite(v)}

    def relative(gap: dict[str, float]) -> dict[str, float]:
        largest = max(size.values()) or 1.0
        return {n: g / (size[n] if size[n] > 1e-12 * largest else largest) for n, g in gap.items()}

    diffuses = dims == 2 and bool(diffusion(_Setup(model)))

    def stretch(lo: float, hi: float, degrees: tuple[int, ...], before: list, limit: float = deadline, onset: bool = False):
        """Both chains over one stretch, and the largest difference of every unknown."""
        fits = []
        for m, degree in enumerate(degrees):
            s = _Setup(_stretch(model, problem, orders, lo, hi, before[m]))
            if s.layers and (not onset or any(jumps for _, _, _, jumps, _ in s.layers.values())):
                raise _Useless
            s.layers, s.onset = {}, onset and before[m] is None
            s.cost[s.names.index(axis)] = COST if len(s.names) <= 3 else 1
            place_probes(s)
            fits.append(_fit(s, degree, cfg, None if before[m] is None else fits[0] if m else None, limit, plain=True))
        low, high = fits[0].at_probes(), fits[-1].at_probes()
        for n, v in high.items():
            size[n] = max(size.get(n, 0.0), float(np.max(np.abs(v))))
        gap = {n: max(float(np.max(np.abs(v - low[n]))), fits[-1].boundary) for n, v in high.items()}
        return fits, gap

    def chain(degrees: tuple[int, int], strict: float, onset: bool = False):
        before, fits, rough, marks, gaps = [None, None], [], [], [start], []
        length, carried, earlier, failed = total / 64, 0.0, np.inf, set()
        if onset:  # as long as possible: the longer the first stretch, the smoother is what the next one starts from
            length = min(total, Onset(_Setup(model), degrees[0]).reach())
        shortest = min(total / 4000, length / 16)
        shorter = False  # shorten the stretch or raise the degree? The two measures take turns.
        while marks[-1] < domain.end - 1e-9 * total:
            lo, left = marks[-1], domain.end - marks[-1]
            hi = domain.end if left < 1.01 * length else lo + (0.5 * left if left < 2 * length else length)
            allowed = strict * cfg.tol * max(0.1, (hi - lo) / total)
            try:
                now, gap = stretch(lo, hi, degrees, before, onset=onset)
                error = max(relative(gap).values())
            except SolveFailure:
                if clock.monotonic() > deadline:
                    raise
                error = np.inf
            if not np.isfinite(error):  # Newton's method starts too far away; a higher degree is no remedy
                if hi - lo < 1e-6 * total:
                    raise _Useless
                length, earlier = 0.25 * (hi - lo), np.inf
                continue
            added = error - carried
            if added > (0.2 if shorter else 0.5) * earlier:  # the last measure did not help much
                failed.add(shorter)
                shorter = not shorter
            if not shorter and degrees[1] + step > HIGHEST[dims]:
                failed.add(False)
                shorter = True
            stuck = failed == {True, False} or shorter and hi - lo < shortest
            if error <= cfg.tol and (added <= allowed or stuck):
                before, carried, failed = now, error, set()
                if np.isfinite(earlier):
                    shorter, earlier = not shorter, np.inf
                fits.append(now[1])
                rough.append(now[0])
                note(expansions=len(fits), degree=degrees[1], error=error)
                marks.append(hi)
                gaps.append(gap)
                expected = error + max(added, 0.0) * (domain.end - hi) / (hi - lo)
                if expected > cfg.tol and degrees[1] + step <= HIGHEST[dims]:  # it would become too large in the end
                    degrees = (degrees[0] + step, degrees[1] + step)
                length = (hi - lo) * (2.0 if added < 0.02 * allowed else 1.4 if added < 0.3 * allowed else 1.0)
                continue
            if stuck:
                raise _Useless
            earlier = added
            if shorter:
                length = 0.5 * (hi - lo)
            else:
                degrees = (degrees[0] + step, degrees[1] + step)
        errors = relative({n: max(g[n] for g in gaps) for n in gaps[0]})
        return max(errors.values()), (np.array(marks), fits, rough), errors, degrees

    if not size:  # a rough solution tells how large the unknowns become
        before = [None]
        try:
            limit = clock.monotonic() + 0.15 * (deadline - clock.monotonic())
            for lo, hi in pairwise(np.linspace(start, domain.end, 9)):
                before = stretch(float(lo), float(hi), DEGREES[dims][:1], before, limit)[0]
        except SolveFailure:
            size.clear()
        except _Useless:
            size.clear()
            if not diffuses:
                return None
    best, step = None, 8 // dims
    low, high = DEGREES[dims], (HIGHEST[dims] - step, HIGHEST[dims])
    tries = [(low, 1.0, False), (high, 0.2, False), (low, 1.0, True), (high, 0.2, True)]
    for degrees, strict, onset in tries if diffuses else tries[:2]:
        try:
            best = chain(degrees, strict, onset)
            break
        except _Useless:
            continue
        except SolveFailure:
            break
    if best is None:
        return None
    worst, (marks, fits, rough), errors, degrees = best

    def evaluate(points: Mapping[str, np.ndarray], fits=fits) -> dict[str, np.ndarray]:
        t = np.atleast_1d(np.asarray(points[axis], dtype=float))
        width = max(np.size(v) for v in points.values())
        t = np.broadcast_to(t, (width,))
        which = np.clip(np.searchsorted(marks, t, side="right") - 1, 0, len(fits) - 1)
        out = {n: np.empty(width) for n in fits[0].ansatz.s.fields}
        for k in np.unique(which):
            here = which == k
            part = {n: np.broadcast_to(np.asarray(v, dtype=float), (width,))[here] for n, v in points.items()}
            for n, v in fits[k].evaluate(part).items():
                out[n][here] = v
        return out

    warnings = list(problem.warnings)
    if worst > cfg.tol:
        warnings.append(f"Requested tolerance {cfg.tol:g} not reached; the estimated relative error is {worst:.1e}.")
    info = {"degree": degrees[1], "expansions": len(fits), "coefficients": sum(f.ansatz.n for f in fits)}
    info["boundary_error"] = max(f.boundary for f in fits)
    status = "converged" if worst <= cfg.tol else "not_converged"
    coarse = PolynomialResult(model, problem, "", partial(evaluate, fits=rough), {}, chain=rough, size=0.5 * degrees[1])
    return PolynomialResult(
        model, problem, status, evaluate, errors, info, warnings, chain=fits, size=float(degrees[1]), earlier=[coarse]
    )
