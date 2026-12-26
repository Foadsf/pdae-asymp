"""Removal of trivial equations such as `a = b`, `a + b = 0`, `v = R*i` and `p = 3`.

Connections between components produce many of them. Each one expresses an unknown by another, so that it need not be
solved for: a circuit with fifteen stages shrinks from about 180 unknowns to 30.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from dataclasses import replace

import numpy as np
import sympy as sp
from sympy.core.function import AppliedUndef

from .ast_nodes import ModelSpec
from .results import PolynomialResult


def without_aliases(model: ModelSpec) -> tuple[ModelSpec, dict[str, sp.Expr]]:
    """The smaller model, and every removed unknown in terms of one that remains (or as a number)."""
    calls = {
        d.symbol_or_func(*(model.domains[a].symbol for a in d.domain_args)): n
        for n, d in model.fields.items()
        if d.domain_args and not d.is_eigenvalue
    }
    kept = {n for e in model.events for n in e.values}
    known: dict[sp.Expr, sp.Expr] = {}
    equations, starts = [], {n: d.start for n, d in model.fields.items()}
    for eq in model.equations:
        found = _solved_for(eq.residual.xreplace(known), calls, kept) if eq.manifold_ref is None else None
        if found is None or len(known) == len(calls) - 1:
            equations.append(eq)
            continue
        old, new = found
        known = {k: v.xreplace({old: new}) for k, v in known.items()} | {old: new}
        for other in new.atoms(AppliedUndef):  # a start value is worth keeping as a guess
            if starts[calls[other]] is None and starts[calls[old]] is not None:
                slope = new.coeff(other)
                starts[calls[other]] = (starts[calls[old]] - (new - slope * other)) / slope
    if not known:
        return model, {}

    def reduced(eq):
        return replace(eq, lhs=eq.lhs.xreplace(known), rhs=eq.rhs.xreplace(known))

    out = copy(model)
    gone = {calls[k] for k in known}
    out.fields = {n: replace(d, start=starts[n]) for n, d in model.fields.items() if n not in gone}
    out.equations = [reduced(e) for e in equations]
    out.initial_equations = [reduced(e) for e in model.initial_equations]
    out.boundary_equations = [reduced(e) for e in model.boundary_equations]
    out.start_equations = [reduced(e) for e in model.start_equations]
    names = {sp.Symbol(f"pre({calls[k]})", real=True): v for k, v in known.items()}
    if any(v.free_symbols & set(names) for e in model.events for v in e.values.values()):
        return model, {}  # pre(...) of a removed variable
    out.events = []
    for e in model.events:
        values = {n: v.xreplace(known) for n, v in e.values.items()}
        out.events.append(replace(e, conditions=tuple(c.xreplace(known) for c in e.conditions), values=values))
    return out, {calls[k]: v for k, v in known.items()}


def _solved_for(residual: sp.Expr, calls: Mapping[sp.Expr, str], kept: set[str]) -> tuple[sp.Expr, sp.Expr] | None:
    """`(u, expression)` if the equation is linear in one or two unknowns and contains nothing else."""
    if residual.has(sp.Derivative, sp.Subs, sp.Piecewise):
        return None
    unknowns = sorted(residual.atoms(AppliedUndef), key=str)
    if not 1 <= len(unknowns) <= 2 or any(u not in calls for u in unknowns):
        return None
    residual = sp.expand(residual)
    slopes = [residual.coeff(u) for u in unknowns]
    rest = residual - sp.Add(*(a * u for a, u in zip(slopes, unknowns)))
    if not all(a.is_number and a != 0 for a in slopes) or not sp.expand(rest).is_number:
        return None
    for a, u in zip(reversed(slopes), reversed(unknowns)):
        if calls[u] not in kept:
            return u, sp.expand(-(residual - a * u) / a)
    return None


def with_aliases(result: PolynomialResult, model: ModelSpec, removed: Mapping[str, sp.Expr]) -> PolynomialResult:
    """The result for all unknowns of the original model."""
    lines = {}
    for name, expr in removed.items():
        unknowns = list(expr.atoms(AppliedUndef))
        if unknowns:
            slope = expr.coeff(unknowns[0])
            lines[name] = str(unknowns[0].func), float(slope), float(sp.expand(expr - slope * unknowns[0]))
        else:
            lines[name] = None, 0.0, float(expr)
    inner, symbolic = result.evaluate, result.to_sympy

    def evaluate(points: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        values = inner(points)
        size = len(next(iter(values.values())))
        return {
            n: values[n] if n in values else np.full(size, lines[n][2]) if lines[n][0] is None
            else lines[n][1] * values[lines[n][0]] + lines[n][2]
            for n in model.fields
        }  # fmt: skip

    def to_sympy() -> dict[str, sp.Expr]:
        exprs = symbolic()
        return {
            n: exprs[n] if n in exprs else sp.Float(lines[n][2]) + (lines[n][1] * exprs[lines[n][0]] if lines[n][0] else 0)
            for n in model.fields
        }

    def coefficients(known: dict[str, np.ndarray], name: str) -> np.ndarray:
        if name in known:
            return known[name]
        other, slope, shift = lines[name]
        c = slope * known[other] if other else np.zeros(2)
        c[0] += shift
        return c

    result.pieces = [(t, h, {n: coefficients(known, n) for n in model.fields}) for t, h, known in result.pieces]
    result.model, result.evaluate = model, evaluate
    result.errors = {n: result.errors.get(n if n not in lines else lines[n][0], 0.0) for n in model.fields}
    result.terms = {n: result.terms.get(n if n not in lines else lines[n][0], 1) for n in model.fields} if result.terms else {}
    result.to_sympy = to_sympy if symbolic else None
    result.earlier = [with_aliases(r, model, removed) for r in result.earlier]
    return result
