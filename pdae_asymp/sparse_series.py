"""Exact truncated power-series arithmetic for polynomial equations.

Substituting an ansatz of degree N into u*u_x and expanding produces terms up to degree
2N, almost all of which are discarded. Here products are truncated while they are formed
and coefficients are sparse polynomials over the rationals, which is orders of magnitude
faster than expanding SymPy expressions and gives identical results.

A coefficient polynomial is a dict {sorted tuple of unknown indices: Fraction}; a series
is a dict {exponent tuple over all axes: coefficient polynomial}.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from math import perm

import sympy as sp

from .jets import Jet, JetSpace

Coefficient = dict[tuple[int, ...], Fraction]
Series = dict[tuple[int, ...], Coefficient]


class Unsupported(Exception):
    """The expression is not polynomial with rational coefficients."""


def _fraction(value: sp.Expr) -> Fraction:
    value = sp.sympify(value)
    if not value.is_Rational:
        raise Unsupported
    return Fraction(int(value.p), int(value.q))


class SeriesKernel:
    """Projects lowered equations onto the monomials accepted by `keep`."""

    def __init__(
        self,
        space: JetSpace,
        axes: list[sp.Symbol],
        centers: dict[sp.Symbol, sp.Expr],
        coefficients: dict[str, dict[tuple[int, ...], int]],
    ) -> None:
        self.space, self.axes = space, axes
        self.centers = {a: _fraction(c) for a, c in centers.items()}
        self.coefficients = coefficients
        self.zero = (0,) * len(axes)

    def project(self, expr: sp.Expr, keep: Callable[[tuple[int, ...]], bool]) -> list[Coefficient]:
        """Coefficients of all kept monomials of the expression (each must vanish)."""
        return [c for c in self._series(sp.expand(expr), keep).values() if c]

    def _series(self, expr: sp.Expr, keep) -> Series:
        if expr.is_Number:
            value = _fraction(expr)
            return {self.zero: {(): value}} if value else {}
        if isinstance(expr, sp.Symbol):
            if expr in self.centers:
                k = self.axes.index(expr)
                unit = tuple(int(i == k) for i in range(len(self.axes)))
                out: Series = {self.zero: {(): self.centers[expr]}} if self.centers[expr] else {}
                if keep(unit):
                    out[unit] = {(): Fraction(1)}
                return out
            try:
                jet = self.space.jet(expr)
            except KeyError:
                raise Unsupported from None
            return self._jet(jet, keep)
        if expr.is_Add:
            out = {}
            for arg in expr.args:
                _accumulate(out, self._series(arg, keep))
            return out
        if expr.is_Mul:
            out = {self.zero: {(): Fraction(1)}}
            for arg in expr.args:
                out = _multiply(out, self._series(arg, keep), keep)
            return out
        if expr.is_Pow and expr.exp.is_Integer and expr.exp > 0:
            base = self._series(expr.base, keep)
            out = base
            for _ in range(int(expr.exp) - 1):
                out = _multiply(out, base, keep)
            return out
        raise Unsupported

    def _jet(self, jet: Jet, keep) -> Series:
        out: Series = {}
        slots = []
        for axis, point, order in zip(self.space.field_axes(jet.field), jet.point, jet.orders):
            fixed = None if point == axis else _fraction(point) - self.centers[axis]
            if fixed is None and point not in self.axes:
                raise Unsupported
            slots.append((self.axes.index(axis), order, fixed))
        for index, unknown in self.coefficients[jet.field].items():
            factor, monomial = Fraction(1), [0] * len(self.axes)
            for degree, (axis, order, fixed) in zip(index, slots):
                if degree < order:
                    factor = Fraction(0)
                    break
                factor *= perm(degree, order)
                if fixed is None:
                    monomial[axis] = degree - order
                else:
                    factor *= fixed ** (degree - order)
            key = tuple(monomial)
            if factor and keep(key):
                target = out.setdefault(key, {})
                target[(unknown,)] = target.get((unknown,), Fraction(0)) + factor
        return out


def _accumulate(into: Series, other: Series) -> None:
    for monomial, coeff in other.items():
        target = into.setdefault(monomial, {})
        for key, value in coeff.items():
            total = target.get(key, 0) + value
            if total:
                target[key] = total
            else:
                target.pop(key, None)


def _multiply(a: Series, b: Series, keep) -> Series:
    out: Series = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            monomial = tuple(i + j for i, j in zip(ma, mb))
            if not keep(monomial):
                continue
            target = out.setdefault(monomial, {})
            for ka, va in ca.items():
                for kb, vb in cb.items():
                    key = tuple(sorted(ka + kb)) if ka and kb else ka or kb
                    target[key] = target.get(key, 0) + va * vb
    return {m: c for m, raw in out.items() if (c := {k: v for k, v in raw.items() if v})}


def eliminate(equations: list[Coefficient]) -> tuple[dict[int, Fraction], list[Coefficient]]:
    """Repeatedly solve equations that contain a single unknown linearly.

    Returns the determined unknowns and what is left; a remaining constant equation
    `{(): c}` with c != 0 marks an inconsistent system.
    """
    active = {i: dict(eq) for i, eq in enumerate(equations) if eq}
    users: dict[int, set[int]] = {}
    for i, eq in active.items():
        for key in eq:
            for u in key:
                users.setdefault(u, set()).add(i)
    solved: dict[int, Fraction] = {}
    queue = list(active)
    while queue:
        i = queue.pop()
        eq = active.get(i)
        if eq is None:
            continue
        present = {u for key in eq for u in key}
        if len(present) != 1 or max(map(len, eq)) != 1:
            continue
        (u,) = present
        value = -eq.get((), Fraction(0)) / eq[(u,)]
        solved[u] = value
        for j in users.pop(u, ()):
            other = active.get(j)
            if other is None:
                continue
            reduced: Coefficient = {}
            for key, coeff in other.items():
                count = key.count(u)
                if count:
                    key = tuple(v for v in key if v != u)
                    coeff = coeff * value**count
                total = reduced.get(key, 0) + coeff
                if total:
                    reduced[key] = total
                else:
                    reduced.pop(key, None)
            if reduced:
                active[j] = reduced
                queue.append(j)
            else:
                del active[j]
    return solved, list(active.values())


def to_expr(eq: Coefficient, unknowns: list[sp.Basic]) -> sp.Expr:
    return sp.Add(
        *[sp.Rational(v.numerator, v.denominator) * sp.Mul(*[unknowns[u] for u in key]) for key, v in eq.items()]
    )


__all__ = ["SeriesKernel", "Unsupported", "eliminate", "to_expr"]
