"""One coordinate for several that never meet.

Two walls with fields `u(x, t)` and `v(y, t)` need no polynomials in x, y and t: no equation contains x and y at the
same time. The second coordinate is therefore written as `y = shift + slope*x`, an exact change of variables, and the
model has two coordinates instead of three. The size of the polynomials does not grow with the number of walls.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, replace

import numpy as np
import sympy as sp

from .algorithms import place_at
from .ast_nodes import EquationSpec, ModelSpec
from .jets import JetSpace
from .problem import _classify
from .results import PolynomialResult


@dataclass
class Shared:
    """`old = shift + slope*new` for every coordinate that has been replaced."""

    model: ModelSpec
    small: ModelSpec
    lines: dict[str, tuple[str, sp.Expr, sp.Expr]]  # new name, slope, shift

    def __post_init__(self) -> None:
        self.space = JetSpace(self.model)

    def new_name(self, name: str) -> str:
        return self.lines[name][0] if name in self.lines else name

    def _symbol(self, name: str) -> sp.Expr:
        """An old coordinate in terms of the new one."""
        new, slope, shift = self.lines[name]
        return shift + slope * self.model.domains[new].symbol

    def expression(self, expr: sp.Expr) -> sp.Expr:
        """An expression of the original model in the new coordinates."""
        old = {self.model.domains[n].symbol: self._symbol(n) for n in self.lines}
        expr = self.space.lower(expr)
        known: dict[sp.Expr, sp.Expr] = dict(old)
        for symbol, jet in self.space.jets_in(expr):
            decl = self.model.fields[jet.field]
            axes = [self.model.domains[self.new_name(a)].symbol for a in decl.domain_args]
            value = decl.symbol_or_func(*axes) if axes else decl.symbol_or_func
            orders = [(x, o) for x, o in zip(axes, jet.orders) if o]
            value = sp.Derivative(value, *orders) if orders else value
            factor, place = sp.Integer(1), {}
            for a, x, o, p in zip(decl.domain_args, axes, jet.orders, jet.point):
                _, slope, shift = self.lines.get(a, (a, sp.Integer(1), sp.Integer(0)))
                factor /= slope**o
                if p != self.model.domains[a].symbol:
                    place[x] = (p - shift) / slope
            known[symbol] = factor * place_at(value, place)
        return expr.subs(known, simultaneous=True)

    def equation(self, eq: EquationSpec) -> EquationSpec:
        return replace(eq, lhs=self.expression(eq.residual), rhs=sp.Integer(0))

    def place(self, place: Mapping[str, float], used: set[str]) -> dict[str, float]:
        """A place in the original coordinates, for a quantity that depends on the coordinates `used`."""
        out = {}
        for name in self.model.domains:
            if name in used and self.new_name(name) in place:
                _, slope, shift = self.lines.get(name, (name, 1, 0))
                out[name] = float(shift) + float(slope) * place[self.new_name(name)]
        return out


def share_coordinates(model: ModelSpec) -> Shared | None:
    """The model with as few coordinates as possible, None if there is nothing to gain."""
    if len(model.domains) < 2 or model.geometries or model.events or "system" in model.metadata:
        return None
    space = JetSpace(model)
    fixed_order = {n for n in model.domains if n in ("t", "time")}  # time is integrated in its own way
    meet = [set(f.domain_args) for f in model.fields.values()]
    for eq in model.all_equations:
        row = _classify(space, eq)
        if eq.kind in ("initial", "start"):
            fixed_order |= set(row.fixed)
        meet += [{a, b} for a in row.free for b in (*row.free, *row.fixed)]
    groups: list[list[str]] = []
    for name in model.domains:
        others = set().union(*(m for m in meet if name in m)) if name not in fixed_order else set(model.domains)
        home = next((g for g in groups if not others & set(g) and not fixed_order & set(g)), None)
        if home is None:
            groups.append([name])
        else:
            home.append(name)
    lines = {}
    for first, *rest in groups:
        base = model.domains[first]
        lo, hi = (sp.nsimplify(v, rational=True) for v in (base.start, base.end))
        for name in rest:
            d = model.domains[name]
            start, end = (sp.nsimplify(v, rational=True) for v in (d.start, d.end))
            slope = (end - start) / (hi - lo)
            lines[name] = first, slope, start - slope * lo
    if not lines:
        return None
    shared = Shared(model, copy(model), lines)
    small = shared.small
    small.domains = {n: d for n, d in model.domains.items() if n not in lines}
    small.fields = {
        n: replace(
            f,
            domain_args=tuple(map(shared.new_name, f.domain_args)),
            start=None if f.start is None else shared.expression(f.start),
        )
        for n, f in model.fields.items()
    }
    small.equations = [shared.equation(e) for e in model.equations]
    small.boundary_equations = [shared.equation(e) for e in model.boundary_equations]
    small.initial_equations = [shared.equation(e) for e in model.initial_equations]
    small.start_equations = [shared.equation(e) for e in model.start_equations]
    return shared


def in_own_coordinates(result: PolynomialResult, shared: Shared) -> PolynomialResult:
    """The result as a function of the coordinates of the original model."""
    model, inner, symbolic = shared.model, result.evaluate, result.to_sympy

    def field_of(name: str) -> str:
        return name if name in model.fields else name.partition("#")[0]  # modes are called u#1, u#2, ...

    def evaluate(points: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for args in dict.fromkeys(f.domain_args for f in model.fields.values()):
            here = {n: np.asarray(points[n], dtype=float) for n in shared.small.domains}
            for a in args:
                if a in shared.lines:
                    new, slope, shift = shared.lines[a]
                    here[new] = (np.asarray(points[a], dtype=float) - float(shift)) / float(slope)
            for name, v in inner(here).items():
                if field_of(name) in model.fields and model.fields[field_of(name)].domain_args == args:
                    out[name] = v
        return out

    def to_sympy() -> dict[str, sp.Expr]:
        out = {}
        for name, expr in symbolic().items():
            args = model.fields[field_of(name)].domain_args if field_of(name) in model.fields else ()
            back = {}
            for a in args:
                if a in shared.lines:
                    new, slope, shift = shared.lines[a]
                    back[model.domains[new].symbol] = (model.domains[a].symbol - shift) / slope
            out[name] = expr.subs(back, simultaneous=True)
        return out

    result.model, result.evaluate, result.shared = model, evaluate, shared
    result.earlier = [in_own_coordinates(r, shared) for r in result.earlier]
    result.to_sympy = to_sympy if symbolic else None
    return result
