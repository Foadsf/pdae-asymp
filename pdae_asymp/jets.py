"""Jet representation of equations: every field derivative at every location is one symbol.

`u_xx(x, t)` or `u_x(0, t)` becomes a `Jet`, and a residual becomes an ordinary function
of coordinates and jet symbols. Exact Jacobians, total derivatives (for index reduction)
and compiled evaluation then need no unevaluated `Derivative`/`Subs` handling.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import sympy as sp

from .ast_nodes import ModelSpec, NormalDerivative


class NotApplicable(ValueError):
    """The chosen method cannot treat this model; the message says why."""


@dataclass(frozen=True)
class Jet:
    """`orders[k]` derivatives along axis k of `field`, evaluated at `point`.

    A point entry equal to the axis symbol means "at the running coordinate".
    """

    field: str
    orders: tuple[int, ...]
    point: tuple[sp.Expr, ...]


class JetSpace:
    """Bidirectional map between jets and the plain symbols standing for them."""

    def __init__(self, model: ModelSpec) -> None:
        self.model = model
        self.axes = {name: d.symbol for name, d in model.domains.items()}
        self._symbols: dict[Jet, sp.Symbol] = {}
        self._jets: dict[sp.Symbol, Jet] = {}
        self._cache: dict[sp.Expr, sp.Expr] = {}
        self.normals = tuple(sp.Symbol(f"_n{i}", real=True) for i in range(3))
        self.normal_axes: tuple[sp.Symbol, ...] = ()

    def field_axes(self, name: str) -> tuple[sp.Symbol, ...]:
        return tuple(self.axes[d] for d in self.model.fields[name].domain_args)

    def symbol(self, jet: Jet) -> sp.Symbol:
        if jet not in self._symbols:
            sym = sp.Symbol(f"_j{len(self._symbols)}", real=True)
            self._symbols[jet] = sym
            self._jets[sym] = jet
        return self._symbols[jet]

    def jet(self, sym: sp.Symbol) -> Jet:
        return self._jets[sym]

    def jets_in(self, expr: sp.Expr) -> list[tuple[sp.Symbol, Jet]]:
        found = [(s, self._jets[s]) for s in expr.free_symbols if s in self._jets]
        return sorted(found, key=lambda p: int(p[0].name[2:]))

    def base(self, name: str, **orders: int) -> sp.Symbol:
        args = self.model.fields[name].domain_args
        return self.symbol(Jet(name, tuple(orders.get(a, 0) for a in args), self.field_axes(name)))

    def order_along(self, jet: Jet, axis: str) -> int:
        args = self.model.fields[jet.field].domain_args
        return jet.orders[args.index(axis)] if axis in args else 0

    # ------------------------------------------------------------------------- lowering

    def lower(self, expr: sp.Expr) -> sp.Expr:
        """Replace all fields, derivatives and point evaluations by jet symbols."""
        if expr in self._cache:
            return self._cache[expr]
        out = self._lower(expr)
        self._cache[expr] = out
        return out

    def _lower(self, expr: sp.Expr) -> sp.Expr:
        fields = self.model.fields
        if isinstance(expr, NormalDerivative):
            if not self.normal_axes:
                raise NotApplicable("Normal derivatives are only defined inside on(Geometry.face).")
            inner = self.lower(expr.args[0])
            return sp.Add(
                *(n * self.differentiate(inner, x) for n, x in zip(self.normals, self.normal_axes))
            )
        if isinstance(expr, sp.Derivative):
            out = self.lower(expr.expr)
            for sym, count in expr.variable_count:
                if not sp.sympify(count).is_Integer:
                    raise NotApplicable("Derivative orders must be integers.")
                for _ in range(int(count)):
                    out = self.differentiate(out, sym)
            return out
        if isinstance(expr, sp.Subs):
            point = {v: self.lower(p) for v, p in zip(expr.variables, expr.point)}
            return self.evaluate_at(self.lower(expr.expr), point)
        if isinstance(expr, sp.Function) and expr.func.__name__ in fields:
            name = expr.func.__name__
            axes = self.field_axes(name)
            running = self.symbol(Jet(name, (0,) * len(axes), axes))
            return self.evaluate_at(running, {a: self.lower(v) for a, v in zip(axes, expr.args)})
        if isinstance(expr, sp.Symbol):
            if expr.name in fields and fields[expr.name].is_algebraic_scalar:
                return self.symbol(Jet(expr.name, (), ()))
            return expr
        if not expr.args:
            return expr
        return expr.func(*[self.lower(a) for a in expr.args])

    def evaluate_at(self, expr: sp.Expr, point: dict[sp.Symbol, sp.Expr]) -> sp.Expr:
        point = {k: v for k, v in point.items() if k != v}
        if not point:
            return expr
        axes = set(self.axes.values())
        for value in point.values():
            if self.jets_in(value):
                raise NotApplicable("Evaluation points must not depend on the unknowns.")
            if value.free_symbols & axes and value not in axes:
                raise NotApplicable(
                    f"Shifted evaluation u(..{value}..) (delay/functional equations) is not supported."
                )
        subs: dict[sp.Symbol, sp.Expr] = dict(point)
        for sym, jet in self.jets_in(expr):
            moved = tuple(point.get(p, p) for p in jet.point)
            subs[sym] = self.symbol(Jet(jet.field, jet.orders, moved))
        return expr.subs(subs, simultaneous=True)

    def differentiate(self, expr: sp.Expr, axis: sp.Symbol) -> sp.Expr:
        """Total derivative along `axis`; jets pinned to a fixed point do not vary."""
        out = sp.diff(expr, axis)
        for sym, jet in self.jets_in(expr):
            partial = sp.diff(expr, sym)
            if partial == 0:
                continue
            slots = [i for i, p in enumerate(jet.point) if p == axis]
            for i in slots:
                orders = tuple(o + (k == i) for k, o in enumerate(jet.orders))
                out += partial * self.symbol(Jet(jet.field, orders, jet.point))
        return out

    # -------------------------------------------------------------------------- raising

    def to_expr(self, expr: sp.Expr, values: dict[str, sp.Expr] | None = None) -> sp.Expr:
        """Back to SymPy functions; with `values`, substitute explicit solutions instead."""
        subs = {}
        for sym, jet in self.jets_in(expr):
            subs[sym] = self.jet_value(jet, values)
        return expr.subs(subs, simultaneous=True)

    def jet_value(self, jet: Jet, values: dict[str, sp.Expr] | None = None) -> sp.Expr:
        axes = self.field_axes(jet.field)
        decl = self.model.fields[jet.field]
        if values is not None:
            base = values[jet.field]
        else:
            base = decl.symbol_or_func(*axes) if axes else decl.symbol_or_func
        wrt = [(a, o) for a, o in zip(axes, jet.orders) if o]
        if wrt:
            base = sp.diff(base, *wrt) if values is not None else sp.Derivative(base, *wrt)
        moved = [(a, p) for a, p in zip(axes, jet.point) if a != p]
        if not moved:
            return base
        if values is not None:
            return base.subs(dict(moved), simultaneous=True)
        return sp.Subs(base, [a for a, _ in moved], [p for _, p in moved])


def max_orders(space: JetSpace, exprs: Iterable[sp.Expr], axis: str) -> dict[str, int]:
    """Highest derivative order along `axis` of each field appearing in `exprs`."""
    out: dict[str, int] = {}
    for expr in exprs:
        for _, jet in space.jets_in(expr):
            order = space.order_along(jet, axis)
            out[jet.field] = max(out.get(jet.field, 0), order)
    return out
