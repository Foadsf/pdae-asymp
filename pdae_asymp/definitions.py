"""Fields that are declared with their value, such as `field Real q(x, y) = -k*pder(T, x)`.

They are names for expressions in the unknowns and no unknowns themselves. The expression takes their place wherever
they stand, so that a stress or a flux costs nothing and its derivatives are exact.
"""

from __future__ import annotations

from collections.abc import Mapping

import sympy as sp
from sympy.core.function import AppliedUndef

from .ast_nodes import FieldDecl, ModelSpec

Definitions = Mapping[str, tuple[FieldDecl, sp.Expr]]


def usable(model: ModelSpec, given: Definitions) -> dict[str, tuple[FieldDecl, sp.Expr]]:
    """The definitions with each other's expressions inserted, without those that depend on themselves.

    What is left out stays an unknown with an equation. So does everything that depends on time or one coordinate only,
    where equations of this kind belong to the system that is solved step by step, and everything in models with modes.
    """
    if any(d.is_eigenvalue for d in model.fields.values()):
        return {}
    given = {
        n: (d, e)
        for n, (d, e) in given.items()
        if (len(d.domain_args) > 1 or d.geometry) and d.start is None and _names(e, model) <= set(d.domain_args)
    }
    done: dict[str, tuple[FieldDecl, sp.Expr]] = {}

    def resolve(name: str, above: tuple[str, ...]) -> bool:
        if name in done:
            return True
        if name in above:
            return False
        decl, expr = given[name]
        if not all([resolve(other, (*above, name)) for other in _calls(expr) & set(given)]):
            return False
        done[name] = decl, insert(expr, model, done)
        return True

    for name in given:
        resolve(name, ())
    return done


def _calls(expr: sp.Expr) -> set[str]:
    return {f.func.__name__ for f in expr.atoms(AppliedUndef)}


def _names(expr: sp.Expr, model: ModelSpec) -> set[str]:
    """Coordinates on which an expression depends."""
    free = {a for f in expr.atoms(AppliedUndef) for a in f.free_symbols} | expr.free_symbols
    return {n for n, d in model.domains.items() if d.symbol in free}


def insert(expr: sp.Expr, model: ModelSpec, known: Definitions) -> sp.Expr:
    """An expression in which the defined fields are replaced by what they stand for."""
    if not _calls(expr) & set(known):
        return expr
    if isinstance(expr, AppliedUndef):
        if expr.func.__name__ not in known:
            return expr.func(*(insert(a, model, known) for a in expr.args))
        decl, value = known[expr.func.__name__]
        axes = [model.domains[a].symbol for a in decl.domain_args]
        moved = [(a, insert(p, model, known)) for a, p in zip(axes, expr.args) if a != p]
        return sp.Subs(value, [a for a, _ in moved], [p for _, p in moved]) if moved else value
    if isinstance(expr, sp.Derivative):
        return sp.diff(insert(expr.expr, model, known), *expr.variables)
    if isinstance(expr, sp.Subs):
        return sp.Subs(
            insert(expr.expr, model, known),
            expr.variables,
            tuple(insert(p, model, known) for p in expr.point),
        )
    return expr.func(*(insert(a, model, known) for a in expr.args))
