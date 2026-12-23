"""Exact expressions as functions of floating-point arrays."""

from __future__ import annotations

from typing import Any

import sympy as sp

LARGE = 2**53  # whole numbers beyond this have no exact double, and NumPy has no functions for those beyond 64 bits


def lambdify(args: Any, expressions: Any, modules: Any = None, **options: Any):
    """`sympy.lambdify` for expressions with whole numbers and fractions of any size."""
    return sp.lambdify(args, rounded(expressions), modules, **options)


def rounded(expressions: Any) -> Any:
    """The same expressions, in which every constant part with a very large whole number is one rounded number.

    The part is evaluated as a whole and with more digits than a double has, so that terms that cancel do so exactly.
    """
    if isinstance(expressions, (list, tuple)):
        return type(expressions)(rounded(e) for e in expressions)
    if isinstance(expressions, sp.MatrixBase):
        return expressions.applyfunc(rounded)
    if not isinstance(expressions, sp.Basic) or not _has_large(expressions):
        return expressions
    if not expressions.free_symbols and isinstance(expressions, sp.Expr):
        value = expressions.evalf(25, maxn=400)
        if all(part.is_Float or part.is_Rational and not _has_large(part) for part in value.as_real_imag()):
            return value
    if not expressions.args:  # a fraction or whole number by itself
        return expressions.evalf(25)
    return expressions.func(*(rounded(a) for a in expressions.args))


def _has_large(expression: sp.Basic) -> bool:
    return any(max(abs(r.p), r.q) > LARGE for r in expression.atoms(sp.Rational))
