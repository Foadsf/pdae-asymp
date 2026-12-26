"""Truncated power series in any number of variables, with floating-point coefficients.

Evaluating a compiled expression with `Series` arguments gives its Taylor coefficients.
"""

from __future__ import annotations

from collections.abc import Callable
import math

import mpmath
import numpy as np
import sympy as sp
from sympy.printing.pycode import PythonCodePrinter

from .jets import NotApplicable


class Series:
    """`c[i, j, ...]` is the coefficient of x^i y^j ...; terms of total degree > n are dropped."""

    __slots__ = ("c", "n")
    __array_ufunc__ = None  # let `numpy.float64 * Series` reach __rmul__

    def __init__(self, c: np.ndarray, n: int) -> None:
        self.c, self.n = c, n

    @staticmethod
    def constant(value: float, dims: int, n: int) -> Series:
        c = np.zeros((n + 1,) * dims)
        c[(0,) * dims] = value
        return Series(c, n)

    @property
    def base(self) -> float:
        return float(self.c[(0,) * self.c.ndim])

    def _shifted(self, value: float) -> Series:
        c = self.c.copy()
        c[(0,) * c.ndim] += value
        return Series(c, self.n)

    def __add__(self, other):
        return Series(self.c + other.c, self.n) if isinstance(other, Series) else self._shifted(float(other))

    __radd__ = __add__

    def __neg__(self):
        return Series(-self.c, self.n)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if not isinstance(other, Series):
            return Series(self.c * float(other), self.n)
        if self.c.ndim == 1:
            return Series(np.convolve(self.c, other.c)[: self.n + 1], self.n)
        a, b = self.c, other.c
        if np.count_nonzero(a) > np.count_nonzero(b):
            a, b = b, a
        if a.ndim == 2 and np.count_nonzero(a) > 12:
            # With rows padded to twice their length nothing runs over into the next row, and one sum does it all.
            size, width = self.n + 1, 2 * self.n + 1
            flat = [np.pad(v, ((0, 0), (0, self.n))).ravel() for v in (a, b)]
            out = np.convolve(*flat)[: size * width].reshape(size, width)[:, :size].copy()
            out[total_degree(2, self.n) > self.n] = 0.0
            return Series(out, self.n)
        out = np.zeros_like(b)
        for m in zip(*np.nonzero(a)):
            out[tuple(slice(k, None) for k in m)] += a[m] * b[tuple(slice(0, b.shape[0] - k) for k in m)]
        out[total_degree(b.ndim, self.n) > self.n] = 0.0
        return Series(out, self.n)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * (other**-1) if isinstance(other, Series) else Series(self.c / float(other), self.n)

    def __rtruediv__(self, other):
        return (self**-1) * other

    def __pow__(self, p):
        if isinstance(p, Series):
            return FUNCTIONS["exp"](p * FUNCTIONS["log"](self))
        if float(p).is_integer() and p >= 0:
            out, base, k = None, self, int(p)
            while k:
                if k & 1:
                    out = base if out is None else out * base
                k >>= 1
                base = base * base if k else base
            return out if out is not None else Series.constant(1.0, self.c.ndim, self.n)
        a, p = self.base, float(p)
        if a == 0 or (a < 0 and not p.is_integer()):
            raise NotApplicable(f"A power with exponent {p:g} has no Taylor expansion at 0.")
        taylor, factor = [], a**p
        for k in range(self.n + 1):
            taylor.append(factor)
            factor *= (p - k) / ((k + 1) * a)
        return self.compose(taylor)

    def __rpow__(self, base):
        return FUNCTIONS["exp"](self * math.log(base))

    def compose(self, taylor: list[float]) -> Series:
        """f(self) from the Taylor coefficients of f at the constant term."""
        delta = self._shifted(-self.base)
        delta.c[(0,) * delta.c.ndim] = 0.0
        # The sum of the sizes of the coefficients bounds every power, and thus the terms that rounding would hide.
        bound, last = float(np.abs(delta.c).sum()), len(taylor)
        with np.errstate(all="ignore"):
            sizes = np.abs(taylor) * bound ** np.arange(len(taylor), dtype=float)
            tails = np.cumsum(sizes[::-1])[::-1]
        largest = float(np.abs(taylor[0])) or float(np.max(np.abs(taylor)))
        # That bound is for variables up to 1. The time of a step is not scaled, and dropping terms there gave every
        # run the same error, which comparing runs cannot show; with one variable all terms cost little.
        if delta.c.ndim > 1 and np.all(np.isfinite(tails)):
            last = max(1, int(np.count_nonzero(tails > 1e-17 * largest)))
        taylor = taylor[:last]
        # A polynomial of degree m needs about 2 sqrt(m) products instead of m if some powers are kept.
        width = max(1, int(np.sqrt(len(taylor))))
        powers = [None, delta]
        while len(powers) <= width:
            powers.append(powers[-1] * delta)
        out = None
        for start in range((len(taylor) - 1) // width * width, -1, -width):
            block = Series.constant(taylor[start], self.c.ndim, self.n)
            for k, value in enumerate(taylor[start + 1 : start + width], 1):
                block = block + powers[k] * value
            out = block if out is None else out * powers[width] + block
        return out


_DEGREES: dict[tuple[int, int], np.ndarray] = {}


def total_degree(dims: int, n: int) -> np.ndarray:
    if (dims, n) not in _DEGREES:
        _DEGREES[dims, n] = np.indices((n + 1,) * dims).sum(axis=0) if dims else np.zeros(())
    return _DEGREES[dims, n]


def _factorials(n: int) -> list[float]:
    """1 / k!; beyond 170! the factorial itself is too large for a floating-point number."""
    return [1 / math.factorial(k) if k <= 170 else 0.0 for k in range(n + 1)]


def _exp(a: float, n: int) -> list[float]:
    return [math.exp(a) * f for f in _factorials(n)]


def _cycle(values: tuple[float, ...]) -> Callable[[int], list[float]]:
    return lambda n: [values[k % len(values)] * f for k, f in enumerate(_factorials(n))]


def _log(a: float, n: int) -> list[float]:
    if a <= 0:
        raise NotApplicable("log has no Taylor expansion at a non-positive value.")
    return [math.log(a), *((-1) ** (k + 1) / (k * a**k) for k in range(1, n + 1))]


_TAYLOR: dict[str, Callable[[float, int], list[float]]] = {
    "exp": _exp,
    "log": _log,
    "sin": lambda a, n: _cycle((math.sin(a), math.cos(a), -math.sin(a), -math.cos(a)))(n),
    "cos": lambda a, n: _cycle((math.cos(a), -math.sin(a), -math.cos(a), math.sin(a)))(n),
    "sinh": lambda a, n: _cycle((math.sinh(a), math.cosh(a)))(n),
    "cosh": lambda a, n: _cycle((math.cosh(a), math.sinh(a)))(n),
}


def _lift(name: str, scalar: Callable[[float], float], taylor: Callable[[float, int], list[float]]):
    def apply(x):
        return x.compose(taylor(x.base, x.n)) if isinstance(x, Series) else scalar(x)

    return apply


def _by_mpmath(fn) -> Callable[[float, int], list[float]]:
    def taylor(a: float, n: int) -> list[float]:
        with mpmath.workdps(30):
            return [float(mpmath.re(v)) for v in mpmath.taylor(fn, a, n)]

    return taylor


def _bessel(fn):
    def apply(order, x):
        call = lambda z: fn(float(order), z)  # noqa: E731
        return x.compose(_by_mpmath(call)(x.base, x.n)) if isinstance(x, Series) else float(mpmath.re(call(x)))

    return apply


FUNCTIONS: dict[str, Callable] = {name: _lift(name, getattr(math, name), t) for name, t in _TAYLOR.items()}
FUNCTIONS |= {
    name: _lift(name, getattr(math, name), _by_mpmath(getattr(mpmath, name)))
    for name in ("asin", "acos", "atan", "asinh", "acosh", "atanh", "erf", "erfc", "gamma")
}
FUNCTIONS |= {
    "sqrt": lambda x: x**0.5 if isinstance(x, Series) else math.sqrt(x),
    "tan": lambda x: FUNCTIONS["sin"](x) / FUNCTIONS["cos"](x),
    "tanh": lambda x: FUNCTIONS["sinh"](x) / FUNCTIONS["cosh"](x),
    "jv": _bessel(mpmath.besselj),
    "yv": _bessel(mpmath.bessely),
    "iv": _bessel(mpmath.besseli),
    "kv": _bessel(mpmath.besselk),
}
_NAMES = {sp.besselj: "jv", sp.bessely: "yv", sp.besseli: "iv", sp.besselk: "kv"}
NOT_ANALYTIC = (sp.Piecewise, sp.Abs, sp.sign, sp.Max, sp.Min, sp.Heaviside)


def compile_series(args: list[sp.Symbol], exprs: list[sp.Expr]) -> Callable:
    """Function of numbers or `Series` returning one value per expression."""
    for e in exprs:
        if e.has(*NOT_ANALYTIC):
            kind = next(type(a).__name__ for a in sp.preorder_traversal(e) if isinstance(a, NOT_ANALYTIC))
            raise NotApplicable(f"{kind} is not analytic, so it has no Taylor series (abs, sign, min, max, if).")
    return sp.lambdify(args, exprs, modules=[FUNCTIONS, "math"], cse=True, printer=_Printer)


class _Printer(PythonCodePrinter):
    def __init__(self, settings=None) -> None:
        super().__init__({**(settings or {}), "fully_qualified_modules": False})

    def _print_Function(self, expr):
        name = _NAMES.get(expr.func, expr.func.__name__)
        return f"{name}({', '.join(self._print(a) for a in expr.args)})"

    _print_exp = _print_log = _print_sin = _print_cos = _print_tan = _print_erf = _print_erfc = _print_Function
    _print_besselj = _print_bessely = _print_besseli = _print_besselk = _print_gamma = _print_Function

    def _print_Pow(self, expr, rational=False):
        return f"({self._print(expr.base)})**({self._print(expr.exp)})"

    def _print_Rational(self, expr):
        return repr(float(expr))
