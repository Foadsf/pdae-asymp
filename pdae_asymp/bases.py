"""Series other than powers: which functions of one coordinate an unknown is made of, and how to calculate with them.

A `Family` holds the functions of one coordinate: Chebyshev polynomials, a Fourier series, or sines and cosines that
vanish (or have no slope) at the ends, each trigonometric one also with a few powers added.

An `Interval` or a `Circle` is the set of functions in which equations are written down: Chebyshev polynomials or
sines and cosines. Both are sums of powers of z and 1/z,

    T_k = (z^k + z^-k) / 2,   cos(k a) = (z^k + z^-k) / 2,   sin(k a) = (z^k - z^-k) / 2i,

so that products are convolutions of the coefficients: for sines and cosines these are the addition theorems.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
import math

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.signal import fftconvolve
import sympy as sp

from .jets import NotApplicable
from .tps import NOT_ANALYTIC, _Printer

TINY = 1e-16  # share of the largest coefficient below which a term of a known function is left out


# ------------------------------------------------------------------------ where equations live


@dataclass(frozen=True)
class Interval:
    """Chebyshev polynomials up to degree `top` on [lo, hi]."""

    lo: float
    hi: float
    top: int

    @property
    def size(self) -> int:
        return self.top + 1

    def nodes(self, extra: int = 0) -> np.ndarray:
        n = self.size + extra
        return 0.5 * (self.lo + self.hi) + 0.5 * (self.hi - self.lo) * np.cos(np.pi * (np.arange(n) + 0.5) / n)

    def transform(self, extra: int = 0) -> np.ndarray:
        """Matrix from values at the nodes to coefficients: the Gauss formula for the defining integrals."""
        return _cosines(self.top, extra)

    def to_z(self) -> np.ndarray:
        """Coefficients of z^-top ... z^top of every function."""
        return _powers_of_z(self.top)[0]

    def from_z(self) -> np.ndarray:
        return _powers_of_z(self.top)[1]

    def orthonormal(self) -> np.ndarray:
        """Matrix to coefficients of functions whose squares have the mean value one (Legendre polynomials)."""
        return _to_legendre(self.top)

    def degrees(self) -> np.ndarray:
        return np.arange(self.size)

    def resized(self, top: int) -> Interval:
        return replace(self, top=int(top))


@lru_cache(maxsize=32)
def _cosines(top: int, extra: int) -> np.ndarray:
    n = top + 1 + extra
    out = 2.0 / n * np.cos(np.outer(np.arange(top + 1), np.pi * (np.arange(n) + 0.5) / n))
    out[0] *= 0.5
    return out


@lru_cache(maxsize=32)
def _powers_of_z(top: int) -> tuple[np.ndarray, np.ndarray]:
    """Chebyshev polynomials in powers of z, and back."""
    k = np.arange(top + 1)
    there, back = np.zeros((2 * top + 1, top + 1)), np.zeros((top + 1, 2 * top + 1))
    there[top + k, k] += 0.5
    there[top - k, k] += 0.5
    back[k, top + k] = back[k, top - k] = 1.0
    return there, back


@lru_cache(maxsize=32)
def _turns_of_z(top: int) -> tuple[np.ndarray, np.ndarray]:
    """Cosines and sines in powers of z, and back."""
    k, m = np.arange(1, top + 1), top
    there, back = (np.zeros(s, dtype=complex) for s in ((2 * m + 1, 2 * m + 1), (2 * m + 1, 2 * m + 1)))
    there[m, 0] = back[0, m] = 1.0
    there[m + k, k] = there[m - k, k] = 0.5
    there[m + k, m + k], there[m - k, m + k] = -0.5j, 0.5j
    back[k, m + k] = back[k, m - k] = 1.0
    back[m + k, m + k], back[m + k, m - k] = 1j, -1j
    return there, back


@lru_cache(maxsize=32)
def _to_legendre(n: int) -> np.ndarray:
    from .polynomial import _chebyshev

    return _chebyshev(n)[1]


@dataclass(frozen=True)
class Circle:
    """1, cos(a) ... cos(top a), sin(a) ... sin(top a) with a = 2 pi (x - origin) / period."""

    origin: float
    period: float
    top: int
    mirror: tuple[float, float] | None = None  # the ends of the domain if it is only a part of the period

    @property
    def size(self) -> int:
        return 2 * self.top + 1

    def nodes(self, extra: int = 0) -> np.ndarray:
        n = self.size + extra
        return self.origin + self.period * (np.arange(n) + 0.5) / n

    def transform(self, extra: int = 0) -> np.ndarray:
        n = self.size + extra
        angle = 2 * np.pi * np.outer(np.arange(self.top + 1), np.arange(n) + 0.5) / n
        out = 2.0 / n * np.vstack([np.cos(angle), np.sin(angle[1:])])
        out[0] *= 0.5
        return out

    def to_z(self) -> np.ndarray:
        return _turns_of_z(self.top)[0]

    def from_z(self) -> np.ndarray:
        return _turns_of_z(self.top)[1]

    def orthonormal(self) -> np.ndarray:
        return np.diag(np.where(np.arange(self.size) > 0, math.sqrt(0.5), 1.0))

    def degrees(self) -> np.ndarray:
        return np.concatenate([np.arange(self.top + 1), np.arange(1, self.top + 1)])

    def resized(self, top: int) -> Circle:
        return replace(self, top=int(top))


@dataclass(frozen=True)
class Point:
    """A coordinate that has one value, or on which nothing depends."""

    top: int = 0
    size: int = 1

    def nodes(self, extra: int = 0) -> np.ndarray:
        return np.zeros(1)

    def transform(self, extra: int = 0) -> np.ndarray:
        return np.ones((1, 1))

    to_z = from_z = orthonormal = lambda self: np.ones((1, 1))

    def degrees(self) -> np.ndarray:
        return np.zeros(1, dtype=int)

    def resized(self, top: int) -> Point:
        return self


def along(matrix: np.ndarray, values: np.ndarray, axis: int) -> np.ndarray:
    """Apply a matrix to one axis of an array."""
    return np.moveaxis(np.tensordot(matrix, values, axes=(1, axis)), 0, axis)


class Expansion:
    """A function of all coordinates as a sum of products, with the arithmetic of such sums.

    Whatever lies beyond the highest functions of the space is dropped.
    """

    __array_ufunc__ = None  # let `numpy.float64 * Expansion` reach __rmul__

    def __init__(self, c: np.ndarray, space: Sequence) -> None:
        self.c, self.space = c, tuple(space)

    @classmethod
    def constant(cls, value: float, space: Sequence) -> Expansion:
        c = np.zeros([s.size for s in space])
        c[(0,) * c.ndim] = value
        return cls(c, space)

    @classmethod
    def of(cls, function: Callable[..., np.ndarray], space: Sequence) -> Expansion:
        """A known function of the coordinates; its coefficients are integrals, computed with twice as many points."""
        extra = [0 if isinstance(s, Point) else s.size + 32 for s in space]
        grid = np.meshgrid(*[s.nodes(e) for s, e in zip(space, extra)], indexing="ij")
        c = np.broadcast_to(np.asarray(function(*grid), dtype=float), grid[0].shape if grid else ()).copy()
        if not np.all(np.isfinite(c)):
            raise NotApplicable("A given function is infinite somewhere in the domain; its series does not exist.")
        for k, (s, e) in enumerate(zip(space, extra)):
            c = along(s.transform(e), c, k)
        c[np.abs(c) < TINY * np.max(np.abs(c), initial=0.0)] = 0.0
        return cls(c, space)

    def _z(self) -> np.ndarray:
        out = self.c
        for k, s in enumerate(self.space):
            out = along(s.to_z(), out, k)
        return out

    def __add__(self, other):
        if isinstance(other, Expansion):
            return Expansion(self.c + other.c, self.space)
        c = self.c.copy()
        c[(0,) * c.ndim] += float(other)
        return Expansion(c, self.space)

    def __mul__(self, other):
        if not isinstance(other, Expansion):
            return Expansion(self.c * float(other), self.space)
        for a, b in ((self, other), (other, self)):  # a constant factor
            if np.count_nonzero(a.c) <= 1 and (a.c[(0,) * a.c.ndim] != 0 or not np.any(a.c)):
                return Expansion(b.c * a.c[(0,) * a.c.ndim], self.space)
        both = fftconvolve(self._z(), other._z(), mode="same")
        for k, s in enumerate(self.space):
            both = along(s.from_z(), both, k)
        return Expansion(np.real(both), self.space)

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return -self + other

    def __truediv__(self, other):
        return self * other**-1 if isinstance(other, Expansion) else self * (1.0 / float(other))

    def __rtruediv__(self, other):
        return self**-1 * other

    def __pow__(self, p):
        if isinstance(p, Expansion):
            return (p * self.through(np.log, "log")).through(np.exp, "exp")
        if float(p).is_integer() and p >= 0:
            out, base, k = None, self, int(p)
            while k:
                if k & 1:
                    out = base if out is None else out * base
                k >>= 1
                base = base * base if k else base
            return out if out is not None else Expansion.constant(1.0, self.space)
        lowest = self.bounds()[0]
        if lowest <= 0 and not (float(p).is_integer() and self.bounds()[1] < 0):
            raise NotApplicable(f"A power with exponent {float(p):g} needs a base that does not reach zero.")
        return self.through(lambda v: v ** float(p), "power")

    def __rpow__(self, base):
        return (self * math.log(base)).through(np.exp, "exp")

    __radd__, __rmul__ = __add__, __mul__

    def bounds(self) -> tuple[float, float]:
        """Smallest and largest value, from a sample."""
        out = self.c
        for k, s in enumerate(self.space):
            out = along(_sample(s), out, k)
        return float(out.min()), float(out.max())

    def largest(self) -> float:
        return max(map(abs, self.bounds()))

    def through(self, f: Callable[[np.ndarray], np.ndarray], name: str = "f") -> Expansion:
        """f(self) as a Chebyshev series of f on the range of values, summed with products only."""
        lo, hi = self.bounds()
        margin = 0.05 * (hi - lo)
        a, b = lo - margin, hi + margin
        if name in ("log", "power") and lo > 0:
            a = max(a, 0.5 * lo)
        if name in ("log", "power") and hi < 0:
            b = min(b, 0.5 * hi)
        if b - a <= 1e-14 * max(abs(a), abs(b), 1e-300):
            return Expansion.constant(float(f(np.float64(0.5 * (a + b)))), self.space)
        for top in (24, 60, 160):
            line = Interval(a, b, top)
            with np.errstate(all="ignore"):
                c = line.transform(top) @ np.asarray(f(line.nodes(top)), dtype=float)
            if not np.all(np.isfinite(c)):
                raise NotApplicable(f"{name} cannot be evaluated for the values of the solution.")
            used = np.flatnonzero(np.abs(c) > 1e-15 * np.abs(c).max())
            if used[-1] < top - 3:
                break
        w = (self - 0.5 * (a + b)) * (2.0 / (b - a))
        later = latest = Expansion.constant(0.0, self.space)
        for k in range(int(used[-1]), 0, -1):  # Clenshaw's recurrence
            later, latest = latest, (w * latest) * 2.0 - later + float(c[k])
        return w * latest - later + float(c[0])


@lru_cache(maxsize=64)
def _sample(s) -> np.ndarray:
    """Values of the functions of a space at points that include the ends."""
    if isinstance(s, Point):
        return np.ones((1, 1))
    n = min(max(9, 2 * s.size + 1), 400)
    if isinstance(s, Interval):
        return np.cos(np.outer(np.pi * np.arange(n) / (n - 1), np.arange(s.size)))
    angle = 2 * np.pi * np.outer(np.arange(n) / n, np.arange(s.top + 1))
    return np.hstack([np.cos(angle), np.sin(angle[:, 1:])])


# ---------------------------------------------------------------------- functions of unknowns


def _lift(name: str, f: Callable):
    def apply(x):
        return x.through(f, name) if isinstance(x, Expansion) else float(f(x))

    return apply


def _special(name: str):
    import scipy.special

    f = getattr(scipy.special, name)

    def apply(*args):
        *order, x = args
        given = [float(v) for v in order]
        return x.through(lambda v: f(*given, v), name) if isinstance(x, Expansion) else float(f(*given, x))

    return apply


_NUMPY = {"exp": "exp", "log": "log", "sin": "sin", "cos": "cos", "tan": "tan", "sinh": "sinh", "cosh": "cosh", "tanh": "tanh"}
_NUMPY |= {"asin": "arcsin", "acos": "arccos", "atan": "arctan", "asinh": "arcsinh", "acosh": "arccosh", "atanh": "arctanh"}
FUNCTIONS: dict[str, Callable] = {name: _lift(name, getattr(np, own)) for name, own in _NUMPY.items()}
FUNCTIONS |= {name: _special(name) for name in ("erf", "erfc", "gamma", "jv", "yv", "iv", "kv")}
FUNCTIONS["sqrt"] = lambda x: x**0.5 if isinstance(x, Expansion) else math.sqrt(x)


class Compiled:
    """Expressions in coordinates and unknowns, with the known functions of the coordinates taken out.

    `known` lists these functions; the rest contains only them, numbers and the unknowns.
    """

    def __init__(self, exprs: Sequence[sp.Expr], jets: Sequence[sp.Symbol], axes: Sequence[sp.Symbol]) -> None:
        self.axes, self.known = list(axes), {}
        self._jets, self._axes = set(jets), set(axes)
        self.exprs = [self._split(sp.sympify(e)) for e in exprs]
        for e in self.exprs:
            if e.has(*NOT_ANALYTIC):
                kind = next(type(a).__name__ for a in sp.preorder_traversal(e) if isinstance(a, NOT_ANALYTIC))
                raise NotApplicable(f"{kind} of an unknown is not smooth, so it has no series (abs, sign, min, max, if).")
        self.names = list(self.known.values())
        self._functions = [sp.lambdify(self.axes, e, modules=["numpy", "scipy"]) for e in self.known]
        self._rest = sp.lambdify([*self.names, *jets], self.exprs, modules=[FUNCTIONS, "math"], cse=True, printer=_Printer)

    def _split(self, e: sp.Expr) -> sp.Expr:
        free = e.free_symbols
        if not free & self._jets:
            if not free & self._axes:
                return e
            return self.known.setdefault(e, sp.Symbol(f"_known{len(self.known)}"))
        if isinstance(e, (sp.Add, sp.Mul)):
            alone = [a for a in e.args if not a.free_symbols & self._jets]
            rest = [self._split(a) for a in e.args if a.free_symbols & self._jets]
            return e.func(self._split(e.func(*alone)), *rest) if alone else e.func(*rest)
        return e.func(*[self._split(a) for a in e.args]) if e.args else e

    def expand(self, space: Sequence) -> list[Expansion]:
        return [Expansion.of(f, space) for f in self._functions]

    def __call__(self, known: Sequence, jets: Sequence) -> list:
        return self._rest(*known, *jets)


# ----------------------------------------------------------------- the functions of an unknown


KINDS = ("taylor", "chebyshev", "fourier", "sine", "cosine", "sine-cosine", "cosine-sine", "exponential", "plane-waves")


@dataclass(frozen=True)
class Family:
    """The first functions of a series in one coordinate.

    `size` is the highest degree or the number of waves. `powers` counts the Chebyshev polynomials that are added to
    a trigonometric series for unknowns whose values or slopes do not fit its symmetry at the ends.
    """

    kind: str
    lo: float
    hi: float
    size: int
    powers: int = 0
    period: float | None = None  # of a Fourier series, if it is not the length of the domain

    @property
    def length(self) -> float:
        return self.hi - self.lo

    @cached_property
    def waves(self) -> tuple[np.ndarray, np.ndarray]:
        """Angular frequency and phase of every function cos(w (x - lo) - phase)."""
        k = np.arange(self.size + 1)
        if self.kind == "fourier":
            w = 2 * np.pi / (self.period or self.length)
            return np.concatenate([w * k, w * k[1:]]), np.repeat([0.0, 0.5 * np.pi], [len(k), len(k) - 1])
        if self.kind == "chebyshev":
            return np.zeros(0), np.zeros(0)
        half = 0.5 if "-" in self.kind else 0.0
        k = k[1:] if self.kind != "cosine" else k
        phase = 0.5 * np.pi if self.kind.startswith("sine") else 0.0
        return np.pi / self.length * (k - half), np.full(len(k), phase)

    @property
    def skip(self) -> int:
        """1 if the constant is among the waves already, so that the powers start with x."""
        return int(self.powers > 0 and self.kind in ("fourier", "cosine"))

    @property
    def polynomials(self) -> int:
        return self.size + 1 if self.kind == "chebyshev" else max(self.powers - self.skip, 0)

    @property
    def count(self) -> int:
        return len(self.waves[0]) + self.polynomials

    @cached_property
    def degrees(self) -> np.ndarray:
        """Rank of every function within its series; the powers of a mixed series always belong to it."""
        if self.kind == "chebyshev":
            return np.arange(self.size + 1)
        return np.concatenate([np.round(self.waves[0] / self.basic).astype(int), np.zeros(self.polynomials, dtype=int)])

    @property
    def basic(self) -> float:
        """Lowest frequency of which all others are multiples."""
        if self.kind == "fourier":
            return 2 * np.pi / (self.period or self.length)
        return np.pi / self.length * (0.5 if "-" in self.kind else 1.0)

    def values(self, x: np.ndarray, order: int = 0) -> np.ndarray:
        """Values of a derivative of every function at points, one column per function."""
        x, parts = np.asarray(x, dtype=float), []
        w, phase = self.waves
        if len(w):
            parts.append(w**order * np.cos(np.outer(x - self.lo, w) - phase + 0.5 * np.pi * order))
        if n := self.polynomials:
            xi = (x - 0.5 * (self.lo + self.hi)) / (0.5 * self.length)
            whole = cheb.chebvander(xi, n + self.skip - 1) @ _slope(n + self.skip, order) / (0.5 * self.length) ** order
            parts.append(whole[:, self.skip :])
        return np.hstack(parts)

    def at(self, x: float, order: int = 0) -> np.ndarray:
        """Values at one point; a sine that vanishes there is exactly zero, so that it does not couple with others."""
        out = self.values(np.array([x]), order)[0]
        w, waves = self.waves[0], len(self.waves[0])
        out[:waves] = np.where(np.abs(out[:waves]) < 1e-15 * w**order * (1 + w * abs(x - self.lo)), 0.0, out[:waves])
        return out

    def circle(self, top: int) -> Circle:
        """The circle on which the waves live; half and quarter waves use two and four lengths of the domain."""
        if self.kind == "fourier":
            return Circle(self.lo, self.period or self.length, top)
        return Circle(self.lo, 2 * np.pi / self.basic, top, (self.lo, self.hi))

    def table(self, space, order: int) -> np.ndarray:
        """Coefficients of a derivative of every function in the functions of a space."""
        if isinstance(space, Circle):
            w, phase = self.waves
            out = np.zeros((space.size, len(w)))
            k = np.round(w * space.period / (2 * np.pi)).astype(int)
            here, turned = np.flatnonzero(k <= space.top), 0.5 * np.pi * order - phase
            # cos(a + t) = cos(t) cos(a) - sin(t) sin(a); t is a multiple of pi / 2
            c, s = np.round(np.cos(turned)), np.round(np.sin(turned))
            out[k[here], here] = (w**order * c)[here]
            moving = here[k[here] > 0]
            out[space.top + k[moving], moving] = -(w**order * s)[moving]
            return out
        n = self.polynomials
        out = np.zeros((space.size, self.count))
        if n:
            slope = _slope(n + self.skip, order)[:, self.skip :] / (0.5 * self.length) ** order
            rows = min(len(slope), space.size)
            out[:rows, self.count - n :] = slope[:rows]
        if waves := self.count - n:
            fine = int(np.ceil(self.waves[0].max() * self.length)) + 32
            out[:, :waves] = space.transform(fine) @ self.values(space.nodes(fine), order)[:, :waves]
        return out

    def reach(self) -> int:
        """Degree up to which Chebyshev polynomials are needed to write the functions down."""
        w = self.waves[0].max(initial=0.0) * 0.5 * self.length
        return max(self.polynomials + self.skip - 1, int(np.ceil(w + 6 * w ** (1 / 3) + 12)) if len(self.waves[0]) else 0)

    def terms(self, x: sp.Symbol) -> list[sp.Expr]:
        """Every function as an expression; the Chebyshev polynomials as cos(k acos(xi))."""
        out, (w, phase) = [], self.waves
        lo = sp.Float(self.lo) if self.lo else sp.Integer(0)
        for f, p in zip(w, phase):
            out.append(sp.Integer(1) if f == 0 else (sp.sin if p else sp.cos)(sp.Float(f) * (x - lo)))
        middle = 0.5 * (self.lo + self.hi)
        xi = (x - sp.Float(middle)) / sp.Float(0.5 * self.length) if middle else x / sp.Float(0.5 * self.length)
        count = self.polynomials + self.skip
        powers = [sp.Integer(1) if k == 0 else xi if k == 1 else sp.cos(k * sp.acos(xi)) for k in range(count)]
        return out + powers[self.skip :]


@lru_cache(maxsize=64)
def _slope(n: int, order: int) -> np.ndarray:
    """Chebyshev coefficients of a derivative of T_0 ... T_(n-1), one column each."""
    out = np.eye(n)
    for _ in range(order):
        lower = cheb.chebder(out) if n > 1 else np.zeros((1, 1))
        out = np.vstack([lower, np.zeros((n - len(lower), n))])
    return out
