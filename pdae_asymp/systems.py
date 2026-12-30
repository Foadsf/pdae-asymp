"""Coordinates other than Cartesian ones, given by the map from them to x, y (and z).

Everything follows from the map: the metric, the operators grad, div, curl and laplacian, the elements of length, area
and volume, which coordinates close on themselves, and which reflections lead to the same point of space. In an
orthogonal system the components of vectors and matrices are physical ones, along the coordinate lines. In any other
system they are the Cartesian ones, since the directions of the lines are then no good basis.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import product

import numpy as np
import sympy as sp

from .ast_nodes import EquationSpec, ModelSpec, NormalDerivative
from .jets import NotApplicable, max_orders
from .lambdas import lambdify

FULL = (0.0, 2 * np.pi)


def _spherical(r, theta, phi):
    return r * sp.sin(theta) * sp.cos(phi), r * sp.sin(theta) * sp.sin(phi), r * sp.cos(theta)


def _bipolar(tau, sigma, a):
    below = sp.cosh(tau) - sp.cos(sigma)
    return a * sp.sinh(tau) / below, a * sp.sin(sigma) / below


def _toroidal(tau, sigma, phi, a):
    below = sp.cosh(tau) - sp.cos(sigma)
    return a * sp.sinh(tau) * sp.cos(phi) / below, a * sp.sinh(tau) * sp.sin(phi) / below, a * sp.sin(sigma) / below


# Number of coordinates, the map, and the whole range of the coordinates on which a solution may not depend at all.
KNOWN: dict[str, tuple[int, Callable, dict[int, tuple[float, float]]]] = {
    "polar": (2, lambda r, phi: (r * sp.cos(phi), r * sp.sin(phi)), {1: FULL}),
    "cylindrical": (3, lambda r, phi, z: (r * sp.cos(phi), r * sp.sin(phi), z), {1: FULL}),
    "spherical": (3, _spherical, {1: (0.0, np.pi), 2: FULL}),
    "elliptic": (2, lambda mu, nu, a: (a * sp.cosh(mu) * sp.cos(nu), a * sp.sinh(mu) * sp.sin(nu)), {}),
    "parabolic": (2, lambda s, t: (s * t, (t**2 - s**2) / 2), {}),
    "bipolar": (2, _bipolar, {}),
    "toroidal": (3, _toroidal, {2: FULL}),
}


def _others(e: sp.Expr) -> set[sp.Expr]:
    """The largest parts that are neither rational nor square roots nor made of sin, cos, sinh and cosh."""
    if e.is_Atom:
        return set()
    if isinstance(e, sp.Pow):
        return _others(e.base) if e.exp.is_Rational and e.exp.q <= 2 else {e}
    if isinstance(e, (sp.Add, sp.Mul)):
        return set().union(*(_others(a) for a in e.args))
    return set() if isinstance(e, (sp.sin, sp.cos, sp.sinh, sp.cosh)) else {e}


def _of_one_angle(e: sp.Expr) -> tuple[sp.Expr, list[tuple[sp.Expr, bool]]]:
    """`e` with sin(4 x) and cos(4 x) written in sin(x) and cos(x) if both angles occur, and all such angles x.

    As functions of their own they hide that a fraction can be reduced, for example by 1 + 4 cos(x) cos(4 x) - 4 sin(x) sin(4 x)
    = 1 + 4 cos(5 x). The second item of a pair is True for sinh and cosh.
    """
    shared = []
    for (sin, cos), hyperbolic in (((sp.sin, sp.cos), False), ((sp.sinh, sp.cosh), True)):
        found: dict[sp.Expr, set[sp.Rational]] = {}
        for f in e.atoms(sin, cos):
            number, rest = f.args[0].as_coeff_Mul()
            if number.is_Rational and rest != 1:
                found.setdefault(rest, set()).add(number)
        for rest, numbers in found.items():
            if len(numbers) < 2:
                continue
            unit = sp.gcd_list(sorted(numbers))
            x = unit * rest
            new = {cos(n * rest): sp.chebyshevt(abs(n / unit), cos(x)) for n in numbers}
            new |= {sin(n * rest): sp.sign(n) * sin(x) * sp.chebyshevu(abs(n / unit) - 1, cos(x)) for n in numbers}
            e = e.xreplace(new)
            shared.append((x, hyperbolic))
    return e, shared


def _of_many_angles(e: sp.Expr, x: sp.Expr, hyperbolic: bool) -> sp.Expr:
    """A product whose factors hold cos(5 x) in the place of 16 cos(x)^5 - 20 cos(x)^3 + 5 cos(x)."""
    sin, cos, unit = (sp.sinh, sp.cosh, sp.Integer(1)) if hyperbolic else (sp.sin, sp.cos, sp.I)
    z = sp.Dummy("z")
    waves = {cos(x): (z + 1 / z) / 2, sin(x): (z - 1 / z) / (2 * unit)}
    out = sp.Integer(1)
    for factor in sp.Mul.make_args(e):
        base, power = factor.as_base_exp()
        if not base.is_Add or not base.has(*waves):
            out *= factor
            continue
        above, below = sp.fraction(sp.together(base.xreplace(waves)))
        top = sp.degree(below, z)
        parts = {n - top: k / sp.Poly(below, z).LC() for (n,), k in sp.Poly(sp.expand(above), z).terms()}
        total = parts.get(0, sp.Integer(0))
        for n in range(1, max(abs(k) for k in parts) + 1):
            up, down = parts.get(n, sp.Integer(0)), parts.get(-n, sp.Integer(0))
            total += sp.expand(up + down) * cos(n * x) + sp.expand(unit * (up - down)) * sin(n * x)
        out *= total**power
    return out


def _reduced(e: sp.Expr, keep: str) -> sp.Expr:
    """`e` as a fraction in lowest terms; squares of the other one of sin and cos (sinh and cosh) are replaced."""
    e = e.replace(sp.tan, lambda x: sp.sin(x) / sp.cos(x)).replace(sp.tanh, lambda x: sp.sinh(x) / sp.cosh(x))
    e, angles = _of_one_angle(e)
    names, squares = {f: sp.Dummy("f") for f in _others(e)}, []
    e = e.xreplace(names)
    for x in sorted({f.args[0] for f in e.atoms(sp.sin, sp.cos)}, key=str):
        s, c = names.setdefault(sp.sin(x), sp.Dummy("s")), names.setdefault(sp.cos(x), sp.Dummy("c"))
        squares.append((s, 1 - c**2) if keep == "cos" else (c, 1 - s**2))
    for x in sorted({f.args[0] for f in e.atoms(sp.sinh, sp.cosh)}, key=str):
        s, c = names.setdefault(sp.sinh(x), sp.Dummy("s")), names.setdefault(sp.cosh(x), sp.Dummy("c"))
        squares.append((s, c**2 - 1) if keep == "cos" else (c, 1 + s**2))
    e = e.xreplace(names)
    for p in sorted((p for p in e.atoms(sp.Pow) if p.exp.is_Rational and p.exp.q == 2), key=sp.count_ops):
        r = names.setdefault(sp.sqrt(p.base.xreplace({v: k for k, v in names.items()})), sp.Dummy("r"))
        if all(r is not q for q, _ in squares):
            squares.append((r, p.base))
        e = e.xreplace({p: r**p.exp.p})

    def low(part: sp.Expr) -> sp.Expr:
        for g, square in reversed(squares):
            if part.has(g):
                terms = sp.Poly(part, g).terms()
                part = sp.expand(sp.Add(*[k * square ** (n // 2) * g ** (n % 2) for (n,), k in terms]))
        return part

    above, below = sp.fraction(sp.together(e))
    above, below = low(sp.expand(above)), low(sp.expand(below))
    above, below = sp.fraction(sp.cancel(above / below))
    out = ((sp.factor(above) if angles else sp.factor_terms(above)) / sp.factor(below)).xreplace({v: k for k, v in names.items()})
    for x, hyperbolic in angles:
        out = _of_many_angles(out, x, hyperbolic)
    return out


def _choices(e: sp.Expr) -> tuple[str, ...]:
    """Which functions `_reduced` may keep. With several angles the result is written in their multiples in any case."""
    return ("cos",) if _of_one_angle(sp.sympify(e))[1] else ("cos", "sin")


@dataclass(frozen=True)
class Fold:
    """A map of the coordinates that leads to the same point of space, such as (r, phi) to (-r, phi + pi)."""

    slope: tuple[int, ...]  # 1 or -1 for every coordinate
    shift: tuple[float, ...]
    turns: tuple[int, ...]  # sign that every direction of the frame gets


@dataclass
class CoordinateSystem:
    """A map from the coordinates q to Cartesian ones."""

    name: str
    cartesian: tuple[str, ...]
    names: tuple[str, ...]  # all coordinates of the system, also those that are no domains
    symbols: tuple[sp.Symbol, ...]
    place: tuple[sp.Expr, ...]  # x, y, z as expressions
    lo: tuple[float, ...]
    hi: tuple[float, ...]
    hidden: frozenset[str] = frozenset()  # nothing depends on these

    def __post_init__(self) -> None:
        if len(self.names) != len(self.cartesian):
            raise NotApplicable(f"{self.name}: {len(self.cartesian)} Cartesian coordinates need as many others.")
        if self._jacobian_at_middle() < 1e-12:
            raise NotApplicable(f"The map of the coordinates {', '.join(self.names)} is not invertible.")

    def _middle(self) -> np.ndarray:
        lo, hi = np.array(self.lo), np.array(self.hi)
        return lo + (hi - lo) * (0.31 + 0.11 * np.arange(len(lo)))

    def _jacobian_at_middle(self) -> float:
        m = sp.Matrix(self.place).jacobian(self.symbols).subs(dict(zip(self.symbols, self._middle())))
        value = np.array(m.evalf(), dtype=float)
        return abs(np.linalg.det(value)) / max(np.abs(value).max(), 1e-300) ** len(value)

    # ------------------------------------------------------------------------------ metric

    def _simple(self, e: sp.Expr) -> sp.Expr:
        """In lowest terms, with sin^2 + cos^2 = 1 and the like taken into account; exactly 0 if it is 0."""
        e = sp.sympify(e)
        if not e.free_symbols:
            return sp.nsimplify(e) if e.is_Rational else e
        some = np.random.default_rng(1).random((7, len(self.lo))) * np.subtract(self.hi, self.lo) + self.lo
        terms = lambdify(self.symbols, list(sp.Add.make_args(e)), "numpy")(*some.T)
        terms = np.array([np.broadcast_to(np.asarray(v, dtype=float), (7,)) for v in terms])
        if np.all(np.abs(terms.sum(axis=0)) <= 1e-13 * np.abs(terms).max()):
            return sp.Integer(0)
        return min((_reduced(e, keep) for keep in _choices(e)), key=sp.count_ops)

    def _root(self, e: sp.Expr, again: bool = True) -> sp.Expr:
        """The square root of something positive; squares leave it, with the sign that they have inside the domain."""
        found = []
        for keep in _choices(e):
            whole = sp.Integer(1)
            for part, turn in zip(sp.fraction(_reduced(sp.sympify(e), keep)), (1, -1)):
                number, factors = sp.factor_list(part)
                inside = abs(number)
                for f, k in factors:
                    f = f * self._sign(f) if self._sign(f) else sp.Abs(f)
                    whole *= f ** (turn * (k // 2))
                    inside *= f ** (k % 2)
                rest = sp.sqrt(sp.factor_terms(sp.expand(inside)))
                if again and inside.free_symbols:  # cosh^2 - 1 is a square as well
                    rest = self._root(inside, again=False)
                whole *= rest**turn
            found.append(whole)
        return min(found, key=lambda v: (sum(p.exp.is_Rational and p.exp.q == 2 for p in v.atoms(sp.Pow)), sp.count_ops(v)))
    def _sign(self, f: sp.Expr) -> int:
        """1 or -1 if an expression has this sign everywhere inside the domain."""
        some = np.random.default_rng(1).random((60, len(self.lo))) * np.subtract(self.hi, self.lo) + self.lo
        value = np.broadcast_to(lambdify(self.symbols, f, "numpy")(*some.T), (60,))
        return int(np.sign(value[0])) if np.all(value > 0) or np.all(value < 0) else 0
    @cached_property
    def jacobian(self) -> sp.Matrix:
        return sp.Matrix(self.place).jacobian(self.symbols)

    @cached_property
    def metric(self) -> sp.Matrix:
        return (self.jacobian.T * self.jacobian).applyfunc(self._simple)

    @cached_property
    def inverse_metric(self) -> sp.Matrix:
        if self.orthogonal:
            return sp.diag(*[self._simple(1 / self.metric[i, i]) for i in range(len(self.names))])
        return (self.metric.adjugate() / self._simple(self.metric.det())).applyfunc(self._simple)

    @cached_property
    def orthogonal(self) -> bool:
        return self.metric.is_diagonal()

    @cached_property
    def volume(self) -> sp.Expr:
        return self._root(self.metric.det())

    @cached_property
    def frame(self) -> sp.Matrix:
        """The directions of vector components, as Cartesian columns."""
        n = len(self.names)
        if not self.orthogonal:
            return sp.eye(n)
        scale = [self._root(self.metric[i, i]) for i in range(n)]
        return sp.Matrix(n, n, lambda i, j: self._simple(self.jacobian[i, j] / scale[j]))

    @cached_property
    def along(self) -> sp.Matrix:
        """Derivative in direction i of the frame = sum of along[i, j] * d/dq_j."""
        if self.orthogonal:
            return sp.diag(*[1 / self._root(self.metric[i, i]) for i in range(len(self.names))])
        return (self.jacobian.adjugate().T / self._simple(self.jacobian.det())).applyfunc(self._simple)

    @cached_property
    def turning(self) -> dict[tuple[int, int, int], sp.Expr]:
        """(i, k, j): component i of the change of direction k of the frame along direction j."""
        n, out = len(self.names), {}
        if self.orthogonal:
            for i, k, j in product(range(n), repeat=3):
                value = sum(self.along[j, m] * self.frame[:, i].dot(self.frame[:, k].diff(self.symbols[m])) for m in range(n))
                if (value := self._simple(value)) != 0:
                    out[i, k, j] = value
        return out

    @cached_property
    def handed(self) -> int:
        """1 for a right-handed frame, -1 for a left-handed one such as that of parabolic coordinates."""
        det = self.frame.subs(dict(zip(self.symbols, self._middle()))).evalf().det()
        return 1 if det > 0 else -1

    # --------------------------------------------------------------------------- operators

    def _d(self, f: sp.Expr, j: int) -> sp.Expr:
        f = sp.sympify(f)
        if self.names[j] in self.hidden or not f.has(self.symbols[j]):
            return sp.Integer(0)
        return sp.diff(f, self.symbols[j])

    def _in_direction(self, f: sp.Expr, i: int) -> sp.Expr:
        return sp.Add(*[self.along[i, j] * self._d(f, j) for j in range(len(self.names)) if self.along[i, j] != 0])

    def gradient(self, f: sp.Expr) -> list[sp.Expr]:
        return [self._in_direction(f, i) for i in range(len(self.names))]

    def vector_gradient(self, v: Sequence[sp.Expr]) -> list[list[sp.Expr]]:
        """Row i, column j: the change of component i in direction j."""
        n = range(len(self.names))
        turn = self.turning
        return [
            [self._in_direction(v[i], j) + sp.Add(*[turn[i, k, j] * v[k] for k in n if (i, k, j) in turn]) for j in n] for i in n
        ]

    def divergence(self, v: Sequence[sp.Expr]) -> sp.Expr:
        rows = self.vector_gradient(v)
        return sp.Add(*[rows[i][i] for i in range(len(rows))])

    def tensor_divergence(self, s: Sequence[Sequence[sp.Expr]]) -> list[sp.Expr]:
        """Component i is the divergence of row i, as for a stress."""
        n, turn, out = range(len(self.names)), self.turning, []
        for i in n:
            total = [self._in_direction(s[i][j], j) for j in n]
            total += [turn[i, k, j] * s[k][j] for j in n for k in n if (i, k, j) in turn]
            total += [turn[j, k, j] * s[i][k] for j in n for k in n if (j, k, j) in turn]
            out.append(sp.Add(*total))
        return out

    def curl(self, v: Sequence[sp.Expr]) -> sp.Expr | list[sp.Expr]:
        g = self.vector_gradient(v)
        if len(g) == 2:
            return self.handed * (g[1][0] - g[0][1])
        return [self.handed * (g[(i + 2) % 3][(i + 1) % 3] - g[(i + 1) % 3][(i + 2) % 3]) for i in range(3)]

    def laplacian(self, f: sp.Expr) -> sp.Expr:
        n, out = range(len(self.names)), []
        for i, j in product(n, repeat=2):
            if self.inverse_metric[i, j] != 0:
                out.append(self.inverse_metric[i, j] * self._d(self._d(f, i), j))
        for j in n:
            out.append(self._drift[j] * self._d(f, j))
        return sp.Add(*out)

    @cached_property
    def _drift(self) -> list[sp.Expr]:
        n = range(len(self.names))
        flux = self.volume * self.inverse_metric
        return [self._simple(sum(sp.diff(flux[i, j], self.symbols[i]) for i in n) / self.volume) for j in n]

    def normal_derivative(self, f: sp.Expr, axis: str, end: int) -> sp.Expr:
        """Along the outward normal of the surface on which a coordinate has its lowest (-1) or highest (1) value."""
        i, g = self.names.index(axis), self.inverse_metric
        size = self._root(1 / g[i, i])
        return end * sp.Add(*[size * g[i, j] * self._d(f, j) for j in range(len(self.names)) if g[i, j] != 0])

    # ---------------------------------------------------------------------------- elements

    def element(self, fixed: set[str]) -> Callable[[Mapping[str, np.ndarray]], np.ndarray]:
        """Length, area or volume per step of the coordinates that are not fixed, over the whole range of hidden ones."""
        free = [i for i, n in enumerate(self.names) if n not in fixed]
        if not free:
            return lambda points: np.ones(np.size(next(iter(points.values()), 0)))
        part = self.metric.extract(free, free).det()
        f = lambdify(self.symbols, part, "numpy")
        own = [i for i in free if self.names[i] in self.hidden]
        grids = [np.polynomial.legendre.leggauss(24) for _ in own]
        rules = [(0.5 * (self.hi[i] - self.lo[i]) * (x + 1) + self.lo[i], 0.5 * (self.hi[i] - self.lo[i]) * w)
                 for i, (x, w) in zip(own, grids)]  # fmt: skip

        def of(points: Mapping[str, np.ndarray]) -> np.ndarray:
            size, total = max(np.size(v) for v in points.values()), 0.0
            here = [np.broadcast_to(np.asarray(points.get(n, 0.0), dtype=float), (size,)) for n in self.names]
            for choice in product(*(range(len(x)) for x, _ in rules)):
                now, weight = list(here), 1.0
                for i, (x, w), k in zip(own, rules, choice):
                    now[i], weight = np.full(size, x[k]), weight * w[k]
                total = total + weight * np.sqrt(np.maximum(np.broadcast_to(f(*now), (size,)), 0.0))
            return total

        return of

    def size(self, fixed: Mapping[str, float]) -> float:
        """Length, area or volume of the domain, or of the place where some coordinates are fixed."""
        free = [i for i, n in enumerate(self.names) if n not in fixed and n not in self.hidden]
        x, w = np.polynomial.legendre.leggauss(40)
        grids = np.meshgrid(*(0.5 * (self.hi[i] - self.lo[i]) * (x + 1) + self.lo[i] for i in free), indexing="ij")
        weights = np.prod(np.meshgrid(*(0.5 * (self.hi[i] - self.lo[i]) * w for i in free), indexing="ij"), axis=0)
        points = {self.names[i]: g.ravel() for i, g in zip(free, grids)} | {n: np.full(weights.size, v) for n, v in fixed.items()}
        return float(np.ravel(weights) @ self.element(set(fixed))(points))

    # --------------------------------------------------------------------- places in space

    def to_cartesian(self, points: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        size = max(np.size(v) for v in points.values())
        q = [np.asarray(points.get(n, self.lo[i]), dtype=float) for i, n in enumerate(self.names)]
        found = lambdify(self.symbols, self.place, "numpy")(*q)
        return {n: np.broadcast_to(np.asarray(v, dtype=float), (size,)) for n, v in zip(self.cartesian, found)}

    def from_cartesian(self, points: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The coordinates of points in space; Newton's method from the closest of many places."""
        wanted = np.column_stack([np.asarray(points[n], dtype=float).ravel() for n in self.cartesian])
        dims, lo, hi = len(self.names), np.array(self.lo), np.array(self.hi)
        count = {1: 400, 2: 60}.get(dims, 24)
        axes = [a + (b - a) * (np.arange(count) + 0.5) / count for a, b in zip(lo, hi)]
        grid = np.column_stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")])
        place = lambdify(self.symbols, self.place, "numpy")
        slope = lambdify(self.symbols, list(self.jacobian), "numpy")

        def at(f, q: np.ndarray, m: int) -> np.ndarray:
            return np.column_stack([np.broadcast_to(np.asarray(v, dtype=float), (len(q),)) for v in f(*q.T)]).reshape(len(q), m)

        from scipy.spatial import cKDTree

        q = grid[cKDTree(at(place, grid, dims)).query(wanted)[1]]
        size = max(1.0, np.abs(wanted).max(initial=0.0))
        for _ in range(60):
            gap = wanted - at(place, q, dims)
            if np.abs(gap).max(initial=0.0) < 1e-15 * size:
                break
            step = np.einsum("pij,pj->pi", np.linalg.pinv(at(slope, q, dims * dims).reshape(-1, dims, dims), rcond=1e-12), gap)
            much = np.max(np.abs(step) / (0.1 * (hi - lo)), axis=1)
            q = q + step / np.maximum(much, 1.0)[:, None]
        for k, (a, b) in enumerate(zip(lo, hi)):  # across the seam, and a hair beyond an end
            if self.names[k] in self.periodic:
                q[:, k] = a + np.mod(q[:, k] - a, b - a)
            near = 1e-9 * (b - a)
            q[(q[:, k] < a) & (q[:, k] > a - near), k] = a
            q[(q[:, k] > b) & (q[:, k] < b + near), k] = b
        gap = np.abs(wanted - at(place, q, dims)).max(axis=1, initial=0.0)
        if np.any(gap > 1e-9 * size) or np.any(q < lo) or np.any(q > hi):
            worst = int(np.argmax(np.maximum(gap, np.max(np.maximum(lo - q, q - hi), axis=1))))
            where = ", ".join(f"{n}={v:g}" for n, v in zip(self.cartesian, wanted[worst]))
            raise ValueError(f"The point {where} is outside the domain.")
        return dict(zip(self.names, q.T))

    # ----------------------------------------------------------------------------- symmetry

    def _alike(self, slope: Sequence[int], shift: Sequence[float]) -> tuple[int, ...] | None:
        """Whether q and slope*q + shift are the same point; if so, how the directions of the frame turn."""
        q = np.random.default_rng(5).random((5, len(self.names))) * np.subtract(self.hi, self.lo) + self.lo
        p = np.array(slope) * q + np.array(shift)
        a, b = (np.array([v * np.ones(5) for v in self._place(*x.T)], dtype=float) for x in (q, p))
        if not np.allclose(a, b, rtol=0, atol=1e-10 * max(1.0, np.abs(a).max())):
            return None
        a, b = (np.array([v * np.ones(5) for v in self._directions(*x.T)], dtype=float) for x in (q, p))
        n, turns = len(self.names), []
        a, b = a.reshape(n, n, 5), b.reshape(n, n, 5)
        for j in range(n):
            sign = 1 if np.sum(a[:, j] * b[:, j]) > 0 else -1
            if not np.allclose(a[:, j], sign * b[:, j], rtol=0, atol=1e-9):
                return None
            turns.append(sign)
        return tuple(turns)

    @cached_property
    def _place(self):
        return lambdify(self.symbols, self.place, "numpy")

    @cached_property
    def _directions(self):
        """The frame as a formula that also holds beyond the ends of the domain, where a radius is negative."""
        return lambdify(self.symbols, list(self.frame), "numpy")

    @cached_property
    def periodic(self) -> frozenset[str]:
        """Coordinates whose two ends are the same place."""
        out = set()
        for i, name in enumerate(self.names):
            shift = [0.0] * len(self.names)
            shift[i] = self.hi[i] - self.lo[i]
            if self._alike([1] * len(self.names), shift) is not None:
                out.add(name)
        return frozenset(out)

    @cached_property
    def folds(self) -> list[Fold]:
        """Reflections about the end of a coordinate that, perhaps with half a turn of others, change nothing."""
        n, choices = len(self.names), []
        for i, name in enumerate(self.names):
            lo, hi = self.lo[i], self.hi[i]
            own = [(1, 0.0, False), (-1, 2 * lo, True), (-1, 2 * hi, True), (-1, lo + hi, False)]
            choices.append(own + ([(1, 0.5 * (hi - lo), False)] if name in self.periodic else []))
        out: list[Fold] = []
        for chosen in product(*choices):
            ends = [i for i, c in enumerate(chosen) if c[2] and self.names[i] not in self.periodic]
            if len(ends) != 1 or self.names[ends[0]] in self.hidden:
                continue
            slope, shift = tuple(c[0] for c in chosen), tuple(c[1] for c in chosen)
            turns = self._alike(slope, shift)
            if turns is not None and all(f.slope != slope or not np.allclose(f.shift, shift) for f in out):
                out.append(Fold(slope, shift, turns))
        return out if n else []


    @cached_property
    def cuts(self) -> dict[str, float]:
        """Coordinates that begin or end where nothing ends in space, such as mu = 0 between the foci of an ellipse.

        The equation does not degenerate there as it does on an axis, and yet there is no boundary.
        """
        out, f = {}, lambdify(self.symbols, self.metric.det(), "numpy")
        for fold in self.folds:
            for i, name in enumerate(self.names):
                about = 0.5 * fold.shift[i]
                if fold.slope[i] == -1 and name not in self.periodic and about in (self.lo[i], self.hi[i]):
                    some = np.random.default_rng(3).random((9, len(self.lo))) * np.subtract(self.hi, self.lo) + self.lo
                    inside = np.abs(f(*some.T) * np.ones(9)).max()
                    some[:, i] = about
                    if np.abs(f(*some.T) * np.ones(9)).max() > 1e-12 * inside:
                        out[name] = about
        return out


# ------------------------------------------------------------------------ equations of a model


def open_cuts(model: ModelSpec) -> list[str]:
    """The cuts at which the user prescribes nothing, so that the unknowns have to go on across them."""
    system = model.metadata.get("system")
    out = []
    for name, at in (system.cuts if system else {}).items():
        x = model.domains[name].symbol
        held = [dict(zip(s.variables, s.point)).get(x) for e in model.boundary_equations for s in e.residual.atoms(sp.Subs)]
        if not any(p is not None and p.is_number and abs(float(p) - at) < 1e-9 for p in held):
            out.append(name)
    return out


def refuse_cuts(model: ModelSpec, crossed=()) -> None:
    """Only series that go on across a cut can be used there."""
    for name in open_cuts(model):
        if name not in crossed:
            system = model.metadata["system"]
            others = " or ".join(sorted(system.periodic - system.hidden)) or "the other coordinate"
            raise NotApplicable(
                f"{name} = {system.cuts[name]:g} lies inside the domain in space, and the unknowns must go on across it. "
                f"Choose a Fourier series for {others} (or polynomials, if it is symmetric), or give conditions there."
            )


def cartesian(names: Sequence[str], domains: Mapping) -> CoordinateSystem:
    symbols = tuple(domains[n].symbol for n in names)
    ends = tuple(domains[n].start for n in names), tuple(domains[n].end for n in names)
    return CoordinateSystem("cartesian", tuple(names), tuple(names), symbols, symbols, *ends)


def without_normals(e: sp.Expr, system: CoordinateSystem, axis: str, end: int) -> sp.Expr:
    """The normal derivatives of a condition at an end of a coordinate as ordinary ones."""
    return e.replace(lambda v: isinstance(v, NormalDerivative), lambda v: system.normal_derivative(v.args[0], axis, end))


def cleared(residual: sp.Expr, system: CoordinateSystem) -> sp.Expr:
    """An equation times the common denominator of its coefficients, for example r^2, which is zero on the axis.

    A factor that all terms share, such as the metric in the Laplace equation, is left out as well.
    """
    own, unknown = set(system.symbols), sp.core.function.AppliedUndef
    if system.name == "cartesian" or not residual.free_symbols & own:
        return residual
    # Known values may already stand at their place, as in `at(r = 1): T := x`.
    residual = residual.replace(lambda e: isinstance(e, sp.Subs) and not e.has(unknown), lambda e: e.doit())
    parts: dict[sp.Expr, list[sp.Expr]] = {}
    for term in sp.Add.make_args(sp.expand(residual)):
        known, rest = [], []
        for f in sp.Mul.make_args(term):
            known_one = f.is_number or f.free_symbols & own and not f.has(unknown, sp.Derivative)
            (known if known_one else rest).append(f)
        parts.setdefault(sp.Mul(*rest), []).append(sp.Mul(*known))
    found = {rest: sp.fraction(system._simple(sp.Add(*known))) for rest, known in parts.items()}
    found = {rest: part for rest, part in found.items() if part[0] != 0}
    if not found:
        return sp.Integer(0)
    below = sp.lcm_list([b for _, b in found.values()])
    above = sp.gcd_list([a for a, _ in found.values()])
    factor = sp.Mul(*[f**k for f, k in sp.factor_list(below)[1] if f.free_symbols & own])
    factor /= sp.Mul(*[f**k for f, k in sp.factor_list(above)[1] if f.free_symbols & own])
    return sp.Add(*[sp.cancel(a * factor / b) * rest for rest, (a, b) in found.items()])

def seams(model: ModelSpec, system: CoordinateSystem, space) -> list[EquationSpec]:
    """At both ends of a coordinate that closes on itself the unknowns and their slopes agree."""
    out = []
    exprs = [space.lower(e.residual) for e in model.equations]
    for name in system.names:
        if name in system.hidden or name not in system.periodic:
            continue
        d = model.domains[name]
        held = {f for e in model.boundary_equations for f in _pinned(e.residual, d.symbol)}
        for field, order in max_orders(space, exprs, name).items():
            decl = model.fields[field]
            if name not in decl.domain_args or field in held:
                continue
            value = decl.symbol_or_func(*[model.domains[n].symbol for n in decl.domain_args])
            for k in range(order):
                e = sp.Derivative(value, (d.symbol, k)) if k else value
                a, b = (sp.Subs(e, d.symbol, sp.Integer(int(v)) if v == int(v) else sp.Float(v, 17)) for v in (d.start, d.end))
                text = f"{field} goes on across the seam of {name}" + (f" (derivative {k})" if k else "")
                out.append(EquationSpec(a, b, "boundary", raw_text=text))
    return out


def _pinned(e: sp.Expr, x: sp.Symbol) -> set[str]:
    """Unknowns for which an expression holds at a fixed value of a coordinate."""
    return {
        f.func.__name__ for s in e.atoms(sp.Subs) if x in s.variables for f in s.expr.atoms(sp.core.function.AppliedUndef)
    }
