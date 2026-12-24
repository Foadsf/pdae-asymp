"""The first moments of diffusion when start and boundary values contradict each other.

Take A(x) u_t = B(x) u_xx + C(x) u_x + D(x) u + f and the distance d to an end of the domain. Near that end and shortly
after the start the solution contains the products d^m W_j of powers and

    W_j = w^j i^j erfc(d / w),   w = sqrt(4 a t),   a = B / A at the end,

with the repeated integrals of the error function. No polynomial can imitate them. Because dW_j/dd = -W_(j-1) and
dW_j/dt = a W_(j-2), the equation turns products into products. So the factors of all products follow from comparing
coefficients, just like the coefficients of the polynomials, and one free number per order j remains. The boundary
conditions determine it. What is left out has a high power of w, so the functions serve for the first stretch of time.

If A vanishes at the end like a0 d, as the velocity of a flow along a wall does, the layer grows with the cube root of
time instead. With a = B / a0 the functions are

    W_j = w^j F_j(d / w),   w = (9 a t)^(1/3),   F_j(z) = exp(-z^3) U((2 + j)/3, 2/3, z^3)

with Kummer's function U. Since F_j'' = 3 z (j F_j - z F_j'), the products w^i z^m F_j and w^i z^m F_j' with z = d / w
are closed as well.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sympy as sp

from .jets import Jet, NotApplicable
from .tps import Series, compile_series

Terms = dict[tuple[int, ...], float]  # factors of the products d^m W_j; at a wall (i, m, k) stands for w^i z^m and slope k of F_j


def repeated_erfc(top: int, z: np.ndarray) -> np.ndarray:
    """i^j erfc(z) for j = 0 ... top as rows, for z >= 0, with small relative errors.

    The recurrence 2 j y_j = y_(j-2) - 2 z y_(j-1) loses digits upwards if z is not small; downwards all terms add up.
    """
    from scipy.special import erfc

    out = np.zeros((top + 1, len(z)))
    before, now = 2 / np.sqrt(np.pi) * np.exp(-(z**2)), erfc(z)
    out[0] = now
    for j in range(1, top + 1):
        before, now = now, (before - 2 * z * now) / (2 * j)
        out[j] = now
    far = z > 0.7
    if top and far.any():
        v, above = z[far], np.zeros(int(far.sum()))
        here, kept = np.full(len(v), 1e-250), np.zeros((top + 1, len(v)))
        for j in range(top + 400, 0, -1):  # from y_(j+1), y_j to y_(j-1)
            above, here = here, 2 * (j + 1) * above + 2 * v * here
            if j - 1 <= top:
                kept[j - 1] = here
            big = here > 1e200
            if big.any():
                above[big], here[big] = above[big] * 1e-200, here[big] * 1e-200
                kept[:, big] *= 1e-200
        out[:, far] = kept * (erfc(v) / kept[0])
    return out


def along(terms: Terms) -> Terms:
    """Derivative with respect to d."""
    out: Terms = {}
    for (m, j), v in terms.items():
        out[m, j - 1] = out.get((m, j - 1), 0.0) - v
        if m:
            out[m - 1, j] = out.get((m - 1, j), 0.0) + m * v
    return out


def later(terms: Terms, a: float) -> Terms:
    """Derivative with respect to time."""
    return {(m, j - 2): a * v for (m, j), v in terms.items()}


def onset_terms(order: int, top: int, factors: np.ndarray) -> Terms:
    """W_order and the products that the equation demands with it, up to m + j = top.

    `factors` holds the power series in d of A, B, C and D as rows, with C for the derivative towards growing d.
    """
    a0, b0 = factors[0, 0], factors[1, 0]
    a = b0 / a0
    out: Terms = {}
    residual: Terms = {}

    def add(m: int, j: int, v: float) -> None:
        out[m, j] = out.get((m, j), 0.0) + v
        term = {(m, j): v}
        slope = along(term)
        for sign, row, part in ((1, 0, later(term, a)), (-1, 1, along(slope)), (-1, 2, slope), (-1, 3, term)):
            for (p, q), u in part.items():
                for i, g in enumerate(factors[row]):
                    if g and p + i + q <= top:
                        residual[p + i, q] = residual.get((p + i, q), 0.0) + sign * g * u

    add(0, order, 1.0)
    for degree in range(order - 2, top - 1):
        while True:
            left = [key for key, v in residual.items() if sum(key) == degree and v]
            if not left:
                break
            m, j = max(left)
            v = residual[m, j]
            # The product (m + 1, j + 1) contributes 2 B (m + 1) to (m, j), and otherwise only to fewer powers of d.
            add(m + 1, j + 1, -v / (2 * b0 * (m + 1)))
            residual[m, j] = 0.0
    return out


def wall_functions(top: int, z: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """F_j and its slope for j = 0 ... top.

    Downwards 3 F_(j-3) = j F_j - z F_j' has only positive terms.
    """
    from scipy.special import hyperu

    first = max(top, 15) + 2  # SciPy's function loses digits at lower orders
    s, fade = z**3, np.exp(-(z**3))
    out = {j: (fade * hyperu((2 + j) / 3, 2 / 3, s), -3 * fade * hyperu(j / 3, 1 / 3, s)) for j in range(first - 2, first + 1)}
    for j in range(first, 2, -1):
        value = (j * out[j][0] - z * out[j][1]) / 3
        out[j - 3] = value, (j - 1) * out[j][1] / 3 - 3 * z**2 * value
    return out


def _collect(pairs) -> Terms:
    out: Terms = {}
    for key, v in pairs:
        if v:
            out[key] = out.get(key, 0.0) + v
    return out


def along_wall(terms: Terms, j: int) -> Terms:
    """Derivative with respect to d, next to a wall."""

    def parts():
        for (i, m, slope), v in terms.items():
            yield (i - 1, m - 1, slope), m * v
            if slope:
                yield (i - 1, m + 1, 0), 3 * j * v
                yield (i - 1, m + 2, 1), -3 * v
            else:
                yield (i - 1, m, 1), v

    return _collect(parts())


def later_wall(terms: Terms, j: int, a: float) -> Terms:
    """Derivative with respect to time, next to a wall, where dw/dt = 3 a / w^2."""

    def parts():
        for (i, m, slope), v in terms.items():
            yield (i - 3, m, slope), 3 * a * (i - m) * v
            if slope:
                yield (i - 3, m + 2, 0), -9 * a * j * v
                yield (i - 3, m + 3, 1), 9 * a * v
            else:
                yield (i - 3, m + 1, 1), -3 * a * v

    return _collect(parts())


def _left_over(terms: Terms, j: int, rows: list[list[float]], power: int) -> dict[tuple[int, int], float]:
    """What remains of the equation at one power of w: the factors of z^m F_j and z^m F_j'."""
    a = rows[1][0] / rows[0][1]
    slope = along_wall(terms, j)
    out: dict[tuple[int, int], float] = {}
    for sign, row, part in ((1, 0, later_wall(terms, j, a)), (-1, 1, along_wall(slope, j)), (-1, 2, slope), (-1, 3, terms)):
        for (i, m, k), v in part.items():
            n = power - i
            if 0 <= n < len(rows[row]) and rows[row][n]:
                out[m + n, k] = out.get((m + n, k), 0.0) + sign * rows[row][n] * v
    return out


def wall_terms(order: int, top: int, factors: np.ndarray) -> Terms:
    """W_order and the corrections up to w^top that the equation demands with it, where A = factors[0, 1] d + ...

    At every power of w a polynomial times F_j and another one times its slope cancel what the lower powers leave over.
    """
    rows = [[float(g) for g in row] for row in factors]
    rows[0][0] = 0.0
    leading = [[0.0, rows[0][1]], [rows[1][0]], [], []]
    size = lambda m: (max(m, 1) / (3 * np.e)) ** (m / 3)  # largest value of z^m exp(-z^3)  # noqa: E731
    out: Terms = {(order, 0, 0): 1.0}
    for power in range(order + 1, top + 1):
        wrong = _left_over(out, order, rows, power - 2)
        if not wrong:
            continue
        keys = [(m, k) for m in range(4 * (power - order) + 2) for k in (0, 1)]
        columns = [_left_over({(power, m, k): 1 / size(m)}, order, leading, power - 2) for m, k in keys]
        places = {key: n for n, key in enumerate(sorted({*wrong, *(key for c in columns for key in c)}))}
        matrix, right = np.zeros((len(places), len(keys))), np.zeros(len(places))
        for col, column in enumerate(columns):
            for key, v in column.items():
                matrix[places[key], col] = v * size(key[0])
        for key, v in wrong.items():
            right[places[key]] = -v * size(key[0])
        found = np.linalg.lstsq(matrix, right, rcond=1e-13)[0]
        out |= {(power, m, k): float(v / size(m)) for (m, k), v in zip(keys, found) if abs(v) > 1e-15 * np.abs(found).max()}
    return out


@dataclass
class _Part:
    """One free function: the products that belong to W_order at one end for one unknown."""

    name: str
    end: float
    sign: float  # direction of the distance d
    a: float  # diffusivity
    terms: Terms
    order: int
    wall: bool  # whether A vanishes at the end


class Onset:
    """These functions for all unknowns that diffuse, at both ends of the domain."""

    def __init__(self, setup, degree: int) -> None:
        self.s = setup
        found = diffusion(setup)
        if not found:
            raise NotApplicable("The functions for contradicting start values need diffusion in one coordinate.")
        self.k = found[0][1]
        self.top = 4 + degree // 3
        self.parts: list[_Part] = []
        for name, k, coefficients in found:
            for end, sign in ((setup.lo[k], 1.0), (setup.hi[k], -1.0)):
                rows = _series(coefficients, setup.symbols[k], end, sign, self.top + 2)
                wall = rows[0, 0] / np.abs(rows[0]).max() < 1e-9
                if rows[0, int(wall)] / np.abs(rows[0]).max() < 1e-9 or rows[1, 0] <= 1e-9 * np.abs(rows[1]).max():
                    continue  # the middle of a sphere, for example, where nothing diffuses in from outside
                a = float(rows[1, 0] / rows[0, int(wall)])
                for order in range(self.top + 1):
                    terms = (wall_terms if wall else onset_terms)(order, self.top, rows)
                    self.parts.append(_Part(name, float(end), sign, a, terms, order, wall))
        self.n = len(self.parts)

    def reach(self) -> float:
        """The time in which the functions of one end stay away from the other end."""
        length = self.s.hi[self.k] - self.s.lo[self.k]
        times = [(length / 3.5) ** 3 / (9 * p.a) if p.wall else (length / 6.5) ** 2 / (4 * p.a) for p in self.parts]
        return float(min(times, default=np.inf))

    def keys(self) -> list[tuple]:
        return [(p.name, p.end, p.order) for p in self.parts]

    def matrix(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), self.n))
        k, tables = self.k, {}
        if jet.field not in {p.name for p in self.parts}:
            return out
        at = [x[:, m] if jet.point[m] == self.s.symbols[m] else np.full(len(x), float(jet.point[m])) for m in range(2)]
        time = np.maximum(at[1 - k] - self.s.lo[1 - k], 0.0)
        for col, part in enumerate(self.parts):
            if part.name != jet.field:
                continue
            terms = part.terms
            for _ in range(jet.orders[k]):
                slope = along_wall(terms, part.order) if part.wall else along(terms)
                terms = {key: part.sign * v for key, v in slope.items()}
            for _ in range(jet.orders[1 - k]):
                terms = later_wall(terms, part.order, part.a) if part.wall else later(terms, part.a)
            if (part.end, part.a) not in tables:
                d = np.maximum(part.sign * (at[k] - part.end), 0.0)
                d[d < 1e-14 * (self.s.hi[k] - self.s.lo[k])] = 0.0
                width = np.cbrt(9 * part.a * time) if part.wall else np.sqrt(4 * part.a * time)
                now = (width > 0) & (d < (8.9 if part.wall else 26) * width)
                z = d[now] / width[now]
                of_z = wall_functions(self.top, z) if part.wall else repeated_erfc(self.top + 1, z)
                tables[part.end, part.a] = d[now], width[now], z, now, of_z, {}
            d, width, z, now, of_z, negative = tables[part.end, part.a]
            value = np.zeros(len(d))
            if part.wall:
                low, high = min(i for i, _, _ in terms), max(i for i, _, _ in terms)
                table = np.zeros((2, high - low + 1, 1 + max(m for _, m, _ in terms)))
                for (i, m, slope), v in terms.items():
                    table[slope, i - low, m] = v
                in_width, in_z = np.power.outer(width, np.arange(low, high + 1.0)), np.vander(z, table.shape[2], increasing=True)
                out[now, col] = sum(((in_width @ c) * in_z).sum(axis=1) * f for c, f in zip(table, of_z[part.order]))
                continue
            for (m, j), v in terms.items():
                if j >= 0:
                    value += v * d**m * width**j * of_z[j]
                    continue
                if j not in negative:
                    from scipy.special import eval_hermite

                    negative[j] = 2 / np.sqrt(np.pi) * eval_hermite(-j - 1, z) * np.exp(-(z**2))
                value += v * d**m * width ** float(j) * negative[j]
            out[now, col] = value
        return out


def diffusion(setup) -> list[tuple[str, int, list[sp.Expr]]]:
    """Unknown, number of the space coordinate and A, B, C, D for every equation A u_t = B u_xx + C u_x + D u + f."""
    if setup.geometry or setup.eigen or len(setup.names) != 2:
        return []
    out = []
    for e in setup.interior:
        orders = {j.orders: e.partials[s] for s, j in e.jets.items()}
        fields = {j.field for j in e.jets.values()}
        k = 0 if (2, 0) in orders else 1
        unit = lambda n, k=k: (n, 0) if k == 0 else (0, n)  # noqa: E731
        time = (0, 1) if k == 0 else (1, 0)
        if len(fields) != 1 or not {unit(2), time} <= set(orders) <= {unit(2), unit(1), unit(0), time}:
            continue
        found = [orders[time], *(-orders.get(unit(n), sp.Integer(0)) for n in (2, 1, 0))]
        if any(v.free_symbols - {setup.symbols[k]} for v in found):
            continue
        middle = float(found[0].subs(setup.symbols[k], setup.centre[k]))
        out.append((fields.pop(), k, [v if middle > 0 else -v for v in found]))
    return out if len({k for _, k, _ in out}) == 1 else []


def _series(coefficients: list[sp.Expr], x: sp.Symbol, end: float, sign: float, n: int) -> np.ndarray:
    """Power series of A, B, C, D in the distance to an end."""
    at = Series(np.zeros(n + 1), n)
    at.c[:2] = end, sign
    out = np.zeros((4, n + 1))
    for row, v in zip(out, compile_series([x], coefficients)(at)):
        row[:] = v.c if isinstance(v, Series) else [float(v), *[0.0] * n]
    out[2] *= sign
    return out
