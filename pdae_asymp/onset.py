"""The first moments of diffusion when start and boundary values contradict each other.

Take A(x) u_t = B(x) u_xx + C(x) u_x + D(x) u + f and the distance d to an end of the domain. Near that end and shortly
after the start the solution contains the products d^m W_j of powers and

    W_j = w^j i^j erfc(d / w),   w = sqrt(4 a t),   a = B / A at the end,

with the repeated integrals of the error function. No polynomial can imitate them. Because dW_j/dd = -W_(j-1) and
dW_j/dt = a W_(j-2), the equation turns products into products. So the factors of all products follow from comparing
coefficients, just like the coefficients of the polynomials, and one free number per order j remains. The boundary
conditions determine it. What is left out has a high power of w, so the functions serve for the first stretch of time.
"""

from __future__ import annotations

import numpy as np
import sympy as sp

from .jets import Jet, NotApplicable
from .tps import Series, compile_series

Terms = dict[tuple[int, int], float]  # factors of the products d^m W_j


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


class Onset:
    """These functions for all unknowns that diffuse, at both ends of the domain."""

    def __init__(self, setup, degree: int) -> None:
        self.s = setup
        found = diffusion(setup)
        if not found:
            raise NotApplicable("The functions for contradicting start values need diffusion in one coordinate.")
        self.k = found[0][1]
        self.top = 4 + degree // 3
        self.parts: list[tuple[str, float, float, float, Terms]] = []  # unknown, end, direction of d, diffusivity, terms
        for name, k, coefficients in found:
            for end, sign in ((setup.lo[k], 1.0), (setup.hi[k], -1.0)):
                rows = _series(coefficients, setup.symbols[k], end, sign, self.top + 2)
                if rows[0, 0] / np.abs(rows[0]).max() < 1e-9 or rows[1, 0] <= 0:
                    continue  # the middle of a sphere, for example, where nothing diffuses in from outside
                a = float(rows[1, 0] / rows[0, 0])
                for order in range(self.top + 1):
                    self.parts.append((name, float(end), sign, a, onset_terms(order, self.top, rows)))
        self.n = len(self.parts)

    def reach(self) -> float:
        """The time in which the functions of one end stay away from the other end."""
        length = self.s.hi[self.k] - self.s.lo[self.k]
        return float((length / 6.5) ** 2 / (4 * max(a for _, _, _, a, _ in self.parts))) if self.parts else np.inf

    def keys(self) -> list[tuple]:
        return [(name, end, min(j for m, j in terms if m == 0)) for name, end, _, _, terms in self.parts]

    def matrix(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), self.n))
        k, tables = self.k, {}
        if jet.field not in {p[0] for p in self.parts}:
            return out
        at = [x[:, m] if jet.point[m] == self.s.symbols[m] else np.full(len(x), float(jet.point[m])) for m in range(2)]
        time = np.maximum(at[1 - k] - self.s.lo[1 - k], 0.0)
        for col, (name, end, sign, a, terms) in enumerate(self.parts):
            if name != jet.field:
                continue
            for _ in range(jet.orders[k]):
                terms = {key: sign * v for key, v in along(terms).items()}
            for _ in range(jet.orders[1 - k]):
                terms = later(terms, a)
            if (end, a) not in tables:
                d = np.maximum(sign * (at[k] - end), 0.0)
                d[d < 1e-14 * (self.s.hi[k] - self.s.lo[k])] = 0.0
                width = np.sqrt(4 * a * time)
                now = (width > 0) & (d < 26 * width)
                z = d[now] / width[now]
                tables[end, a] = d[now], width[now], z, now, repeated_erfc(self.top + 1, z), {}
            d, width, z, now, positive, negative = tables[end, a]
            value = np.zeros(len(d))
            for (m, j), v in terms.items():
                if j >= 0:
                    value += v * d**m * width**j * positive[j]
                    continue
                if j not in negative:
                    from scipy.special import eval_hermite

                    negative[j] = 2 / np.sqrt(np.pi) * eval_hermite(-j - 1, z) * np.exp(-(z**2))
                value += v * d**m * width**j * negative[j]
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
