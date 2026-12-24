"""Exact solutions that a polynomial cannot imitate, added to the Taylor polynomials where the problem needs them.

* `Layers`: start and boundary values that contradict each other in a corner of (x, t).
* `Laurent`: holes in a part, and corners of its outline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
import sympy as sp

from .jets import Jet


class Layers:
    """Repeated integrals of erfc at the ends of a rod, reflected at both ends (method of images).

    The functions (4 a t)^(k/2) i^k erfc(d / sqrt(4 a t)) of the distance d to an end satisfy the heat equation,
    vanish at the start and are proportional to t^(k/2) at the end itself. They take over what no polynomial can
    do: start and boundary values that disagree. With d measured from a place where the start values jump, the same
    functions start as a piece (x - place)^k on one side of it.
    """

    def __init__(self, setup) -> None:
        self.s = setup
        self.k = next(j.orders.index(2) for j in setup.interior[0].jets.values() if 2 in j.orders)  # which one is x
        lo, hi = setup.lo[self.k], setup.hi[self.k]
        self.parts: dict[str, list] = {}  # per unknown: column, [(order, constant, sign, weight)], distance = c + sign x
        col = 0
        for name, (a, kinds, disagree, jumps, top) in setup.layers.items():
            reach = 6.5 * np.sqrt(4 * a * (setup.hi[1 - self.k] - setup.lo[1 - self.k]))
            count = min(int(np.ceil(reach / (2 * (hi - lo)))) + 1, 60)
            flip = {end: -1.0 if kind == "value" else 1.0 for end, kind in kinds.items()}
            both, parts = flip["lo"] * flip["hi"], []
            for end, other, first, sign in (("lo", "hi", -lo, 1.0), ("hi", "lo", hi, -1.0)) if disagree else ():
                images = []
                for m in range(count):
                    images.append((2 * m * (hi - lo) + first, sign, both**m))
                    images.append((2 * (m + 1) * (hi - lo) - first, -sign, flip[other] * both**m))
                # A jump in the value needs t^0, t^1, ...; a jump in the slope needs t^(1/2), t^(3/2), ...
                for order in {"value": (0, 2, 4, 6), "slope": (1, 3, 5), "mixed": (0, 1, 2, 3, 4)}[kinds[end]]:
                    parts.append((col, [(order, *image) for image in images]))
                    col += 1
            for place, m in product(jumps, range(top + 1)):
                parts.append((col, _pieces(place, m, lo, hi, flip, both, count)))
                col += 1
            self.parts[name] = parts
        self.n = col

    def matrix(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), self.n))
        if jet.field not in self.parts:
            return out
        from math import factorial

        k, a = self.k, self.s.layers[jet.field][0]
        at = [x[:, m] if jet.point[m] == self.s.symbols[m] else np.full(len(x), float(jet.point[m])) for m in range(2)]
        width = np.sqrt(4 * a * np.maximum(at[1 - k] - self.s.lo[1 - k], 0.0))
        started = width > 0
        m = jet.orders[k] + 2 * jet.orders[1 - k]  # because u_t = a u_xx
        for col, images in self.parts[jet.field]:
            for order, c, sign, weight in images:
                d, n = c + sign * at[k], order - m
                d[np.abs(d) < 1e-14 * (self.s.hi[k] - self.s.lo[k])] = 0.0
                z = np.where(started, d / np.where(started, width, 1.0), np.where(d > 0, np.inf, 0.0))
                near = (z < 26) & (z > -1e3) & (started | (n == 0))
                value = np.zeros(len(x))
                value[near] = _ierfc(n, z[near]) * np.where(started, width, 1.0)[near] ** n
                behind = (d < 0) & ~(started & (z > -1e3))
                value[behind] = 2 * (-d[behind]) ** n / factorial(n) if n >= 0 else 0.0
                out[:, col] += a ** jet.orders[1 - k] * (-sign) ** m * weight * value
        return out

    def to_sympy(self, name: str, q: np.ndarray) -> list[sp.Expr]:
        if name not in self.parts:
            return []
        a = sp.Float(self.s.layers[name][0])
        x, t = self.s.symbols[self.k], self.s.symbols[1 - self.k] - sp.Float(self.s.lo[1 - self.k])
        width, terms = 2 * sp.sqrt(a * t), []
        for col, images in self.parts[name]:
            for order, c, sign, weight in images:
                z = (sp.Float(c) + int(sign) * x) / width
                chain = [2 / sp.sqrt(sp.pi) * sp.exp(-(z**2)), sp.erfc(z)]
                for j in range(1, order + 1):
                    chain.append((chain[-2] - 2 * z * chain[-1]) / (2 * j))
                terms.append(sp.Float(q[col] * weight) * width**order * chain[order + 1])
        return terms


def _pieces(place: float, m: int, lo: float, hi: float, flip: dict[str, float], both: float, count: int) -> list[tuple]:
    """The start values (x - place)^m for x > place and 0 below, reflected at both ends so that the end conditions hold."""
    from math import comb, factorial

    def shifted(sign: float, at: float) -> list[float]:
        """Coefficients of (sign (x - at) + at' - place)^m in powers of x - at, for the point `at` of the piece."""
        gap = (hi if at == hi else place) - place
        return [comb(m, j) * sign**j * gap ** (m - j) for j in range(m + 1)]

    out: list[tuple] = []

    def piece(start: float, end: float, first: list[float], last: list[float], weight: float) -> None:
        """A polynomial between `start` and `end`, given by its powers about both; written so that far pieces are small."""
        for edge, powers, factor in ((start, first, 1.0), (end, last, -1.0)):
            for j, p in enumerate(powers):
                size = 0.5 * factorial(j) * p * weight * factor
                if size and (start + end < 2 * lo):  # left of the rod
                    out.append((j, -edge, 1.0, -size * (-1.0) ** j))
                elif size:
                    out.append((j, edge, -1.0, size))

    length = hi - lo
    for k in range(-count, count + 1):
        move, weight = 2 * k * length, both ** abs(k)
        piece(place + move, hi + move, shifted(1.0, place), shifted(1.0, hi), weight)
        piece(hi + move, 2 * hi - place + move, shifted(-1.0, hi), shifted(-1.0, place), weight * flip["hi"])
    return out


def _ierfc(k: int, z: np.ndarray) -> np.ndarray:
    """Repeated integral of erfc; for negative k its derivatives (-d/dz)^|k| erfc."""
    from scipy.special import erfc, eval_hermite

    if k < 0:
        return 2 / np.sqrt(np.pi) * eval_hermite(-k - 1, z) * np.exp(-(z**2))
    before, now = 2 / np.sqrt(np.pi) * np.exp(-(z**2)), erfc(z)
    for j in range(1, k + 1):
        before, now = now, (before - 2 * z * now) / (2 * j)
    return now


@dataclass
class Corner:
    """A corner of the outline and the functions that describe the solution of a u_xx + a u_yy + b u = f in it.

    With the coordinate t = (z - corner) / (z - beyond), z = x + i y, these are Re and Im of t^p for the powers p that
    the angle and the conditions on both sides allow, and of t^m log t where such a power is an integer m. The point
    `beyond` lies outside the part, so that all of them are smooth in the part. Without obstacle it is at infinity.
    """

    at: complex
    beyond: complex | None
    turn: complex  # unit number along the bisector into the part
    angle: float
    first: float  # lowest power for a homogeneous problem
    jump: bool  # both sides prescribe the value, which may jump
    reach: float = 1.0  # largest |t| in the part
    stiffness: float = 0.0  # b / a
    curved: bool = False  # whether a side is not straight
    mixed: bool = False  # whether a condition links the slope to the value, as in convection
    exponents: list[float] = field(default_factory=list)  # where several parts meet, these take the place of `first`

    def coordinate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """t and its first two derivatives with respect to z."""
        if self.beyond is None:
            slope = self.turn.conjugate() / self.reach
            return (z - self.at) * slope, np.full(z.shape, slope), np.zeros(z.shape, complex)
        slope = (self.at - self.beyond) / (z - self.beyond) ** 2 / self.reach
        return (z - self.at) / (z - self.beyond) / self.reach, slope, -2 * slope / (z - self.beyond)

    def powers(self, limit: float) -> tuple[list[float], list[int]]:
        """Fractional powers, and integer powers that come with a logarithm, up to `limit`."""
        step, found, logs = np.pi / self.angle, set(), {0} if self.jump else set()
        known = self.exponents or [self.first + k * step for k in range(int((limit - self.first) / step) + 1)]
        for p in known:
            if p > limit:
                continue
            if abs(p - round(p)) < 1e-6:
                logs |= set(range(round(p), int(limit) + 1)) if self.mixed and round(p) else {round(p)}
            else:
                # Curved sides, and a coordinate that bends straight ones, mix in the powers p + 1, p + 2, ...
                more = int(limit - p) if self.curved or self.mixed or self.beyond is not None else 0
                found |= {round(p + m, 10) for m in range(more + 1)}
        return sorted(found), sorted(logs)


@dataclass
class PlateCorner(Corner):
    """A corner between two edges of a plate, where w_xxxx + 2 w_xxyy + w_yyyy = f.

    With the coordinate t = z - corner the functions are Re and Im of conj(t) t^p and of t^(p + 1). The complex powers p
    are the roots of sin(p angle)^2 = p^2 sin(angle)^2 between clamped edges, of sin(p angle)^2 = sin(angle)^2 between
    simply supported ones and of sin(2 p angle) = p sin(2 angle) between one of each. An integer root comes with a
    logarithm. Where the prescribed slope jumps, as next to a moving wall, t log t and conj(t) log t join them. In slow
    flow w is the stream function and the clamped edges are walls. If the data of the edges contradict each other in
    the derivatives of order `start` first, only functions of the size |t|^start and smaller belong to the solution.

    A term (m, p, i, j) stands for conj(t)^m t^p (log t)^i conj(log t)^j. Inertia in a flow multiplies the leading terms
    with each other, which gives products of powers and of logarithms that no solution of the plate equation contains.
    """

    more: bool = False  # whether the equation has other terms than the biharmonic ones
    edges: tuple[str, str] = ("clamped", "clamped")
    start: int = 1

    def _relation(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The function whose roots are the powers, and its derivative."""
        w = self.angle
        if self.edges == ("clamped", "clamped"):
            return np.sin(p * w) ** 2 - (p * np.sin(w)) ** 2, w * np.sin(2 * p * w) - 2 * p * np.sin(w) ** 2
        if self.edges == ("supported", "supported"):
            return np.sin(p * w) ** 2 - np.sin(w) ** 2, w * np.sin(2 * p * w)
        return np.sin(2 * p * w) - p * np.sin(2 * w), 2 * w * np.cos(2 * p * w) - np.sin(2 * w)

    def roots(self, limit: float) -> list[complex]:
        w = self.angle
        re, im = np.meshgrid(np.arange(0.3, limit, 0.1), np.arange(0.0, 3.0, 0.25))
        p = (re + 1j * im).ravel()
        for _ in range(60):
            f, slope = self._relation(p)
            p = p - f / np.where(np.abs(slope) < 1e-12, 1e-12, slope)
            p = np.where(np.abs(p) < 4 * limit, p, 1.0)
        good = np.abs(self._relation(p)[0]) < 1e-9 * np.exp(2 * w * np.abs(p.imag)) * (1 + np.abs(p) ** 2)
        found: list[complex] = []
        for q in sorted(p[good & (p.real > 0.05) & (p.real < limit) & (p.imag > -1e-9)], key=lambda q: (q.real, q.imag)):
            q = complex(q.real, q.imag if abs(q.imag) > 1e-7 else 0.0)
            if abs(q - 1) > 1e-5 and all(abs(q - o) > 1e-6 for o in found):
                found.append(q)
        return found

    def terms(self, limit: float) -> list[tuple]:
        out = []
        for q in self.roots(limit):
            for r in {q, q.conjugate()}:
                out += [(1, r), (0, r + 1)]
        whole = {(m, round(p.real) + 0j, 1, 0) for m, p in out if not p.imag and abs(p.real - round(p.real)) < 1e-5}
        out = [(m, p, 0, 0) for m, p in out if p.imag or abs(p.real - round(p.real)) > 1e-5]
        if self.jump:
            sizes = range(self.start, 5)
            whole |= {(1, k - 1 + 0j, 1, 0) for k in sizes} | {(0, k + 0j, 1, 0) for k in sizes}
        if self.more:  # what the other terms of the equation make of the leading ones
            first = [q for q in self.roots(3.0) if q.imag or abs(q.real - round(q.real)) > 1e-5][:2]
            for q in first:
                for r in {q, q.conjugate()}:
                    out += [(m, r + 1 + j - m, 0, 0) for j in (1, 2) for m in (2, 3)]
            if self.jump:
                for size in range(2 * self.start, 6):
                    for m in range(-1, size + 2):
                        for logs in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)):
                            n = size - m
                            # The conjugate of a product is no new function, and without logarithm it may be a polynomial.
                            if (n, *logs[::-1]) >= (m, *logs) and (any(logs) or m < 0):
                                whole.add((m, n + 0j, *logs))
        return out + sorted(whole, key=lambda e: (-e[0], e[1].real, e[2:]))

    def values(self, terms: list[tuple], p: int, q: int, z: np.ndarray) -> np.ndarray:
        """d^p/dx^p d^q/dy^q of the terms, one complex column each."""
        if len(z) > 3000:  # keeps the tables small
            return np.vstack([PlateCorner.values(self, terms, p, q, z[k : k + 3000]) for k in range(0, len(z), 3000)])
        slope = self.turn.conjugate() / self.reach
        t = (z - self.at) * slope
        t = np.where(np.abs(t) < 1e-30, 1e-30, t)
        log = np.log(t)
        ahead_keys = list(dict.fromkeys((complex(n), i) for _, n, i, _ in terms))
        back_keys = list(dict.fromkeys((complex(m), j) for m, _, _, j in terms))
        first = np.array([ahead_keys.index((complex(n), i)) for _, n, i, _ in terms])
        second = np.array([back_keys.index((complex(m), j)) for m, _, _, j in terms])
        ahead, back = (_powers(t, log, keys, p + q) for keys in (ahead_keys, back_keys))
        total = np.zeros((len(z), len(terms)), complex)
        for b in range(p + q + 1):  # derivatives with respect to conj(z), the rest with respect to z
            a = p + q - b
            factor = _share(p, q, a)
            if factor:
                total += factor * slope**a * slope.conjugate() ** b * ahead[a][:, first] * np.conj(back[b][:, second])
        return total


@dataclass
class MixedCorner(Corner):
    """A corner for a (u_xx + u_yy) + other terms = f, where the other terms or a may vary, as around an axis.

    Near the corner u behaves like Re, Im t^p with the powers p of the Laplace equation. The other terms add functions of
    the size |t|^(p + 1), |t|^(p + 2), ..., which are sums of conj(t)^m t^(p + k - m), with a logarithm where the
    size is one of the powers itself. A term (m, p, i) stands for conj(t)^m t^p (log t)^i.
    """

    products: bool = False  # whether the equation is nonlinear, so that the leading terms multiply each other

    def terms(self, limit: float) -> list[tuple]:
        step = np.pi / self.angle
        lead = self.exponents or [self.first + k * step for k in range(int((limit - self.first) / step) + 1)]
        lead = [float(round(p)) if abs(p - round(p)) < 1e-6 else p for p in lead if p <= limit]
        lead = [p for p in lead if p] + ([0.0] if self.jump else [])
        out = {}
        for p in lead:
            for k in range(int(limit - p) + 1):
                again = any(abs(p + k - o) < 1e-6 for o in lead if o != p)
                logs = (1,) if p == round(p) else (0, 1) if again and k else (0,)
                for m in range(min(k, 3) + 1):
                    out |= {(m, round(p + k - m, 10), i): None for i in logs}
        if self.products:
            for p in [p for p in lead if p and p != round(p)][:1]:
                for a in range(4):
                    for b in range(a, 5 - a):
                        whole = a * p == round(a * p) and b * p == round(b * p)
                        if a + b > 1 and not whole:
                            out |= {(m + a * p, round(k - m + b * p, 10), 0): None for k in range(2) for m in range(k + 1)}
        return sorted(out, key=lambda e: (e[0] + e[1], e[0], e[2]))

    def values(self, terms: list[tuple], p: int, q: int, z: np.ndarray) -> np.ndarray:
        """d^p/dx^p d^q/dy^q of the terms, one complex column each."""
        if p + q > 2:
            raise ValueError("Conditions with third derivatives are not available in corners.")
        t, first, second = self.coordinate(z)
        t = np.where(np.abs(t) < 1e-30, 1e-30, t)
        log = np.log(t)
        ahead_keys = list(dict.fromkeys((n, i) for _, n, i in terms))
        back_keys = list(dict.fromkeys((m, 0) for m, _, _ in terms))
        left = np.array([ahead_keys.index((n, i)) for _, n, i in terms])
        right = np.array([back_keys.index((m, 0)) for m, _, _ in terms])

        def chain(keys: list[tuple]) -> list[np.ndarray]:
            f = _powers(t, log, keys, p + q)
            out = [f[0]]
            if p + q:
                out.append(f[1] * first[:, None])
            if p + q > 1:
                out.append(f[2] * first[:, None] ** 2 + f[1] * second[:, None])
            return out

        ahead, back = chain(ahead_keys), chain(back_keys)
        total = np.zeros((len(z), len(terms)), complex)
        for a in range(p + q + 1):
            factor = _share(p, q, a)
            if factor:
                total += factor * ahead[a][:, left] * np.conj(back[p + q - a][:, right])
        infinite = [k for k, (m, n, i) in enumerate(terms) if i and not m and not n]
        total[:, infinite] = 1j * total[:, infinite].imag  # log|t| itself is infinite in the corner
        return total


def _share(p: int, q: int, a: int) -> complex:
    """Factor of the a-th derivative with respect to z, the others with respect to conj(z), in d^p/dx^p d^q/dy^q."""
    return sum(_choose(p, i) * _choose(q, a - i) * 1j**q * (-1) ** (q - a + i) for i in range(p + 1) if 0 <= a - i <= q)


def _powers(t: np.ndarray, log: np.ndarray, keys: list[tuple[complex, int]], order: int) -> list[np.ndarray]:
    """The derivatives of t^p (log t)^i up to `order`, one column for every pair (p, i)."""
    top = max(i for _, i in keys)
    powers, logs = np.array([p for p, _ in keys]), log[:, None] ** np.arange(top + 1)
    share = np.array([[float(i == k) for k in range(top + 1)] for _, i in keys], complex)  # factors of the (log t)^k
    base, out = np.exp(log[:, None] * powers), []
    for k in range(order + 1):
        out.append(base * (logs @ share.T) * (t**-k)[:, None])
        share = (powers - k)[:, None] * share + np.column_stack([share[:, 1:] * np.arange(1, top + 1), np.zeros(len(keys))])
    return out


class PlateHole(PlateCorner):
    """The functions around a hole for the same equation, with t = (z - centre) / radius.

    Every solution is a sum of polynomials, of Re and Im of t^-k and conj(t) t^-k, and of log|t|, |t|^2 log|t| and
    conj(t) log|t|. If the equation has other terms, as in fast flow, all products of negative powers of t and conj(t)
    take part.
    """

    def __init__(self, at: complex, radius: float, more: bool) -> None:
        super().__init__(at, None, 1 + 0j, 2 * np.pi, 0.0, False, radius, more=more)
        self.highest = 3 if more else 1  # power of conj(t)

    def terms(self, limit: float) -> list[tuple]:
        n = max(2, int(limit))
        out = [(0, 0j, 1, 0), (1, 0j, 1, 0), (1, 1 + 0j, 1, 0)]
        for m in range(self.highest, -n if self.more else -1, -1):
            # The conjugate of a product is no new function, so the power of t is the lower one.
            # Together they fall off with the distance like |t|^(m - k), which is limited, not m and k by themselves.
            out += [(m, -k + 0j, 0, 0) for k in range(max(1, -m), n + min(m, 0) + 1)]
        return out

    def values(self, terms: list[tuple], p: int, q: int, z: np.ndarray) -> np.ndarray:
        out = super().values(terms, p, q, z)
        for k, (m, power, logarithm, _) in enumerate(terms):
            if logarithm and m == 1 and not power:  # conj(t) log|t| = conj(t) (log t + conj(log t)) / 2
                out[:, k] = 0.5 * (out[:, k] + super().values([(m, power, 0, 1)], p, q, z)[:, 0])
            elif logarithm:  # the imaginary part is the angle, which has no single value
                out[:, k] = out[:, k].real
        return out


@dataclass
class Slit:
    """The middle line of a long, straight hole and the series that belongs to it.

    The coordinate w = u + sqrt(u^2 - 1), u = (2 z - a - b) / (b - a), maps the plane without the line from a to b to the
    outside of a circle. log|w| and Re, Im w^-k describe what a long hole does: they jump across the line, as powers
    about single points cannot.
    """

    a: complex
    b: complex
    circles: list[tuple[complex, float]]
    size: float = 1.0  # least |w| on the outline of the hole

    @classmethod
    def of(cls, circles: list[tuple[complex, float]], outline: np.ndarray) -> Slit | None:
        """The line through the centres of circles that fill a hole, if they lie on one."""
        centres = np.array([c for c, _ in circles])
        if len(centres) < 2:
            return None
        far = np.abs(centres[:, None] - centres)
        a, b = centres[list(np.unravel_index(np.argmax(far), far.shape))]
        if np.abs(((centres - a) / (b - a)).imag).max() * abs(b - a) > 0.1 * min(r for _, r in circles):
            return None
        slit = cls(complex(a), complex(b), circles)
        slit.size = float(np.abs(slit.coordinate(outline)[2]).min())
        return slit

    def coordinate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """u, sqrt(u^2 - 1) and w; the square root changes its sign only on the line itself."""
        u = (2 * z - self.a - self.b) / (self.b - self.a)
        root = np.sqrt(u - 1) * np.sqrt(u + 1)
        return u, root, u + root

    def derivatives(self, z: np.ndarray, order: int, k: np.ndarray) -> np.ndarray:
        """The derivative of log w and of (size / w)^k with respect to z: one column for each."""
        u, root, w = (v[:, None] for v in self.coordinate(z))
        chain = [np.hstack([np.log(w), (self.size / w) ** k])]
        chain.append(np.hstack([1 / root, -k * chain[0][:, 1:] / root]))
        squares = np.append(0.0, k**2)
        for n in range(order - 1):  # (u^2 - 1) F'' + u F' = k^2 F, differentiated n times
            chain.append(((squares - n * n) * chain[n] - (2 * n + 1) * u * chain[n + 1]) / root**2)
        return chain[order] * (2 / (self.b - self.a)) ** order

    def to_sympy(self, x: sp.Symbol, y: sp.Symbol) -> tuple[sp.Expr, sp.Expr]:
        """|w| and the angle of w."""
        half, turn = abs(self.b - self.a) / 2, (self.b - self.a) / abs(self.b - self.a)
        middle = (self.a + self.b) / 2
        dx, dy = x - sp.Float(middle.real), y - sp.Float(middle.imag)
        c, s, h = sp.Float(turn.real), sp.Float(turn.imag), sp.Float(half)
        re, im = (c * dx + s * dy) / h, (c * dy - s * dx) / h
        far = (sp.sqrt((re - 1) ** 2 + im**2) + sp.sqrt((re + 1) ** 2 + im**2)) / 2
        root = sp.sqrt(far**2 - 1)
        return far + root, sp.atan2(im / root, re / far)


class Laurent:
    """The functions of all holes and corners, for every unknown.

    A compact hole has log|z - c| and Re, Im (r / (z - c))^k, a long one the functions of its `Slit`.
    """

    def __init__(self, setup, degree: int) -> None:
        degree = int(np.ceil(degree / setup.cost.max()))
        places = [*setup.holes, *setup.images, *setup.arcs] if degree else []
        self.slits = [h for h in places if isinstance(h, Slit)]
        products = setup.plate or setup.mixed  # functions of z and conj(z) instead of those of z alone
        self.holes = [h for h in places if not isinstance(h, Slit)] if not products else []
        plates = [PlateHole(c, r, setup.pointwise) for c, r in places] if products else []
        self.long = 2 * min(degree, 30)  # number of powers for a long hole
        self.s, self.order = setup, min(degree, 40) if len(self.holes) < 5 else min(degree, 40) // 2 + 2
        fields = [f for f in setup.fields if setup.model.fields[f].domain_args]  # the others are unknown numbers
        self.columns: dict[str, list] = {}  # per unknown: (corner, power, whether with a logarithm)
        for name in fields:
            found = []
            for hole in plates if name == setup.plate or name in setup.mixed else []:
                found += [(hole, term, False) for term in hole.terms(min(degree, 40) if len(plates) < 5 else degree / 2 + 2)]
            for corner in setup.corners.get(name, []) if degree else []:
                if isinstance(corner, (PlateCorner, MixedCorner)):
                    share = 3 if isinstance(corner, MixedCorner) else 2  # of these there are up to four for every power
                    found += [(corner, term, False) for term in corner.terms(min(degree, 24) / share + 2)]
                    continue
                powers, logs = corner.powers(min(degree, 24) / 2 + 2)
                found += [(corner, p, False) for p in powers] + [(corner, float(m), True) for m in logs]
            self.columns[name] = found
        self.start, self.n = {}, 0
        for name in fields:
            self.start[name] = self.n
            self.n += len(self.holes) * (2 * self.order + 1) + len(self.slits) * (2 * self.long + 1)
            self.n += 2 * len(self.columns[name])

    def keys(self) -> list[tuple]:
        """A name for every function, the same for all degrees."""
        out: list[tuple] = []
        for name, found in self.columns.items():
            out += [(name, centre, k) for centre, _ in self.holes for k in range(2 * self.order + 1)]
            out += [(name, slit.a, slit.b, k) for slit in self.slits for k in range(2 * self.long + 1)]
            out += [(name, corner.at, power, logarithm, k) for corner, power, logarithm in found for k in (0, 1)]
        return out

    def matrix(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), self.n))
        if not self.n or jet.field not in self.columns:
            return out
        p, q = jet.orders
        z, col = x[:, 0] + 1j * x[:, 1], self.start[jet.field]
        for centre, r in self.holes:
            w = (z - centre) / r
            m = p + q
            value = np.log(w) if m == 0 else (-1) ** (m - 1) * float(sp.factorial(m - 1)) * w**-m / r**m
            out[:, col] = (1j**q * value).real
            col += 1
            for k in range(1, self.order + 1):
                rising = float(sp.rf(k, m)) * (-1) ** m
                value = 1j**q * rising * w ** -(k + m) / r**m
                out[:, col], out[:, col + 1] = value.real, value.imag
                col += 2
        for slit in self.slits:
            values = 1j**q * slit.derivatives(z, p + q, np.arange(1, self.long + 1))
            out[:, col] = values[:, 0].real
            out[:, col + 1 : col + 2 * self.long : 2] = values[:, 1:].real
            out[:, col + 2 : col + 2 * self.long + 1 : 2] = values[:, 1:].imag
            col += 2 * self.long + 1
        columns = self.columns[jet.field]
        while columns and isinstance(place := columns[0][0], (PlateCorner, MixedCorner)):
            terms = [term for c, term, _ in columns if c is place]
            values = place.values(terms, p, q, z)
            out[:, col : col + 2 * len(terms) : 2], out[:, col + 1 : col + 2 * len(terms) : 2] = values.real, values.imag
            col, columns = col + 2 * len(terms), columns[len(terms) :]
        for corner, power, logarithm in columns:
            value = _corner_value(corner, power, logarithm, p, q, z)
            out[:, col + 1] = value.imag
            if power or not logarithm:  # log|t| itself is infinite in the corner
                out[:, col] = value.real
            col += 2
        return out

    def to_sympy(self, name: str, q: np.ndarray) -> list[sp.Expr]:
        x, y = self.s.symbols
        col, terms = self.start[name], []
        for centre, r in self.holes:
            dx, dy = x - sp.Float(centre.real), y - sp.Float(centre.imag)
            rho, phi = sp.sqrt(dx**2 + dy**2) / sp.Float(r), sp.atan2(dy, dx)
            terms.append(sp.Float(q[col]) * sp.log(rho))
            col += 1
            for k in range(1, self.order + 1):
                terms.append(sp.Float(q[col]) * rho**-k * sp.cos(k * phi))
                terms.append(-sp.Float(q[col + 1]) * rho**-k * sp.sin(k * phi))
                col += 2
        for slit in self.slits:
            rho, phi = slit.to_sympy(x, y)
            terms.append(sp.Float(q[col]) * sp.log(rho))
            rho = rho / sp.Float(slit.size)
            for k in range(1, self.long + 1):
                terms.append(sp.Float(q[col + 2 * k - 1]) * rho**-k * sp.cos(k * phi))
                terms.append(-sp.Float(q[col + 2 * k]) * rho**-k * sp.sin(k * phi))
            col += 2 * self.long + 1
        for corner, power, logarithm in self.columns[name]:
            dx, dy = x - sp.Float(corner.at.real), y - sp.Float(corner.at.imag)
            if isinstance(corner, PlateCorner):
                c, s = sp.Float(corner.turn.real), sp.Float(corner.turn.imag)
                m, p, i, j = power
                rho, phi = sp.sqrt(dx**2 + dy**2) / sp.Float(corner.reach), sp.atan2(c * dy - s * dx, c * dx + s * dy)
                size = rho ** sp.Float(m + p.real) * sp.exp(-sp.Float(p.imag) * phi)
                turn = sp.Float(p.real - m) * phi + sp.Float(p.imag) * sp.log(rho)
                u, v = sp.symbols("u v", real=True)
                if isinstance(corner, PlateHole):
                    i, logs = 0, sp.log(rho) if i else sp.Integer(1)
                else:
                    logs = sp.Integer(1)
                product = sp.expand((u + sp.I * v) ** i * (u - sp.I * v) ** j).as_real_imag()
                re, im = (g.subs({u: sp.log(rho), v: phi}) * size * logs for g in product)
                a, b = sp.cos(turn), sp.sin(turn)
                terms += [sp.Float(q[col]) * (a * re - b * im), sp.Float(q[col + 1]) * (a * im + b * re)]
                col += 2
                continue
            if corner.beyond is None:
                c, s = sp.Float(corner.turn.real), sp.Float(corner.turn.imag)
                re, im = c * dx + s * dy, c * dy - s * dx
                rho = sp.sqrt(dx**2 + dy**2) / sp.Float(corner.reach)
            else:
                ex, ey = x - sp.Float(corner.beyond.real), y - sp.Float(corner.beyond.imag)
                re, im = dx * ex + dy * ey, dy * ex - dx * ey
                rho = sp.sqrt((dx**2 + dy**2) / (ex**2 + ey**2)) / sp.Float(corner.reach)
            phi = sp.atan2(im, re)
            if isinstance(corner, MixedCorner):
                m, p, i = power
                size, turn = rho ** sp.Float(m + p), sp.Float(p - m) * phi
                a, b = size * sp.cos(turn), size * sp.sin(turn)
                if i:
                    a, b = a * sp.log(rho) - b * phi, a * phi + b * sp.log(rho)
                terms += [sp.Float(q[col]) * a if q[col] else sp.Integer(0), sp.Float(q[col + 1]) * b]
                col += 2
                continue
            p = sp.Float(power)

            def pair(p, corner=corner, phi=phi, rho=rho, square=dx**2 + dy**2):
                size = rho**p
                if corner.stiffness:
                    size *= sp.hyper((), (p + 1,), -sp.Float(corner.stiffness) * square / 4)
                return size * sp.cos(p * phi), size * sp.sin(p * phi)

            a, b = pair(p)
            if logarithm and corner.stiffness:
                a, b = ((u - v) * 500 for u, v in zip(pair(p + sp.Float(1e-3)), pair(p - sp.Float(1e-3))))
            elif logarithm:
                a, b = a * sp.log(rho) - b * phi, a * phi + b * sp.log(rho)
            terms += [sp.Float(q[col]) * a if q[col] else sp.Integer(0), sp.Float(q[col + 1]) * b]
            col += 2
        return terms


def _corner_value(corner: Corner, power: float, logarithm: bool, p: int, q: int, z: np.ndarray) -> np.ndarray:
    """d^p/dx^p d^q/dy^q of the complex corner function."""
    t, first, second = corner.coordinate(z)
    t = np.where(np.abs(t) < 1e-30, 1e-30, t)
    if corner.stiffness and logarithm:
        # The difference of two neighbouring powers solves the equation too, and behaves like t^p log t.
        h = 1e-3
        above, below = (_corner_value(corner, power + d, False, p, q, z) for d in (h, -h))
        return (above - below) / (2 * h)
    if corner.stiffness:
        # F_k = t^k 0F1(k + 1; -b |z|^2 / 4) solves the equation; its two complex derivatives are F_(k-1) and F_(k+1).
        from scipy.special import hyp0f1

        b, total = corner.stiffness * corner.reach**2, 0.0
        for i in range(p + 1):
            for j in range(q + 1):
                back = (p - i) + (q - j)  # derivatives with respect to the conjugate of z
                ahead, k, factor = i + j, power, _choose(p, i) * _choose(q, j) * 1j**q * (-1) ** (q - j)
                for _ in range(ahead):
                    factor, k = factor * k * first[0], k - 1
                for _ in range(back):
                    factor, k = factor * -b / 4 / (k + 1) * np.conj(first[0]), k + 1
                total = total + factor * t**k * hyp0f1(k + 1, -b * np.abs(t) ** 2 / 4)
        return total
    m = p + q
    if m > 2:
        raise ValueError("Conditions with third derivatives are not available in corners.")
    chain = [_outer(t, power, logarithm, k) for k in range(m + 1)]
    value = chain[0] if m == 0 else chain[1] * first if m == 1 else chain[2] * first**2 + chain[1] * second
    return 1j**q * value


def _choose(n: int, k: int) -> int:
    from math import comb

    return comb(n, k)


def _outer(t: np.ndarray, power: complex, logarithm: bool, k: int) -> np.ndarray:
    """k-th derivative of t^power, or of t^power log t."""
    falling = np.prod([power - j for j in range(k)])
    out = falling * t ** (power - k)
    if logarithm:  # product rule, one factor of the falling power differentiated at a time
        rest = sum(np.prod([power - j for j in range(k) if j != i]) for i in range(k))
        out = out * np.log(t) + rest * t ** (power - k)
    return out
