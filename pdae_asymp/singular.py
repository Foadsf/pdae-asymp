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
    flow w is the stream function and the clamped edges are walls.
    """

    more: bool = False  # whether the equation has other terms than the biharmonic ones
    edges: tuple[str, str] = ("clamped", "clamped")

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

    def terms(self, limit: float) -> list[tuple[int, complex]]:
        """Triples (m, p, logarithm) that stand for conj(t)^m t^p, times log t if so."""
        out = []
        for q in self.roots(limit):
            for r in {q, q.conjugate()}:
                out += [(1, r), (0, r + 1)]
        whole = {(m, round(p.real) + 0j, True) for m, p in out if not p.imag and abs(p.real - round(p.real)) < 1e-5}
        out = [(m, p, False) for m, p in out if p.imag or abs(p.real - round(p.real)) > 1e-5]
        if self.jump:
            whole |= {(1, k + 0j, True) for k in range(4)} | {(0, k + 1 + 0j, True) for k in range(4)}
        out += sorted(whole, key=lambda e: (-e[0], e[1].real))
        if self.more:  # what the other terms of the equation make of the leading ones
            first = [q for q in self.roots(3.0) if q.imag or abs(q.real - round(q.real)) > 1e-5][:2]
            for q in first:
                for r in {q, q.conjugate()}:
                    out += [(m, r + 1 + j - m, False) for j in (1, 2) for m in (2, 3)]
            if self.jump:
                out += [(m, j - m + 0j, True) for m in (2, 3) for j in (2, 3, 4)]
        return out

    def value(self, m: int, power: complex, logarithm: bool, p: int, q: int, z: np.ndarray) -> np.ndarray:
        """d^p/dx^p d^q/dy^q of conj(t)^m t^power, times log t if wanted."""
        if logarithm:  # the difference of two neighbouring powers behaves like that and solves the equation as well
            h = 1e-3
            return (self.value(m, power + h, False, p, q, z) - self.value(m, power - h, False, p, q, z)) / (2 * h)
        t = (z - self.at) * self.turn.conjugate() / self.reach
        t = np.where(np.abs(t) < 1e-30, 1e-30, t)
        slope, total = self.turn.conjugate() / self.reach, 0.0
        for i in range(p + 1):
            for j in range(q + 1):
                back, ahead = (p - i) + (q - j), i + j
                if back > m:
                    continue
                factor = _choose(p, i) * _choose(q, j) * 1j**q * (-1) ** (q - j)
                factor = factor * np.prod([power - k for k in range(ahead)]) * np.prod([m - k for k in range(back)])
                factor = factor * slope**ahead * slope.conjugate() ** back
                total = total + factor * np.conj(t) ** (m - back) * t ** (power - ahead)
        return total


class Laurent:
    """log|z - c| and Re, Im (r / (z - c))^k about every hole, and the functions of every corner, for every unknown."""

    def __init__(self, setup, degree: int) -> None:
        self.holes = setup.holes if degree else []
        self.s, self.order = setup, min(degree, 40) if len(self.holes) < 5 else min(degree, 40) // 2 + 2
        self.columns: dict[str, list] = {}  # per unknown: (corner, power, whether with a logarithm)
        for name in setup.fields:
            found = []
            for corner in setup.corners.get(name, []) if degree else []:
                if isinstance(corner, PlateCorner):
                    found += [(corner, term, False) for term in corner.terms(min(degree, 24) / 2 + 2)]
                    continue
                powers, logs = corner.powers(min(degree, 24) / 2 + 2)
                found += [(corner, p, False) for p in powers] + [(corner, float(m), True) for m in logs]
            self.columns[name] = found
        self.start, self.n = {}, 0
        for name in setup.fields:
            self.start[name] = self.n
            self.n += len(self.holes) * (2 * self.order + 1) + 2 * len(self.columns[name])

    def keys(self) -> list[tuple]:
        """A name for every function, the same for all degrees."""
        out: list[tuple] = []
        for name, found in self.columns.items():
            out += [(name, centre, k) for centre, _ in self.holes for k in range(2 * self.order + 1)]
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
        for corner, power, logarithm in self.columns[jet.field]:
            if isinstance(corner, PlateCorner):
                value = corner.value(*power, p, q, z)
                out[:, col], out[:, col + 1] = value.real, value.imag
                col += 2
                continue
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
        for corner, power, logarithm in self.columns[name]:
            dx, dy = x - sp.Float(corner.at.real), y - sp.Float(corner.at.imag)
            if isinstance(corner, PlateCorner):
                c, s = sp.Float(corner.turn.real), sp.Float(corner.turn.imag)
                m, p, logs = power
                rho, phi = sp.sqrt(dx**2 + dy**2) / sp.Float(corner.reach), sp.atan2(c * dy - s * dx, c * dx + s * dy)
                for shift, weight in ((1e-3, 500), (-1e-3, -500)) if logs else ((0.0, 1),):
                    size = weight * rho ** sp.Float(m + p.real + shift) * sp.exp(-sp.Float(p.imag) * phi)
                    turn = sp.Float(p.real + shift - m) * phi + sp.Float(p.imag) * sp.log(rho)
                    terms += [sp.Float(q[col]) * size * sp.cos(turn), sp.Float(q[col + 1]) * size * sp.sin(turn)]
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
            phi, p = sp.atan2(im, re), sp.Float(power)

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


def _outer(t: np.ndarray, power: float, logarithm: bool, k: int) -> np.ndarray:
    """k-th derivative of t^power, or of t^power log t."""
    falling = float(np.prod([power - j for j in range(k)]))
    out = falling * t ** (power - k)
    if logarithm:  # product rule, one factor of the falling power differentiated at a time
        rest = sum(float(np.prod([power - j for j in range(k) if j != i])) for i in range(k))
        out = out * np.log(t) + rest * t ** (power - k)
    return out
