"""Plane elasticity around holes and in corners: exact solutions that a polynomial cannot imitate.

Every plane displacement without body force follows from two analytic functions f and g of z = x + i y (Kolosov):

    u + i v = k f(z) - (z - c) conj(f'(z)) - conj(g(z)),    k = (a + b) / (a - b)

for the equations a u_xx + b u_yy + (a - b) v_xy = 0 and the same with the coordinates exchanged. About a hole f and g
have negative powers of z - c; a force on its edge adds logarithms. In a corner they behave like powers whose exponent
depends on the angle and on how both sides are held (Williams).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sympy as sp

from .jets import Jet
from .singular import _choose


def constants(setup) -> tuple[float, float, str, str] | None:
    """a, b and the names of both displacements, if the model is plane elasticity with constant coefficients."""
    if not setup.outline or len(setup.names) != 2 or len(setup.interior) != 2 or setup.eigen or setup.clock is not None:
        return None
    if len(setup.fields) != 2:
        return None
    pure, own = [], []
    for e in setup.interior:
        found = {(j.field, j.orders): e.partials[s] for s, j in e.jets.items()}
        if len(found) != 3 or any(v.free_symbols for v in found.values()):
            return None
        name = next((f for f in setup.fields if (f, (2, 0)) in found and (f, (0, 2)) in found), None)
        other = next((f for f in setup.fields if f != name), None)
        if name is None or (other, (1, 1)) not in found:
            return None
        pure.append((float(found[name, (2, 0)]), float(found[name, (0, 2)]), float(found[other, (1, 1)])))
        own.append(name)
    if set(own) != set(setup.fields):
        return None
    # The displacement along x has its larger factor in front of its second derivative along x.
    if abs(pure[0][0]) < abs(pure[0][1]):
        pure, own = pure[::-1], own[::-1]
    (a, b, mixed), (b2, a2, mixed2) = pure
    scale = a / a2
    if b / a <= 0 or max(abs(b2 * scale - b), abs(mixed - (a - b)), abs(mixed2 * scale - (a - b))) > 1e-9 * abs(a) or a == b:
        return None
    return a, b, own[0], own[1]


@dataclass
class ElasticCorner:
    """A corner of the outline: position, unit number along the bisector, angle, how both sides are held, size."""

    at: complex
    turn: complex
    angle: float
    sides: tuple[str, str]  # "fixed", "free" or "guided"
    reach: float
    beyond: complex | None = None

    def powers(self, k: float, limit: float) -> tuple[list[complex], list[int]]:
        """Exponents of f and g, and those that are integers, which come with a logarithm."""
        # A guided side is a line of symmetry: the corner and its mirror image together have twice the angle.
        w = self.angle * (2 if "guided" in self.sides else 1)
        kinds = {s for s in self.sides if s != "guided"}
        if not kinds:  # both guided: products of sines and cosines
            relation = lambda p: np.sin(p * self.angle) ** 2 - np.sin(self.angle) ** 2  # noqa: E731
        elif kinds == {"free"}:
            relation = lambda p: np.sin(p * w) ** 2 - (p * np.sin(w)) ** 2  # noqa: E731
        elif kinds == {"fixed"}:
            relation = lambda p: np.sin(p * w) ** 2 - (p * np.sin(w) / k) ** 2  # noqa: E731
        else:
            relation = lambda p: np.sin(p * w) ** 2 - ((k + 1) ** 2 - 4 * (p * np.sin(w)) ** 2) / (4 * k)  # noqa: E731
        re, im = np.meshgrid(np.arange(0.2, limit, 0.1), np.arange(0.0, 3.0, 0.25))
        p, h = (re + 1j * im).ravel(), 1e-6
        for _ in range(60):
            slope = (relation(p + h) - relation(p - h)) / (2 * h)
            p = p - relation(p) / np.where(np.abs(slope) < 1e-12, 1e-12, slope)
            p = np.where(np.abs(p) < 4 * limit, p, 1.0)
        good = np.abs(relation(p)) < 1e-9 * np.exp(2 * w * np.abs(p.imag)) * (1 + np.abs(p) ** 2)
        found: list[complex] = []
        whole = {1, 2, 3}  # loads that jump in the corner need z log z, and their slopes the next powers
        for q in sorted(p[good & (p.real > 0.05) & (p.real < limit) & (p.imag > -1e-6)], key=lambda q: (q.real, q.imag)):
            q = complex(q.real, q.imag if abs(q.imag) > 1e-5 else 0.0)
            if not q.imag and abs(q.real - round(q.real)) < 1e-5:
                whole.add(round(q.real))
            elif all(abs(q - o) > 1e-5 for o in found):
                found.append(q)
        return [r for q in found for r in ((q, q.conjugate()) if q.imag else (q,))], sorted(whole)


class Kolosov:
    """The functions of all holes and corners of a plane elastic part."""

    def __init__(self, setup, degree: int) -> None:
        self.s = setup
        a, b, self.u, self.v = setup.elastic
        self.k = (a + b) / (a - b)
        self.columns: list[tuple] = []  # (centre, factor of the coordinate, power, logarithm, factors of f and of g)
        order = min(degree, 40) if len(setup.holes) < 5 else min(degree, 40) // 2 + 2
        for c, r in [*setup.holes, *setup.arcs] if degree else []:
            for unit in (1.0, 1j):
                # Only this pair of logarithms gives the same displacement after one turn about the hole.
                self.columns.append((c, 1 / r, 0, True, unit, -self.k * np.conj(unit)))
            for m in range(1, order + 1):
                self.columns += [(c, 1 / r, -m, False, *pair) for pair in ((1.0, 0), (1j, 0), (0, 1.0), (0, 1j))]
        for corner in setup.corners.get(self.u, []) if degree else []:
            powers, whole = corner.powers(self.k, min(degree, 24) / 2 + 2)
            scale = np.conj(corner.turn) / corner.reach
            for p, logarithm in [*((p, False) for p in powers), *((m, True) for m in whole)]:
                self.columns += [(corner.at, scale, p, logarithm, *pair) for pair in ((1.0, 0), (1j, 0), (0, 1.0), (0, 1j))]
        self.n = len(self.columns)
        members: dict[tuple, list[int]] = {}
        for k, (c, scale, _, logarithm, _, _) in enumerate(self.columns):
            members.setdefault((c, scale, logarithm), []).append(k)
        self.groups = {}  # the columns of one centre share their powers
        for key, places in members.items():
            powers, back = np.unique([complex(self.columns[k][2]) for k in places], return_inverse=True)
            factors = np.array([self.columns[k][4:] for k in places], complex)
            self.groups[key] = (np.array(places), powers, back, factors[:, 0], factors[:, 1])

    def keys(self) -> list[tuple]:
        return list(self.columns)

    def matrix(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), self.n))
        if not self.n or jet.field not in (self.u, self.v):
            return out
        p, q = jet.orders
        parts: dict[tuple[int, int], complex] = {}  # d/dx = D + E and d/dy = i (D - E) with D = d/dz, E = d/d conj(z)
        for i in range(p + 1):
            for j in range(q + 1):
                key = (i + j, p + q - i - j)
                parts[key] = parts.get(key, 0) + _choose(p, i) * _choose(q, j) * 1j**q * (-1) ** (q - j)
        z = x[:, 0] + 1j * x[:, 1]
        for (c, scale, logarithm), (places, powers, back, f, g) in self.groups.items():
            t = (z - c) * scale
            t = np.where(np.abs(t) < 1e-30, 1e-30, t)
            d = [_chain(t, powers, logarithm, m) * scale**m for m in range(p + q + 2)]  # one column per power
            value = np.zeros((len(z), len(places)), complex)
            for (i, j), factor in parts.items():
                if j == 0:
                    value += d[i][:, back] * (factor * self.k * f)
                if i == 0:
                    value -= factor * ((z - c)[:, None] * np.conj(d[1 + j][:, back] * f) + np.conj(d[j][:, back] * g))
                elif i == 1:
                    value -= factor * np.conj(d[1 + j][:, back] * f)
            out[:, places] = value.real if jet.field == self.u else value.imag
        return out

    def to_sympy(self, name: str, q: np.ndarray) -> list[sp.Expr]:
        x, y = self.s.symbols
        out = []

        def number(v: complex) -> sp.Expr:
            return sp.Float(np.real(v)) + sp.I * sp.Float(np.imag(v))

        for value, (c, scale, power, logarithm, f, g) in zip(q, self.columns):
            if not value:
                continue
            dx, dy = x - sp.Float(c.real), y - sp.Float(c.imag)
            unit = complex(scale / abs(scale))
            real, imag = sp.Float(unit.real) * dx - sp.Float(unit.imag) * dy, sp.Float(unit.real) * dy + sp.Float(unit.imag) * dx
            log = sp.log(sp.Float(abs(scale)) * sp.sqrt(dx**2 + dy**2)) + sp.I * sp.atan2(imag, real)
            h, before = sp.exp(number(power) * log), sp.exp(number(power - 1) * log)
            first = number(power) * before
            if logarithm:
                h, first = h * log, first * log + before
            slope = (dx + sp.I * dy) * sp.conjugate(number(f * scale) * first)
            both = number(self.k * f) * h - slope - sp.conjugate(number(g) * h)
            out.append(sp.Float(value) * (sp.re(both) if name == self.u else sp.im(both)))
        return out


def _chain(t: np.ndarray, powers: np.ndarray, logarithm: bool, m: int) -> np.ndarray:
    """The m-th derivative of t^p, or of t^p log t, for all powers p: one column per power."""
    lead = np.prod([powers - j for j in range(m)], axis=0) * np.ones(len(powers))
    log = np.log(t)[:, None]
    base = np.exp(log * (powers - m))
    if not logarithm:
        return base * lead
    rest = sum((np.prod([powers - j for j in range(m) if j != i], axis=0) * np.ones(len(powers)) for i in range(m)), 0 * powers)
    return base * (lead * log + rest)


def sides(setup, patch) -> str | None:
    """How a side is held: both displacements, both stresses, or one of each given."""
    orders = [max(sum(j.orders) for j in e.jets.values()) for e in setup.conditions if setup._holds_on(e, patch)]
    return {(0, 0): "fixed", (1, 1): "free", (0, 1): "guided"}.get(tuple(sorted(orders)))


def corners(setup) -> dict[str, list[ElasticCorner]]:
    """The corners of the outline in which the stress may be infinite or a load jumps."""
    from .polynomial import _closed_loops

    loops, out = _closed_loops(setup.outline), []
    for v in setup._vertices():
        held = tuple(sides(setup, patch) for _, _, patch in v.sides)
        if None in held or any(patch.kind != "LINE" for _, _, patch in v.sides):
            continue
        given = [{id(e) for e in setup.conditions if setup._holds_on(e, patch)} for _, _, patch in v.sides]
        if abs(v.angle - np.pi) < 1e-6 and given[0] == given[1]:
            continue
        if abs(v.angle - np.pi / 2) < 1e-6 and held == ("guided", "guided"):
            continue
        corner = setup._corner(v, loops, 1.0, first=0.0, jump=False)
        if corner:  # otherwise the cut of the powers would cross the part
            out.append(ElasticCorner(corner.at, corner.turn, corner.angle, held, corner.reach))
    return {setup.elastic[2]: out} if out else {}
