"""Straight edges of bodies in 3D: exact solutions of the Laplace equation whose slope is infinite along a line.

Across an edge the solution behaves as in the corner of a flat part, like r^p cos(p v) or r^p sin(p v), where the angles and
the conditions on the faces decide about p. Along the edge its size changes, like a polynomial A(z). The product of
both is no solution, but the sum

    r^p e^(i p v) (A - A'' r^2 / (4 (p + 1)) + A'''' r^4 / (4^2 2! (p + 1)(p + 2)) - ...)

is one, and it ends after a few terms. All terms have the same angle in them, so on faces that are flat, conditions on the
value or the slope which hold for the first term hold for the sum as well. Where several parts meet in an edge, one
such function belongs to all of them together: its angles satisfy the conditions between them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
import sympy as sp

from .jets import Jet

LIMIT = 14.0  # largest power of the distance
MEETING = 5.0  # largest power of the distance from a point in which edges meet
WIDEST = 0.5 + 1e-9  # largest (1 - cos v) / 2 for the angle v between a point of a part and an axis of its functions
NODES = 24


@dataclass
class Sector:
    """The part of space around an edge that one part of the model fills, as seen along the edge."""

    part: int
    fields: list[str]
    turn: complex  # unit number from the edge into the part, along the bisector
    angle: float
    sides: list[tuple[complex, complex, list]]  # along each face, its outward normal, and the conditions on it


@dataclass
class Edge:
    """A straight edge: its middle, the frame (two directions across it and one along it), and half its length."""

    middle: np.ndarray
    frame: np.ndarray
    half: float
    sectors: list[Sector]
    reach: float = 1.0  # largest distance from the line in the parts that touch it
    shapes: list[tuple[float, dict[str, complex]]] = field(default_factory=list)  # power, factor of t^p in every unknown

    def coordinates(self, x: np.ndarray, turn: complex) -> tuple[np.ndarray, np.ndarray]:
        """The complex coordinate t = r e^(i v) across the edge, v measured from the bisector, and z along it; both scaled."""
        local = (x - self.middle) @ self.frame.T
        return (local[:, 0] + 1j * local[:, 1]) * turn.conjugate() / self.half, local[:, 2] / self.half


def find(s) -> list[Edge]:
    """The straight edges of a model along which slopes are infinite, with their powers."""
    parts = s.parts or [s]
    if len(s.names) != 3 or s.eigen or any(p.clock is not None or not _laplace(p) for p in parts):
        return []
    size = max(float(np.max(p.half)) for p in parts)
    found: list[tuple[np.ndarray, np.ndarray, int, list]] = []
    for k, p in enumerate(parts):
        found += [(a, b, k, faces) for a, b, faces in _segments(p)]
    out, known = [], []
    for a, b, *_ in sorted(found, key=lambda q: float(np.linalg.norm(q[1] - q[0]))):
        middle, half = 0.5 * (a + b), 0.5 * float(np.linalg.norm(b - a))
        if any(np.abs(middle - m).max() < 1e-6 * size and abs(half - h) < 1e-6 * size for m, h in known):
            continue
        known.append((middle, half))
        # The edge of one part may be longer than those of its neighbours, which then share it.
        here = [q for q in found if all(_apart(q[0], q[1], end) < 1e-6 * size for end in (a, b))]
        edge = _edge(parts, a, b, here)
        if edge is None:
            continue
        edge.shapes = _shapes(s, parts, edge)
        if edge.shapes:
            out.append(edge)
    return out


def _apart(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> float:
    """Distance of a point from the line between a and b."""
    share = np.clip((x - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
    return float(np.abs(a + share * (b - a) - x).max())


def _laplace(p) -> bool:
    """Whether every equation of a part reads a (u_xx + u_yy + u_zz) = f with a constant a."""
    owners = []
    for e in p.interior:
        orders = {j.orders: e.partials[q] for q, j in e.jets.items()}
        fields = {j.field for j in e.jets.values()}
        if len(fields) != 1 or set(orders) != {(2, 0, 0), (0, 2, 0), (0, 0, 2)}:
            return False
        if any(sp.sympify(v).free_symbols for v in orders.values()) or len({sp.nsimplify(v) for v in orders.values()}) != 1:
            return False
        owners += fields
    return sorted(owners) == sorted(p.fields)


def _segments(p) -> list[tuple[np.ndarray, np.ndarray, list]]:
    """The straight edges between two flat faces: both ends and, for every face, its outward normal and its conditions."""
    faces = []
    if p.geometry:
        place = [p.names.index(n) for n in p.geometry.coord_names]
        for patch in p.geometry.patches:
            if patch.kind != "PLANE" or not patch.outline:
                continue
            given = [e for e in p.conditions if p._holds_on(e, patch)]
            for curve in patch.outline:
                if curve.kind != "LINE":
                    continue
                ends = np.array(curve.param_ranges[0], dtype=float)[:, None]
                x, normals = patch.evaluate(curve.evaluate(ends)[0])[:2]
                faces.append((x[:, np.argsort(place)], normals[0][np.argsort(place)], given))
    else:
        for k in range(3):
            for end, sign in ((p.lo[k], -1.0), (p.hi[k], 1.0)):
                given = [e for e in p.conditions if _on_side(p, e, k, end)]
                i, j = [q for q in range(3) if q != k]
                for along, across in ((i, j), (j, i)):
                    for at in (p.lo[across], p.hi[across]):
                        x = np.zeros((2, 3))
                        x[:, k], x[:, across], x[:, along] = end, at, (p.lo[along], p.hi[along])
                        faces.append((x, sign * np.eye(3)[k], given))
    out, size = [], float(np.max(p.half))
    while faces:
        x, normal, given = faces.pop()
        for m, (y, other, others) in enumerate(faces):
            if min(np.abs(x - y).max(), np.abs(x - y[::-1]).max()) < 1e-6 * size:
                faces.pop(m)
                out.append((x[0], x[1], [(normal, given), (other, others)]))
                break
    return out


def _on_side(p, e, k: int, end: float) -> bool:
    values = e.row.fixed.get(p.names[k], ())
    return len(e.row.fixed) == len(values) == 1 and abs(float(values[0]) - end) < 1e-9 * p.half[k] and not e.spec.whole


def _edge(parts: list, a: np.ndarray, b: np.ndarray, here: list) -> Edge | None:
    along = (b - a) / np.linalg.norm(b - a)
    first = np.cross(along, np.eye(3)[np.argmin(np.abs(along))])
    first /= np.linalg.norm(first)
    frame = np.array([first, np.cross(along, first), along])
    flat = lambda v: complex(*(frame[:2] @ v))  # noqa: E731
    edge = Edge(0.5 * (a + b), frame, 0.5 * float(np.linalg.norm(b - a)), [])
    for _, _, k, faces in here:
        n, m = (flat(normal) for normal, _ in faces)
        # Every part is convex, so its faces run away from the edge on the inner side of each other.
        ways = [w if (w * np.conj(o)).real < 0 else -w for w, o in ((1j * n, m), (1j * m, n))]
        if abs((n * np.conj(m)).imag) < 1e-9:  # one flat face in two pieces
            ways = [1j * n, -1j * n]
        angle = float(abs(np.angle(ways[0] * np.conj(ways[1]))))
        share = Fraction(angle / np.pi).limit_denominator(24)
        if abs(angle - np.pi * share) < 1e-8:
            angle = float(np.pi * share)
        turn = ways[0] + ways[1] if angle < np.pi - 1e-9 else -n
        sides = [(w, normal, given) for w, normal, (_, given) in zip(ways, (n, m), faces)]
        edge.sectors.append(Sector(k, parts[k].fields, turn / abs(turn), angle, sides))
    corners = [np.array([[x, y, z] for x in q[0] for y in q[1] for z in q[2]]) for q in
               (np.column_stack([parts[c.part].lo, parts[c.part].hi]) for c in edge.sectors)]  # fmt: skip
    edge.reach = max(float(np.abs((x - edge.middle) @ frame[:2].T @ [1, 1j]).max()) for x in corners) / edge.half
    return edge


def _shapes(s, parts: list, edge: Edge) -> list[tuple[float, dict[str, complex]]]:
    """The powers p for which r^p Re(c e^(i p v)), with one factor c for every unknown, satisfies all conditions at an edge."""
    column = {name: 2 * k for k, name in enumerate(f for c in edge.sectors for f in c.fields)}
    sector = {name: c for c in edge.sectors for name in c.fields}
    rows = []  # for every condition: [(column, point on the unit circle, factor of the value, direction of the slope)]
    for c in edge.sectors:
        for along, normal, given in c.sides:
            for e in given:
                jets = list(e.jets.values())
                if e.order > 1 or any(j.field not in column for j in jets):
                    return []
                unit = (edge.frame[:2].T @ [normal.real, normal.imag])[None, :]
                _, partials = e.at(edge.middle[None, :], unit, [np.zeros(1)] * len(jets))
                row = []
                for j, g in zip(jets, partials):
                    if sum(j.orders) == e.order:
                        turn = sector[j.field].turn
                        at = along * np.conj(turn)
                        slope = complex(*(edge.frame[:2] @ np.array(j.orders, dtype=float))) * np.conj(turn)
                        row.append((column[j.field], float(np.angle(at)), float(g[0]), slope if e.order else None))
                rows.append(row)
    groups = _linked([{k for k, *_, g, _ in row if g} for row in rows], set(column.values()))
    if len(rows) != 2 * len(column):
        return []
    out = []
    for group in groups:
        own = [[(c, *r) for c, *r in row if r[1]] for row in rows if any(c in group and r[1] for c, *r in row)]
        if len(own) == 2 * len(group):
            place = {k: 2 * i for i, k in enumerate(sorted(group))}
            names = {name: place[k] for name, k in column.items() if k in group}
            found = _powers([[(place[c], *r) for c, *r in row] for row in own], names)
            out += [(p, {**dict.fromkeys(column, 0j), **factors}) for p, factors in found]
    return out


def _linked(named: list[set], everything: set) -> list[set]:
    """Groups of unknowns that conditions link; every group gets functions of its own."""
    out = [{k} for k in everything]
    for group in named:
        touched = [g for g in out if g & group]
        out = [g for g in out if not g & group] + ([set().union(*touched)] if touched else [])
    return out


def _powers(rows: list, column: dict[str, int]) -> list[tuple[float, dict[str, complex]]]:
    """Powers and factors for the unknowns of one group, whose real and imaginary parts have the places in `column`."""

    def matrix(p: np.ndarray) -> np.ndarray:
        m = np.zeros((len(p), len(rows), 2 * len(column)))
        for i, row in enumerate(rows):
            for c, angle, g, slope in row:
                value = np.exp(1j * p * angle) if slope is None else slope * np.exp(1j * (p - 1) * angle)
                m[:, i, c] += g * value.real
                m[:, i, c + 1] -= g * value.imag
        return m / np.linalg.norm(m, axis=2, keepdims=True).clip(1e-300)

    smallest = lambda p: np.linalg.svd(matrix(p), compute_uv=False)[:, -1]  # noqa: E731
    from scipy.optimize import minimize_scalar

    grid = np.arange(0.02, LIMIT, 0.01)
    sizes, out = smallest(grid), []
    for i in np.flatnonzero((sizes[1:-1] <= sizes[:-2]) & (sizes[1:-1] <= sizes[2:])) + 1:
        best = minimize_scalar(
            lambda p: smallest(np.array([p]))[0], bounds=(grid[i - 1], grid[i + 1]), method="bounded", options={"xatol": 1e-13}
        )
        p = float(best.x)
        near = float(Fraction(p).limit_denominator(48))
        if abs(near - p) < 1e-6 and smallest(np.array([near]))[0] < 1e-12:
            p = near
        elif best.fun > 1e-7:
            continue
        if abs(p - round(p)) < 1e-6:  # a polynomial
            continue
        _, values, v = np.linalg.svd(matrix(np.array([p]))[0])
        for null in v[values < 1e-6]:
            out.append((p, {name: complex(null[k], null[k + 1]) for name, k in column.items()}))
    return out


class Edges:
    """The functions of all edges. One coefficient belongs to a function in all parts that touch its edge."""

    def __init__(self, s, edges: list[Edge], vertices: list[Vertex], degree: int) -> None:
        self.s, self.degree = s, degree
        self.columns: list[tuple[int, int, int]] = []  # edge, shape, degree along the edge
        self.edges = edges
        for i, edge in enumerate(edges):
            for j, (p, _) in enumerate(edge.shapes):
                self.columns += [(i, j, m) for m in range(int(degree - p) + 1)]
        self.along = len(self.columns)
        self.vertices = vertices
        self.n = self.along + sum(len(v.shapes) for v in vertices)
        # Rows: coefficients of the Legendre polynomial of degree m and of its derivatives, in Legendre polynomials.
        n = degree + 1
        self.derived = [np.eye(n)]
        for _ in range(n + 2):
            self.derived.append(np.array([np.pad(np.polynomial.legendre.legder(c), (0, 1))[:n] for c in self.derived[-1]]))

    def keys(self) -> list[tuple]:
        out: list[tuple] = [(tuple(self.edges[i].middle), self.edges[i].shapes[j][0], j, m) for i, j, m in self.columns]
        return out + [(tuple(v.at), k) for v in self.vertices for k in range(len(v.shapes))]

    def matrix(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        out, start = np.zeros((len(x), self.n)), 0
        for edge in self.edges:
            sector, made = next((c for c in edge.sectors if jet.field in c.fields), None), {}
            for p, factors in edge.shapes:
                many = int(self.degree - p) + 1 if self.degree >= p else 0
                if many and sector is not None and factors[jet.field]:
                    out[:, start : start + many] = self._values(edge, sector, p, factors[jet.field], many, jet.orders, x, made)
                start += many
        for vertex in self.vertices:
            out[:, start : start + len(vertex.shapes)] = vertex.values(jet, x)
            start += len(vertex.shapes)
        return out

    def _values(
        self, edge: Edge, sector: Sector, p: float, factor: complex, many: int, orders: tuple, x: np.ndarray, made: dict
    ) -> np.ndarray:
        """The derivative of the functions with one power p, for the degrees 0 to many - 1 along the edge."""
        if not made:
            t, z = edge.coordinates(x, sector.turn)
            made["t"] = np.where(np.abs(t) < 1e-30, 1e-30, t)
            made["legendre"] = np.polynomial.legendre.legvander(z, self.degree)
        t = made["t"]
        scale = edge.reach**-p
        # A derivative in x, y or z is a sum of those with respect to t, conj(t) and z.
        weights = {(0, 0, 0): 1.0 + 0j}
        for k, order in enumerate(orders):
            across, along = complex(*edge.frame[:2, k]) * np.conj(sector.turn) / edge.half, edge.frame[2, k] / edge.half
            for _ in range(order):
                following: dict[tuple, complex] = {}
                for (a, b, c), w in weights.items():
                    for key, v in (((a + 1, b, c), across), ((a, b + 1, c), np.conj(across)), ((a, b, c + 1), along)):
                        following[key] = following.get(key, 0.0) + w * v
                weights = following
        power, total = t**p, np.zeros((len(x), many), complex)
        for k in range((many + 1) // 2):
            size = (-1.0) ** k / (4.0**k * np.prod([(q + 1) * (p + q + 1) for q in range(k)]))
            for (a, b, c), w in weights.items():
                if b > k or not w:
                    continue
                fall = np.prod([p + k - q for q in range(a)]) * np.prod([float(k - q) for q in range(b)])
                if 2 * k + c not in made:
                    made[2 * k + c] = made["legendre"] @ self.derived[2 * k + c].T
                along = made[2 * k + c][:, :many]
                total += (w * size * scale * fall * power * t ** (k - a) * np.conj(t) ** (k - b))[:, None] * along
        return (factor * total).real

    def to_sympy(self, name: str, q: np.ndarray) -> list[sp.Expr]:
        terms = []
        x = np.array(self.s.symbols if not self.s.parts else self.s.parts[0].symbols)
        for (i, j, m), size in zip(self.columns, q):
            edge = self.edges[i]
            sector = next((c for c in edge.sectors if name in c.fields), None)
            if sector is None or not size:
                continue
            p, factors = edge.shapes[j]
            shifted = [v - sp.Float(o) for v, o in zip(x, edge.middle)]
            local = [sum(sp.Float(f) * v for f, v in zip(row, shifted) if f) / sp.Float(edge.half) for row in edge.frame]
            c, d = sp.Float(sector.turn.real), sp.Float(sector.turn.imag)
            re, im = c * local[0] + d * local[1], c * local[1] - d * local[0]
            rr, v, z = re**2 + im**2, sp.atan2(im, re), local[2]
            at, along = sp.Symbol("_z"), sp.Integer(0)
            shape = sp.legendre(m, at)
            for k in range(m // 2 + 1):
                scale = (-1.0) ** k / (4.0**k * np.prod([(o + 1) * (p + o + 1) for o in range(k)]))
                along += sp.Float(scale) * shape.diff(at, 2 * k).subs(at, z) * rr**k
            f = factors[name]
            wave = sp.Float(f.real) * sp.cos(sp.Float(p) * v) - sp.Float(f.imag) * sp.sin(sp.Float(p) * v)
            terms.append(sp.Float(size * edge.reach**-p) * rr ** sp.Float(p / 2) * wave * along)
        start = self.along
        for vertex in self.vertices:
            terms += vertex.to_sympy(name, x, q[start : start + len(vertex.shapes)])
            start += len(vertex.shapes)
        return terms


# --------------------------------------------------------------------- where edges meet


def _solid(degree: float, orders: np.ndarray, x: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """R^l P_l^-m(cos v) e^(i m w) for the degree l and several orders m, which need not be whole; one column for each.

    v is the angle from the third axis of the frame `turn` and w that around it. These functions solve the Laplace equation.
    For orders that are not whole they are infinite on the opposite side of the axis.
    """
    from scipy.special import hyp2f1

    r, beside, s = _polar(x, turn)
    n, factor = _forward(degree, orders)
    out = np.exp(np.log(beside)[:, None] * n) * hyp2f1(-degree, degree + 1, 1 + n, s[:, None]) * (r**degree)[:, None] * factor
    return np.where(n == orders, out, np.conj(out))


def _polar(x: np.ndarray, turn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The distance R, tan(v / 2) e^(i w) and (1 - cos v) / 2."""
    x = x @ turn.T
    r = np.maximum(np.linalg.norm(x, axis=1), 1e-30)
    t = x[:, 0] + 1j * x[:, 1]
    beside = np.where(np.abs(t) < 1e-15 * r, 1e-15 * r, t) / np.maximum(r + x[:, 2], 1e-12 * r)
    return r, beside, 0.5 * np.abs(beside) ** 2 * (r + x[:, 2]) / r


def _forward(degree: float, orders: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orders and factors with which the functions are computed: P_l^m follows from P_l^-m for whole orders."""
    from scipy.special import poch, rgamma

    k = np.round(orders)
    back = (k < 0) & (np.abs(orders - k) < 1e-12)
    n = np.where(back, -k, orders)
    return n, rgamma(1 + n) * np.where(back, (-1.0) ** k * poch(degree + 1 - np.abs(k), 2 * np.abs(k)), 1.0)


def _solid_derivative(degree: float, orders: np.ndarray, derivative: tuple, x: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """A derivative of the same functions in the coordinates of x."""
    lower = degree - sum(derivative)
    return sum(w * _solid(lower, orders + shift, x, turn) for shift, w in _shifts(degree, orders, derivative, turn).items())


def _shifts(degree: float, orders: np.ndarray, derivative: tuple, turn: np.ndarray) -> dict[int, np.ndarray]:
    """A derivative as a sum of the functions of a lower degree: by how much the orders shift, and the factors.

    2 d/dt lowers the order m by one, 2 d/dconj(t) raises it with the factor -(l - m)(l - m - 1), and d/dz keeps it with
    the factor l - m.
    """
    weights = {0: np.ones(len(orders), complex)}
    for axis, count in enumerate(derivative):
        across, along = complex(turn[0, axis], turn[1, axis]), turn[2, axis]
        for _ in range(count):
            following: dict[int, np.ndarray] = {}
            for shift, w in weights.items():
                free = degree - (orders + shift)
                for step, v in ((-1, 0.5 * across), (1, -0.5 * np.conj(across) * free * (free - 1)), (0, along * free)):
                    following[shift + step] = following.get(shift + step, 0.0) + w * v
            weights, degree = following, degree - 1
    return {shift: w for shift, w in weights.items() if np.any(w)}


@dataclass
class Vertex:
    """A point in which edges meet, and the functions R^l f(direction) that satisfy all conditions near it.

    In every part such a function is a sum of functions about its middle axis, which are smooth, and of functions about
    the edges that begin in the point, which have the powers of these edges. The conditions on the faces fix the sums up to a
    factor, for certain degrees l only.
    """

    at: np.ndarray
    size: float
    pieces: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, slice]]]  # unknown: frame, orders, factors, columns
    count: int  # of all columns
    shapes: list[tuple[float, np.ndarray]] = field(default_factory=list)  # degree, coefficients of the columns
    _tables: dict = field(default_factory=dict, repr=False, compare=False)

    def columns(self, name: str, degree: float, derivative: tuple, x: np.ndarray) -> np.ndarray:
        """The derivative of all functions of one degree, for one unknown at points relative to the vertex."""
        out = np.zeros((len(x), self.count))
        for turn, orders, factors, place in self.pieces.get(name, []):
            values = _solid_derivative(degree, orders, derivative, x, turn)
            if factors is None:
                out[:, place] = np.hstack([values.real, values[:, 1:].imag])
            else:
                out[:, place] = (values * factors).real
        return out

    def values(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        """The derivative of the functions in `shapes`, one column for each.

        On the parts the factors that depend on the angle v are as good as polynomials of degree 23 in cos v. All sums over the
        orders become one product of matrices with their coefficients.
        """
        out, x = np.zeros((len(x), len(self.shapes))), (x - self.at) / self.size
        for k, (turn, *_) in enumerate(self.pieces.get(jet.field, [])):
            r, beside, s = _polar(x, turn)
            waves = np.polynomial.chebyshev.chebvander(2 * s / WIDEST - 1, NODES - 1)
            first, log = np.zeros_like(out), np.log(beside)
            for n, table in self._table(jet, k):
                sums = np.exp(log[:, None] * n) @ table.reshape(len(n), -1)
                first += np.einsum("ij,ijk->ik", waves, sums.reshape(len(x), NODES, -1).real)
            out += first * r[:, None] ** np.array([degree - sum(jet.orders) for degree, _ in self.shapes])
        return out / self.size ** sum(jet.orders)

    def _table(self, jet: Jet, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """For every shift of the orders: the orders, and coefficients [order, Chebyshev polynomial, function]."""
        from scipy.special import hyp2f1

        key = jet.field, jet.orders, k
        if key not in self._tables:
            turn, orders, factors, place = self.pieces[jet.field][k]
            nodes = np.cos(np.pi * (np.arange(NODES) + 0.5) / NODES)
            change = np.linalg.inv(np.polynomial.chebyshev.chebvander(nodes, NODES - 1))
            found: dict[int, np.ndarray] = {}
            for i, (degree, c) in enumerate(self.shapes):
                own = c[place]
                if factors is None:
                    own = own[: len(orders)] - 1j * np.append(0.0, own[len(orders) :])
                else:
                    own = own * factors
                lower = degree - sum(jet.orders)
                for shift, w in _shifts(degree, orders, jet.orders, turn).items():
                    n, factor = _forward(lower, orders + shift)
                    shape = change @ hyp2f1(-lower, lower + 1, 1 + n, 0.5 * WIDEST * (nodes[:, None] + 1))
                    table = found.setdefault(shift, np.zeros((len(orders), NODES, len(self.shapes)), complex))
                    sizes = own * w * factor
                    # Only the real part counts, so the conjugate of a function takes the conjugate factor.
                    table[:, :, i] = np.where(n == orders + shift, sizes, np.conj(sizes))[:, None] * shape.T
            self._tables[key] = [(_forward(1.5, orders + shift)[0], table) for shift, table in found.items()]
        return self._tables[key]

    def to_sympy(self, name: str, x: np.ndarray, q: np.ndarray) -> list[sp.Expr]:
        terms, x = [], [(v - sp.Float(o)) / sp.Float(self.size) for v, o in zip(x, self.at)]
        for turn, orders, factors, place in self.pieces.get(name, []):
            a, b, c = (sum(sp.Float(f) * v for f, v in zip(row, x)) for row in turn)
            r = sp.sqrt(a**2 + b**2 + c**2)
            beside, angle, s = sp.sqrt(a**2 + b**2) / (r + c), sp.atan2(b, a), (1 - c / r) / 2
            for size, (degree, all_) in zip(q, self.shapes):
                own = all_[place]
                own = own[: len(orders)] - 1j * np.append(0.0, own[len(orders) :]) if factors is None else own * factors
                own = size * own * _forward(degree, orders)[1]
                for m, f in zip(orders, own):
                    if abs(f) > 1e-14 * np.abs(own).max():
                        wave = sp.Float(f.real) * sp.cos(sp.Float(m) * angle) - sp.Float(f.imag) * sp.sin(sp.Float(m) * angle)
                        shape = sp.hyper((-sp.Float(degree), sp.Float(degree + 1)), (sp.Float(1 + m),), s)
                        terms.append(r ** sp.Float(degree) * beside ** sp.Float(m) * wave * shape)
        return terms


def _faces(p) -> list[tuple[np.ndarray | None, np.ndarray, list, object]]:
    """Outward normal, a point and the conditions of every face of a part; the normal is None for one that is not flat."""
    out = []
    if not p.geometry:
        for k in range(3):
            for end, sign in ((p.lo[k], -1.0), (p.hi[k], 1.0)):
                given = [e for e in p.conditions if _on_side(p, e, k, end)]
                out.append((sign * np.eye(3)[k], np.where(np.arange(3) == k, end, p.centre), given, None))
        return out
    place = np.argsort([p.names.index(n) for n in p.geometry.coord_names])
    for patch in p.geometry.patches:
        x, normal = patch.evaluate(np.array([[0.5 * (lo + hi) for lo, hi in patch.param_ranges]]))[:2]
        flat = patch.kind == "PLANE"
        out.append((normal[0][place] if flat else None, x[0][place], [e for e in p.conditions if p._holds_on(e, patch)], patch))
    return out


def meet(s, found: list[Edge], limit: float | None = None) -> list[Vertex]:
    """The points at the ends of edges, with their functions up to the degree `limit`."""
    limit = limit or MEETING
    parts = s.parts or [s]
    size = max(float(np.max(p.half)) for p in parts)
    faces = [_faces(p) for p in parts]
    ends: list[np.ndarray] = []
    for edge in found:
        for sign in (-1, 1):
            at = edge.middle + sign * edge.half * edge.frame[2]
            if not any(np.abs(at - o).max() < 1e-6 * size for o in ends):
                ends.append(at)
    out = []
    for at in ends:
        vertex = _vertex(parts, faces, found, at, size, limit)
        if vertex is not None and vertex.shapes:
            out.append(vertex)
    return out


def _vertex(parts: list, faces: list, found: list[Edge], at: np.ndarray, size: float, limit: float) -> Vertex | None:
    near, cones = 1e-6 * size, {}
    for k, p in enumerate(parts):
        if np.any(at < p.lo - near) or np.any(at > p.hi + near):
            continue
        active = []
        for normal, x, given, patch in faces[k]:
            if normal is None:
                where = dict(zip(p.geometry.coord_symbols, at[[p.names.index(n) for n in p.geometry.coord_names]]))
                if float(patch.implicit_eq.subs(where)) > -1e-6 * size:
                    return None  # a curved face, or a point outside
                continue
            gap = float((at - x) @ normal)
            if gap > near:
                active = None
                break
            if gap > -near:
                if any(normal @ n > 1 - 1e-9 for n, _ in active):
                    return None  # pieces of one plane
                active.append((normal, given))
        if active:
            cones[k] = active
    # The edges that begin here. If a part goes on beyond the end of an edge, there are no functions for it.
    begin = []
    for edge in found:
        for sign in (-1.0, 1.0):
            if np.abs(edge.middle + sign * edge.half * edge.frame[2] - at).max() < near:
                along = -sign * edge.frame[2]
                if any(all(n @ along > -1e-9 for n, _ in cones.get(c.part, [])) for c in edge.sectors):
                    return None
                begin.append((edge, along, sign))
    pieces: dict[str, list] = {}
    count = 0
    for k, active in cones.items():
        axis = -sum(n for n, _ in active)
        frame = _frame(axis / np.linalg.norm(axis))
        for name in parts[k].fields:
            orders = np.arange(15.0)
            pieces.setdefault(name, []).append((frame, orders, None, slice(count, count + 2 * len(orders) - 1)))
            count += 2 * len(orders) - 1
    for edge, along, sign in begin:
        orders = np.array([p for p, _ in edge.shapes])
        for c in edge.sectors:
            first = edge.frame[:2].T @ [c.turn.real, c.turn.imag]
            frame = np.array([first, np.cross(along, first), along])
            for name in c.fields:
                # Seen from the other end of the edge, the angles run the other way.
                factors = np.array([f[name] if sign < 0 else np.conj(f[name]) for _, f in edge.shapes])
                pieces[name].append((frame, orders, factors, slice(count, count + len(orders))))
        count += len(orders)
    vertex = Vertex(at, size, pieces, count)
    sectors = _arcs(parts, cones)
    if sectors is None:
        return None
    rows, inside = sectors
    if not all(terms for _, terms in rows):
        return None
    for group in _linked([{j.field for j, _ in terms} for _, terms in rows], set(pieces)):
        own = [row for row in rows if row[1][0][0].field in group]
        vertex.shapes += _degrees(vertex, own, [(d, [n for n in names if n in group]) for d, names in inside], limit)
    return vertex


def _frame(axis: np.ndarray) -> np.ndarray:
    first = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    first /= np.linalg.norm(first)
    return np.array([first, np.cross(axis, first), axis])


def _arcs(parts: list, cones: dict) -> tuple[list, list] | None:
    """Conditions with directions on the faces around a vertex, and directions inside of every part."""
    known = {name for k in cones for name in parts[k].fields}
    rows, inside = [], []
    nodes = np.polynomial.legendre.leggauss(18)[0]
    rng = np.random.default_rng(5)
    for k, active in cones.items():
        for i, (normal, given) in enumerate(active):
            _, a, b = np.roll(_frame(normal), 1, axis=0)
            angles = np.linspace(0, 2 * np.pi, 3601)[:-1]
            d = np.outer(np.cos(angles), a) + np.outer(np.sin(angles), b)
            free = np.all([d @ n < 1e-9 for j, (n, _) in enumerate(active) if j != i] or [np.ones(len(d), bool)], axis=0)
            if free.all():
                lo, hi = 0.0, 2 * np.pi
            elif free.any():
                start = int(np.flatnonzero(free & ~np.roll(free, 1))[0])
                many = int(free.sum())
                lo, hi = angles[start], angles[start] + (many - 1) * (angles[1] - angles[0])
            else:
                return None
            v = 0.5 * (lo + hi) + 0.5 * (hi - lo) * nodes
            d = np.outer(np.cos(v), a) + np.outer(np.sin(v), b)
            for e in given:
                jets = list(e.jets.values())
                if e.order > 1 or any(j.field not in known for j in jets):
                    return None
                _, partials = e.at(d * 0, np.tile(normal, (len(d), 1)), [np.zeros(len(d))] * len(jets))
                leading = [(j, g) for j, g in zip(jets, partials) if sum(j.orders) == e.order]
                rows.append((d, [(j, g) for j, g in leading if np.any(g)]))
        d = rng.standard_normal((4000, 3))
        d = d[np.all([d @ n < 0 for n, _ in active], axis=0)][:60]
        inside.append((d / np.linalg.norm(d, axis=1)[:, None], parts[k].fields))
    return rows, inside


def _degrees(vertex: Vertex, rows: list, inside: list, limit: float) -> list[tuple[float, np.ndarray]]:
    from scipy.linalg import qr

    def matrices(degree: float) -> tuple[np.ndarray, np.ndarray]:
        faces, made = [], {}
        for d, terms in rows:
            for j, _ in terms:  # the same directions serve several conditions
                if (id(d), j.field, j.orders) not in made:
                    made[id(d), j.field, j.orders] = vertex.columns(j.field, degree, j.orders, d)
            m = sum(g[:, None] * made[id(d), j.field, j.orders] for j, g in terms)
            faces.append(m / max(max(np.abs(g).max() for _, g in terms), 1e-300) / np.sqrt(len(d)))
        body = [vertex.columns(name, degree, (0, 0, 0), d) / np.sqrt(len(d)) for d, names in inside for name in names]
        return np.vstack(faces), np.vstack(body)

    # The matrices are smooth functions of the degree, so a few of them give all others.
    many = int(8 * limit) + 8
    nodes = np.cos(np.pi * (np.arange(many) + 0.5) / many)
    samples = [matrices(0.5 * limit * (1 + v)) for v in nodes]
    split, change = len(samples[0][0]), np.linalg.inv(np.polynomial.chebyshev.chebvander(nodes, many - 1))
    samples = np.array([np.vstack(m) for m in samples])
    series = np.tensordot(change, samples, axes=(1, 0))

    def between(degree: float) -> tuple[np.ndarray, np.ndarray]:
        terms = np.polynomial.chebyshev.chebvander(np.array([2 * degree / limit - 1]), many - 1)[0]
        both = np.tensordot(terms, series, axes=(0, 0))
        return both[:split], both[split:]

    def smallest(degree: float, whole: bool = False):
        faces, body = matrices(degree) if whole else between(degree)
        both = np.vstack([faces, body])
        size = np.linalg.norm(both, axis=0)
        used = size > 1e-13 * size.max()
        q, r, order = qr(both[:, used] / size[used], mode="economic", pivoting=True, check_finite=False)
        rank = int((np.abs(np.diag(r)) > 1e-11 * abs(r[0, 0])).sum())
        _, values, v = np.linalg.svd(q[: len(faces), :rank], full_matrices=False)
        if not whole:
            return values[-1]
        out = []
        for null in v[values < 1e-5]:
            y = np.zeros(used.sum())
            y[order[:rank]] = np.linalg.solve(r[:rank, :rank], null)
            c = np.zeros(vertex.count)
            c[used] = y / size[used]
            out.append(c / np.abs(body @ c).max())
        return values, out

    grid = np.arange(0.03, limit, 0.03)
    sizes = np.array([smallest(v) for v in grid])
    found = []
    for i in np.flatnonzero((sizes[1:-1] <= sizes[:-2]) & (sizes[1:-1] <= sizes[2:])) + 1:
        # Next to such a degree the value grows like the distance from it on both sides, so two values tell where it is.
        degree, least, step = grid[i], sizes[i], 0.03
        while step > 1e-9:
            below, above = smallest(degree - step), smallest(degree + step)
            guess = degree - step + 2 * step * below / (below + above)
            value = smallest(guess)
            tried = (degree, least), (guess, value), (degree - step, below), (degree + step, above)
            degree, least = min(tried, key=lambda q: q[1])
            step = min(0.5 * step, max(3 * least * step / (below + above), 2e-10))  # the distance that is left, and some more
        if abs(degree - round(degree)) < 1e-6:
            degree = float(round(degree)) + 1e-9
        values, shapes = smallest(degree, whole=True)
        if least < 1e-5:
            found += [(degree, c) for c in shapes if not _ordinary(vertex, degree, c, inside)]
    return found


def _ordinary(vertex: Vertex, degree: float, c: np.ndarray, inside: list) -> bool:
    """Whether a function consists of polynomials and functions of the edges, as at the end of an edge on a straight wall."""
    keep = np.zeros(vertex.count, bool)
    for pieces in vertex.pieces.values():
        for _, orders, factors, place in pieces:
            free = degree - orders
            good = (np.abs(free - np.round(free)) < 1e-6) & (free > -1e-6)
            keep[place] = np.append(good, good[1:]) if factors is None else good
    if not keep.any():
        return False
    m = np.vstack([vertex.columns(name, degree, (0, 0, 0), d) for d, names in inside for name in names])
    target = m @ c
    m = m[:, keep]
    m = m / np.linalg.norm(m, axis=0).clip(1e-300)
    rest = target - m @ np.linalg.lstsq(m, target, rcond=1e-10)[0]
    return bool(np.abs(rest).max() < 1e-4 * np.abs(target).max())
