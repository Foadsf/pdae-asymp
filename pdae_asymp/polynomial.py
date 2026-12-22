"""One multivariate Taylor polynomial per unknown for boundary value, initial-boundary value and
eigenvalue problems, on boxes and on STEP geometries. There is no mesh and no grid.

1. Every unknown is a polynomial with undetermined coefficients about the centre of the domain.
2. Inserting it in the differential equations and comparing powers gives linear relations
   between the coefficients (`_eliminate`). What remains is the family of polynomials that
   satisfy the equations; it does not depend on the boundary conditions.
3. The remaining coefficients minimise the integral of (boundary condition)^2 over the exact
   boundary curves or surfaces.

For the Laplace equation on a part with holes, polynomials alone are not complete; negative
powers and a logarithm about each hole are added (Runge's theorem, Laurent series).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
import time as clock

import numpy as np
import scipy.linalg as sla
from scipy.optimize import linprog
import sympy as sp

from .ast_nodes import ModelSpec
from .evolution import solve_algebraic, solve_evolution
from .jets import Jet, JetSpace, NotApplicable
from .problem import IllPosed, Row, _classify, build_problem
from .results import PolynomialResult, SolveFailure, TaylorConfig, relative_change
from .tps import Series, compile_series, total_degree

DEGREES = {
    1: (8, 14, 20, 28, 38, 50, 64, 90, 130, 180),
    2: (6, 10, 14, 19, 25, 32, 40, 50),
    3: (4, 6, 8, 11, 14, 17, 21),
    4: (3, 5, 7, 9),
}
MAX_COEFFICIENTS = 4000


def solve_polynomial(model: ModelSpec, config: TaylorConfig | None = None) -> PolynomialResult:
    """Solve with Taylor polynomials; the degree grows until two results agree to `tol`."""
    cfg = config or TaylorConfig()
    if not 1e-13 <= cfg.tol < 1:
        raise ValueError("tol must lie in [1e-13, 1).")
    try:
        problem = build_problem(model)
    except NotApplicable:
        if not model.domains:
            raise
        problem = None  # the analysis is stricter than this method; the fit itself decides
    if problem and not problem.axes and not problem.eigenvalue:
        return solve_evolution(problem, cfg) if problem.time else solve_algebraic(problem, cfg)
    if any(f.is_eigenvalue for f in model.fields.values()):
        return _solve_eigen(model, cfg)
    return _increase_degree(model, problem, cfg)


# ------------------------------------------------------------------------------ the ansatz


class _Setup:
    """Lowered equations, scaled coordinates and boundary points of a model."""

    def __init__(self, model: ModelSpec) -> None:
        self.model = model
        self.space = JetSpace(model)
        if len(model.geometries) > 1:
            raise NotApplicable("Only one transcluded geometry per model is supported.")
        self.gdecl = next(iter(model.geometries.values()), None)
        self.geometry = self.gdecl.geometry if self.gdecl else None
        self.names = list(model.domains)
        self.symbols = [model.domains[n].symbol for n in self.names]
        self.eigen = [n for n, f in model.fields.items() if f.is_eigenvalue]
        self.fields = [n for n in model.fields if n not in self.eigen]
        lo = np.array([model.domains[n].start for n in self.names])
        hi = np.array([model.domains[n].end for n in self.names])
        self.clock: int | None = None
        if self.geometry:
            if len(self.geometry.coord_names) == 3:
                _check_solid(self.geometry)
            moving = self.geometry.moving_symbols
            if moving:
                others = [k for k, n in enumerate(self.names) if n not in self.geometry.bbox]
                if len(others) != 1 or moving != {self.symbols[others[0]]}:
                    raise NotApplicable(f"The boundary depends on {sorted(map(str, moving))}, which is not a coordinate.")
                self.clock = others[0]
            for k, n in enumerate(self.names):
                if n in self.geometry.bbox:
                    lo[k], hi[k] = self.geometry.bbox[n]
            if self.clock is not None:
                ks = [self.names.index(c) for c in self.geometry.coord_names]
                lo[ks], hi[ks] = self.geometry.swept_box(self.symbols[self.clock], lo[self.clock], hi[self.clock])
        self.lo, self.hi = lo, hi
        self.centre, self.half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        rows = [_classify(self.space, eq) for eq in model.all_equations if eq.kind != "start"]
        rows = [r for r in rows if r.expr != 0]
        for r in rows:
            if not self.space.jets_in(r.expr):
                raise IllPosed(f"Equation can never hold: {r.spec.raw_text}", "inconsistent")
        self.eigenvalue = 0.0
        self.interior = [_Equation(self, r) for r in rows if self._is_interior(r)]
        self.conditions = [_Equation(self, r) for r in rows if not self._is_interior(r)]
        self.linear = all(e.linear for e in (*self.interior, *self.conditions))
        self.holes = self._holes()
        self.homogeneous = _is_homogeneous(self.interior)

    def moment(self, t) -> dict | None:
        """Values that place a moving boundary at time t."""
        return None if self.clock is None else {self.symbols[self.clock]: t}

    @staticmethod
    def _is_interior(r: Row) -> bool:
        return r.spec.kind == "equation" and not r.fixed and r.spec.manifold_ref is None

    def _holes(self) -> list[tuple[complex, float]]:
        """Centre and radius of every hole, if the equations are Laplace or Poisson equations."""
        if not self.geometry or len(self.names) != 2 or not self.interior:
            return []
        for e in self.interior:
            orders = {j.orders: e.partials[s] for s, j in e.jets.items()}
            fields = {j.field for j in e.jets.values()}
            if len(fields) != 1 or set(orders) != {(2, 0), (0, 2)} or orders[2, 0] != orders[0, 2]:
                return []
            if orders[2, 0].free_symbols:
                return []
        loops = _closed_loops(self.geometry)
        outer = max(range(len(loops)), key=lambda k: np.ptp(loops[k], axis=0).max())
        out = []
        for k, loop in enumerate(loops):
            if k != outer:
                centre = loop[:-1].mean(axis=0)
                out.append((complex(*centre), float(np.linalg.norm(loop - centre, axis=1).min())))
        return out


def _check_solid(geometry) -> None:
    """3D containment uses face half-spaces; refuse bodies for which that is wrong."""
    open_faces = sorted({p.name for p in geometry.patches if p.implicit_eq is None})
    if open_faces:
        raise NotApplicable(
            f"Faces {open_faces} have no implicit equation; 3D bodies are limited to planes, cylinders and spheres."
        )
    if geometry.metadata.get("num_solids", 0) > 1:
        raise NotApplicable("The STEP file contains several solids; export one body.")
    corners = np.array(geometry.metadata.get("vertices", [])).reshape(-1, 3)
    extent = max(hi - lo for lo, hi in geometry.bbox.values())
    if len(corners) and not geometry.contains_points(corners, tol=1e-6 * max(extent, extent**2)).all():
        raise NotApplicable(
            "The body is not the intersection of its face half-spaces (re-entrant edges); such 3D shapes are not supported."
        )


def _closed_loops(geometry) -> list[np.ndarray]:
    lines = geometry.boundary_polylines()
    if lines is None:
        raise NotApplicable(f"The curves of {geometry.name!r} do not form closed outlines.")
    rest, loops = [ln.copy() for ln in lines], []
    tol = 1e-6 * np.ptp(np.vstack(lines), axis=0).max()
    while rest:
        loop = rest.pop()
        while np.linalg.norm(loop[0] - loop[-1]) > tol:
            gaps = [min(np.linalg.norm(ln[0] - loop[-1]), np.linalg.norm(ln[-1] - loop[-1])) for ln in rest]
            if not gaps or min(gaps) > tol:
                raise NotApplicable(f"The curves of {geometry.name!r} do not form closed outlines.")
            ln = rest.pop(int(np.argmin(gaps)))
            if np.linalg.norm(ln[0] - loop[-1]) > tol:
                ln = ln[::-1]
            loop = np.vstack([loop, ln[1:]])
        loops.append(loop)
    return loops


class _Equation:
    """A residual F and its derivatives with respect to every jet, compiled two ways."""

    def __init__(self, setup: _Setup, row: Row) -> None:
        space = setup.space
        self.row, self.spec = row, row.spec
        self.jets: dict[sp.Symbol, Jet] = dict(space.jets_in(row.expr))
        self.partials = {s: sp.diff(row.expr, s) for s in self.jets}
        inner = {s for s, j in self.jets.items() if j.field in setup.eigen}
        self.linear = not any(p.free_symbols & (set(self.jets) - inner) for s, p in self.partials.items() if s not in inner)
        self.args = [*setup.symbols, *space.normals, *self.jets]
        self.exprs = [row.expr, *self.partials.values()]
        self.order = max(sum(j.orders) for j in self.jets.values())
        self._points = sp.lambdify(self.args, self.exprs, modules=["numpy", "scipy"], cse=True)
        self._series = None

    def series(self, coordinates: list[Series], jets: list) -> tuple:
        if self._series is None:
            self._series = compile_series(self.args, self.exprs)
        out = self._series(*coordinates, 0.0, 0.0, 0.0, *jets)
        return out[0], out[1:]

    def at(self, x: np.ndarray, normals: np.ndarray, jets: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
        with np.errstate(all="ignore"):
            out = self._points(*x.T, *normals.T, *jets)
        full = [np.broadcast_to(np.asarray(v, dtype=float), (len(x),)) for v in out]
        return full[0], full[1:]


def _is_homogeneous(equations: list[_Equation]) -> bool:
    """Whether scaling the coordinates leaves the equations unchanged, as for u_t = u_xx but not u'' + u = 0.

    Only then do polynomials exist that satisfy the equations in every power. The test looks for weights
    of the coordinates and unknowns that give all terms of each equation the same weight.
    """
    names: dict[str, int] = {}
    terms = [[(names.setdefault(j.field, len(names)), j.orders) for j in e.jets.values()] for e in equations]
    dims = max((len(o) for e in terms for _, o in e), default=0)
    rows = []
    for equation in terms:
        for field, orders in equation[1:]:
            row = np.zeros(dims + len(names))
            for sign, (f, o) in ((1.0, equation[0]), (-1.0, (field, orders))):
                row[: len(o)] += sign * np.array(o)
                row[dims + f] += sign
            rows.append(row)
    if not rows:
        return True
    limits = [(1, 20)] * dims + [(None, None)] * len(names)
    return linprog(np.zeros(dims + len(names)), A_eq=np.array(rows), b_eq=np.zeros(len(rows)), bounds=limits).success


class _Ansatz:
    """Exponents of the undetermined coefficients of all unknowns for one degree."""

    def __init__(self, setup: _Setup, degree: int) -> None:
        self.s, self.degree = setup, degree
        dims = len(setup.names)
        exps, owner, self.start = [], [], {}
        for f, name in enumerate(setup.fields):
            args = setup.model.fields[name].domain_args
            ranges = [range(degree + 1) if n in args else range(1) for n in setup.names]
            here = [e for e in product(*ranges) if sum(e) <= degree]
            here.sort(key=lambda e: (sum(e), e))
            self.start[name] = len(exps)
            exps += here
            owner += [f] * len(here)
        self.exps = np.array(exps, dtype=int).reshape(-1, dims)
        self.owner = np.array(owner)
        self.n = len(exps)
        self.index = {(int(f), *map(int, e)): k for k, (f, e) in enumerate(zip(owner, exps))}

    def members(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.owner == self.s.fields.index(name))

    def full_orders(self, jet: Jet) -> tuple[int, ...]:
        args = self.s.model.fields[jet.field].domain_args
        return tuple(jet.orders[args.index(n)] if n in args else 0 for n in self.s.names)

    def jet_series(self, jet: Jet, c: np.ndarray) -> Series:
        """The derivative as a series in the scaled coordinates."""
        dims, n = len(self.s.names), self.degree
        if jet.field in self.s.eigen:
            return Series.constant(self.s.eigenvalue, dims, n)
        out = np.zeros((n + 1,) * dims)
        rows = self.members(jet.field)
        e, values = self.exps[rows], c[rows].copy()
        shifted = e.copy()
        for k, o in enumerate(self.full_orders(jet)):
            for _ in range(o):
                values = values * np.maximum(shifted[:, k], 0) / self.s.half[k]
                shifted[:, k] -= 1
        ok = np.all(shifted >= 0, axis=1)
        out[tuple(shifted[ok].T)] = values[ok]
        return Series(out, n)

    def jet_matrix(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        """Value of the derivative at points `x` as a linear function of the coefficients."""
        if jet.field in self.s.eigen:
            return np.zeros((len(x), self.n))
        rows = self.members(jet.field)
        e = self.exps[rows]
        out = np.ones((len(x), len(rows)))
        args = self.s.model.fields[jet.field].domain_args
        for k, (name, o) in enumerate(zip(self.s.names, self.full_orders(jet))):
            if name not in args:
                continue
            p = jet.point[args.index(name)]
            at = x[:, k] if p == self.s.symbols[k] else np.full(len(x), float(p))
            xi = (at - self.s.centre[k]) / self.s.half[k]
            table = np.zeros((len(x), self.degree + 1))
            for m in range(o, self.degree + 1):
                factor = np.prod([(m - q) / self.s.half[k] for q in range(o)])
                table[:, m] = factor * xi ** (m - o)
            out *= table[:, e[:, k]]
        full = np.zeros((len(x), self.n))
        full[:, rows] = out
        return full


class _Laurent:
    """log|z - c| and Re, Im (r / (z - c))^k about every hole, for every unknown."""

    def __init__(self, setup: _Setup, degree: int) -> None:
        self.s, self.powers = setup, min(degree, 40)
        self.n = len(setup.fields) * len(setup.holes) * (2 * self.powers + 1)

    def matrix(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), self.n))
        if not self.n:
            return out
        p, q = jet.orders
        z, col = x[:, 0] + 1j * x[:, 1], self.s.fields.index(jet.field) * (self.n // len(self.s.fields))
        for centre, r in self.s.holes:
            w = (z - centre) / r
            m = p + q
            value = np.log(w) if m == 0 else (-1) ** (m - 1) * float(sp.factorial(m - 1)) * w**-m / r**m
            out[:, col] = (1j**q * value).real
            col += 1
            for k in range(1, self.powers + 1):
                rising = float(sp.rf(k, m)) * (-1) ** m
                value = 1j**q * rising * w ** -(k + m) / r**m
                out[:, col], out[:, col + 1] = value.real, value.imag
                col += 2
        return out


# -------------------------------------------------------- step 2: the differential equations


def _coefficient_equations(a: _Ansatz, c: np.ndarray):
    """Newton equations for the coefficients of every power that the truncation keeps complete,
    and separately those of the higher powers."""
    s, n = a.s, a.degree
    dims = len(s.names)
    coordinates = []
    for k in range(dims):
        x = Series.constant(s.centre[k], dims, n)
        x.c[tuple(1 if m == k else 0 for m in range(dims))] = s.half[k]
        coordinates.append(x)
    degree = total_degree(dims, n)
    hard, soft = [], []
    for number, eq in enumerate(s.interior):
        jets = [a.jet_series(j, c) for j in eq.jets.values()]
        value, partials = eq.series(coordinates, jets)
        value = value.c if isinstance(value, Series) else Series.constant(value, dims, n).c
        rows: dict[tuple[int, ...], dict[int, float]] = {}
        constant = True
        for jet, g in zip(eq.jets.values(), partials):
            if jet.field in s.eigen:
                continue
            g = g.c if isinstance(g, Series) else Series.constant(float(g), dims, n).c
            big = np.max(np.abs(g))
            terms = [(m, g[m]) for m in zip(*np.nonzero(np.abs(g) > 1e-17 * big))] if big else []
            constant &= all(sum(m) == 0 for m, _ in terms)
            orders = a.full_orders(jet)
            for k in a.members(jet.field):
                e, factor = a.exps[k], 1.0
                for x, o, h in zip(e, orders, s.half):
                    for q in range(o):
                        factor *= (x - q) / h
                if factor == 0:
                    continue
                low = [int(x - o) for x, o in zip(e, orders)]
                for m, v in terms:
                    target = tuple(int(x + y) for x, y in zip(low, m))
                    if sum(target) <= n:
                        row = rows.setdefault(target, {})
                        row[k] = row.get(k, 0.0) + factor * v
        for m in zip(*np.nonzero(value)):
            if degree[m] <= n:
                rows.setdefault(tuple(map(int, m)), {})
        for target, row in rows.items():
            item = (row, -float(value[target]), (number, target))
            # With constant coefficients and one scaling, all powers can be matched: the equation holds exactly.
            exact = constant and s.linear and s.homogeneous and not s.eigen
            (hard if exact or sum(target) <= n - eq.order else soft).append(item)
    return hard, soft


def _eliminate(equations, n: int, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """General solution c = c0 + Z q of the sparse relations, and the largest contradiction.

    Each relation is solved for one of its highest-order coefficients, as in the usual
    recurrences for power series, which keeps the families of different degree apart.
    """
    pivots: dict[int, tuple[dict[int, float], float]] = {}
    order: list[int] = []
    defect = 0.0
    for row, rhs, _ in sorted(equations, key=lambda e: max((weight[k] for k in e[0]), default=0)):
        size = max(map(abs, row.values()), default=0.0)
        row = dict(row)
        while True:  # substitute what is already known
            known = [k for k in row if k in pivots]
            if not known:
                break
            for k in known:
                v = row.pop(k)
                other, value = pivots[k]
                rhs -= v * value
                for m, u in other.items():
                    row[m] = row.get(m, 0.0) - v * u
        row = {k: v for k, v in row.items() if abs(v) > 1e-13 * size}
        if not row:
            defect = max(defect, abs(rhs))
            continue
        top = max(weight[k] for k in row)
        lead = max((k for k in row if weight[k] == top), key=lambda k: abs(row[k]))
        pivot = row.pop(lead)
        # value = rhs/pivot - sum(other); stored so that x_lead = value - sum(u x_m)
        pivots[lead] = ({m: u / pivot for m, u in row.items()}, rhs / pivot)
        order.append(lead)
    free = np.array([k for k in range(n) if k not in pivots], dtype=int)
    c0, z = np.zeros(n), np.zeros((n, len(free)))
    z[free, np.arange(len(free))] = 1.0
    for lead in reversed(order):  # a relation only refers to later pivots and free coefficients
        other, value = pivots[lead]
        c0[lead] = value
        if other:
            ks = np.fromiter(other, dtype=int)
            us = np.fromiter(other.values(), dtype=float)
            c0[lead] -= us @ c0[ks]
            z[lead] = -us @ z[ks]
    return c0, z, defect


# ------------------------------------------------------------- step 3: the boundary integral


@dataclass
class _Boundary:
    """Quadrature of one condition: points, normals and weights."""

    eq: _Equation
    x: np.ndarray
    normals: np.ndarray
    w: np.ndarray


def _gauss(lo: float, hi: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    g, w = np.polynomial.legendre.leggauss(n)
    return lo + (hi - lo) * (g + 1) / 2, w * (hi - lo) / 2


def _patch_quadrature(geometry, patch, n: int, moment: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss points on the exact curve or surface with weights ds or dS."""
    if patch.unit_normal is None:
        raise NotApplicable(f"Face {patch.name!r} has no normal.")
    dim = len(patch.param_ranges)
    axes = []
    ranges = [list(r) for r in patch.param_ranges]
    extent = max(hi - lo for lo, hi in geometry.bbox.values())
    # Faces without trimming information extend beyond the body and are clipped to it.
    clip = dim == 2 and patch.kind in ("PLANE", "CYLINDRICAL_SURFACE", "CONICAL_SURFACE")
    if clip:
        ranges = [[-1.5 * extent, 1.5 * extent] if patch.kind == "PLANE" or k else r for k, r in enumerate(ranges)]
    for lo, hi in ranges:
        pieces = (4 if dim == 2 and clip else 1) if dim == 2 else max(1, round((hi - lo) / 1.6) if patch.is_closed[0] else 1)
        edges = np.linspace(lo, hi, pieces + 1)
        parts = [_gauss(a, b, max(4, int(np.ceil(n / pieces)) if dim == 1 else n)) for a, b in zip(edges, edges[1:])]
        axes.append(tuple(np.concatenate(v) for v in zip(*parts)))
    mesh = np.meshgrid(*(a[0] for a in axes), indexing="ij")
    s = np.column_stack([m.ravel() for m in mesh])
    w = np.prod(np.meshgrid(*(a[1] for a in axes), indexing="ij"), axis=0).ravel()
    x, normals = patch.evaluate(s, moment)
    tangents = []
    for k in range(dim):
        step = np.zeros(dim)
        step[k] = 1e-6 * (ranges[k][1] - ranges[k][0])
        tangents.append((patch.evaluate(s + step, moment)[0] - patch.evaluate(s - step, moment)[0]) / (2 * step[k]))
    w = w * (np.linalg.norm(tangents[0], axis=1) if dim == 1 else np.linalg.norm(np.cross(*tangents), axis=1))
    if clip:
        keep = geometry.contains_points(x, tol=1e-7 * extent, values=moment)
        x, normals, w = x[keep], normals[keep], w[keep]
    return x, normals, w


def _boundary(s: _Setup, n: int) -> list[_Boundary]:
    out = []
    for eq in s.conditions:
        ref = eq.spec.manifold_ref
        in_geometry = s.geometry.coord_names if ref is not None else ()
        free = [k for k, name in enumerate(s.names) if name in eq.row.free and name not in in_geometry]
        if ref is None and s.geometry and any(s.names[k] in s.geometry.bbox for k in free):
            free = [k for k in free if s.names[k] not in s.geometry.bbox]
            ks = [s.names.index(c) for c in s.geometry.coord_names]
            at = eq.row.fixed.get(s.names[s.clock]) if s.clock is not None else None
            area = _inside_points(s, 12 * n, at=float(at[0]) if at else None)[:, ks]
        else:
            area = None
        m = n if len(free) < 2 else max(8, int(1.2 * n**0.75))
        grids = [_gauss(s.lo[k], s.hi[k], m) for k in free]
        t = np.column_stack([g.ravel() for g in np.meshgrid(*(g[0] for g in grids), indexing="ij")]) if free else np.zeros((1, 0))
        wt = np.prod(np.meshgrid(*(g[1] for g in grids), indexing="ij"), axis=0).ravel() if free else np.ones(1)
        parts = [(np.zeros((1, 0)), np.zeros((1, 3)), np.ones(1), [])]
        if ref is not None or area is not None:
            ks = [s.names.index(c) for c in s.geometry.coord_names]
            parts = []
            if area is not None:
                parts.append((area, np.zeros((len(area), 3)), np.full(len(area), 1.0 / len(area)), ks))
            for patch in s.geometry.resolve_selector(ref.selector) if ref is not None and s.clock is None else []:
                x, normal, w = _patch_quadrature(s.geometry, patch, n if len(ks) == 2 else max(10, n))
                parts.append((x, np.pad(normal, ((0, 0), (0, 3 - normal.shape[1]))), w, ks))
        if ref is not None and s.clock is not None:
            out += _moving_boundary(s, eq, ref, n)
            continue
        for x, normal, w, ks in parts:
            full = np.tile(s.centre, (len(x) * len(t), 1))
            full[:, free] = np.tile(t, (len(x), 1))
            full[:, ks] = np.repeat(x, len(t), axis=0)
            for name, values in eq.row.fixed.items():
                full[:, s.names.index(name)] = float(values[0])
            out.append(_Boundary(eq, full, np.repeat(normal, len(t), axis=0), np.outer(w, wt).ravel()))
    return out


def _moving_boundary(s: _Setup, eq: _Equation, ref, n: int) -> list[_Boundary]:
    """The boundary traces a surface in space-time; integrate over that surface."""
    ks = [s.names.index(c) for c in s.geometry.coord_names]
    out = []
    for patch in s.geometry.resolve_selector(ref.selector):
        for t, wt in zip(*_gauss(s.lo[s.clock], s.hi[s.clock], n)):
            x, normal, w = _patch_quadrature(s.geometry, patch, n, s.moment(t))
            full = np.tile(s.centre, (len(x), 1))
            full[:, ks], full[:, s.clock] = x, t
            out.append((full, np.pad(normal, ((0, 0), (0, 3 - normal.shape[1]))), w * wt))
    return [_Boundary(eq, *(np.concatenate(v) for v in zip(*out)))]


def _inside_points(s: _Setup, n: int, seed: int = 7, at: float | None = None) -> np.ndarray:
    """Quasi-uniform points of the domain, for measuring errors and for initial data."""
    rng = np.random.default_rng(seed)
    if not s.geometry:
        return s.lo + (s.hi - s.lo) * rng.random((n, len(s.names)))
    if len(s.names) == 2:
        _closed_loops(s.geometry)
    ks = [s.names.index(c) for c in s.geometry.coord_names]
    times = [None] if s.clock is None else [at] if at is not None else np.linspace(s.lo[s.clock], s.hi[s.clock], 20)
    each, out = int(np.ceil(n / len(times))), []
    for t in times:
        found = np.zeros((0, len(s.names)))
        while len(found) < each:
            x = s.lo + (s.hi - s.lo) * rng.random((8 * each, len(s.names)))
            if t is not None:
                x[:, s.clock] = t
            x = x[s.geometry.contains_points(x[:, ks], values=s.moment(t))]
            if not len(x):
                raise NotApplicable("The STEP geometry encloses no volume.")
            found = np.vstack([found, x])
        out.append(found[:each])
    return np.vstack(out)


def _condition_rows(b: _Boundary, a: _Ansatz, extra: _Laurent, c: np.ndarray, q: np.ndarray, normalise: bool = True):
    """Linearised condition at the quadrature points: matrices for both parts, and -F."""
    s = a.s
    jets = list(b.eq.jets.values())
    mats = [a.jet_matrix(j, b.x) for j in jets]
    more = [extra.matrix(j, b.x) for j in b.eq.jets.values()] if extra.n else []
    values = [m @ c for m in mats]
    if extra.n:
        values = [v + m @ q for v, m in zip(values, more)]
    values = [np.full(len(b.x), s.eigenvalue) if j.field in s.eigen else v for j, v in zip(jets, values)]
    f, partials = b.eq.at(b.x, b.normals, values)
    if not (np.all(np.isfinite(f)) and all(np.all(np.isfinite(g)) for g in partials)):
        raise SolveFailure(f"The condition {b.eq.spec.raw_text!r} cannot be evaluated.")
    scale = 1.0
    if normalise:
        length = np.min(s.half)
        scale = sum(np.max(np.abs(g)) / length ** sum(j.orders) for g, j in zip(partials, jets))
    main = sum(g[:, None] * m for g, m in zip(partials, mats))
    side = sum(g[:, None] * m for g, m in zip(partials, more)) if extra.n else np.zeros((len(f), 0))
    return main / scale, side / scale, -f / scale


# ----------------------------------------------------------------------------------- driver


@dataclass
class _Fit:
    ansatz: _Ansatz
    extra: _Laurent
    c: np.ndarray
    q: np.ndarray
    boundary: float
    defect: float
    parameters: int
    nullity: int
    iterations: int

    def evaluate(self, points: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        s = self.ansatz.s
        size = max((np.size(v) for v in points.values()), default=1)
        x = np.column_stack([np.broadcast_to(np.asarray(points[n], dtype=float), (size,)) for n in s.names])
        out = {n: np.empty(size) for n in s.fields}
        for start in range(0, size, 5000):
            part = x[start : start + 5000]
            for n in s.fields:
                axes = s.space.field_axes(n)
                jet = Jet(n, (0,) * len(axes), axes)
                value = self.ansatz.jet_matrix(jet, part) @ self.c
                if self.extra.n:
                    value = value + self.extra.matrix(jet, part) @ self.q
                out[n][start : start + 5000] = value
        return out

    def to_sympy(self) -> dict[str, sp.Expr]:
        a, s = self.ansatz, self.ansatz.s
        xi = [(x - sp.Float(c)) / sp.Float(h) if c else x / sp.Float(h) for x, c, h in zip(s.symbols, s.centre, s.half)]
        out = {}
        for n in s.fields:
            terms = [
                sp.Float(self.c[k]) * sp.prod([v ** int(e) for v, e in zip(xi, a.exps[k])])
                for k in a.members(n)
                if self.c[k] != 0
            ]
            if self.extra.n:
                x, y = s.symbols
                col = s.fields.index(n) * (self.extra.n // len(s.fields))
                for centre, r in s.holes:
                    dx, dy = x - sp.Float(centre.real), y - sp.Float(centre.imag)
                    rho, phi = sp.sqrt(dx**2 + dy**2) / sp.Float(r), sp.atan2(dy, dx)
                    terms.append(sp.Float(self.q[col]) * sp.log(rho))
                    col += 1
                    for k in range(1, self.extra.powers + 1):
                        terms.append(sp.Float(self.q[col]) * rho**-k * sp.cos(k * phi))
                        terms.append(-sp.Float(self.q[col + 1]) * rho**-k * sp.sin(k * phi))
                        col += 2
            out[n] = sp.Add(*terms)
        return out


def _initial_coefficients(a: _Ansatz, cfg: TaylorConfig) -> np.ndarray:
    """Taylor coefficients of the start values, for nonlinear problems."""
    c, s = np.zeros(a.n), a.s
    dims = len(s.names)
    for name in s.fields:
        start = s.model.fields[name].start
        expr = sp.sympify(cfg.guess if start is None else start)
        coordinates = []
        for k in range(dims):
            x = Series.constant(s.centre[k], dims, a.degree)
            x.c[tuple(1 if m == k else 0 for m in range(dims))] = s.half[k]
            coordinates.append(x)
        value = compile_series(s.symbols, [expr])(*coordinates)[0]
        rows = a.members(name)
        c[rows] = value.c[tuple(a.exps[rows].T)] if isinstance(value, Series) else 0.0
        if not isinstance(value, Series):
            c[a.start[name]] = float(value)
    return c


def _fit(s: _Setup, degree: int, cfg: TaylorConfig, previous: _Fit | None, deadline: float) -> _Fit:
    a, extra = _Ansatz(s, degree), _Laurent(s, degree if s.holes else 0)
    c, q = np.zeros(a.n), np.zeros(extra.n)
    if not s.linear:
        if previous is None:
            c = _initial_coefficients(a, cfg)
        else:
            old = previous.ansatz
            for k, (f, e) in enumerate(zip(old.owner, old.exps)):
                c[a.index[(int(f), *map(int, e))]] = previous.c[k]
    boundary = _boundary(s, max(12, 2 * degree + 6))
    weight = a.exps.sum(axis=1)
    norm = None
    iteration = 0
    while True:
        iteration += 1
        if iteration > 40:
            raise SolveFailure("the Newton iteration for the coefficients did not converge")
        if clock.monotonic() > deadline:
            raise SolveFailure("time limit reached")
        hard, soft = _coefficient_equations(a, c)
        c0, z, defect = _eliminate(hard, a.n, weight)
        blocks, rhs = [], []
        noise = np.zeros(z.shape[1] + extra.n)  # size that rounding alone can give a column
        for b in boundary:
            main, side, f = _condition_rows(b, a, extra, c, q)
            largest = np.abs(np.hstack([main, side])).max(axis=0, initial=0.0)
            noise = np.maximum(noise, np.concatenate([largest[: a.n] @ np.abs(z), largest[a.n :]]))
            root = np.sqrt(b.w / b.w.sum())[:, None]
            blocks.append(root * np.hstack([main @ z, side]))
            rhs.append(root[:, 0] * (f - main @ c0))
        if soft:
            rows = np.zeros((len(soft), a.n))
            for k, (row, _, _) in enumerate(soft):
                rows[k, list(row)] = list(row.values())
            scale = max(np.abs(rows).max(), 1e-300)
            blocks.append(np.hstack([rows @ z / scale, np.zeros((len(soft), extra.n))]))
            rhs.append((np.array([v for _, v, _ in soft]) - rows @ c0) / scale)
        matrix, target = np.vstack(blocks), np.concatenate(rhs)
        size = np.linalg.norm(matrix, axis=0)
        used = size > 1e-14 * np.maximum(noise, 1e-300)
        step = np.zeros(matrix.shape[1])
        scaled = matrix[:, used] / size[used]
        solution, _, rank, _ = sla.lstsq(scaled, target, cond=1e-13, lapack_driver="gelsd")
        step[used] = solution / size[used]
        dc, dq = c0 + z @ step[: z.shape[1]], step[z.shape[1] :]
        c, q = c + dc, q + dq
        change = np.max(np.abs(dc), initial=0.0) / max(np.max(np.abs(c), initial=0.0), 1e-300)
        if not np.all(np.isfinite(c)) or np.max(np.abs(c), initial=0.0) > 1e12 * max(1.0, abs(cfg.guess)):
            raise SolveFailure("the Newton iteration for the coefficients diverged")
        if s.linear or change < 1e-11 or (norm is not None and change < 1e-7 and change > 0.5 * norm):
            break
        norm = change
    worst = 0.0
    fit = _Fit(a, extra, c, q, 0.0, defect, matrix.shape[1], int(matrix.shape[1] - rank), iteration)
    for b in _boundary(s, max(12, 2 * degree + 9)):  # other points than those used for the fit
        _, _, f = _condition_rows(b, a, extra, c, q)
        worst = max(worst, float(np.max(np.abs(f), initial=0.0)))
    fit.boundary = worst
    return fit


def _increase_degree(model: ModelSpec, problem, cfg: TaylorConfig) -> PolynomialResult:
    s = _Setup(model)
    if not s.conditions:
        raise IllPosed("The model has no boundary or initial conditions.", "underdetermined")
    dims = len(s.names)
    ladder = DEGREES.get(dims, (3, 5, 7))
    if cfg.degree:
        ladder = (max(2, cfg.degree - max(2, cfg.degree // 5)), cfg.degree)
    probes = _inside_points(s, 400)
    points = {n: probes[:, k] for k, n in enumerate(s.names)}
    deadline = clock.monotonic() + cfg.max_seconds
    best, previous, old = None, None, None
    failure: SolveFailure | None = None
    unique, history = True, []
    for degree in ladder:
        if len(s.fields) * _count(degree, dims) > MAX_COEFFICIENTS and best is not None:
            break
        try:
            fit = _fit(s, degree, cfg, previous, deadline)
        except SolveFailure as exc:
            failure = exc
            if clock.monotonic() > deadline:
                break
            continue
        values = fit.evaluate(points)
        if previous is None and fit.nullity and s.linear:
            unique = False
        if old is not None:
            errors = relative_change(old, values)
            size = max((np.max(np.abs(v)) for v in values.values()), default=1.0) or 1.0
            gap = fit.boundary / size
            errors = {k: max(v, gap) for k, v in errors.items()}
            worst = max(errors.values())
            history.append(worst)
            if best is None or worst < best[0]:
                best = (worst, fit, errors)
            if worst <= cfg.tol:
                break
            if len(history) >= 4 and min(history[-2:]) > 0.8 * min(history[:-2]) and worst < 1e-3:
                break  # rounding or limited smoothness dominates
        previous, old = fit, values
    if best is None:
        raise SolveFailure(f"No polynomial solution was found: {failure or 'raise the degree'}")
    worst, fit, errors = best
    warnings = list(problem.warnings) if problem else []
    status = "converged" if worst <= cfg.tol else "not_converged"
    if not unique:
        status = "underdetermined"
        warnings.append("The conditions leave part of the solution free; one possible solution is shown.")
    elif status == "not_converged":
        warnings.append(
            f"Requested tolerance {cfg.tol:g} not reached; the estimated relative error is {worst:.1e}. A Taylor "
            "polynomial converges slowly near corners, layers and other places where the solution is not analytic."
        )
    info: dict[str, object] = {
        "degree": fit.ansatz.degree,
        "coefficients": fit.ansatz.n,
        "free_coefficients": fit.parameters,
        "boundary_error": fit.boundary,
    }
    if s.holes:
        info["laurent_centres"] = len(s.holes)
    if fit.iterations > 1:
        info["newton_iterations"] = fit.iterations
    return PolynomialResult(
        model,
        problem,
        status,
        fit.evaluate,
        errors,
        info,
        warnings,
        terms={n: int(np.count_nonzero(fit.c[fit.ansatz.members(n)])) for n in s.fields},
        to_sympy=fit.to_sympy,
    )


def _count(degree: int, dims: int) -> int:
    out = 1
    for k in range(dims):
        out = out * (degree + k + 1) // (k + 1)
    return out


# ------------------------------------------------------------------------------ eigenvalues


def _pencil(s: _Setup, a: _Ansatz, name: str) -> tuple[list[np.ndarray], np.ndarray]:
    """Matrices of (A0 + v A1 + v^2 A2) c = 0: recurrences first, then boundary conditions."""
    boundary = _boundary(s, max(12, 2 * a.degree + 6))
    zero, none = np.zeros(a.n), _Laurent(s, 0)
    powers: dict[tuple, int] = {}

    def at(value: float) -> np.ndarray:
        s.eigenvalue = value
        hard, _ = _coefficient_equations(a, zero)
        blocks = [np.zeros((len(s.interior) * _count(a.degree, len(s.names)), a.n))]
        for row, rhs, (number, target) in hard:
            if abs(rhs) > 1e-12:
                raise NotApplicable("Eigenvalue problems must be homogeneous in the unknown fields.")
            k = powers.setdefault((number, target), len(powers))
            blocks[0][k, list(row)] = list(row.values())
        for b in boundary:
            main, _, f = _condition_rows(b, a, none, zero, np.zeros(0), normalise=False)
            if np.max(np.abs(f), initial=0.0) > 1e-12:
                raise NotApplicable("Boundary conditions of eigenvalue problems must be homogeneous.")
            blocks.append(np.sqrt(b.w / b.w.sum())[:, None] * main)
        return np.vstack(blocks)

    m0, plus, minus, two = at(0.0), at(1.0), at(-1.0), at(2.0)
    a2 = 0.5 * (plus + minus) - m0
    a1 = 0.5 * (plus - minus)
    if np.max(np.abs(m0 + 2 * a1 + 4 * a2 - two)) > 1e-9 * np.max(np.abs(two)):
        raise NotApplicable("The eigenvalue may enter at most quadratically.")
    mats = [m0, a1, a2] if np.max(np.abs(a2)) > 1e-14 * np.max(np.abs(m0)) else [m0, a1]
    size = np.max(np.abs(np.hstack(mats)), axis=1)
    keep = size > 0
    return [m[keep] / size[keep, None] for m in mats], a.exps.sum(axis=1)


def _polynomial_eigen(mats: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues of a rectangular matrix polynomial, compressed to its dominant row space."""
    n = mats[0].shape[1]
    column = np.linalg.norm(np.vstack(mats), axis=0)
    column[column == 0] = 1.0
    mats = [m / column for m in mats]
    u = sla.svd(np.hstack(mats), full_matrices=False)[0][:, :n]
    small = [u.T @ m for m in mats]
    if len(small) == 2:
        big_a, big_b = small[0], -small[1]
    else:
        eye, zero = np.eye(n), np.zeros((n, n))
        big_a = np.block([[zero, eye], [small[0], small[1]]])
        big_b = np.block([[eye, zero], [zero, -small[2]]])
    values, vectors = sla.eig(big_a, big_b)
    ok = np.isfinite(values)
    return values[ok], vectors[:n, ok] / column[:, None]


def _solve_eigen(model: ModelSpec, cfg: TaylorConfig) -> PolynomialResult:
    """Values for which a polynomial satisfies the equation and all homogeneous conditions.

    Physical values settle as the degree grows, spurious ones move.
    """
    s = _Setup(model)
    if len(s.eigen) != 1:
        raise NotApplicable("Only one eigenvalue per model is supported.")
    if not s.linear:
        raise NotApplicable("Eigenvalue problems must be linear in the unknown fields.")
    if s.geometry and len(s.names) == 2 and len(_closed_loops(s.geometry)) > 1:
        raise NotApplicable("Eigenvalue problems on parts with holes need more than polynomials; not supported.")
    dims, target, wanted = len(s.names), cfg.eigen_target, cfg.n_eigenvalues
    ladder = {1: (14, 20, 28, 40, 56, 76, 96), 2: (10, 13, 16, 19, 22, 25), 3: (6, 8, 10, 12)}.get(dims, (4, 6))
    if cfg.degree:
        ladder = (max(4, cfg.degree - 3), cfg.degree)
    deadline = clock.monotonic() + cfg.max_seconds
    previous, best = None, None
    for degree in ladder:
        a = _Ansatz(s, degree)
        mats, _ = _pencil(s, a, s.eigen[0])
        values, vectors = _polynomial_eigen(mats)
        order = np.argsort(np.abs(values - target), kind="stable")
        values, vectors = values[order], vectors[:, order]
        if previous is not None:
            head = values[: 6 * wanted]
            drift = np.array([np.min(np.abs(previous - v)) / max(abs(v), 1e-3) for v in head])
            limit = max(1e-3, 10 * cfg.tol)
            good = np.flatnonzero(drift <= limit)[:wanted]
            worst = np.max(drift[good]) if len(good) else np.inf
            if len(good) and (best is None or (len(good), -worst) > (len(best[1]), -best[4])):
                reach = np.max(np.abs(head[good] - target))
                open_ = head[(drift > limit) & (drift < 0.1) & (np.abs(head - target) < reach)]
                best = (a, values[good], vectors[:, good], drift[good], worst, open_)
            if len(good) == wanted and worst <= cfg.tol:
                break
        previous = values
        if clock.monotonic() > deadline:
            break
    if best is None:
        raise SolveFailure("No eigenvalue settled; raise the degree or change the target.")
    a, values, vectors, drift, worst, unsettled = best
    rank = np.lexsort((np.abs(values.imag), values.real))
    values, vectors, drift = values[rank], vectors[:, rank], drift[rank]
    values = np.where(np.abs(values.imag) <= 1e-8 * np.maximum(np.abs(values), 1e-3), values.real, values)
    probes = _inside_points(s, 400)
    none = _Laurent(s, 0)
    modes = []
    for v in vectors.T:
        parts = [_Fit(a, none, p, np.zeros(0), 0, 0, 0, 0, 1) for p in (v.real, v.imag)]
        points = {n: probes[:, k] for k, n in enumerate(s.names)}
        both = [p.evaluate(points) for p in parts]
        flat = np.concatenate([both[0][n] + 1j * both[1][n] for n in s.fields])
        v = v / flat[np.argmax(np.abs(flat))]
        real = np.max(np.abs(v.imag)) < 1e-6 * np.max(np.abs(v.real))
        modes.append([_Fit(a, none, p, np.zeros(0), 0, 0, 0, 0, 1) for p in ((v.real,) if real else (v.real, v.imag))])

    def evaluate(points: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        for k, parts in enumerate(modes, start=1):
            values = [p.evaluate(points) for p in parts]
            for n in s.fields:
                out[f"{n}#{k}"] = values[0][n] if len(parts) == 1 else values[0][n] + 1j * values[1][n]
        return out

    warnings = []
    if len(values) < wanted:
        warnings.append(f"Only {len(values)} of {wanted} requested eigenvalues have settled.")
    if worst > cfg.tol:
        warnings.append(f"Requested tolerance {cfg.tol:g} not reached; the largest change with the degree is {worst:.1e}.")
    if len(unsettled):
        near = ", ".join(f"{v.real:.4g}" for v in np.sort(unsettled)[:5])
        warnings.append(f"The list may have gaps: values near {near} have not settled. Raise --tol to see them.")
    return PolynomialResult(
        model,
        None,
        "converged" if worst <= cfg.tol and len(values) == wanted else "not_converged",
        evaluate,
        {s.eigen[0]: float(worst)},
        {"degree": a.degree, "coefficients": a.n},
        warnings,
        eigenvalues=[complex(v) for v in values],
        eigen_errors=[float(d) for d in drift],
        eigenvalue=s.eigen[0],
        to_sympy=lambda: {f"{n}#{k}": m[0].to_sympy()[n] for k, m in enumerate(modes, start=1) for n in s.fields},
    )
