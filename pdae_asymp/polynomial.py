"""One multivariate Taylor polynomial per unknown for boundary value, initial-boundary value and
eigenvalue problems, on boxes and on STEP geometries. There is no mesh.

1. Every unknown is a polynomial with undetermined coefficients about the centre of the domain.
2. Inserting it in the differential equations and comparing powers gives linear relations
   between the coefficients (`_eliminate`). What remains is the family of polynomials that
   satisfy the equations; it does not depend on the boundary conditions.
3. The remaining coefficients minimise the integral of (boundary condition)^2 over the exact
   boundary curves or surfaces.

For the Laplace equation on a part with holes, polynomials alone are not complete; negative
powers and a logarithm about each hole are added (Runge's theorem, Laurent series). In a corner of
the outline the solution behaves like a fractional power of the distance; the exact functions of the
corner are added as well (`singular`).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import dataclasses
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
import time as clock
from types import SimpleNamespace

import numpy as np
from scipy import sparse
import scipy.linalg as sla
from scipy.signal import fftconvolve
import sympy as sp

from . import edges, elastic, energy
from .ast_nodes import ModelSpec
from .coordinates import in_own_coordinates, share_coordinates
from .geometry import _inside_loops
from .evolution import solve_algebraic, solve_evolution
from .jets import Jet, JetSpace, NotApplicable
from .lambdas import lambdify
from .problem import IllPosed, Row, _classify, build_problem, starts_singular
from .onset import Onset
from .singular import Corner, Laurent, Layers, MixedCorner, PlateCorner, Slit
from .results import PolynomialResult, SolveFailure, TaylorConfig, drift_of, projected, reconsidered, relative_change, sizes_of
from .tps import Series, compile_series, total_degree
from .watch import Stopped, limited, note, tick, too_long, until, watching

DEGREES = {
    1: (8, 14, 20, 28, 38, 50, 64, 90, 130, 180, 250, 350, 500),
    2: (6, 10, 14, 19, 25, 32, 40, 50),
    3: (4, 6, 8, 11, 14, 17, 21, 26, 32),
    4: (3, 5, 7, 9, 11, 13),
}
MAX_COEFFICIENTS = 5200  # and twice as many if the equations leave only a small part of them free
BOUNDARY_NOISE = 1e-9  # boundary error, relative to the size of the function, that counts as none for modes
# Boundary error of the functions with which Galerkin's method works. It is orthogonal to these only, so what they violate
# stays in the result, magnified by the size of the coefficients; 1e-9 cost the driven cavity a factor of twenty.
ADMITTED = 1e-12
UNRESOLVED = 0.05  # conditions that are violated by this share of the solution point to a layer that no degree so far shows
UNDETERMINED = 100.0  # times the solution: what the errors of the conditions could add if they hardly fix it, as for a front
USELESS = 0.3  # of two results with larger errors than this, the one of higher degree counts, whatever the estimates say
NEAR = 1e-9  # in a corner a solution may have two values, so it is looked at this share of the length away from it
CUT = 1e-13  # singular values below this share of the largest are rounding noise


def solve_polynomial(model: ModelSpec, config: TaylorConfig | None = None) -> PolynomialResult:
    """Solve with Taylor polynomials; the degree grows until two results agree to `tol`."""
    cfg = config or TaylorConfig()
    if not 1e-13 <= cfg.tol < 1:
        raise ValueError("tol must lie in [1e-13, 1).")
    with watching(cfg) as watch:
        out = _solve(model, cfg)
        if out.status == "not_converged" and (reason := watch.reason()) and reason not in out.warnings:
            out.warnings.append(reason)
        return out


def _solve(model: ModelSpec, cfg: TaylorConfig) -> PolynomialResult:
    if cfg.basis or model.metadata.get("series"):
        from .basis_choice import requested, solve_in_series

        if wanted := requested(model, cfg):  # the user chose other series than powers for some coordinates
            return solve_in_series(model, cfg, wanted)
    if shared := share_coordinates(model):
        return in_own_coordinates(solve_polynomial(shared.small, cfg), shared)
    try:
        problem = build_problem(model)
    except NotApplicable:
        if not model.domains:
            raise
        problem = None  # the analysis is stricter than this method; the fit itself decides
    if problem and not problem.axes and not problem.eigenvalue:
        if not problem.time:
            return solve_algebraic(problem, cfg)
        if problem.model.events or not starts_singular(problem):
            return solve_evolution(problem, cfg)
    if any(f.is_eigenvalue for f in model.fields.values()):
        return _solve_eigen(model, cfg)
    # Chains in time are for boxes; on a drawn shape one polynomial gets all the time.
    marching = problem and problem.time and problem.axes and not cfg.degree and not model.geometries
    first = replace(cfg, max_seconds=min(0.3 * cfg.max_seconds, 30.0)) if marching else cfg
    start, out, failure = clock.monotonic(), None, None
    try:
        out = _increase_degree(model, problem, first, impatient=bool(marching))
    except SolveFailure as exc:
        if not marching:
            raise
        failure = exc
    if marching and (out is None or out.status == "not_converged"):
        from .marching import march

        # A useless first attempt may be larger than the solution by any factor.
        known = out and out.fit and out.estimated_error < 0.5
        size = {n: float(np.max(np.abs(v))) for n, v in out.fit.at_probes().items()} if known else None
        chain = march(model, problem, cfg, start + cfg.max_seconds, size)
        if chain and (out is None or chain.estimated_error < out.estimated_error):
            out = chain
        left = start + cfg.max_seconds - clock.monotonic()
        if not chain and left > first.max_seconds:  # one polynomial is all there is, so it gets the remaining time
            try:
                again = _increase_degree(model, problem, replace(cfg, max_seconds=left))
                out = again if out is None or again.estimated_error < out.estimated_error else out
            except SolveFailure as exc:
                failure = exc
    if out is None:
        raise failure
    return out


# ------------------------------------------------------------------------------ the ansatz


class _Setup:
    """Lowered equations, scaled coordinates and boundary points of a model, or of one of its parts.

    A model may join several parts, each with its own unknowns and so with its own polynomials. The setup of one
    `region` holds the equations inside that part and the conditions on its faces; those may name unknowns of others.
    """

    parts: list[_Setup] = []
    cover: dict[str, tuple[float, float]] = {}  # wider ranges of coordinates that are reflected, see `basis_folds`
    folded = None
    images: list = []  # mirror images of the holes behind straight walls
    arcs: list = []  # circles of which only a hollow arc belongs to the outline
    elastic = None  # the constants of plane elasticity, if the model is that
    plate: str | None = None  # the unknown of a plate equation, which is also that of slow flow
    mixed: Mapping[str, sp.Expr] = {}  # for unknowns with a (u_xx + u_yy) + other terms = f in a drawn part: a
    whole = False  # whether a condition contains an integral
    same: Mapping[str, set[str]] = {}  # unknowns of joined parts that are one quantity
    rim: Mapping[str, np.ndarray] = {}  # points on the edges for the comparison of two results
    minimum = False  # whether the solution makes an energy as small as possible
    onset = False  # whether the functions for contradicting start values are in use
    spare: Mapping[str, list[Corner]] = {}  # corners of a box that are not in use yet
    edges: list[edges.Edge] = []  # edges of bodies along which slopes are infinite, once their functions are in use
    vertices: list[edges.Vertex] = []  # the points in which they meet
    sharp_edges: list[edges.Edge] = []  # those that are not in use yet

    def __init__(self, model: ModelSpec, region: str | None = None) -> None:
        self.model = model
        self._weights: dict[int | tuple[int, bool], np.ndarray] = {}
        self.space = JetSpace(model)
        self.gdecl = model.geometries[region] if region else next(iter(model.geometries.values()), None)
        self.geometry = self.gdecl.geometry if self.gdecl else None
        self.names = list(model.domains)
        self.symbols = [model.domains[n].symbol for n in self.names]
        self.eigen = [n for n, f in model.fields.items() if f.is_eigenvalue]
        self.fields = [n for n, f in model.fields.items() if not f.is_eigenvalue and region in (None, f.geometry)]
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
        self.whole = any(r.spec.whole for r in rows)
        for r in rows:
            if not self.space.jets_in(r.expr):
                raise IllPosed(f"Equation can never hold: {r.spec.raw_text}", "inconsistent")
        if region:
            rows = [r for r in rows if self._belongs(r, region)]
        self.eigenvalue = 0.0
        if self.geometry and len(self.geometry.coord_names) == 3:
            _check_shared_surfaces(self.geometry, rows)
        self.interior = [_Equation(self, r) for r in rows if self._is_interior(r)]
        self.conditions = [_Equation(self, r) for r in rows if not self._is_interior(r)]
        self.linear = all(e.linear for e in (*self.interior, *self.conditions))
        self.whole_axis: int | None = None  # a coordinate whose degree does not limit that of the others
        self.most: int | None = None  # coefficients that may be computed together, if not the usual number
        self.cost = np.ones(len(self.names))  # a power of coordinate k counts cost[k] times towards the degree
        self.outline = self.geometry or self._rectangle()
        self.elastic = elastic.constants(self) if self.linear else None
        self.plate, self.lower = self._plate()
        self.mixed = {} if self.elastic or self.plate or self._laplacians() else self._leading()
        self.holes = self._holes()
        self.images = [] if self.elastic else self._images()
        self.arcs = self._arcs()
        self.corners = elastic.corners(self) if self.elastic else self._outline_corners()
        self.layers = self._corner_layers()
        # Often the solution is smooth, so the corners wait until polynomials fail.
        self.waiting: list = []
        if not self.geometry or self.elastic or self.mixed and not self.holes and region is None:
            self.spare, self.corners = self.corners, {}
            if self.mixed:
                self.waiting, self.arcs = self.arcs, []
        self._choose_residual()
        self.linear_conditions = all(e.linear for e in self.conditions)
        self.same = self._vectors()
        self.blocks = self._blocks() if region is None else [_Block(set(self.fields), self.interior, self.conditions)]
        # Whether mean squares can be taken over the part itself instead of the box around it.
        self.on_part = self.geometry is not None and len(self.names) == len(self.geometry.coord_names)
        self.on_part = self.on_part and (len(self.names) == 2 or _volume_quadrature(self.geometry, 2) is not None)
        self.sharp_edges = edges.find(self) if region is None else []

    def compared(self, name: str) -> np.ndarray:
        """The points at which two results for an unknown are compared, see `place_probes`."""
        return np.vstack([self.probes[name], self.rim[name]]) if name in self.rim else self.probes[name]

    def _choose_residual(self) -> None:
        """Other terms of an equation do not vanish for the functions of holes and corners, so the residual contains these."""
        self.pointwise = bool((self.lower or self.mixed) and (self.holes or self.corners or self.arcs))
        if self.pointwise:  # in a long part more powers along it; elsewhere exact polynomials need all of one degree
            self.cost = np.clip(np.round(np.sqrt(self.half.max() / self.half)), 1, 3)

    def _belongs(self, r: Row, region: str) -> bool:
        fields = {j.field for _, j in self.space.jets_in(r.expr)}
        if r.spec.manifold_ref is not None:
            return r.spec.manifold_ref.geometry_name == region
        if fields & set(self.fields) and not fields <= set(self.fields):
            raise NotApplicable(f"Unknowns of different parts meet only in conditions on faces: {r.spec.raw_text}")
        return fields <= set(self.fields)

    def factor(self, e: _Equation, s: sp.Symbol) -> float:
        """Size of the factor of a derivative in the middle of the domain and for small unknowns; 0 if it has none."""
        value = e.partials[s]
        if not value.is_number:
            value = value.subs({**dict(zip(self.symbols, self.centre)), **dict.fromkeys(e.jets, 0)})
        return abs(float(value)) if value.is_number and value.is_finite else 0.0

    def _vectors(self) -> dict[str, set[str]]:
        """Unknowns that are components of one vector, such as a displacement: together they have one size.

        An equation contains the same highest derivatives of all of them, with factors of similar size. The error of a
        component that is nearly zero would say nothing if it were compared with that component alone. Factors that
        vary are taken in the middle of the domain and for small unknowns.
        """
        out = {f: {f} for f in self.fields}
        for e in self.interior:
            size: dict[str, float] = {}
            for s, j in e.jets.items():
                if e.order and sum(j.orders) == e.order and j.field in out and (v := self.factor(e, s)):
                    size[j.field] = max(v, size.get(j.field, 0.0))
            if len(size) > 1 and max(size.values()) < 30 * min(size.values()):
                joined = set().union(*(out[f] for f in size))
                for f in joined:
                    out[f] = joined
        return out

    def _blocks(self) -> list[_Block]:
        """Unknowns that can be computed one group after another, such as a temperature before the expansion it causes.

        A group has as many equations as unknowns and does not contain later unknowns. Solving in this order keeps
        the errors of a later group, which may be far larger, out of the earlier ones.
        """
        out, known, left = [], set(), list(self.fields)

        def fields(e: _Equation) -> set[str]:
            return {j.field for j in e.jets.values()}

        def places(e: _Equation) -> list:
            if e.spec.manifold_ref is not None:
                return [id(p) for p in self.geometry.resolve_selector(e.spec.manifold_ref.selector)]
            return [tuple(sorted((n, str(v)) for n, v in e.row.fixed.items()))]

        def complete(group: set[str]) -> bool:
            """Whether the group has its own conditions wherever another condition links it to later unknowns."""
            if sum(not fields(e) - known - group and bool(fields(e) & group) for e in self.interior) != len(group):
                return False
            mine = [e for e in self.interior if fields(e) & group and not fields(e) - known - group]
            own = [p for e in self.conditions if fields(e) & group and not fields(e) - known - group for p in places(e)]
            for e in self.conditions:
                fixed = set(e.row.fixed) if e.spec.manifold_ref is None else set(self.geometry.coord_names)
                here = {n for n in group & fields(e) if fixed & set(self.model.fields[n].domain_args)}
                if here and fields(e) - known - group:
                    needed = max(len(group), sum(self._conditions_needed(q, group, fixed) for q in mine))
                    if any(own.count(p) < needed for p in places(e)):
                        return False
            return True

        together = self.eigen or self.holes or self.arcs or self.corners or self.layers or self.whole or self.clock is not None
        if not together and 1 < len(left) <= 10:
            while left:
                sizes = (set(g) for n in range(1, len(left) + 1) for g in combinations(left, n))
                group = next(filter(complete, sizes), set(left))
                member = lambda e, g=group, k=known: not fields(e) - k - g and bool(fields(e) & g)  # noqa: E731
                out.append(_Block(group, list(filter(member, self.interior)), list(filter(member, self.conditions))))
                known, left = known | group, [n for n in left if n not in group]
            if not all(b.conditions for b in out) or sum(len(b.interior) for b in out) != len(self.interior):
                out = []
        return out or [_Block(set(self.fields), self.interior, self.conditions)]

    def _conditions_needed(self, e: _Equation, group: set[str], across: set[str]) -> int:
        """How many conditions an equation for the unknowns of `group` asks for where the coordinates `across` are fixed.

        That is half its order in these coordinates. A plate needs two on every edge: with one of its own, and another that it
        shares with a second plate, it cannot be computed first. All are needed in one place if none can be given at the other
        end, as for time.
        """
        order = {s: sum(self.space.order_along(j, n) for n in across) for s, j in e.jets.items() if j.field in group}
        top = max(order.values(), default=0)
        ends = {str(v) for c in self.conditions for n in across for v in c.row.fixed.get(n, ())}
        symbols = {self.model.domains[n].symbol for n in across}
        degenerate = any(sp.sympify(e.partials[s]).free_symbols & symbols for s, k in order.items() if k == top)
        return top if len(ends) == 1 and not degenerate else (top + 1) // 2

    def element(self, eq: _Equation, x: np.ndarray) -> np.ndarray | None:
        """How large a step of the free coordinates is in space, compared with the mean; None if it is always the same."""
        system = self.model.metadata.get("system")
        if not system or eq.spec.manifold_ref is not None or not set(system.names) & (set(self.names) - set(eq.row.fixed)):
            return None
        size = system.element(set(system.names) & set(eq.row.fixed))({n: x[:, k] for k, n in enumerate(self.names)})
        return None if np.ptp(size) <= 1e-12 * size.max() else size / size.mean()

    def moment(self, t) -> dict | None:
        """Values that place a moving boundary at time t."""
        return None if self.clock is None else {self.symbols[self.clock]: t}

    def _corner_layers(self) -> dict[str, tuple]:
        """What `Layers` needs for every unknown with contradicting data in a corner of (x, t) or a jump at the start:
        diffusivity, kind of both end conditions, whether a corner disagrees, places of jumps, degree of the pieces.

        Only for u_t = a u_xx + f(x, t), where the functions that describe such a corner are known.
        """
        if self.geometry or self.eigen or len(self.names) != 2 or not self.linear:
            return {}
        out: dict[str, tuple] = {}
        for e in self.interior:
            found = {j.orders: e.partials[s] for s, j in e.jets.items()}
            fields = {j.field for j in e.jets.values()}
            k = 0 if (2, 0) in found else 1
            second, first = ((2, 0), (0, 1)) if k == 0 else ((0, 2), (1, 0))
            if len(fields) != 1 or set(found) != {second, first} or not e.constant:
                return {}
            a = -found[second] / found[first]
            if not a.is_positive:
                return {}
            x, clock, field = self.symbols[k], self.names[1 - k], fields.pop()
            source = -e.row.expr.subs({s: 0 for s in e.jets}) / found[first]
            start = [c for c in self.conditions if clock in c.row.fixed and {j.field for j in c.jets.values()} == {field}]
            if len(start) != 1 or len(start[0].jets) != 1 or start[0].order:
                return {}
            if self.model.fields[field].domain_args != tuple(self.names):
                return {}
            (s, coefficient), t0 = next(iter(start[0].partials.items())), sp.sympify(start[0].row.fixed[clock][0])
            profile = -start[0].row.expr.subs(s, 0) / coefficient
            jumps, top = _breaks(profile, x, self.lo[k], self.hi[k])
            rate = a * profile.diff(x, 2) + source.subs(self.symbols[1 - k], t0)
            kinds, disagree = {}, False
            for c in self.conditions:
                if self.names[k] not in c.row.fixed or {j.field for j in c.jets.values()} != {field}:
                    continue
                if any(j.orders[1 - k] for j in c.jets.values()):
                    return {}
                here = {x: c.row.fixed[self.names[k]][0]}
                end = "lo" if abs(float(here[x]) - self.lo[k]) < 1e-12 * self.half[k] else "hi"
                slopes = {j.orders[k] for j in c.jets.values()}
                kinds[end] = {(0,): "value", (1,): "slope"}.get(tuple(slopes), "mixed")
                known = {s: profile.diff(x, j.orders[k]).subs(here) for s, j in c.jets.items()}
                t = self.symbols[1 - k]
                gap = c.row.expr.subs(known).subs(t, t0)
                drift = c.row.expr.diff(t).subs(known).subs(t, t0)
                drift += sum(c.partials[s].subs(t, t0) * rate.diff(x, j.orders[k]).subs(here) for s, j in c.jets.items())
                size = 1e-9 * (1 + sum(abs(float(v)) for v in known.values()))
                disagree |= abs(float(gap)) > size or abs(float(drift)) > size
            if (disagree or jumps) and len(kinds) == 2:
                out[field] = (float(a), kinds, disagree, jumps, top)
        return out

    def part_weight(self, n: int, sharp: bool = False) -> np.ndarray:
        """Matrix R for which |R c|^2 is the mean square over the part of the polynomial with Legendre coefficients c.

        In 2D the area integral of a polynomial is an integral along the outline (divergence theorem), so the part
        does not have to be divided into anything.

        In a part that fills little of its box some polynomials are nearly zero. The mean squares of all products hide
        those below 1e-8 of the largest in rounding. For the weights of a fit that is good enough. With `sharp` an
        orthogonal reduction of the values keeps them, at several times the cost.
        """
        if len(self.names) == 3 or sharp:
            if (n, True) not in self._weights and (n, sharp) not in self._weights:
                self._weights[n, sharp] = self._weight_of_body(n, sharp)
            return self._weights[n, True] if (n, True) in self._weights else self._weights[n, False]
        if n not in self._weights:
            size = (n + 1) * (n + 2) // 2
            powers = np.argwhere(total_degree(2, n) <= n)
            gram, area = np.zeros((size, size)), 0.0
            nodes, weights = np.polynomial.legendre.leggauss(n + 1)
            norm = np.sqrt(2 * np.arange(n + 1) + 1)
            pieces = len(self.geometry.patches)
            for patch in self.geometry.patches:
                many = n + 12 if pieces < 12 else n // 4 + 12
                if patch.kind in ("CIRCLE", "ELLIPSE"):  # along an arc the products oscillate, the more the longer it is
                    angle = patch.param_ranges[0][1] - patch.param_ranges[0][0]
                    parts = max(1, round(angle / 1.6)) if patch.is_closed[0] else 1  # as they are divided there
                    many = parts * (int(np.ceil(1.5 * n * max(1.0, angle / parts / 1.6))) + 12)
                x, normal, ds = _patch_quadrature(self.geometry, patch, many)
                share = ds * normal[:, 0]
                keep = np.abs(share) > 1e-14 * np.abs(ds).max()
                xi, share = ((x - self.centre) / self.half)[keep], share[keep]
                area += float(share @ x[keep, 0])
                for start in range(0, len(xi), 64):
                    part, w = xi[start : start + 64], share[start : start + 64]
                    reach = (part[:, 0] + 1) / 2  # antiderivative with respect to x, from the left edge of the box
                    along = (reach[:, None] * (nodes + 1) - 1).ravel()
                    u = np.polynomial.legendre.legvander(along, n) * norm
                    v = np.repeat(np.polynomial.legendre.legvander(part[:, 1], n) * norm, n + 1, axis=0)
                    basis = u[:, powers[:, 0]] * v[:, powers[:, 1]]
                    signed = np.outer(w * reach * self.half[0], weights).ravel()
                    gram += (basis * signed[:, None]).T @ basis
            values, vectors = np.linalg.eigh(gram / area)
            self._weights[n] = (vectors * np.sqrt(np.maximum(values, 0.0))).T
        return self._weights[n]

    def _weight_of_body(self, n: int, sharp: bool) -> np.ndarray:
        dims = len(self.names)
        x, w = _volume_quadrature(self.geometry, n + 1) if dims == 3 else _area_quadrature(self.geometry, 2 * n + 4)
        powers = np.argwhere(total_degree(dims, n) <= n)
        size = max(4000, 3 * len(powers)) if sharp else 4000
        found, gram = np.zeros((0, len(powers))), np.zeros((len(powers),) * 2)
        for start in range(0, len(x), size):
            xi = (x[start : start + size] - self.centre) / self.half
            tables = [np.polynomial.legendre.legvander(v, n) * np.sqrt(2 * np.arange(n + 1) + 1) for v in xi.T]
            basis = np.prod([v[:, powers[:, k]] for k, v in enumerate(tables)], axis=0)
            basis *= np.sqrt(w[start : start + size] / w.sum())[:, None]
            if sharp:
                found = np.linalg.qr(np.vstack([found, basis]), mode="r")
            else:
                gram += basis.T @ basis
        if sharp:
            return found
        values, vectors = np.linalg.eigh(gram)
        return (vectors * np.sqrt(np.maximum(values, 0.0))).T

    @staticmethod
    def _is_interior(r: Row) -> bool:
        return r.spec.kind == "equation" and not r.fixed and r.spec.manifold_ref is None and not r.spec.whole

    def _rectangle(self) -> _Rectangle | None:
        """The outline of a box with two coordinates, if every condition belongs to one of its sides."""
        if len(self.names) != 2 or self.eigen:
            return None
        out = _Rectangle(self.names, self.lo, self.hi)
        local = [e for e in self.conditions if not e.spec.whole]
        return out if all(any(self._holds_on(e, side) for side in out.patches) for e in local) else None

    def _holds_on(self, e: _Equation, patch) -> bool:
        """Whether a condition holds in every point of a curve of the outline."""
        if e.spec.whole:
            return False
        if isinstance(patch, _Side):
            values = e.row.fixed.get(self.names[patch.k], ())
            near = 1e-9 * self.half[patch.k]
            return len(e.row.fixed) == len(values) == 1 and abs(float(values[0]) - patch.at) < near
        ref = e.spec.manifold_ref
        return ref is not None and any(p is patch for p in self.geometry.resolve_selector(ref.selector))

    def add_corners(self) -> bool:
        """Use the functions for the corners of a box, or for the edges of bodies, from now on; False if there are none."""
        if self.sharp_edges:
            self.edges, self.sharp_edges = self.sharp_edges, []
            self.vertices = edges.meet(self, self.edges)
            return True
        self.corners, self.spare = self.spare or self.corners, {}
        self.arcs, self.waiting = self.waiting or self.arcs, []
        if not self.corners and not self.arcs:
            return False
        self._choose_residual()
        self.blocks = [_Block(set(self.fields), self.interior, self.conditions)]
        return True

    def _laplacians(self) -> dict[str, float] | None:
        """b / a for every unknown if all equations read a (u_xx + u_yy) + b u = f(x, y), otherwise None."""
        if not self.outline or len(self.names) != 2 or not self.interior or self.eigen or self.clock is not None:
            return None
        out = {}
        for e in self.interior:
            orders = {j.orders: e.partials[s] for s, j in e.jets.items()}
            fields = {j.field for j in e.jets.values()}
            if len(fields) != 1 or not {(2, 0), (0, 2)} <= set(orders) <= {(2, 0), (0, 2), (0, 0)}:
                return None
            if orders[2, 0] != orders[0, 2] or any(v.free_symbols for v in orders.values()):
                return None
            out[fields.pop()] = float(orders.get((0, 0), 0) / orders[2, 0])
        return out

    def _leading(self) -> dict[str, sp.Expr]:
        """The factor a of every unknown in equations a (u_xx + u_yy) + terms of lower order = f, otherwise nothing."""
        if not self.geometry or len(self.names) != 2 or not self.interior or self.eigen or self.clock is not None:
            return {}
        out: dict[str, sp.Expr] = {}
        for e in self.interior:
            top = {(j.field, j.orders): e.partials[s] for s, j in e.jets.items() if sum(j.orders) > 1}
            fields = {f for f, _ in top}
            if len(fields) != 1 or {o for _, o in top} != {(2, 0), (0, 2)} or fields & set(out):
                return {}
            name = fields.pop()
            if sp.simplify(top[name, (2, 0)] - top[name, (0, 2)]) != 0:
                return {}
            out[name] = top[name, (2, 0)]
        return out if set(out) == {f for f in self.fields if self.model.fields[f].domain_args} else {}

    def _regular(self, name: str, at: complex) -> bool:
        """Whether the leading factor is neither zero nor infinite in a point; on the axis of a round part it is zero."""
        here = dict(zip(self.symbols, (at.real, at.imag)))
        size = {s: abs(sp.sympify(e.partials[s]).subs(here)) for e in self.interior for s, j in e.jets.items() if j.field == name}
        lead = sp.sympify(self.mixed[name]).subs(here)
        if not all(v.is_finite is not False for v in size.values()) or lead.is_finite is False:
            return False
        return bool(lead.free_symbols) or abs(float(lead)) > 1e-9 * abs(float(self.mixed[name].subs(self._middle())))

    def _middle(self) -> dict:
        return dict(zip(self.symbols, self.centre + 0.1234 * self.half))

    def _holes(self) -> list[tuple[complex, float] | Slit]:
        """Circles that fill every hole, or the middle line of a long one, if exact solutions about them are known."""
        known = self.elastic or self.plate or self.mixed or not any((self._laplacians() or {"": 1.0}).values())
        if not self.geometry or not known:
            return []
        loops = _closed_loops(self.geometry)
        outer = max(range(len(loops)), key=lambda k: np.ptp(loops[k], axis=0).max())
        out = []
        for k, loop in enumerate(loops):
            if k != outer:
                circles = _fill_hole(loop)
                slit = None if self.elastic or self.plate or self.mixed else Slit.of(circles, loop @ np.array([1, 1j]))
                out += [slit] if slit else circles
        return out

    def _arcs(self) -> list[tuple[complex, float]]:
        """The circles of hollow arcs. Seen from the part, the solution has its singular points inside, as with a hole."""
        known = self.elastic or self.plate or self.mixed or not any((self._laplacians() or {"": 1.0}).values())
        if not self.geometry or len(self.names) != 2 or not known or self.clock is not None:
            return []
        out, loops = [], _closed_loops(self.geometry)
        for patch in self.geometry.patches:
            lo, hi = patch.param_ranges[0]
            if patch.kind != "CIRCLE" or patch.is_closed[0] and hi - lo > 2 * np.pi - 1e-6:
                continue
            x, normal = patch.evaluate(np.linspace(lo, hi, 3)[:, None])[:2]
            z, n = x @ np.array([1, 1j]), normal[1, :2] @ np.array([1, 1j])
            a, b = z[1] - z[0], z[2] - z[0]
            c = z[0] + a * b * np.conj(a - b) / (2j * (np.conj(a) * b).imag)
            hollow = ((c - z[1]) * np.conj(n)).real > 0
            new = hollow and all(abs(c - o) > 1e-9 for o, _ in out)
            if new and not _inside_loops(np.array([[c.real, c.imag]]), loops, 0.0)[0]:
                out.append((complex(c), float(abs(c - z[1]))))
        return out

    def _images(self) -> list[tuple[complex, float] | Slit]:
        """Mirror images of the holes behind straight walls that are near, compared with the size of the part.

        What a hole leaves behind on such a wall varies over the distance between them. Polynomials for the whole part
        would need a high degree to cancel it; the functions about the mirror image do so at once.
        """
        if not self.holes:
            return []
        loops, out = _closed_loops(self.geometry), []
        outer = max(loops, key=lambda loop: np.ptp(loop, axis=0).max()) @ np.array([1, 1j])
        for patch in self.geometry.patches:
            if patch.kind != "LINE":
                continue
            lo, hi = patch.param_ranges[0]
            a, b = patch.evaluate(np.array([[lo], [hi]]))[0] @ np.array([1, 1j])
            if np.abs(outer - a).min() > 1e-6 * self.half.max():
                continue  # a side of a hole
            along = (b - a) / abs(b - a)

            def mirror(z: complex, a: complex = a, along: complex = along) -> complex:
                return complex(a + along * np.conj((z - a) / along))

            for hole in self.holes:
                circles = hole.circles if isinstance(hole, Slit) else [hole]
                centre = np.mean([c for c, _ in circles])
                far = abs(((centre - a) / along).imag)
                there = mirror(centre)
                if far > 0.3 * self.half.max() or self.geometry.contains_points(np.array([[there.real, there.imag]]), tol=0.0)[0]:
                    continue
                if isinstance(hole, Slit):
                    slit = Slit(mirror(hole.a), mirror(hole.b), [])
                    slit.size = float(np.abs(slit.coordinate(outer)[2]).min())
                    out.append(slit)
                else:
                    out.append((there, float(np.abs(outer - there).min())))
        return out

    def poles(self) -> list[complex]:
        """Points near which the functions for holes and corners peak."""
        corners = [c for found in self.corners.values() for c in found]
        circles = [c for h in self.holes for c in (h.circles if isinstance(h, Slit) else [h])]
        return [c for c, _ in circles] + [z for c in corners for z in (c.at, c.beyond) if z is not None]

    def _vertices(self) -> list[_Vertex]:
        """Points in which two curves of the outline meet."""
        ends, out = [], []
        size = max(hi - lo for lo, hi in self.outline.bbox.values())
        for patch in self.outline.patches:
            lo, hi = patch.param_ranges[0]
            if patch.is_closed and patch.is_closed[0]:
                continue
            step = 1e-5 * (hi - lo)
            for here, sign in ((lo, 1.0), (hi, -1.0)):
                x, normal = patch.evaluate(np.array([[here], [here + sign * step], [here + 2 * sign * step]]))
                along = complex(*(4 * x[1] - 3 * x[0] - x[2]))
                ends.append((complex(*x[0]), along / abs(along), normal[0][:2], patch))
        while ends:
            at, along, normal, patch = ends.pop()
            near = [k for k, e in enumerate(ends) if abs(e[0] - at) < 1e-6 * size]
            if len(near) != 1:
                continue
            _, other, normal2, neighbour = ends.pop(near[0])
            side = 1.0 if (along.conjugate() * -complex(*normal)).imag > 0 else -1.0  # where the part lies
            angle = float(np.angle(other * along.conjugate()) * side % (2 * np.pi))
            share = Fraction(angle / np.pi).limit_denominator(24)
            if abs(angle - np.pi * share) < 1e-8:  # an exact angle keeps whole powers whole
                angle = float(np.pi * share)
            if angle > 1e-3:
                turn = along * np.exp(0.5j * side * angle)
                out.append(_Vertex(at, angle, turn, [(along, normal, patch), (other, normal2, neighbour)]))
        return out

    def _corner(self, v: _Vertex, loops: list[np.ndarray], b: float, **kind) -> Corner | None:
        """Place the cut of the fractional powers outside the part."""
        cloud = np.vstack(loops)
        curved = any(patch.kind != "LINE" for _, _, patch in v.sides)
        if self.mixed:
            kind["products"] = not self.linear
        corner = (MixedCorner if self.mixed else Corner)(v.at, None, v.turn, v.angle, stiffness=b, curved=curved, **kind)
        obstacle = _next_crossing(loops, v.at, -v.turn, np.ptp(cloud, axis=0).max())
        if obstacle is not None:
            if b:
                return None
            corner.beyond = v.at - v.turn * 0.5 * obstacle
        corner.reach = float(np.abs(corner.coordinate(cloud[:, 0] + 1j * cloud[:, 1])[0]).max())
        return corner

    def _outline_corners(self) -> dict[str, list[Corner]]:
        """The corners of the outline in which each unknown behaves like a fractional power or has a jump."""
        stiffness = self._laplacians() or dict.fromkeys(self.mixed, 0.0)
        if not stiffness:
            return self._plate_corners()
        loops = _closed_loops(self.outline)
        out: dict[str, list[Corner]] = {}
        for v in self._vertices():
            for name, b in stiffness.items():
                kinds = [self._kind(name, patch) for _, _, patch in v.sides]
                same = kinds[0] == kinds[1]
                # On a smooth outline only a change of the condition matters, such as a flux that starts there.
                given = [[id(e) for e in self._conditions_on(name, patch)] for _, _, patch in v.sides]
                if None in kinds or abs(v.angle - np.pi) < 1e-6 and given[0] == given[1]:
                    continue
                if self.mixed and not self._regular(name, v.at):
                    continue
                first = np.pi / v.angle * (1.0 if same else 0.5)
                sloping = [patch for kind, (_, _, patch) in zip(kinds, v.sides) if kind == "slope"]
                jets = [j for patch in sloping for e in self._conditions_on(name, patch) for j in e.jets.values()]
                mixed = any(sum(j.orders) == 0 for j in jets)
                corner = self._corner(v, loops, b, first=first, jump=same and kinds[0] == "value", mixed=mixed)
                if corner:
                    out.setdefault(name, []).append(corner)
        return out

    def _plate(self) -> tuple[str | None, bool]:
        """The unknown of an equation D (w_xxxx + 2 w_xxyy + w_yyyy) + ... = 0, and whether it has other terms."""
        if not self.outline or len(self.names) != 2 or len(self.interior) != 1 or self.eigen or self.clock is not None:
            return None, False
        e = self.interior[0]
        orders = {j.orders: e.partials[s] for s, j in e.jets.items()}
        lead, lower = orders.get((4, 0), sp.Integer(0)), {o for o in orders if sum(o) < 4}
        if lower and not self.geometry:  # the residual would have to be measured inside the box
            return None, False
        named = [f for f in self.fields if self.model.fields[f].domain_args]  # the others are unknown numbers
        if len(named) != 1 or set(orders) - lower != {(4, 0), (2, 2), (0, 4)} or lead.free_symbols:
            return None, False
        if sp.simplify(orders[0, 4] - lead) != 0 or sp.simplify(orders[2, 2] - 2 * lead) != 0:
            return None, False
        return named[0], bool(lower)

    def _plate_corners(self) -> dict[str, list[Corner]]:
        """Corners between clamped or simply supported edges of a bent plate."""
        name, lower = self._plate()
        if name is None:
            return {}
        loops, out = _closed_loops(self.outline), []
        names = {(0, 1): "clamped", (0, 2): "supported"}
        for v in self._vertices():
            edges = [names.get(tuple(sorted(self._orders(name, patch)))) for _, _, patch in v.sides]
            straight = all(patch.kind == "LINE" for _, _, patch in v.sides)
            corner = self._corner(v, loops, 0.0, first=0.0, jump=False) if None not in edges and straight else None
            if corner and corner.beyond is None and abs(v.angle - np.pi) > 1e-6:
                given = [{id(e) for e in self._conditions_on(name, patch)} for _, _, patch in v.sides]
                place, kinds = (corner.at, None, corner.turn, corner.angle), {"more": lower, "edges": tuple(edges)}
                kinds["start"] = self._contradiction(name, v)
                out.append(PlateCorner(*place, 0.0, given[0] != given[1], corner.reach, **kinds))
        return {name: out} if out else {}

    def _contradiction(self, name: str, v: _Vertex) -> int:
        """Lowest order of derivatives for which no polynomial agrees with the data on both sides of a corner; at most 4."""
        s, scale = sp.Symbol("_s"), float(np.min(self.half))
        powers = [(a, b) for a in range(4) for b in range(4 - a)]
        rows: list[tuple[int, list[float]]] = []  # order, factors of the coefficients and the given value
        for along, normal, patch in v.sides:
            place = {self.symbols[0]: v.at.real + s * scale * along.real, self.symbols[1]: v.at.imag + s * scale * along.imag}
            place |= dict(zip(self.space.normals, map(float, normal)))
            for e in self._conditions_on(name, patch):
                if e.spec.whole or any(j.field != name for j in e.jets.values()):
                    return 1
                parts = [e.row.expr.subs(dict.fromkeys(e.jets, 0)).subs(place)]
                for a, b in powers:
                    jets = {}
                    for q, j in e.jets.items():
                        m, n = j.orders
                        factor = sp.ff(a, m) * sp.ff(b, n) if m <= a and n <= b else 0
                        size = float(along.real) ** max(a - m, 0) * float(along.imag) ** max(b - n, 0) / scale ** (m + n)
                        jets[q] = factor * size * s ** max(a + b - m - n, 0)
                    parts.append(e.row.expr.subs(jets).subs(place) - parts[0])
                order = max(sum(j.orders) for j in e.jets.values())
                for k in range(4 - order):
                    try:
                        rows.append((order + k, [float(p.diff(s, k).subs(s, 0)) * scale**order for p in (*parts[1:], parts[0])]))
                    except (TypeError, ValueError):  # not smooth in the corner
                        return max(order + k, 1)
        for order in (1, 2, 3):
            m = np.array([r for o, r in rows if o <= order])[:, [*(k for k, p in enumerate(powers) if sum(p) <= order), -1]]
            found = np.linalg.lstsq(m[:, :-1], -m[:, -1], rcond=None)[0]
            if np.abs(m[:, :-1] @ found + m[:, -1]).max() > 1e-9 * max(np.abs(m).max(), 1e-300):
                return order
        return 4

    def _shared(self, patch) -> bool:
        """Whether a condition on the curve also names unknowns of another part."""
        return any(
            any(j.field not in self.fields for j in e.jets.values())
            and self._holds_on(e, patch)
            for e in self.conditions
        )

    def _kind(self, name: str, patch) -> str | None:
        """What the only condition for an unknown on a curve prescribes: its value or its slope."""
        orders = self._orders(name, patch)
        if any(j.field not in self.fields for e in self.conditions for j in e.jets.values()):
            orders = [] if self._shared(patch) else orders
        return {0: "value", 1: "slope"}.get(orders[0]) if len(orders) == 1 else None

    def _orders(self, name: str, patch) -> list[int]:
        """Order of every condition for an unknown on a curve."""
        return [max(sum(j.orders) for j in e.jets.values() if j.field == name) for e in self._conditions_on(name, patch)]

    def _conditions_on(self, name: str, patch) -> list[_Equation]:
        return [e for e in self.conditions if any(j.field == name for j in e.jets.values()) and self._holds_on(e, patch)]


@dataclass
class _Side:
    """One side of a box with two coordinates; it answers the same questions as a curve of a STEP outline."""

    k: int  # the coordinate that is constant
    at: float
    param_ranges: tuple[tuple[float, float]]
    unit_normal: tuple[float, float]
    name: str = "side"
    kind: str = "LINE"
    dim: int = 1
    is_closed: tuple[bool, ...] = (False,)

    def evaluate(self, params: np.ndarray, values: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        x = np.full((len(params), 2), self.at)
        x[:, 1 - self.k] = params[:, 0]
        return x, np.tile(self.unit_normal, (len(params), 1))


class _Rectangle:
    """The outline of a box with two coordinates."""

    name = "box"

    def __init__(self, names: list[str], lo: np.ndarray, hi: np.ndarray) -> None:
        self.bbox = {n: (float(a), float(b)) for n, a, b in zip(names, lo, hi)}
        self.patches = []
        for k in (0, 1):
            along = ((float(lo[1 - k]), float(hi[1 - k])),)
            for at, sign in ((lo[k], -1.0), (hi[k], 1.0)):
                self.patches.append(_Side(k, float(at), along, (sign, 0.0) if k == 0 else (0.0, sign)))

    def boundary_polylines(self) -> list[np.ndarray]:
        return [s.evaluate(np.array(s.param_ranges).T)[0] for s in self.patches]


@dataclass
class _Vertex:
    """A point where two curves of an outline meet: position, angle inside the part, bisector, and both curves."""

    at: complex
    angle: float
    turn: complex
    sides: list[tuple]  # direction away from the point, outward normal, curve


class _Regions(_Setup):
    """Several parts, such as different materials, joined by conditions on the faces where they touch."""

    def __init__(self, model: ModelSpec) -> None:
        self.model = model
        homeless = [n for n, f in model.fields.items() if f.geometry is None]
        if homeless:
            raise NotApplicable(f"With several parts, every unknown lives on one of them; {homeless} do not.")
        self.parts = [_Setup(model, name) for name in model.geometries]
        self.parts = [p for p in self.parts if p.fields]
        first = self.parts[0]
        if any(set(p.geometry.coord_names) != set(first.geometry.coord_names) for p in self.parts):
            raise NotApplicable("All parts of a model must have the same coordinates.")
        if any(p.clock is not None for p in self.parts):
            raise NotApplicable("Moving boundaries are available for one part only.")
        self.space, self.names, self.symbols, self.eigen = first.space, first.names, first.symbols, []
        self.fields = [n for p in self.parts for n in p.fields]
        self.interior = [e for p in self.parts for e in p.interior]
        self.conditions = [e for p in self.parts for e in p.conditions]
        self._junctions()
        for p in self.parts:
            p._choose_residual()
        self.pointwise, self.waiting = any(p.pointwise for p in self.parts), []
        self.half = np.min([p.half for p in self.parts], axis=0)
        self.linear = all(p.linear for p in self.parts)
        self.cost = np.ones(len(self.names))
        self.linear_conditions = all(p.linear_conditions for p in self.parts)
        self.holes, self.layers = [h for p in self.parts for h in p.holes], {}
        self.corners = {n: c for p in self.parts for n, c in p.corners.items()}
        self.geometry, self.clock, self.eigenvalue = None, None, 0.0
        self.blocks = self._groups()
        self.same = self._continued()
        self.sharp_edges = edges.find(self)

    def _continued(self) -> dict[str, set[str]]:
        """For every unknown its vector and all that continue it in other parts, where a condition makes values equal."""
        out = {f: set().union(*(p.same.get(f, {f}) for p in self.parts if f in p.fields)) for f in self.fields}
        for e in self.conditions:
            names = [j.field for j in e.jets.values()]
            if e.order or not e.linear or len(names) != 2 or names[0] == names[1]:
                continue
            given = e.row.expr.subs(dict.fromkeys(e.jets, 0))
            if sp.simplify(sum(e.partials.values())) == 0 and sp.simplify(given) == 0:
                joined = out[names[0]] | out[names[1]]
                for f in joined:
                    out[f] = joined
        return out

    def _groups(self) -> list[_Block]:
        """Unknowns that can be computed one group after another, such as a potential before the heat that it causes.

        A condition links all unknowns in it, unless one that is not differentiated has a condition of its own on the same
        face, like a temperature that loads an elastic body. An equation makes the unknown with the highest derivatives
        depend on the others. Unknowns that depend on each other belong to one group.
        """
        everything = [_Block(set(self.fields), self.interior, self.conditions)]
        if self.holes or any(self.corners.values()) or any(p.whole or p.arcs for p in self.parts):
            return everything
        needs = {f: {f} for f in self.fields}

        def orders(e: _Equation) -> dict[str, int]:
            return {f: max(sum(j.orders) for j in e.jets.values() if j.field == f) for f in {j.field for j in e.jets.values()}}

        places: dict[int, list[dict[str, int]]] = {}
        for part in self.parts:
            for e in part.conditions:
                if e.spec.manifold_ref is not None:
                    for patch in part.geometry.resolve_selector(e.spec.manifold_ref.selector):
                        places.setdefault(id(patch), []).append(orders(e))
        for part in self.parts:
            for e in part.conditions:
                order = orders(e)
                top = {f for f, k in order.items() if k == max(order.values())}
                patches = part.geometry.resolve_selector(e.spec.manifold_ref.selector) if e.spec.manifold_ref is not None else []
                for f in order:
                    alone = [any(f in o and not top & set(o) for o in places[id(q)]) for q in patches]
                    if f in top or not alone or not all(alone):
                        needs[f] |= set(order)
        for e in self.interior:
            order = orders(e)
            for f, k in order.items():
                if k == max(order.values()):
                    needs[f] |= set(order)
        for _ in self.fields:
            needs = {f: set().union(*(needs[g] for g in needs[f])) for f in needs}
        out: list[_Block] = []
        for f in sorted(self.fields, key=lambda f: len(needs[f])):
            if any(f in b.fields for b in out):
                continue
            group = {g for g in needs[f] if f in needs[g]}
            named = lambda e, n=needs[f], g=group: {j.field for j in e.jets.values()} <= n and any(  # noqa: E731
                j.field in g for j in e.jets.values()
            )
            out.append(_Block(group, [e for e in self.interior if named(e)], [e for e in self.conditions if named(e)]))
        fine = all(len(b.interior) == len(b.fields) and b.conditions for b in out)
        return out if fine and sum(len(b.conditions) for b in out) == len(self.conditions) else everything

    def _junctions(self, fit=None) -> None:
        """Powers with which the unknowns vary near the points where several parts meet.

        In every part an unknown is r^p (a cos(p v) + b sin(p v)) there. The conditions on the curves that start in the
        point are linear equations for all a and b; the powers are the values p for which they have a solution.
        """
        kinds = [p._laplacians() or dict.fromkeys(p.mixed, 0.0) for p in self.parts]
        for p in self.parts:
            p.corners = {n: [c for c in found if not c.exponents] for n, found in p.corners.items()}
        places = [(k, v) for k, p in enumerate(self.parts) if kinds[k] for v in p._vertices()]
        loops = {k: _closed_loops(self.parts[k].geometry) for k, _ in places}
        while places:
            at = places[0][1].at
            size = np.min(self.parts[places[0][0]].half)
            here = [(k, v) for k, v in places if abs(v.at - at) < 1e-6 * size]
            places = [(k, v) for k, v in places if abs(v.at - at) >= 1e-6 * size]
            if not any(self.parts[k]._shared(patch) for k, v in here for _, _, patch in v.sides):
                continue
            powers = self._exponents(here, 14.0, fit)
            for k, v in here if powers else []:
                for name, b in kinds[k].items():
                    if self.parts[k].mixed and not self.parts[k]._regular(name, v.at):
                        continue
                    corner = self.parts[k]._corner(v, loops[k], b, first=0.0, jump=False, exponents=powers)
                    if corner:
                        self.parts[k].corners.setdefault(name, []).append(corner)

    def _exponents(self, here: list[tuple[int, _Vertex]], limit: float, fit=None) -> list[float]:
        column, sector = {}, {}
        for k, v in here:
            for name in self.parts[k].fields:
                column[name] = 2 * len(column)
                sector[name] = v
        rows = []  # for every condition: [(column, angle in the sector, weight of the value, of d/dr, of d/dv)]
        for k, v in here:
            for along, normal, patch in v.sides:
                for e in self.parts[k].conditions:
                    if e.spec.manifold_ref is None:
                        continue
                    if not any(p is patch for p in self.parts[k].geometry.resolve_selector(e.spec.manifold_ref.selector)):
                        continue
                    jets = list(e.jets.values())
                    if any(j.field not in column for j in jets) or e.order > 1 or not e.linear and fit is None:
                        return []
                    x, n = np.array([[v.at.real, v.at.imag]]), np.append(normal, 0.0)[None, :]
                    now = [np.zeros(1) if fit is None or any(j.orders) else fit.values(j.field, x) for j in jets]
                    _, partials = e.at(np.hstack([x, np.zeros((1, len(self.names) - 2))]), n, now)
                    row = []
                    for j, g in zip(jets, partials):
                        if sum(j.orders) != e.order:
                            continue
                        w = sector[j.field]
                        begin = w.turn * np.exp(-0.5j * w.angle)
                        angle = float(np.angle(along * np.conj(begin)) % (2 * np.pi))
                        angle = 0.0 if angle > 2 * np.pi - 1e-6 else angle
                        # Direction of the derivative, relative to the curve; the curve runs away from the point.
                        slope = float(g[0]) * (1j if j.orders[1] else 1.0) * np.conj(along) if e.order else 0.0
                        row.append((column[j.field], angle, 0.0 if e.order else float(g[0]), np.real(slope), np.imag(slope)))
                    rows.append(row)
        if len(rows) != 2 * len(column):
            return []

        def smallest(p: np.ndarray) -> np.ndarray:
            m = np.zeros((len(p), len(rows), 2 * len(column)))
            for i, row in enumerate(rows):
                for c, angle, value, out, round_ in row:
                    cos, sin = np.cos(p * angle), np.sin(p * angle)
                    m[:, i, c] += (value + out) * cos - round_ * sin
                    m[:, i, c + 1] += (value + out) * sin + round_ * cos
            s = np.linalg.svd(m / np.linalg.norm(m, axis=2, keepdims=True).clip(1e-300), compute_uv=False)
            return s[:, -1] / s[:, 0]

        from scipy.optimize import minimize_scalar

        grid = np.arange(0.02, limit, 0.01)
        s = smallest(grid)
        found = []
        for i in np.flatnonzero((s[1:-1] <= s[:-2]) & (s[1:-1] <= s[2:])) + 1:
            best = minimize_scalar(
                lambda p: smallest(np.array([p]))[0],
                bounds=(grid[i - 1], grid[i + 1]),
                method="bounded",
                options={"xatol": 1e-13},
            )
            if best.fun < 1e-6:
                found.append(float(best.x))
        return found


class _JointAnsatz:
    """The coefficients of all parts, one after another."""

    def __init__(self, setup: _Regions, degree: int) -> None:
        self.s, self.degree = setup, degree
        self.parts = [_Ansatz(p, degree) for p in setup.parts]
        self.ranges = [slice(k - p.n, k) for p, k in zip(self.parts, np.cumsum([p.n for p in self.parts]))]
        self.n = sum(p.n for p in self.parts)
        self.exps = np.vstack([p.exps for p in self.parts])
        self.owner = np.concatenate([[setup.fields.index(p.s.fields[f]) for f in p.owner] for p in self.parts])
        self.index = {(int(f), *map(int, e)): k for k, (f, e) in enumerate(zip(self.owner, self.exps))}
        self.home = {n: k for k, p in enumerate(setup.parts) for n in p.fields}

    def members(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.owner == self.s.fields.index(name))

    def columns(self, jets: list[Jet]) -> np.ndarray:
        """The coefficients of the parts to which these unknowns belong."""
        return np.concatenate([np.arange(self.n)[self.ranges[k]] for k in sorted({self.home[j.field] for j in jets})])

    def jet_matrix(self, jet: Jet, x: np.ndarray, columns: np.ndarray | None = None) -> np.ndarray:
        """Values of a derivative at the points, for all coefficients or for those in `columns`."""
        k = self.home[jet.field]
        return self.place(self.parts[k].jet_matrix(jet, x), k, columns)

    def place(self, own: np.ndarray, k: int, columns: np.ndarray | None) -> np.ndarray:
        """The matrix of part k among those of all parts, or among the `columns`."""
        start, all_ = self.ranges[k].start, self.n
        if columns is not None:
            start, all_ = int(np.searchsorted(columns, start)), len(columns)
        out = np.zeros((len(own), all_))
        out[:, start : start + own.shape[1]] = own
        return out


class _JointLaurent:
    """The functions for holes and corners of all parts, one after another."""

    def __init__(self, setup: _Regions, degree: int) -> None:
        self.parts = [Laurent(p, degree) for p in setup.parts]
        self.ranges = [slice(k - p.n, k) for p, k in zip(self.parts, np.cumsum([p.n for p in self.parts]))]
        self.n = sum(p.n for p in self.parts)

    def keys(self) -> list[tuple]:
        return [k for p in self.parts for k in p.keys()]

    def matrix(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        return np.hstack([p.matrix(jet, x) for p in self.parts])


def _fill_hole(loop: np.ndarray) -> list[tuple[complex, float]]:
    """Circles inside a closed curve, so many that every point of the curve is near one of them.

    One circle serves a compact hole. Powers about one point alone describe a long or bent hole badly.
    """
    edge = loop[:-1] @ np.array([1, 1j])
    lo, hi = loop.min(axis=0), loop.max(axis=0)
    grid = [np.linspace(a, b, 80)[1:-1] for a, b in zip(lo, hi)]
    points = np.column_stack([v.ravel() for v in np.meshgrid(*grid)] )
    points = points[_inside_loops(points, [loop], 0.0)] @ np.array([1, 1j])
    middle = complex(*loop[:-1].mean(axis=0))
    points = np.append(points, middle) if _inside_loops(np.array([[middle.real, middle.imag]]), [loop], 0.0)[0] else points
    room = np.array([np.abs(edge - z).min() for z in points])
    first = len(points) - 1 if points[-1] == middle and room[-1] > 0.6 * room.max() else int(np.argmax(room))
    out = [(complex(points[first]), float(room[first]))]
    while len(out) < 24:
        far = np.min([np.abs(edge - c) / r for c, r in out], axis=0)
        worst = int(np.argmax(far))
        if far[worst] < 3.0:
            break
        near = np.abs(points - edge[worst]) < 1.6 * room
        if not near.any():
            break
        best = int(np.argmax(np.where(near, room, 0.0)))
        out.append((complex(points[best]), float(room[best])))
    return out


def _next_crossing(loops: list[np.ndarray], at: complex, direction: complex, size: float) -> float | None:
    """Distance from a corner along a ray to the next point of the outline."""
    found = []
    for loop in loops:
        w = (loop[:, 0] + 1j * loop[:, 1] - at) * np.conj(direction)
        a, b = w[:-1], w[1:]
        cross = np.flatnonzero((a.imag > 0) != (b.imag > 0))
        reach = a.real[cross] - a.imag[cross] * (b.real - a.real)[cross] / (b.imag - a.imag)[cross]
        found += [r for r in reach if r > 1e-4 * size]
    return min(found, default=None)


def _breaks(profile: sp.Expr, x: sp.Symbol, lo: float, hi: float) -> tuple[list[float], int]:
    """Places inside (lo, hi) where a piecewise polynomial changes, and the highest degree of its pieces."""
    if not profile.has(sp.Piecewise):
        return [], 0
    found = sp.piecewise_fold(profile)
    places = {float(v) for c in found.atoms(sp.Rel) for v in sp.solve(c.lhs - c.rhs, x) if v.is_real and lo < float(v) < hi}
    pieces = [e for e, _ in found.args]
    if not all(e.is_polynomial(x) for e in pieces):
        return [], 0
    return sorted(places), max(int(sp.degree(e, x)) if e.has(x) else 0 for e in pieces)


def _check_solid(geometry) -> None:
    """3D containment uses face half-spaces; refuse bodies for which that is wrong."""
    open_faces = sorted({p.name for p in geometry.patches if p.implicit_eq is None})
    if open_faces:
        raise NotApplicable(
            f"Faces {open_faces} have no implicit equation; 3D bodies are limited to planes, cylinders, cones and spheres."
        )
    if geometry.metadata.get("num_solids", 0) > 1:
        raise NotApplicable("The STEP file contains several solids; export one body.")
    corners = np.array(geometry.metadata.get("vertices", [])).reshape(-1, 3)
    extent = max(hi - lo for lo, hi in geometry.bbox.values())
    if len(corners) and not geometry.contains_points(corners, tol=1e-6 * max(extent, extent**2)).all():
        raise NotApplicable(
            "The body is not the intersection of its face half-spaces (re-entrant edges); such 3D shapes are not supported."
        )


def _check_shared_surfaces(geometry, rows: list[Row]) -> None:
    """Curved faces are told apart by their surfaces, so two faces of one sphere need the same conditions."""
    given: dict[int, set[str]] = {id(p): set() for p in geometry.patches}
    for r in rows:
        if r.spec.manifold_ref is not None:
            for p in geometry.resolve_selector(r.spec.manifold_ref.selector):
                given[id(p)].add(str(r.expr))
    for k, p in enumerate(geometry.patches):
        for q in geometry.patches[k + 1 :]:
            known = p.outline and q.outline
            if p.kind in ("PLANE", "SPHERICAL_SURFACE") and p.kind == q.kind and not known and given[id(p)] != given[id(q)]:
                if sp.expand(p.implicit_eq - q.implicit_eq) == 0:
                    raise NotApplicable(f"Faces {p.name!r} and {q.name!r} lie on one surface; give them the same conditions.")


def _same_plane(p, q) -> bool:
    """Whether two faces of a body are pieces of one plane."""
    if p.kind != "PLANE" or q.kind != "PLANE":
        return False
    return p.unit_normal == q.unit_normal and sp.expand(p.implicit_eq - q.implicit_eq) == 0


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
        self.along = []  # every unknown with the order of its derivative in each coordinate, also in those it does not have
        for j in self.jets.values():
            own = dict(zip(setup.model.fields[j.field].domain_args, j.orders))
            self.along.append((j.field, np.array([own.get(n, 0) for n in setup.names])))
        inner = {s for s, j in self.jets.items() if j.field in setup.eigen}
        self.linear = not any(p.free_symbols & (set(self.jets) - inner) for s, p in self.partials.items() if s not in inner)
        self.args = [*setup.symbols, *space.normals, *self.jets]
        self.exprs = [row.expr, *self.partials.values()]
        self.order = max((sum(j.orders) for j in self.jets.values()), default=0)
        self.constant = not any(p.free_symbols - inner for s, p in self.partials.items() if s not in inner)
        self.growth = 0 if self.constant else 10**6  # how much the coefficients raise the degree
        if self.linear and not self.constant:
            parts = [p for s, p in self.partials.items() if s not in inner]
            if all(p.is_polynomial(*setup.symbols) for p in parts):
                self.growth = max(sp.Poly(p, *setup.symbols).total_degree() for p in parts)
        self._points = lambdify(self.args, self.exprs, modules=["numpy", "scipy"], cse=True)
        self._series = self._terms = self._apart = None
        self.load = None if setup.eigen else self._given(setup.symbols)
        self._loads: dict[tuple, np.ndarray | None] = {}

    def _given(self, coordinates: tuple) -> sp.Expr | None:
        """The terms without unknowns, such as a source, unless they are polynomials and need no approximation."""
        if self.linear:
            given = self.row.expr.subs(dict.fromkeys(self.jets, 0))
        else:
            given = sp.Add(*[t for t in sp.Add.make_args(self.row.expr) if not t.free_symbols & set(self.jets)])
        known = given.free_symbols <= set(coordinates) and given.is_finite is not False
        return None if not known or given.is_polynomial(*coordinates) else given

    def closest_load(self, s: _Setup, n: int) -> np.ndarray | None:
        """The polynomial of degree n that is closest to the given terms in the mean square over the box.

        It is returned in orthonormal Legendre polynomials. Its coefficients are integrals over the box, computed with
        Gauss quadrature. A Taylor series cut at the same degree is good near the centre and may be useless at the ends.
        """
        found = self.spectrum(s, n)
        return None if found is None else found[(slice(n + 1),) * found.ndim]

    def spectrum(self, s: _Setup, n: int) -> np.ndarray | None:
        """The given terms in Legendre polynomials far beyond the degree n; None if they are infinite somewhere."""
        dims = len(s.names)
        many = max(n + 20, {1: 400, 2: 160, 3: 60}.get(dims, 40))
        key = many, *s.lo, *s.hi
        if key not in self._loads:
            nodes, _, change = _nodes(many)
            x = [
                (centre + half * nodes).reshape([-1 if m == k else 1 for m in range(dims)])
                for k, (centre, half) in enumerate(zip(s.centre, s.half))
            ]
            with np.errstate(all="ignore"):
                values = lambdify(s.symbols, self.load, modules=["numpy", "scipy"])(*x)
            values = found = np.broadcast_to(np.asarray(values, dtype=float), (many,) * dims)
            for _ in range(dims):
                found = np.tensordot(found, change, axes=(0, 0))
            self._loads.clear()  # a chain in time never comes back to an earlier stretch
            self._loads[key], self.samples = None, (nodes, values)
            if np.all(np.isfinite(found)):  # what is only rounding would become large in powers
                self._loads[key] = np.where(np.abs(found) > 1e-16 * np.max(np.abs(values)), found, 0.0)
        return self._loads[key]

    def unseen(self, s: _Setup, n: int) -> dict[str, float]:
        """What the part of the given terms that polynomials of degree n cannot follow changes in each unknown.

        Degrees that all miss a narrow source agree with each other, so their difference does not show it. A Legendre
        polynomial of degree k is a wave of about k radians per half length, and the equation divides such a wave by the
        size that its derivatives have there.
        """
        if self.load is None or s.geometry or (found := self.spectrum(s, n)) is None:
            return {}
        many, dims = len(found), found.ndim
        waves = [np.maximum(k, 1) / half for k, half in zip(np.indices(found.shape), s.half)]
        missed = np.where(np.tensordot(s.cost, np.indices(found.shape), axes=1) > n, found, 0.0)
        out = {}
        for name in {f for f, _ in self.along}:
            size = np.zeros(found.shape)
            for symbol, (f, orders) in zip(self.jets, self.along):
                if f == name:
                    size = size + s.factor(self, symbol) * np.prod([w**o for w, o in zip(waves, orders)], axis=0)
            if np.all(size > 0):
                trace = missed / size
                for _ in range(dims):
                    trace = np.tensordot(trace, _nodes(many)[1], axes=(0, 1))
                out[name] = float(np.max(np.abs(trace)))
        return out

    def common(self, x: np.ndarray) -> np.ndarray | None:
        """The value of a factor in the coordinates that all terms share, or None.

        In r^3 u_rr + 3 r^2 u_r + r^3 u_zz = 0 it is r^2. As a weight it would hide all errors near the axis.
        """
        coordinates = self.args[: -len(self.jets) - 3]
        parts = [*self.partials.values(), self.row.expr.subs(dict.fromkeys(self.jets, 0))]
        if not self.linear or not all(p.is_polynomial(*coordinates) for p in parts):
            return None
        shared = sp.gcd_list([sp.nsimplify(sp.expand(p), rational=True) for p in parts])
        if not shared.free_symbols & set(coordinates) or not shared.free_symbols <= set(coordinates):
            return None
        value = np.abs(np.broadcast_to(np.asarray(lambdify(coordinates, shared, modules="numpy")(*x.T), dtype=float), (len(x),)))
        return value if np.min(value) > 0 else None

    def fits(self, a: _Ansatz, n: int) -> bool:
        """Whether the residual is a polynomial of degree n at most for unknowns of the degree of the ansatz."""
        if self._terms is None:
            names = [*self.args[: -len(self.jets) - 3], *self.jets]
            fine = self.row.expr.is_polynomial(*names) and self.row.expr.free_symbols <= set(names)
            powers = np.array(sp.Poly(self.row.expr, *names).monoms() if fine else np.zeros((0, len(names))), dtype=int)
            self._terms = powers[:, : -len(self.jets)], powers[:, -len(self.jets) :]
            self.product = sp.lambdify(names, self.exprs, modules="math", cse=True) if fine else None
        outer, inner = self._terms
        degrees = [0 if j.field in a.s.eigen else a.degree - np.dot(a.full_orders(j), a.s.cost) for j in self.jets.values()]
        return self.product is not None and np.max(outer @ a.s.cost + inner @ np.array(degrees)) <= n

    def series(self, coordinates: list[Series], jets: list) -> tuple:
        if self._series is None:
            self._series = compile_series(self.args, self.exprs)
        out = self._series(*coordinates, 0.0, 0.0, 0.0, *jets)
        return out[0], out[1:]

    def apart(self, coordinates: list[Series], jets: list) -> tuple:
        """The same with the given terms on their own, so that their rounding errors stay away from the others."""
        if self._apart is None:
            others = sp.Add(*[p * q for q, p in self.partials.items()]) if self.linear else self.row.expr - self.load
            self._apart = compile_series(self.args, [others, *self.exprs[1:], self.load])
        out = self._apart(*coordinates, 0.0, 0.0, 0.0, *jets)
        return out[0], out[1:-1], out[-1]

    def at(self, x: np.ndarray, normals: np.ndarray, jets: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
        with np.errstate(all="ignore"):
            out = self._points(*x.T, *normals.T, *jets)
        full = [np.broadcast_to(np.asarray(v, dtype=float), (len(x),)) for v in out]
        return full[0], full[1:]


def _weights(equations: list[_Equation], fields: set[str]) -> tuple[np.ndarray, dict[str, float]] | None:
    """Weights of the coordinates and unknowns that give all terms of each equation the same weight, or None.

    They exist if scaling the coordinates leaves the equations unchanged, as for u_t = u_xx, where time has the weight 2,
    but not for u'' + u = 0. Only then do polynomials exist that satisfy the equations in every power.
    """
    names: dict[str, int] = {}
    terms = [[(names.setdefault(f, len(names)), orders) for f, orders in e.along if f in fields] for e in equations]
    dims = max((len(o) for e in terms for _, o in e), default=0)
    rows = []
    for equation in terms:
        for field, orders in equation[1:]:
            row = np.zeros(dims + len(names))
            for sign, (f, o) in ((1.0, equation[0]), (-1.0, (field, orders))):
                row[:dims] += sign * o
                row[dims + f] += sign
            rows.append(row)
    if not rows:
        return np.ones(dims), dict.fromkeys(names, 0.0)
    from scipy.optimize import linprog

    limits = [(1, 20)] * dims + [(None, None)] * len(names)
    lowest = np.append(np.ones(dims), np.zeros(len(names)))
    found = linprog(lowest, A_eq=np.array(rows), b_eq=np.zeros(len(rows)), bounds=limits)
    return (found.x[:dims], dict(zip(names, found.x[dims:]))) if found.success else None


class _Block:
    """Unknowns that are computed together, with their equations; the unknowns of earlier blocks are known then."""

    def __init__(self, fields: set[str], interior: list[_Equation], conditions: list[_Equation]) -> None:
        self.fields, self.interior, self.conditions = fields, interior, conditions
        self.linear = all(self.is_linear(e) for e in (*interior, *conditions))
        self.weights = _weights(interior, fields)
        self.homogeneous = self.weights is not None

    def matched(self, eq: _Equation, dims: int, n: int) -> np.ndarray:
        """Which powers of a given term an equation can match if the unknowns are polynomials of degree n.

        Two derivatives in x leave the degree n - 2, and a power of time in u_t = u_xx counts twice, since x^n belongs to
        t^(n/2). In a system the unknowns that are linked by an equation share one scale.
        """
        weights, own = self.weights
        weight, linked = next((weights @ orders + own[f], {f}) for f, orders in eq.along if f in self.fields)
        groups = [{f for f, _ in e.along} & self.fields for e in self.interior]
        while more := set().union(*[g for g in groups if g & linked]) - linked:
            linked |= more
        top = n + min(own[f] for f in linked) - weight
        return np.tensordot(weights, np.indices((n + 1,) * dims), axes=1) <= top + 1e-6

    def within(self, part: _Setup) -> _Block:
        """The equations of one part that belong to this block."""
        inside, faces = (
            [e for e in own if any(e is q for q in all_)]
            for own, all_ in ((self.interior, part.interior), (self.conditions, part.conditions))
        )
        return _Block(self.fields & set(part.fields), inside, faces)

    def is_linear(self, e: _Equation) -> bool:
        active = {s for s, j in e.jets.items() if j.field in self.fields}
        return not any(e.partials[s].free_symbols & active for s in active)


class _Ansatz:
    """Exponents of the undetermined coefficients of all unknowns for one degree."""

    def __init__(self, setup: _Setup, degree: int) -> None:
        self.s, self.degree = setup, degree
        dims = len(setup.names)
        exps, owner, self.start = [], [], {}
        for f, name in enumerate(setup.fields):
            args = setup.model.fields[name].domain_args
            ranges = [range(degree + 1) if n in args else range(1) for n in setup.names]
            here = [e for e in product(*ranges) if np.dot(e, setup.cost) <= degree]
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

    def jet_series(self, jet: Jet, c: np.ndarray, n: int) -> Series:
        """The derivative as a series in the scaled coordinates, truncated at degree `n`."""
        dims = len(self.s.names)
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


# -------------------------------------------------------- step 2: the differential equations


def _coefficient_equations(a: _Ansatz, c: np.ndarray, block: _Block, raw: list | None = None) -> tuple[_Relations, _Relations]:
    """Newton equations for the solution coefficients, one row per power of the coordinates.

    The first result holds relations that can be satisfied exactly. The second contains the complete
    residual polynomials of all other equations.
    """
    s = a.s
    if isinstance(a, energy.Line):
        matrix, given = a.equations(block)
        return _stack([], a.n), _Relations(sparse.csr_matrix(matrix), given - matrix @ c)
    if s.parts:
        hard, soft = [], []
        for part, place in zip(a.parts, a.ranges):
            for found, r in zip((hard, soft), _coefficient_equations(part, c[place], block.within(part.s))):
                m = r.matrix.tocoo()
                found.append((sparse.csr_matrix((m.data, (m.row, m.col + place.start)), shape=(m.shape[0], a.n)), r.rhs))
        return _stack(hard, a.n), _stack(soft, a.n)
    dims = len(s.names)
    exact, rest = [], []
    for eq in block.interior if raw is not None or not s.pointwise else ():
        # Coefficients raise the degree of the residual, and a product of two unknowns doubles it.
        # Modes of a part are found best by matching powers about its centre.
        by_power = s.geometry is not None and bool(s.eigen)
        n = a.degree if by_power else a.degree + min(eq.growth, a.degree)
        if raw is None and not s.eigen and dims <= 2 and not eq.linear and eq.fits(a, n):
            rest.append(_product_equations(a, eq, c, n, block))
            continue
        shape = (n + 1,) * dims
        coordinates = []
        for k in range(dims):
            x = Series.constant(s.centre[k], dims, n)
            x.c[tuple(1 if m == k else 0 for m in range(dims))] = s.half[k]
            coordinates.append(x)
        jets, load, apart = [a.jet_series(j, c, n) for j in eq.jets.values()], None, None
        if raw is None and eq.load is not None and not s.geometry:
            apart = eq.closest_load(s, n)
        if apart is None:
            value, partials = eq.series(coordinates, jets)
        else:
            value, partials, load = eq.apart(coordinates, jets)
            load = load.c if isinstance(load, Series) else Series.constant(load, dims, n).c
        value = value.c if isinstance(value, Series) else Series.constant(value, dims, n).c
        entries, scale = [(np.zeros(0, int), np.zeros(0, int), np.zeros(0))], 0.0
        for jet, g in zip(eq.jets.values(), partials):
            if jet.field not in block.fields:
                continue
            g = g.c if isinstance(g, Series) else Series.constant(float(g), dims, n).c
            big = np.max(np.abs(g))
            if not big:
                continue
            powers = np.argwhere(np.abs(g) > 1e-17 * big)
            rows, orders = a.members(jet.field), np.array(a.full_orders(jet))
            scale += _largest_value(g) / np.prod(s.half**orders)
            e = a.exps[rows]
            factor = np.ones(len(rows))
            for k, o in enumerate(orders):
                for q in range(o):
                    factor *= (e[:, k] - q) / s.half[k]
            keep = factor != 0
            target = (e[keep] - orders)[:, None, :] + powers[None, :, :]
            ok = target.sum(axis=2) <= n
            which = np.broadcast_to(rows[keep][:, None], ok.shape)[ok]
            values = np.outer(factor[keep], g[tuple(powers.T)])[ok]
            entries.append((np.ravel_multi_index(tuple(target[ok].T), shape), which, values))
        r, k, v = (np.concatenate(x) for x in zip(*entries))
        matrix = sparse.csr_matrix((v, (r, k)), shape=(value.size, a.n))
        value = value.ravel()
        at = np.flatnonzero((total_degree(dims, n).ravel() <= n) & ((np.diff(matrix.indptr) > 0) | (value != 0)))
        degree = total_degree(dims, n).ravel()
        if raw is not None:
            raw.append((matrix[degree <= n], n, value[degree <= n]))
            continue
        if eq.constant and block.linear and block.homogeneous and not s.eigen and np.all(s.cost == 1):
            if apart is None:
                exact.append((matrix[at], -value[at]))
                continue
            at = np.flatnonzero(degree <= n)
            load = _best_powers(eq, apart, load, block.matched(eq, dims, n))
            exact.append((matrix[at], -value[at] - load.ravel()[at]))
        elif by_power:
            low = degree <= n - eq.order
            rest.append((matrix[low], -value[low]))
        else:
            size = 1.0 if s.eigen else scale
            top = a.degree - eq.order if s.eigen else None
            rest.append(_weigh(s, matrix / size, -value / size, n, top))
            if apart is not None:
                rest[-1] = rest[-1][0], rest[-1][1] - apart.ravel()[degree <= n] / size
    return _stack(exact, a.n), _stack(rest, a.n)


def _best_powers(eq: _Equation, closest: np.ndarray, taylor: np.ndarray, matched: np.ndarray) -> np.ndarray:
    """The given terms as a polynomial of the powers that an equation can match.

    The highest powers cannot be left out of the best polynomial of all degrees, so it is the best one of these powers.
    Where the Taylor series is as good, it is taken, since it has no rounding errors in high powers.
    """
    best, series = np.where(matched, closest, 0.0), np.where(matched, taylor, 0.0)
    n = len(best) - 1
    for _ in range(best.ndim):
        best = np.tensordot(best, _from_legendre(n), axes=(0, 1))
    best = np.where(matched, best, 0.0)
    nodes, given = eq.samples
    errors = []
    for v in (series, best):
        for _ in range(best.ndim):
            v = np.tensordot(v, np.vander(nodes, n + 1, increasing=True), axes=(0, 1))
        errors.append(np.max(np.abs(v - given)))
    return series if errors[0] <= max(2 * errors[1], 1e-14 * np.max(np.abs(given))) else best


def _stack(parts: list, n: int) -> _Relations:
    if not parts:
        return _Relations(sparse.csr_matrix((0, n)), np.zeros(0))
    matrix = sparse.csr_matrix(sparse.vstack([sparse.csr_matrix(m) for m, _ in parts]))
    return _Relations(matrix, np.concatenate([v for _, v in parts]))


def _largest_value(coefficients: np.ndarray) -> float:
    """Largest size of a power series on [-1, 1]^d; its coefficients alone can be much larger than its values."""
    x = np.cos(np.pi * np.arange(9) / 8)
    for _ in range(coefficients.ndim):
        coefficients = np.tensordot(coefficients, np.vander(x, coefficients.shape[0], increasing=True), axes=(0, 1))
    return float(np.max(np.abs(coefficients)))


class _Chebyshev:
    """A polynomial as a sum of Chebyshev polynomials of the scaled coordinates, for sums and products.

    The coefficients of powers can be many orders of magnitude larger than the polynomial itself, and in a product
    of two unknowns their rounding errors are too. Those of Chebyshev polynomials never exceed twice its size.
    """

    __array_ufunc__ = None  # let `numpy.float64 * _Chebyshev` reach __rmul__

    def __init__(self, c: np.ndarray) -> None:
        self.c = c

    def __add__(self, other):
        if isinstance(other, _Chebyshev):
            return _Chebyshev(self.c + other.c)
        c = self.c.copy()
        c[(0,) * c.ndim] += float(other)
        return _Chebyshev(c)

    def __mul__(self, other):
        if not isinstance(other, _Chebyshev):
            return _Chebyshev(self.c * float(other))
        # With T_k = (z^k + z^-k) / 2 the product is one of polynomials in z and 1/z.
        n, dims = self.c.shape[0] - 1, self.c.ndim
        count = np.count_nonzero(np.indices(self.c.shape), axis=0)
        mirror = np.ix_(*[np.abs(np.arange(-n, n + 1))] * dims)
        both = fftconvolve(*((v.c / 2.0**count)[mirror] for v in (self, other)), mode="same")
        return _Chebyshev(both[(slice(n, None),) * dims] * 2.0**count)

    def __pow__(self, p):
        out = self
        for _ in range(int(p) - 1):
            out = out * self
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return -self + other

    def __truediv__(self, other):
        return self * (1.0 / float(other))

    __radd__, __rmul__ = __add__, __mul__


def _product_equations(a: _Ansatz, eq: _Equation, c: np.ndarray, n: int, block: _Block) -> tuple[np.ndarray, np.ndarray]:
    """Newton equations for an equation with products of unknowns; the sum of their squares is the mean square.

    They are what `_weigh` makes of the relations between the powers, but without the rounding errors of products of
    large coefficients, which at high degrees hide the solution.
    """
    s, dims = a.s, len(a.s.names)
    to_chebyshev, to_legendre = _chebyshev(n)
    inside = np.tensordot(s.cost, np.indices((n + 1,) * dims), axes=1) <= n

    def change(table: np.ndarray, value: np.ndarray) -> np.ndarray:
        for k in range(dims):
            value = np.moveaxis(np.tensordot(table, value, axes=(1, k)), 0, k)
        return value

    coordinates = [Series.constant(centre, dims, n).c for centre in s.centre]
    for k, x in enumerate(coordinates):
        x[tuple(int(m == k) for m in range(dims))] = s.half[k]  # a power of one is its Chebyshev polynomial
    jets = [change(to_chebyshev, a.jet_series(j, c, n).c) for j in eq.jets.values()]
    value, *partials = eq.product(*map(_Chebyshev, (*coordinates, *jets)))
    rows, number = np.argwhere(inside), np.cumsum(inside).reshape(inside.shape) - 1
    flat, scale = np.zeros((len(rows), a.n + 1)), 0.0
    flat[:, -1] = -value.c[inside]
    corners = np.cos(np.pi * np.outer(np.arange(9), np.arange(n + 1)) / 8)  # largest of nine values per coordinate
    for jet, g in zip(eq.jets.values(), partials):
        if jet.field not in block.fields:
            continue
        members, orders = a.members(jet.field), np.array(a.full_orders(jet))
        low = a.exps[members]
        size = np.max(np.abs(change(corners, g.c))) if isinstance(g, _Chebyshev) else abs(float(g))
        scale += size / np.prod(s.half**orders)
        shapes = np.ones((len(low), len(members)))  # the derivative of every power in Chebyshev polynomials
        for k, o in enumerate(orders):
            power = a.exps[members, k]
            shapes *= to_chebyshev[low[:, k][:, None], np.maximum(power - o, 0)]
            shapes *= np.prod([(power - q) / s.half[k] for q in range(o)], axis=0)
        if isinstance(g, _Chebyshev):
            flat[:, members] += _times(g.c, rows, low) @ shapes
        else:
            flat[np.ix_(number[tuple(low.T)], members)] += float(g) * shapes
    used = rows.max(axis=0) + 1  # powers of time may end earlier than those of the other coordinates
    full = np.zeros((*used, a.n + 1))
    full[tuple(rows.T)] = flat
    for k, size in enumerate(used):
        full = np.moveaxis(np.tensordot(to_legendre[:size, :size], full, axes=(1, k)), 0, k)
    flat = full[tuple(rows.T)] / scale
    if s.on_part:
        flat = s.part_weight(n) @ flat
    return flat[:, :-1], flat[:, -1]


def _times(g: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Matrix that multiplies by the Chebyshev series g; `rows` and `columns` list the degrees of the polynomials."""
    n, dims = g.shape[0] - 1, g.ndim
    mirrored = np.zeros((4 * n + 1,) * dims)  # powers of z from -2 n to 2 n
    both = np.ix_(*[np.abs(np.arange(-n, n + 1))] * dims)
    mirrored[(slice(n, 3 * n + 1),) * dims] = (g / 2.0 ** np.count_nonzero(np.indices(g.shape), axis=0))[both]
    strides = (4 * n + 1) ** np.arange(dims)[::-1]
    start, out = (rows + 2 * n) @ strides, 0.0
    for signs in product((1, -1), repeat=dims):
        out = out + np.take(mirrored, start[:, None] - (columns * signs) @ strides)
    return out * 2.0 ** (np.count_nonzero(rows, axis=1) - dims)[:, None]


@lru_cache(maxsize=16)
def _chebyshev(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Matrices whose column k holds x^k in Chebyshev polynomials, and T_k in orthonormal Legendre polynomials."""
    powers, legendre, j = np.zeros((n + 1, n + 1)), np.zeros((n + 1, n + 1)), np.arange(n + 1)

    def times_x(p: np.ndarray) -> np.ndarray:
        out, share = np.zeros(n + 1), p / (2 * j + 1)
        out[1:] += (j[:-1] + 1) * share[:-1]
        out[:-1] += j[1:] * share[1:]
        return out

    powers[0, 0] = legendre[0, 0] = 1.0
    for k in range(n):
        legendre[:, k + 1] = times_x(legendre[:, k]) * (2.0 if k else 1.0) - (legendre[:, k - 1] if k else 0.0)
        powers[1:, k + 1] += 0.5 * powers[:-1, k]
        powers[:-1, k + 1] += 0.5 * powers[1:, k]
        powers[1, k + 1] += 0.5 * powers[0, k]
    return powers, legendre / np.sqrt(2 * j + 1)[:, None]


@lru_cache(maxsize=32)
def _legendre(n: int) -> np.ndarray:
    """Column k holds x^k in terms of the Legendre polynomials that are orthonormal on [-1, 1] (mean value)."""
    out = np.zeros((n + 1, n + 1))
    out[0, 0] = 1.0
    j = np.arange(n + 1)
    for k in range(n):  # x P_j = ((j + 1) P_(j+1) + j P_(j-1)) / (2 j + 1)
        share = out[:, k] / (2 * j + 1)
        out[1:, k + 1] += (j[:-1] + 1) * share[:-1]
        out[:-1, k + 1] += j[1:] * share[1:]
    return out / np.sqrt(2 * j + 1)[:, None]


@lru_cache(maxsize=32)
def _from_legendre(n: int) -> np.ndarray:
    """The inverse of `_legendre`, from the recurrence, which loses fewer digits than solving for it."""
    out = np.zeros((n + 1, n + 1))
    out[0, 0] = 1.0
    if n:
        out[1, 1] = 1.0
    for k in range(1, n):
        out[1:, k + 1] = (2 * k + 1) / (k + 1) * out[:-1, k]
        out[:, k + 1] -= k / (k + 1) * out[:, k - 1]
    return out * np.sqrt(2 * np.arange(n + 1) + 1)


@lru_cache(maxsize=16)
def _nodes(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss points on [-1, 1], the orthonormal Legendre polynomials there, and the same with the weights."""
    nodes, weights = np.polynomial.legendre.leggauss(n)
    table = np.polynomial.legendre.legvander(nodes, n - 1) * np.sqrt(2 * np.arange(n) + 1)
    return nodes, table, table * weights[:, None] / 2


@lru_cache(maxsize=16)
def _to_legendre(dims: int, n: int) -> list[sparse.csr_matrix]:
    """One matrix per coordinate that replaces its powers by Legendre polynomials, for all terms of degree <= n."""
    inside = total_degree(dims, n) <= n
    powers, number = np.argwhere(inside), np.full(inside.shape, -1)
    number[inside] = np.arange(len(powers))
    table, out = _legendre(n), []
    for k in range(dims):
        rows, columns, values = [], [], []
        for drop in range(0, n + 1, 2):
            source = np.flatnonzero(powers[:, k] >= drop)
            target = powers[source].copy()
            target[:, k] -= drop
            rows.append(number[tuple(target.T)])
            columns.append(source)
            values.append(table[target[:, k], powers[source, k]])
        entries = (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns)))
        out.append(sparse.csr_matrix(entries, shape=(len(powers),) * 2))
    return out


def _weigh(s: _Setup, matrix: sparse.csr_matrix, rhs: np.ndarray, n: int, top: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Combine the powers so that the sum of squares of the rows is the mean square over the domain.

    With `top`, only the components up to that degree remain, as eigenvalue problems need.
    """
    dims = len(s.names)
    inside = total_degree(dims, n).ravel() <= n
    flat = sparse.csr_matrix(sparse.hstack([matrix[inside], rhs[inside][:, None]]))
    for change in _to_legendre(dims, n):
        flat = change @ flat
    flat = flat.toarray()
    if top is not None:
        flat = flat[total_degree(dims, n).ravel()[inside] <= top]
    if s.on_part and top is None:
        flat = s.part_weight(n) @ flat
    return flat[:, :-1], flat[:, -1]

@dataclass
class _Relations:
    """Linear relations `matrix @ c = rhs`."""

    matrix: sparse.csr_matrix
    rhs: np.ndarray


def _general_solution(r: _Relations, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """All solutions c = c0 + Z q of the relations, and the largest contradiction."""
    if r.matrix.nnz <= 40 * max(len(r.rhs), 1):
        return _eliminate(r, r.matrix.shape[1], weight)
    # Nonlinear equations couple all coefficients; an orthogonal factorisation is faster then.
    dense = r.matrix.toarray()
    size = np.abs(dense).max(axis=1, initial=0.0)
    size[size == 0] = 1.0
    dense, rhs = dense / size[:, None], r.rhs / size
    q, upper, order = sla.qr(dense.T, pivoting=True, check_finite=False)
    diagonal = np.abs(np.diag(upper))
    rank = int(np.count_nonzero(diagonal > 1e-13 * diagonal.max(initial=0.0)))
    c0 = q[:, :rank] @ sla.solve_triangular(upper[:rank, :rank], rhs[order[:rank]], trans="T")
    return c0, q[:, rank:], float(np.max(np.abs(dense @ c0 - rhs), initial=0.0))

def _eliminate(relations: _Relations, n: int, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """General solution c = c0 + Z q of the sparse relations, and the largest contradiction.

    Each relation is solved for one of its highest-order coefficients, as in the usual
    recurrences for power series, which keeps the families of different degree apart.
    """
    pivots: dict[int, tuple[dict[int, float], float]] = {}
    order: list[int] = []
    defect = 0.0
    m = relations.matrix
    rows = [
        (dict(zip(m.indices[i:j].tolist(), m.data[i:j].tolist())), float(b))
        for i, j, b in zip(m.indptr, m.indptr[1:], relations.rhs)
    ]
    for row, rhs in sorted(rows, key=lambda e: max((weight[k] for k in e[0]), default=0)):
        size = max(map(abs, row.values()), default=0.0)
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
    modes: np.ndarray | None = None  # orthonormal polynomials at the points, on the side of a box
    inside: bool = False  # residual of an equation in the interior
    shared: np.ndarray | None = None  # a factor of the whole equation, by which it is divided
    basis: tuple | None = dataclasses.field(default=None, repr=False)  # derivatives of all functions at the points
    weights: dict[str, float] = dataclasses.field(default_factory=dict)  # share of every unknown in the unit of the residual

    def project(self, rows: np.ndarray) -> np.ndarray:
        """Rows whose sum of squares is the mean square of the condition.

        On the side of a box the condition is a polynomial itself. Its Legendre coefficients say the same
        as its values at many points, with far fewer rows. A condition with an integral gives one row, its mean.
        """
        if self.eq.spec.whole:
            return np.tensordot(self.w / self.w.sum(), rows, 1)[None]
        if self.modes is None:
            return np.sqrt(self.w / self.w.sum()).reshape((-1,) + (1,) * (rows.ndim - 1)) * rows
        return self.modes.T @ rows


def _gauss(lo: float, hi: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    g, w = np.polynomial.legendre.leggauss(n)
    return lo + (hi - lo) * (g + 1) / 2, w * (hi - lo) / 2


def _surface_element(patch, s: np.ndarray, moment: dict | None) -> np.ndarray:
    """Length or area on the curve or surface per unit of its parameters."""
    tangents = []
    for k, (lo, hi) in enumerate(patch.param_ranges):
        step = np.zeros(len(patch.param_ranges))
        step[k] = (hi - lo) * (1e-6 if len(step) == 1 else 1e-3)

        def slope(h: np.ndarray, k=k) -> np.ndarray:
            return (patch.evaluate(s + h, moment)[0] - patch.evaluate(s - h, moment)[0]) / (2 * h[k])

        # Curves may consist of pieces, surfaces are smooth: there a wide step leaves less rounding.
        tangents.append(slope(step) if len(step) == 1 else (4 * slope(step / 2) - slope(step)) / 3)
    return np.linalg.norm(tangents[0], axis=1) if len(tangents) == 1 else np.linalg.norm(np.cross(*tangents), axis=1)


def _slack(geometry, patch, moment: dict | None) -> float:
    """How large the equation of a face may become at a point that rounding has moved off the face."""
    kept, known = patch._compiled, tuple(moment or {})
    if ("slack", known) not in kept:
        x = geometry.coord_symbols
        slope = lambdify((*x, *known), [sp.diff(patch.implicit_eq, v) for v in x], modules="numpy")
        kept["slack", known] = slope
    corners = np.array(list(product(*(geometry.bbox[c] for c in geometry.coord_names))))
    found = kept["slack", known](*corners.T, *(moment or {}).values())
    extent = max(hi - lo for lo, hi in geometry.bbox.values())
    return 1e-12 * extent * float(np.sqrt(sum(np.broadcast_to(v, len(corners)) ** 2 for v in found)).max())


def _trimmed_face(geometry, patch, n: int, moment: dict | None, sharp: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    """Points and weights in the parameters of a face, between its exact edges with the other faces.

    With `sharp` the function may be infinite along straight edges of a flat face, like a power above -1 of the distance.

    Along the straight lines of a plane, cylinder or cone the equations of the other faces are quadratic.
    Along the parallels of a sphere their roots are found by bisection.
    """
    if patch.kind == "SPHERICAL_SURFACE":
        return _trimmed_sphere(geometry, patch, n, moment)
    if "shared" not in patch._compiled:
        patch._compiled["shared"] = any(_same_plane(patch, other) for other in geometry.patches if other is not patch)
    if patch.outline and patch._compiled["shared"]:
        symbols = set().union(*(c.position.free_symbols - set(c.param_symbols) for c in patch.outline))
        return _area_quadrature(SimpleNamespace(patches=patch.outline), n, moment) if symbols <= set(moment or {}) else None
    a, b = patch.param_symbols
    known = tuple(moment or {})
    if ("edges", known) not in patch._compiled:
        place, others, bounds = dict(zip(geometry.coord_symbols, patch.position)), [], []
        for other in geometry.patches:
            if other is patch:
                continue
            if other.implicit_eq is None:
                return None
            implicit = sp.expand(other.implicit_eq.subs(place, simultaneous=True))
            if not implicit.is_polynomial(b) or sp.degree(implicit, b) > 2 or implicit.free_symbols - {a, b, *known}:
                return None
            parts = [sp.simplify(implicit.coeff(b, k)) for k in range(3)]
            if parts != [0, 0, 0]:  # not a second face on the same surface
                others.append(parts)
                bounds.append(other)
        if patch.apex is not None:  # the surface goes on beyond the tip of a cone, the face does not
            side = sp.sign(sum(patch.param_ranges[1]) / 2 - patch.apex)
            others.append([side * patch.apex, -side, sp.Integer(0)])
        patch._compiled["edges", known] = lambdify((a, *known), others, modules="numpy"), bounds
    (edges, bounds), values = patch._compiled["edges", known], tuple((moment or {}).values())
    extent = max(hi - lo for lo, hi in geometry.bbox.values())
    (middle_a, middle_b), reach = _middle(geometry, patch, moment), 4 * extent
    slack = [_slack(geometry, other, moment) for other in bounds] + [1e-12 * extent]

    def intervals(at: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ends of the part of every line that belongs to the face, and which cuts they are."""
        quadratics = [[np.broadcast_to(np.asarray(v, dtype=float), at.shape) for v in f] for f in edges(at, *values)]
        cuts = [np.full(at.shape, middle_b - reach), np.full(at.shape, middle_b + reach)]
        with np.errstate(all="ignore"):
            for c0, c1, c2 in quadratics:
                root = np.sqrt(c1 * c1 - 4 * c2 * c0)
                curved = np.abs(c2) > 1e-12
                cuts += [np.where(curved, (-c1 - root) / (2 * c2), np.where(np.abs(c1) > 1e-12, -c0 / c1, np.nan))]
                cuts += [np.where(curved, (-c1 + root) / (2 * c2), np.nan)]
        cuts = np.array(cuts)
        cuts = np.where(np.abs(cuts - middle_b) <= reach, cuts, middle_b + reach)
        order = np.argsort(cuts, axis=0, kind="stable")
        cuts = np.take_along_axis(cuts, order, axis=0)
        middle = 0.5 * (cuts[1:] + cuts[:-1])
        inside = np.diff(cuts, axis=0) > 1e-9 * extent
        for (c0, c1, c2), tiny in zip(quadratics, slack):
            inside &= c0 + c1 * middle + c2 * middle**2 <= tiny
        name = np.where(inside, order[:-1] * 1000 + order[1:], -1)
        return cuts, inside, name

    lo, hi = patch.param_ranges[0]
    if patch.kind == "PLANE":
        lo, hi = middle_a - extent, middle_a + extent
    samples = np.linspace(lo, hi, 1201)
    names = intervals(samples)[2].T
    if not (names >= 0).any():
        return None
    changes = np.flatnonzero(np.any(names[1:] != names[:-1], axis=1))
    left, right = samples[changes], samples[changes + 1]
    first = names[changes]
    for _ in range(45 if len(changes) else 0):
        middle = 0.5 * (left + right)
        same = np.all(intervals(middle)[2].T == first, axis=1)
        left, right = np.where(same, middle, left), np.where(same, right, middle)
    ends = np.concatenate([[lo], 0.5 * (left + right), [hi]])
    ends = ends[np.concatenate([[True], np.diff(ends) > 1e-9 * (hi - lo)])]
    used = [(p, q) for p, q in zip(ends, ends[1:]) if intervals(np.array([0.5 * (p + q)]))[1].any()]
    total = sum(q - p for p, q in used)

    def climbs(p: float, q: float) -> tuple[float, float]:
        """How far the ends of the lines move between p and q, and how long the lines are."""
        cuts, inside, _ = intervals(p + (q - p) * _ALONG)
        ends = np.where(inside, cuts[:-1], np.nan), np.where(inside, cuts[1:], np.nan)
        return _spread(*ends), float(np.nanmax(ends[1]) - np.nanmin(ends[0]))

    steep = [climbs(p, q) for p, q in used]
    tall = max((v for _, v in steep), default=1.0)
    g, gw = np.polynomial.legendre.leggauss(n)
    sharp = sharp and patch.kind == "PLANE"
    if sharp:
        g, gw = _crowded(n + 16)
        n = len(g)
    points, weights = [], []
    radius = 0.0 if patch.kind == "PLANE" else _radius(patch, 0.5 * sum(patch.param_ranges[1]), moment)
    for (p, q), (climb, _) in zip(used, steep):
        if patch.kind != "PLANE" and q - p > 2 * np.pi - 1e-9:  # once around: exact for polynomials of degree n + 7
            at, w = p + (q - p) * (np.arange(n + 8) + 0.5) / (n + 8), np.full(n + 8, (q - p) / (n + 8))
        else:
            # The integral along a line is a polynomial of its ends, which may move far on a short way.
            many = 12 + int(np.ceil(n * min(1.0, max((q - p) / total, climb / tall))))
            if patch.kind != "PLANE":
                many = max(many, _points_on_arc(geometry, n, q - p, radius))
            angle, w = _gauss(0.0, np.pi, many)
            at = 0.5 * (p + q) - 0.5 * (q - p) * np.cos(angle)
            w = w * 0.5 * (q - p) * np.sin(angle)
            if sharp:
                at, w = 0.5 * (p + q) + 0.5 * (q - p) * g, 0.5 * (q - p) * gw
        cuts, inside, _ = intervals(at)
        for start, end, use in zip(cuts, cuts[1:], inside):
            size = (end - start)[use]
            if len(size) and size.max() > 3.9 * extent:
                return None  # nothing bounds the face in this direction
            points.append(np.column_stack([np.repeat(at[use], n), (start[use][:, None] + 0.5 * size[:, None] * (g + 1)).ravel()]))
            weights.append(np.outer(w[use] * 0.5 * size, gw).ravel())
    return np.vstack(points), np.concatenate(weights)


def _crowded(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Points and weights on [-1, 1] for functions like powers of the distance to the ends: near these it is the fourth power of s."""
    s, w = _gauss(0.0, 1.0, n)
    return 2 * s**4 * (35 - 84 * s + 70 * s**2 - 20 * s**3) - 1, 280 * (s * (1 - s)) ** 3 * w


_ALONG = 0.5 - 0.5 * np.cos(np.pi * (np.arange(7) + 0.02) / 6.04)  # from one end of an interval to the other


def _spread(*ends: np.ndarray) -> float:
    """How far the ends of lines move along the last axis; NaN where there is no line."""
    found = [np.fmax.reduce(v, axis=-1) - np.fmin.reduce(v, axis=-1) for v in ends]
    return max((float(np.nanmax(v)) for v in found if np.isfinite(v).any()), default=0.0)


def _middle(geometry, patch, moment: dict | None) -> np.ndarray:
    """Parameters of a plane, cylinder or cone next to the middle of the body; its own origin may be far away."""
    start = patch.param_ranges[0][0]
    origin, *ends = patch.evaluate(np.array([[start, 0.0], [start + 1, 0.0], [start, 1.0]]), moment)[0]
    away = np.mean([geometry.bbox[c] for c in geometry.coord_names], axis=1) - origin
    along = np.array([e - origin for e in ends])
    return along @ away / np.sum(along**2, axis=1) + [start, 0.0]


def _radius(patch, at: float, moment: dict | None) -> float:
    """Half of the distance between opposite points of a round surface."""
    here = patch.param_ranges[0][0]
    ends = patch.evaluate(np.array([[here, at], [here + np.pi, at]]), moment)[0]
    return 0.5 * float(np.linalg.norm(ends[1] - ends[0]))


def _points_on_arc(geometry, n: int, angle: float, radius: float) -> int:
    """Gauss points for products of two polynomials of the part along an arc.

    They bend as often on an arc that spans the whole part, however small its angle is, and more often on the way round.
    """
    narrow = min(hi - lo for lo, hi in geometry.bbox.values())
    return 6 + int(np.ceil(n * max(min(1.0, radius * angle / narrow), 1.5 * angle / np.pi - 0.75)))


def _trimmed_sphere(geometry, patch, n: int, moment: dict | None) -> tuple[np.ndarray, np.ndarray] | None:
    """The same for the part of a sphere that belongs to the body."""
    symbols, values = tuple(moment or {}), tuple((moment or {}).values())
    if ("others", symbols) not in patch._compiled:
        others = [p for p in geometry.patches if p is not patch]
        if any(p.implicit_eq is None for p in others):
            return None
        others = [p for p in others if sp.expand(p.implicit_eq - patch.implicit_eq) != 0]
        arguments = (*geometry.coord_symbols, *symbols)
        equations = [p.implicit_eq for p in others] or [sp.Integer(-1)]
        patch._compiled["others", symbols] = lambdify(arguments, equations, modules="numpy"), others
    cut, others = patch._compiled["others", symbols]
    slack = [_slack(geometry, p, moment) for p in others] or [0.0]
    (a0, a1), (b0, b1) = patch.param_ranges  # longitude, latitude

    def outside(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Positive where some other face cuts the point off."""
        x = patch.evaluate(np.column_stack([a.ravel(), b.ravel()]), moment)[0]
        found = cut(*x.T, *values)
        return np.max([np.broadcast_to(v, len(x)) - tiny for v, tiny in zip(found, slack)], axis=0).reshape(a.shape)

    def refine(level, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        for _ in range(48):
            middle = 0.5 * (left + right)
            same = level(middle) == level(left)
            left, right = np.where(same, middle, left), np.where(same, right, middle)
        return 0.5 * (left + right)

    around = np.linspace(a0, a1, 181)
    radius = _radius(patch, 0.0, moment)

    def pattern(b: np.ndarray) -> np.ndarray:
        """How often a parallel enters the face; parallels that are inside or outside altogether are told apart."""
        inside = outside(*np.broadcast_arrays(around, b[:, None])) <= 0
        return 2 * np.count_nonzero(inside[:, 1:] != inside[:, :-1], axis=1) + inside[:, 0]

    samples = np.linspace(b0, b1, 401)
    found = pattern(samples)
    changes = np.flatnonzero(found[1:] != found[:-1])
    ends = np.concatenate([[b0], refine(pattern, samples[changes], samples[changes + 1]) if len(changes) else [], [b1]])
    points, weights = [], []
    for p, q in zip(ends, ends[1:]):
        if q - p < 1e-9 or not pattern(np.array([0.5 * (p + q)]))[0]:
            continue
        angle, w = _gauss(0.0, np.pi, _points_on_arc(geometry, n, q - p, radius))
        for b, wb in zip(0.5 * (p + q) - 0.5 * (q - p) * np.cos(angle), w * 0.5 * (q - p) * np.sin(angle)):
            level = lambda a, b=b: outside(a, np.full(a.shape, b)) <= 0  # noqa: E731
            inside = level(around)
            at = np.flatnonzero(inside[1:] != inside[:-1])
            cuts = np.concatenate([[a0], refine(level, around[at], around[at + 1]) if len(at) else [], [a1]])
            for start, end in zip(cuts, cuts[1:]):
                if level(np.array([0.5 * (start + end)]))[0]:
                    a, wa = _gauss(start, end, _points_on_arc(geometry, n, end - start, radius * np.cos(b)))
                    points.append(np.column_stack([a, np.full(len(a), b)]))
                    weights.append(wa * wb)
    return (np.vstack(points), np.concatenate(weights)) if points else None


def _patch_quadrature(
    geometry, patch, n: int, moment: dict | None = None, poles: list[complex] | None = None, sharp: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss points on the exact curve or surface with weights ds or dS, denser near `poles`, where a function peaks.

    With `sharp` the function may be infinite in a pole, like a power above -1 of the distance.
    """
    if patch.unit_normal is None:
        raise NotApplicable(f"Face {patch.name!r} has no normal.")
    dim = len(patch.param_ranges)
    if dim == 2 and patch.kind in ("PLANE", "CYLINDRICAL_SURFACE", "CONICAL_SURFACE", "SPHERICAL_SURFACE"):
        kept = {} if moment else patch._compiled  # several conditions may hold on the same face
        if ("points", n, sharp) not in kept:
            trimmed = _trimmed_face(geometry, patch, n, moment, sharp)
            if trimmed is not None:
                s, w = trimmed
                x, normals = patch.evaluate(s, moment)
                trimmed = x, normals, w * _surface_element(patch, s, moment)
            kept["points", n, sharp] = trimmed
        if kept["points", n, sharp] is not None:
            return tuple(v.copy() for v in kept["points", n, sharp])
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
        if poles and dim == 1:
            edges = _near_poles(patch, edges, np.array(poles))
            pieces = min(4, len(edges) - 1)
        few = max(4, int(np.ceil(n / pieces)) if dim == 1 else n)
        # Products of two polynomials must be exact on the long pieces next to a graded end; on the short ones they
        # hardly bend.
        most = max(few, n // 2 + 2) if poles and dim == 1 else few
        parts = [_gauss(a, b, most if b - a > 0.1 * (hi - lo) else few) for a, b in zip(edges, edges[1:])]
        if poles and sharp and dim == 1:
            z = patch.evaluate(edges[[0, -1], None])[0] @ np.array([1, 1j])
            touches = np.abs(z[:, None] - np.array(poles)).min(axis=1) < 1e-9 * extent
            s, ws = _gauss(0.0, 1.0, max(12, len(parts[0][0])))
            # Closer to the pole than this, its distance to a point is only rounding, and the function anything.
            least = 100 * np.finfo(float).eps * max(np.abs(z).max(), extent) * (hi - lo) / max(np.abs(z[1] - z[0]), 1e-3 * extent)
            for k, at, far in ((0, edges[0], edges[1]), (-1, edges[-1], edges[-2])):
                if touches[k] and pieces > 1:  # the distance is s^4, which turns such a power into a smooth function
                    parts[k] = at + np.sign(far - at) * np.maximum(abs(far - at) * s**4, least), 4 * abs(far - at) * s**3 * ws
        axes.append(tuple(np.concatenate(v) for v in zip(*parts)))
    mesh = np.meshgrid(*(a[0] for a in axes), indexing="ij")
    s = np.column_stack([m.ravel() for m in mesh])
    w = np.prod(np.meshgrid(*(a[1] for a in axes), indexing="ij"), axis=0).ravel()
    x, normals = patch.evaluate(s, moment)
    w = w * _surface_element(patch, s, moment)
    if clip:
        keep = geometry.contains_points(x, tol=1e-7 * extent, values=moment)
        x, normals, w = x[keep], normals[keep], w[keep]
    return x, normals, w


def _near_poles(patch, edges: np.ndarray, poles: np.ndarray) -> np.ndarray:
    """Divide a curve until every piece is shorter than its distance to the nearest pole, down to 1e-4 of the curve."""
    done, todo = {edges[0], edges[-1]}, list(zip(edges, edges[1:]))
    least = 1e-4 * (edges[-1] - edges[0])
    while todo:
        a, b = todo.pop()
        z = patch.evaluate(np.linspace(a, b, 5)[:, None])[0] @ np.array([1, 1j])
        if b - a > least and np.abs(np.diff(z)).sum() > np.abs(z[:, None] - poles).min():
            todo += [(a, 0.5 * (a + b)), (0.5 * (a + b), b)]
        else:
            done |= {a, b}
    return np.array(sorted(done))


def measure(geometry, selector: str | None = None) -> float:
    """Length or area of the curves or faces that the selector names; without one, the area or volume of the part."""
    if selector is not None:
        return float(sum(_patch_quadrature(geometry, p, 40)[2].sum() for p in geometry.resolve_selector(selector)))
    found = (_area_quadrature if len(geometry.coord_names) == 2 else _volume_quadrature)(geometry, 12)
    if found is None:
        raise NotApplicable("The size of this part cannot be computed exactly.")
    return float(found[1].sum())


def _area_quadrature(
    geometry, n: int, moment: dict | None = None, near: list[tuple[complex, float, float]] | None = None, least: int = 9
) -> tuple[np.ndarray, np.ndarray] | None:
    """Points and weights that integrate over a 2D part: lines across the part between its exact outline curves.

    Every entry (c, r, h) of `near` is a circle about c with radius r from which a function varies over the distance h.
    The points become denser towards it, so that a small detail of a large part is not missed, with at least `least` of
    them on every short piece of a line.
    """
    pieces, breaks = [], []
    for patch in geometry.patches:
        lo, hi = patch.param_ranges[0]

        def height(at: np.ndarray, patch=patch) -> np.ndarray:
            return patch.evaluate(at[:, None], moment)[0][:, 1]

        at = np.linspace(lo, hi, 61)
        y = height(at)
        turns = np.flatnonzero((y[1:-1] - y[:-2]) * (y[2:] - y[1:-1]) < 0) + 1
        left, right = at[turns - 1], at[turns + 1]
        sign = np.sign(y[turns] - y[turns - 1])
        for _ in range(80 if len(turns) else 0):  # ternary search for the highest and lowest points
            a, b = left + (right - left) / 3, right - (right - left) / 3
            up = sign * height(a) < sign * height(b)
            left, right = np.where(up, a, left), np.where(up, right, b)
        ends = np.concatenate([[lo], (left + right) / 2, [hi]])
        levels = height(ends)
        breaks += list(levels)
        pieces += [(patch, a, b, ya, yb) for a, b, ya, yb in zip(ends, ends[1:], levels, levels[1:])]
    size = np.ptp(breaks)
    breaks = np.sort(breaks)
    breaks = breaks[np.concatenate([[True], np.diff(breaks) > 1e-7 * size])]
    if near:
        centre, radius, scale = (np.array(v) for v in zip(*near))
        breaks = _towards(breaks, centre.imag, 0.0 * radius, radius, scale)
        wide = float(np.ptp(geometry.bbox[geometry.coord_names[0]]))

    def cross(low: float, high: float, y: np.ndarray) -> np.ndarray:
        """Where lines of given y between two levels meet the outline."""
        crossings = []
        for patch, a, b, ya, yb in pieces:
            if min(ya, yb) > low + 1e-6 * (high - low) or max(ya, yb) < high - 1e-6 * (high - low):
                continue
            left, right = np.full(len(y), a), np.full(len(y), b)
            for _ in range(48):
                middle = 0.5 * (left + right)
                beyond = (patch.evaluate(middle[:, None], moment)[0][:, 1] > y) == (yb > ya)
                left, right = np.where(beyond, left, middle), np.where(beyond, middle, right)
            crossings.append(patch.evaluate(0.5 * (left + right)[:, None], moment)[0][:, 0])
        return np.sort(np.array(crossings), axis=0)

    points, weights = [], []
    levels = list(zip(breaks, breaks[1:]))
    seen = [cross(low, high, low + (high - low) * _ALONG) for low, high in levels]
    if any(len(v) % 2 or not len(v) for v in seen):
        return None
    broad = max(v.max() for v in seen) - min(v.min() for v in seen)
    for (low, high), ends in zip(levels, seen):
        # The integral along a line is a polynomial of its ends, which may move far on a short way.
        share = max((high - low) / size, 0.0 if near else _spread(ends) / broad)
        angle, w = _gauss(0.0, np.pi, (least if near else 12) + int(np.ceil(n * share)))
        y = 0.5 * (low + high) - 0.5 * (high - low) * np.cos(angle)
        w = w * 0.5 * (high - low) * np.sin(angle)
        crossings = cross(low, high, y)
        g, gw = np.polynomial.legendre.leggauss(n)
        if near:
            for start, end in zip(crossings[::2], crossings[1::2]):
                for a, b, at, share in zip(start, end, y, w):
                    ends = _towards(np.array([a, b]), centre.real, np.abs(at - centre.imag), radius, scale)
                    for left, right in zip(ends, ends[1:]):
                        x, wx = _gauss(left, right, min(max(n, least), least + int(np.ceil(n * (right - left) / wide))))
                        points.append(np.column_stack([x, np.full(len(x), at)]))
                        weights.append(share * wx)
            continue
        for start, end in zip(crossings[::2], crossings[1::2]):
            x = start[:, None] + 0.5 * (end - start)[:, None] * (g + 1)
            points.append(np.column_stack([x.ravel(), np.repeat(y, n)]))
            weights.append(np.outer(w * 0.5 * (end - start), gw).ravel())
    return np.vstack(points), np.concatenate(weights)


def _towards(edges: np.ndarray, places: np.ndarray, across: np.ndarray, radius: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Halve pieces of a line until none is much longer than its distance to the circles near which a function varies.

    `places` are the positions of their centres along the line, `across` their distances from it.
    """
    done, todo = {edges[0], edges[-1]}, list(zip(edges, edges[1:]))
    while todo:
        a, b = todo.pop()
        along = np.maximum(0.0, np.maximum(a - places, places - b))
        gap = np.maximum(np.hypot(along, across) - radius, 0.0)
        if b - a > 1.5 * (gap + 0.5 * scale).min():
            todo += [(a, 0.5 * (a + b)), (0.5 * (a + b), b)]
        else:
            done |= {a, b}
    return np.array(sorted(done))


def _volume_quadrature(geometry, n: int, moment: dict | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Points and weights that integrate over a 3D body bounded by planes, cylinders, spheres and cones.

    Every slice z = const is divided at those y where a line along x touches a face or meets an edge. These are roots
    of polynomials of degree two and four, and between them the ends of the lines are smooth functions. Products of two
    polynomials of degree n - 1 are integrated to rounding, exactly if all faces are flat.
    """
    if len(geometry.coord_names) != 3:
        return None
    x, y, z = geometry.coord_symbols
    known = tuple(moment or {})
    faces = []
    for patch in geometry.patches:
        if patch.implicit_eq is None:
            return None
        implicit = sp.expand(patch.implicit_eq)
        if not implicit.is_polynomial(x, y) or implicit.free_symbols - {x, y, z, *known}:
            return None
        if sp.Poly(implicit, x, y).total_degree() > 2:
            return None
        inner = [implicit.coeff(x, k) for k in range(3)]
        faces.append([[c.coeff(y, k) for k in range(3)] for c in inner])
    compiled, given = lambdify((z, *known), faces, modules="numpy"), tuple((moment or {}).values())
    (x0, x1), (y0, y1), (z0, z1) = (geometry.bbox[c] for c in geometry.coord_names)
    extent = max(x1 - x0, y1 - y0, z1 - z0)
    tiny = np.array([_slack(geometry, patch, moment) for patch in geometry.patches])[None, :, None]

    def slices(at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For every z the coefficients of all faces, [z, face, power of x, power of y], and where to divide y."""
        full = [[[np.broadcast_to(np.asarray(v, dtype=float), at.shape) for v in q] for q in f] for f in compiled(at, *given)]
        c = np.moveaxis(np.array(full), -1, 0)
        cuts = [np.full((len(at), 1), y0), np.full((len(at), 1), y1)]
        for k, (c0, c1, c2) in enumerate(np.moveaxis(c, 0, 2)):
            cuts += [_real_roots(c0), _real_roots(c1), _real_roots(_product(c1, c1) - 4 * _product(c2, c0))]
            for d0, d1, d2 in np.moveaxis(c[:, k + 1 :], 0, 2):
                cross = _product(c1, d0) - _product(d1, c0)
                straight = not c2.any() and not d2.any()
                outer = _product(c2, d0) - _product(d2, c0)
                mixed = _product(c2, d1) - _product(d2, c1)
                cuts.append(_real_roots(cross if straight else _product(outer, outer) - _product(mixed, cross)))
        return c, np.sort(np.clip(np.nan_to_num(np.hstack(cuts), nan=y1), y0, y1), axis=1)

    def lines(c: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Along every line of given y: where it meets the faces, which parts are inside, and between which faces.

        The last columns tell which faces keep the whole line outside, as negative numbers.
        """
        c0, c1, c2 = np.moveaxis(np.einsum("lfpk,lk->plf", c, at[:, None] ** np.arange(3)), 0, 0)
        with np.errstate(all="ignore"):
            root, curved = np.sqrt(c1 * c1 - 4 * c2 * c0), np.abs(c2) > 1e-12
            one = np.where(curved, (-c1 - root) / (2 * c2), np.where(np.abs(c1) > 1e-12, -c0 / c1, np.nan))
            two = np.where(curved, (-c1 + root) / (2 * c2), np.nan)
        ends = np.hstack([np.full((len(at), 1), x0), np.full((len(at), 1), x1), one, two])
        ends = np.clip(np.nan_to_num(ends, nan=x1, posinf=x1, neginf=x0), x0, x1)
        order = np.argsort(ends, axis=1, kind="stable")
        ends = np.take_along_axis(ends, order, axis=1)
        middle = 0.5 * (ends[:, 1:] + ends[:, :-1])
        inside = np.diff(ends, axis=1) > 1e-9 * extent
        values = c0[:, :, None] + c1[:, :, None] * middle[:, None, :] + c2[:, :, None] * middle[:, None, :] ** 2
        clear = values <= tiny
        apart = ~(clear & inside[:, None, :]).any(axis=2)
        inside &= clear.all(axis=1)
        names = np.where(inside, order[:, :-1] * 1000 + order[:, 1:], -1)
        return ends, inside, np.hstack([names, np.where(apart, -2 - np.arange(apart.shape[1]), -1)])

    def pattern(at: np.ndarray) -> list[tuple]:
        """Which faces bound the lines of a slice, from its first to its last part, and where there are none."""
        c, cuts = slices(at)
        wide = np.diff(cuts, axis=1) > 1e-7 * extent
        names = lines(np.repeat(c, wide.shape[1], axis=0), (0.5 * (cuts[:, 1:] + cuts[:, :-1])).ravel())[2]
        names = names.reshape(len(at), wide.shape[1], -1)
        found = [[tuple(v[v != -1]) for v in names[k][wide[k]]] for k in range(len(at))]
        return [tuple(v for v, before in zip(row, [None, *row]) if v != before) for row in found]

    samples = np.linspace(z0, z1, 121)[1:-1] + 1e-5 * (z1 - z0)
    found = pattern(samples)
    changes = np.array([k for k, (p, q) in enumerate(zip(found, found[1:])) if p != q], dtype=int)
    left, right, first = samples[changes], samples[changes + 1], [found[k] for k in changes]
    for _ in range(40 if len(changes) else 0):
        middle = 0.5 * (left + right)
        same = np.array([p == q for p, q in zip(pattern(middle), first)])
        left, right = np.where(same, middle, left), np.where(same, right, middle)
    levels = np.concatenate([[z0], 0.5 * (left + right), [z1]])
    g, gw = np.polynomial.legendre.leggauss(n)
    points, weights = [], []
    flat = all(patch.kind == "PLANE" for patch in geometry.patches)

    def climb(low: float, high: float) -> float:
        """How far the ends of the lines move between two levels, as a share of the size of the body."""
        c, cuts = slices(low + (high - low) * _ALONG)
        middle = 0.5 * (cuts[:, 1:] + cuts[:, :-1])
        ends, inside, _ = lines(np.repeat(c, middle.shape[1], axis=0), middle.ravel())
        ends = [np.where(inside, v, np.nan).reshape(*middle.shape, -1).transpose(1, 2, 0) for v in (ends[:, :-1], ends[:, 1:])]
        return max(_spread(cuts.T) / (y1 - y0), _spread(*ends) / (x1 - x0))

    def rule(lo: float, hi: float, share: float) -> tuple[np.ndarray, np.ndarray]:
        """The lengths of the lines are linear functions between flat faces and roots of polynomials between others."""
        return _gauss(lo, hi, n + 2) if flat else _bent(lo, hi, 16 + int(np.ceil(1.6 * n * share)))

    for low, high in zip(levels, levels[1:]):
        at, w = rule(low, high, (high - low) / (z1 - z0) if flat else max((high - low) / (z1 - z0), climb(low, high)))
        c, cuts = slices(at)
        for k in range(len(at)):
            for start, end in zip(cuts[k], cuts[k, 1:]):
                if end - start < 1e-9 * extent:
                    continue
                share = (end - start) / (y1 - y0)
                if not flat and share < 1:
                    ends, inside, _ = lines(np.repeat(c[k : k + 1], len(_ALONG), axis=0), start + (end - start) * _ALONG)
                    ends = [np.where(inside, v, np.nan).T for v in (ends[:, :-1], ends[:, 1:])]
                    share = max(share, _spread(*ends) / (x1 - x0))
                here, wy = rule(start, end, share)
                ends, inside, _ = lines(np.repeat(c[k : k + 1], len(here), axis=0), here)
                line, part = np.nonzero(inside)
                size = ends[line, part + 1] - ends[line, part]
                across = (ends[line, part][:, None] + 0.5 * size[:, None] * (g + 1)).ravel()
                points.append(np.column_stack([across, np.repeat(here[line], n), np.full(len(across), at[k])]))
                weights.append(np.outer(w[k] * wy[line] * 0.5 * size, gw).ravel())
    weights = np.concatenate(weights) if weights else np.zeros(0)
    return (np.vstack(points), weights) if len(weights) else None


def _bent(lo: float, hi: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss points that suit functions with a square root at the ends."""
    angle, w = _gauss(0.0, np.pi, n)
    return 0.5 * (lo + hi) - 0.5 * (hi - lo) * np.cos(angle), w * 0.5 * (hi - lo) * np.sin(angle)


def _product(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Products of polynomials, one per row, lowest power first."""
    out = np.zeros((len(p), p.shape[1] + q.shape[1] - 1))
    for k in range(p.shape[1]):
        out[:, k : k + q.shape[1]] += p[:, k : k + 1] * q
    return out


def _real_roots(p: np.ndarray) -> np.ndarray:
    """Real roots of polynomials, one per row, lowest power first; NaN where there are fewer."""
    size = np.abs(p).max(axis=1)
    used = np.flatnonzero(np.abs(p).max(axis=0) > 1e-13 * max(size.max(), 1e-300))
    degree = used[-1] if len(used) else 0
    out = np.full((len(p), degree), np.nan)
    good = size > 1e-13
    if not degree or not good.any():
        return out
    p = p[good, : degree + 1] / size[good, None]
    lead = np.where(np.abs(p[:, -1]) > 1e-13, p[:, -1], 1e-13)
    companion = np.zeros((len(p), degree, degree))
    companion[:, np.arange(1, degree), np.arange(degree - 1)] = 1.0
    companion[:, :, -1] = -p[:, :-1] / lead[:, None]
    roots = np.linalg.eigvals(companion)
    out[good] = np.where(np.abs(roots.imag) < 1e-6 * (1 + np.abs(roots.real)), roots.real, np.nan)
    return out


def _boundary(s: _Setup, degree: int, more: int = 0) -> list[_Boundary]:
    """Points on the exact boundary for every condition; other points with another value of `more`."""
    if s.parts:
        return [b for p in s.parts for b in _boundary(p, degree, more)]
    n = max(12, 2 * degree + 6 + more)
    out = []
    for eq in s.conditions:
        ref = eq.spec.manifold_ref
        in_geometry = s.geometry.coord_names if ref is not None else ()
        free = [k for k, name in enumerate(s.names) if name in eq.row.free and name not in in_geometry]
        if ref is None and s.geometry and any(s.names[k] in s.geometry.bbox for k in free):
            free = [k for k in free if s.names[k] not in s.geometry.bbox]
            ks = [s.names.index(c) for c in s.geometry.coord_names]
            at = eq.row.fixed.get(s.names[s.clock]) if s.clock is not None else None
            moment = s.moment(float(at[0])) if at else None
            rule, extra = (_area_quadrature, 6) if len(ks) == 2 else (_volume_quadrature, 4)
            sharp = getattr(s, "sharp", False) and len(ks) == 2 and s.clock is None and (s.corners or s.holes)
            area = _graded_area(s, degree, s.finer) if sharp else rule(s.geometry, degree + extra + more, moment)
            if area is None:
                area = _inside_points(s, 12 * n, at=float(at[0]) if at else None)[:, ks]
                area = area, np.full(len(area), 1.0 / len(area))
        else:
            area = None
        sides = s.outline.patches if s.corners and not s.geometry else []
        side = next((p for p in sides if s._holds_on(eq, p)), None)
        if side is not None:  # points that crowd towards the corners
            free = []
        on_box = ref is None and area is None and len(free) > 0
        if on_box and len(free) > 1:
            m = degree + (6 if len(free) == 2 else 3) + more
        else:
            m = n if len(free) < 2 else max(8, int(1.2 * n**0.75))
        grids = [_gauss(s.lo[k], s.hi[k], m) for k in free]
        t = np.column_stack([g.ravel() for g in np.meshgrid(*(g[0] for g in grids), indexing="ij")]) if free else np.zeros((1, 0))
        wt = np.prod(np.meshgrid(*(g[1] for g in grids), indexing="ij"), axis=0).ravel() if free else np.ones(1)
        parts = [(np.zeros((1, 0)), np.zeros((1, 3)), np.ones(1), [])]
        if side is not None:
            x, _, w = _patch_quadrature(s.outline, side, n, poles=s.poles())
            parts = [(x, np.zeros((len(x), 3)), w, [0, 1])]
        elif ref is not None or area is not None:
            ks = [s.names.index(c) for c in s.geometry.coord_names]
            parts = []
            if area is not None:
                parts.append((area[0], np.zeros((len(area[0]), 3)), area[1], ks))
            for patch in s.geometry.resolve_selector(ref.selector) if ref is not None and s.clock is None else []:
                m = n if len(ks) == 2 else max(10, n)
                sharp = getattr(s, "sharp", False) and (len(ks) == 2 or bool(s.edges))
                x, normal, w = _patch_quadrature(s.geometry, patch, m, None, s.poles(), sharp)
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
            modes = None
            if on_box and eq.linear and eq.constant and not eq.spec.whole and not s.holes and not s.layers and not s.onset:
                powers = np.argwhere(total_degree(len(free), degree) <= degree)
                modes = (wt / wt.sum())[:, None] * np.ones(len(powers))
                for j, k in enumerate(free):
                    table = np.polynomial.legendre.legvander((t[:, j] - s.centre[k]) / s.half[k], degree)
                    modes *= (table * np.sqrt(2 * np.arange(degree + 1) + 1))[:, powers[:, j]]
            weight = np.outer(w, wt).ravel()
            if isinstance(s, _Setup) and (size := s.element(eq, full)) is not None:
                weight, modes = weight * size, None
            out.append(_Boundary(eq, full, np.repeat(normal, len(t), axis=0), weight, modes))
    return out


def _residual_points(s: _Setup, degree: int) -> list[_Boundary]:
    """Points and weights for the residual of the equations themselves."""
    x, w = _graded_area(s, degree)
    return [_Boundary(e, x, np.zeros((len(x), 3)), w, inside=True, shared=e.common(x)) for e in s.interior]


def _between_sides(geometry, corner: Corner, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The angles, from the middle of a corner, at which circles of radius r about it meet its two sides."""
    found = []
    for patch in geometry.patches:
        lo, hi = patch.param_ranges[0]

        def away(t: np.ndarray, patch=patch) -> np.ndarray:
            return patch.evaluate(t[:, None])[0] @ np.array([1, 1j]) - corner.at

        for start, end in ((lo, hi), (hi, lo)):
            if abs(away(np.array([start]))[0]) > 1e-6 * r.max():
                continue
            t = start + (end - start) * np.linspace(0.0, 1.0, 400)
            beyond = np.abs(away(t)) > r.max()
            near, far = np.full(len(r), start), np.full(len(r), t[np.argmax(beyond)] if beyond.any() else end)
            for _ in range(50):
                middle = 0.5 * (near + far)
                out = np.abs(away(middle)) > r
                near, far = np.where(out, near, middle), np.where(out, middle, far)
            found.append(np.angle(away(0.5 * (near + far)) * np.conj(corner.turn)))
    sides = [next((a for a in found if a[0] * sign > 0), np.full(len(r), 0.5 * sign * corner.angle)) for sign in (-1, 1)]
    return sides[0], sides[1]


def _graded_area(s: _Setup, degree: int, more: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Points and weights for integrals over a part, for functions that may be infinite in its corners.

    `more` points per ring and piece of a line are for integrals that are a result, and do not only weigh the equations of a fit.

    Around every corner the points lie on
    circles whose radii shrink by halves, so that nothing can hide between them. Around a hole they lie on curves
    that follow its outline, closer together near it. A smooth weight leads over from these to the points for the
    whole part.
    """

    def share(r: np.ndarray) -> np.ndarray:
        """1 near the corner, 0 at distance 1, with six continuous derivatives."""
        v = np.clip((r - 0.2) / 0.8, 0.0, 1.0)
        return np.clip(1 - v**7 * np.polyval([924, -6006, 16380, -24024, 20020, -9009, 1716], v), 0.0, 1.0)

    edge = np.vstack(_closed_loops(s.geometry)) @ np.array([1, 1j])
    corners = list({c.at: c for found in s.corners.values() for c in found}.values())
    near, reaches, holes = [], [], []
    for c in corners:
        turned = (edge - c.at) * np.conj(c.turn)
        own = np.abs(np.abs(np.angle(turned)) - 0.5 * c.angle) < 1e-6  # the two sides that meet in the corner
        reach = 0.9 * np.abs(edge - c.at)[~own & (np.abs(turned) > 1e-9)].min()
        reaches.append(min([reach, *(0.45 * abs(c.at - o.at) for o in corners if o is not c)]))
        near.append((c.at, 0.0, reaches[-1]))
    loops = [loop @ np.array([1, 1j]) for loop in _closed_loops(s.geometry)] if s.holes else []
    outer = max(range(len(loops)), key=lambda k: np.ptp(loops[k].real) + np.ptp(loops[k].imag), default=None)
    for k, loop in enumerate(loops):
        inner = [c for c, _ in s.holes if _inside_loops(np.array([[c.real, c.imag]]), [loop.view(float).reshape(-1, 2)], 0.0)[0]]
        if k == outer or len(inner) != 1:
            continue
        ray, start = _star(loop, inner[0])
        if start is None:
            continue
        others = [abs(e - inner[0]) for j, o in enumerate(loops) if j != k for e in o] + [abs(c.at - inner[0]) for c in corners]
        reach = 0.9 * min(others)
        if reach >= 1.05 * start.max():
            holes.append((inner[0], ray, start, reach))
            near.append((inner[0], float(start.max()), float(reach - start.max())))
    x, w = _area_quadrature(s.geometry, int(1.4 * degree) + 16, near=near, least=9 + more)
    z = x @ np.array([1, 1j])
    points, weights = [], []
    for c, reach in zip(corners, reaches):
        w = w * (1 - share(np.abs(z - c.at) / reach))
        keep = w > 0
        z, w = z[keep], w[keep]
        v, wv = _gauss(-1.0, 1.0, 14 + degree // 2)
        for k in range(14):
            # A result is integrable up to the corner. The remainder of an equation may not be, and a fit leaves out the rest.
            inner = 0.0 if more and k == 13 else reach * 2.0 ** -(k + 1)
            r, wr = _gauss(inner, reach * 2.0**-k, (16 if k == 0 else 10 if k < 3 else 6) + more)
            wr = wr * share(r / reach)
            low, high = _between_sides(s.geometry, c, r) if c.curved else (-0.5 * c.angle, 0.5 * c.angle)
            middle, half = 0.5 * (low + high) * np.ones(len(r)), 0.5 * (high - low) * np.ones(len(r))
            points.append((c.at + (r * c.turn)[:, None] * np.exp(1j * (middle[:, None] + np.outer(half, v)))).ravel())
            weights.append(np.outer(wr * r * half, wv).ravel())
    for centre, ray, start, reach in holes:
        gap = (np.abs(z - centre) - np.interp(np.angle(z - centre), ray, start, period=2 * np.pi)) / (reach - start.min())
        w = w * (1 - share(gap))
        keep = w > 0
        z, w = z[keep], w[keep]
        angle = 2 * np.pi * (np.arange(4 * degree + 40) + 0.5) / (4 * degree + 40)
        base = np.interp(angle, ray, start, period=2 * np.pi)
        ends = np.append(0.0, 2.0 ** -np.arange(6.0, -1.0, -1.0))
        for lo, hi in zip(ends[:-1], ends[1:]):
            v, wv = _gauss(lo, hi, 10 + degree // 4)
            r = base + np.outer(v, np.full(len(angle), reach - start.min()))
            points.append((centre + r * np.exp(1j * angle)).ravel())
            weights.append(((wv * share(v))[:, None] * (reach - start.min()) * r * (2 * np.pi / len(angle))).ravel())
    z, w = np.concatenate([z, *points]), np.concatenate([w, *weights])
    return np.column_stack([z.real, z.imag]), w


def _star(loop: np.ndarray, centre: complex) -> tuple[np.ndarray, np.ndarray | None]:
    """Angles and distances of a closed curve seen from a point, if every ray from there meets the curve once."""
    w = loop[:-1] - centre
    angle = np.unwrap(np.angle(w))
    if angle[-1] < angle[0]:
        w, angle = w[::-1], angle[::-1]
    if np.any(np.diff(angle) <= 0) or abs(angle[-1] - angle[0]) > 2 * np.pi:
        return angle, None
    return angle, np.abs(w)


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


def place_probes(s: _Setup) -> None:
    """Choose the points at which two results are compared: some inside the domain, and more on its edges.

    They only serve to measure errors. A polynomial is farthest from the solution on the edges and in the corners, within
    a distance like 1 / degree^2 of them, where points spread evenly over the inside would hardly ever lie.
    """
    s.probes, s.rim = {}, {}
    for p in s.parts or [s]:
        inside, rim = _inside_points(p, 400), _edge_points(p, 600)
        s.probes |= dict.fromkeys(p.fields, inside)
        s.rim |= dict.fromkeys(p.fields, rim)


def _edge_points(s: _Setup, n: int) -> np.ndarray:
    """Points on the faces of the domain, closer together towards its corners, and the corners themselves."""
    rng, dims = np.random.default_rng(11), len(s.names)
    near = NEAR  # functions of the distance to a corner may also have a logarithm of zero there

    def crowded(count: int, k: int) -> np.ndarray:
        share = rng.random(count)
        share[::2] = np.sin(0.5 * np.pi * share[::2]) ** 2
        share = np.clip(share[rng.permutation(count)], near, 1 - near)
        return s.lo[k] + (s.hi[k] - s.lo[k]) * share

    x = np.column_stack([crowded(n, k) for k in range(dims)])
    ends = s.lo + (s.hi - s.lo) * near, s.hi - (s.hi - s.lo) * near
    if not s.geometry:
        faces = np.arange(n) % (2 * dims)
        for k in range(dims):
            x[faces == 2 * k, k], x[faces == 2 * k + 1, k] = ends[0][k], ends[1][k]
        corners = np.array(np.meshgrid(*zip(*ends))).reshape(dims, -1).T
        return np.vstack([x, corners])
    ks = [s.names.index(c) for c in s.geometry.coord_names]
    times = [None] if s.clock is None else np.linspace(s.lo[s.clock], s.hi[s.clock], 5)
    found = []
    for t in times:
        moment, usual, corners = s.moment(t), [], []
        for patch in s.geometry.patches:
            for curve in [patch] if len(patch.param_ranges) == 1 else patch.outline:
                (lo, hi), count = curve.param_ranges[0], 24
                share = np.clip(np.sin(0.5 * np.pi * np.arange(count) / (count - 1)) ** 2, near, 1 - near)
                on = curve.evaluate((lo + (hi - lo) * share)[:, None], moment)[0]
                on = on if curve is patch else patch.evaluate(on, moment)[0]
                corners.append(on[[0, -1]])
                usual.append(on[1:-1])
            if len(patch.param_ranges) == 2:
                usual.append(_patch_quadrature(s.geometry, patch, 8, moment)[0])
        usual, corners = np.vstack(usual), np.vstack([*corners, np.zeros((0, len(ks)))])
        usual, corners = (v[rng.permutation(len(v))[: size // len(times)]] for v, size in ((usual, n), (corners, 100)))
        here = np.vstack([usual, corners])
        out = x[rng.integers(0, n, len(here))]
        out[:, ks] = here
        if s.clock is not None:
            out[:, s.clock] = t
        for k in set(range(dims)) - {*ks, s.clock}:  # every second point at an end of the other coordinates
            out[::4, k], out[2::4, k] = ends[0][k], ends[1][k]
        found.append(out[np.all(np.isfinite(here), axis=1)])
    return np.vstack(found)

def _condition_rows(
    b: _Boundary, a: _Ansatz, extra: Laurent | Layers, c: np.ndarray, q: np.ndarray, normalise: bool = True, fields=None
):
    """Linearised condition at the quadrature points: matrices for both parts, and -F. Other `fields` count as known."""
    return _linearised(b, a, extra, c, q, normalise, fields)[:3]


def _linearised(b: _Boundary, a: _Ansatz, extra, c, q, normalise: bool = True, fields=None, about: _Fit | None = None):
    """The same and the linear part of the condition for the present solution, which c and q or `about` describe."""
    s = a.s
    tick()

    def unit(j: Jet) -> float:
        """Size of the domain to the power of the derivative; the sides of a box can differ by orders of magnitude."""
        if s.parts or s.geometry is not None:
            return np.min(s.half) ** sum(j.orders)
        return np.prod(s.half ** np.array(a.full_orders(j)))

    jets = list(b.eq.jets.values())
    columns = a.columns(jets) if s.parts else slice(None)  # a condition names few of many parts
    if b.basis is None or b.basis[0] is not a:  # the same for every step of Newton's method
        mats = [a.jet_matrix(j, b.x, columns) if s.parts else a.jet_matrix(j, b.x) for j in jets]
        b.basis = a, mats, [extra.matrix(j, b.x) for j in jets] if extra.n else []
    _, mats, more = b.basis
    values = [m @ c[columns] for m in mats]
    if extra.n:
        values = [v + m @ q for v, m in zip(values, more)]
    if about is not None:
        values = [about.ansatz.jet_matrix(j, b.x) @ about.c + about.extra.matrix(j, b.x) @ about.q for j in jets]
    values = [np.full(len(b.x), s.eigenvalue) if j.field in s.eigen else v for j, v in zip(jets, values)]
    f, partials = b.eq.at(b.x, b.normals, values)
    if b.shared is not None:
        f, partials = f / b.shared, [g / b.shared for g in partials]
    if not (np.all(np.isfinite(f)) and all(np.all(np.isfinite(g)) for g in partials)):
        raise SolveFailure(f"The condition {b.eq.spec.raw_text!r} cannot be evaluated.")
    scale = 1.0
    if normalise:
        weights: dict[str, float] = {}
        for g, j in zip(partials, jets):
            # In a corner the factors of the lower derivatives may be infinite; the leading ones set the scale.
            if (fields is None or j.field in fields) and not (b.inside and sum(j.orders) < b.eq.order):
                weights[j.field] = weights.get(j.field, 0.0) + np.max(np.abs(g)) / unit(j)
        scale = sum(weights.values())
        b.weights = {n: float(w / scale) for n, w in weights.items()} if scale else {}
    main = sum(g[:, None] * m for g, m, j in zip(partials, mats, jets) if fields is None or j.field in fields)
    side = np.zeros((len(f), extra.n))
    for g, m, j in zip(partials, more, jets):
        if fields is None or j.field in fields:
            side += g[:, None] * m
    tangent = sum(g * v for g, v, j in zip(partials, values, jets) if fields is None or j.field in fields)
    if s.parts:
        full = np.zeros((len(f), a.n))
        full[:, columns] = main
        main = full
    return main / scale, side / scale, -f / scale, tangent / scale


# ----------------------------------------------------------------------------------- driver


@dataclass
class _Fit:
    ansatz: _Ansatz
    extra: Laurent | Layers
    c: np.ndarray
    q: np.ndarray
    boundary: float
    defect: float
    parameters: int
    nullity: int
    iterations: int
    principle: str = "least squares"
    mismatch: float = 0.0  # error of the conditions on slopes, relative to the slopes and terms in them
    rest: dict[str, float] = dataclasses.field(default_factory=dict)  # mean square of what the equations of an unknown leave
    unsure: dict[str, float] = dataclasses.field(default_factory=dict)  # what the remaining violations may do to each unknown
    broken: list[tuple[float, dict[str, float]]] = dataclasses.field(default_factory=list)  # see `violated`
    missed: dict[str, float] = dataclasses.field(default_factory=dict)  # traces of given terms beyond this degree
    before: _Fit | None = None  # the fit of the last lower degree with the same kind of functions

    def earlier(self, model: ModelSpec, problem) -> list[PolynomialResult]:
        """The fits before this one as results."""
        out, fit = [], self.before
        while fit is not None and len(out) < 2:
            out.append(PolynomialResult(model, problem, "", fit.evaluate, {}, fit=fit, size=float(fit.ansatz.degree)))
            fit = fit.before
        return out

    def at_probes(self) -> dict[str, np.ndarray]:
        s = self.ansatz.s
        return {n: self.values(n, s.compared(n)) for n in s.fields}

    def breaks(self, b: _Boundary, worst: float) -> None:
        """Remember that a condition is off by `worst`, and for which unknowns that counts: those it determines."""
        self.boundary = max(self.boundary, worst)
        s = self.ansatz.s
        own = next((k.fields for k in s.blocks if any(b.eq is e for e in k.conditions)), set(s.fields))
        self.broken.append((worst, {n: w for n, w in b.weights.items() if n in own} or b.weights))

    def misses(self, s: _Setup, degree: int) -> None:
        """Remember what the given terms do to the unknowns that no polynomial of this degree can follow."""
        for p in s.parts or [s]:
            for e in p.interior:
                for n, v in e.unseen(p, degree).items():
                    self.missed[n] = max(v, self.missed.get(n, 0.0))

    def violated(self, sizes: dict[str, float]) -> dict[str, float]:
        """The largest error of a condition for every unknown, relative to the size of the unknowns in it.

        With the size of all unknowns, a temperature of 1000 K would hide what is wrong with a displacement of 1 mm.
        """
        out = dict.fromkeys(sizes, 0.0)
        for worst, weights in self.broken:
            size = sum(w * sizes[n] for n, w in weights.items() if n in sizes) or 1.0
            for n in weights.keys() & out.keys():
                out[n] = max(out[n], worst / size)
        return {n: max(v, self.missed.get(n, 0.0) / (sizes[n] or 1.0)) for n, v in out.items()}

    def values(self, name: str, x: np.ndarray) -> np.ndarray:
        axes = self.ansatz.s.space.field_axes(name)
        return self.derivative(Jet(name, (0,) * len(axes), axes), x)

    def derivative(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        out = np.empty(len(x))
        for start in range(0, len(x), 5000):
            part = x[start : start + 5000]
            value = self.ansatz.jet_matrix(jet, part) @ self.c
            if self.extra.n:
                value = value + self.extra.matrix(jet, part) @ self.q
            out[start : start + 5000] = value
        return out

    def evaluate(self, points: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Values at points; with several parts, NaN outside the part on which an unknown lives."""
        s = self.ansatz.s
        size = max((np.size(v) for v in points.values()), default=1)
        x = np.column_stack([np.broadcast_to(np.asarray(points[n], dtype=float), (size,)) for n in s.names])
        out = {n: self.values(n, x) for n in s.fields}
        for p in s.parts:
            outside = _outside(p, x)
            for n in p.fields:
                out[n][outside] = np.nan
        return out

    def to_sympy(self) -> dict[str, sp.Expr]:
        a, s = self.ansatz, self.ansatz.s
        if s.parts:
            out = {}
            joint = isinstance(self.extra, edges.Edges)  # one set of functions for all parts
            others = [(self.extra, slice(None))] * len(a.parts) if joint else zip(self.extra.parts, self.extra.ranges)
            for p, own, (e, more) in zip(a.parts, a.ranges, others):
                out |= _Fit(p, e, self.c[own], self.q[more], 0, 0, 0, 0, 1).to_sympy()
            return out
        xi = [(x - sp.Float(c)) / sp.Float(h) if c else x / sp.Float(h) for x, c, h in zip(s.symbols, s.centre, s.half)]
        out = {}
        for n in s.fields:
            if isinstance(a, energy.Line):
                own = a.powers(self.c[a.members(n)], 30 + a.degree // 2)
                exactly = (s.symbols[0] - sp.Rational(float(s.centre[0]))) / sp.Rational(float(s.half[0]))
                out[n] = sp.Add(*[v * exactly**k for k, v in enumerate(own) if v])
                continue
            own = a.to_powers(self.c) if isinstance(a, energy._InLegendre) else self.c
            terms = [
                sp.Float(own[k]) * sp.prod([v ** int(e) for v, e in zip(xi, a.exps[k])])
                for k in a.members(n)
                if own[k] != 0
            ]
            if self.extra.n:
                terms += self.extra.to_sympy(n, self.q)
            out[n] = sp.Add(*terms)
        return out


def _outside(p: _Setup, x: np.ndarray) -> np.ndarray:
    """Which points lie outside a part. Its outline is tested as a polygon, so points on an arc may be just outside of it."""
    near = 2e-4 * max(hi - lo for lo, hi in p.geometry.bbox.values())
    return ~p.geometry.contains_points(x[:, [p.names.index(c) for c in p.geometry.coord_names]], tol=near)


def _initial_coefficients(a: _Ansatz, cfg: TaylorConfig) -> np.ndarray:
    """Taylor coefficients of the start values, for nonlinear problems."""
    c, s = np.zeros(a.n), a.s
    if s.parts:
        return np.concatenate([_initial_coefficients(p, cfg) for p in a.parts])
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


def _from_start(s: _Setup, fit: _Fit, cfg: TaylorConfig, deadline: float) -> _Fit | None:
    """Another solution of the same degree that is closer to the start values of the user, if they lead to one.

    A very low degree may be unable to follow the solution that the start values describe. It then slips to another one,
    such as a fluid at rest, and all higher degrees would stay with it.
    """
    given = [f for f in s.fields if s.model.fields[f].start is not None]
    if s.linear or s.parts or not given:
        return None
    try:
        other = _fit(s, fit.ansatz.degree, cfg, None, deadline)
    except (SolveFailure, Stopped):
        return None
    here, there = fit.at_probes(), other.at_probes()
    if max(relative_change(here, there, s.same).values()) < 0.1:
        return None
    return other if _far_from_start(s, given, there) < _far_from_start(s, given, here) else None


def _far_from_start(s: _Setup, names: list[str], values: dict[str, np.ndarray]) -> float:
    """Mean squares of the difference between values at the points of `compared` and the start values, added up."""
    out = 0.0
    for f in names:
        start = lambdify(s.symbols, sp.sympify(s.model.fields[f].start), modules="numpy")
        wanted = np.broadcast_to(np.asarray(start(*s.compared(f).T), dtype=float), values[f].shape)
        out += float(np.mean((values[f] - wanted) ** 2) / max(np.mean(wanted**2), 1e-300))
    return out


def _least_squares(matrix: np.ndarray, rhs: np.ndarray) -> tuple[np.ndarray, int]:
    """Smallest minimiser of |matrix x - rhs| and the numerical rank, by orthogonal factorisations."""
    if len(matrix) > 1.3 * matrix.shape[1]:  # most of the work is then done by the fastest factorisation
        reduced = sla.qr(np.column_stack([matrix, rhs]), mode="r", check_finite=False, overwrite_a=True)[0][: matrix.shape[1] + 1]
        matrix, rhs = reduced[:, :-1], reduced[:, -1]
        square = np.triu(matrix[:-1])  # the last row holds only what remains of the right side
        # A triangle is its own LU factorisation with L = 1. The routine for triangles is missing in older SciPy versions.
        if len(square) == matrix.shape[1] and sla.lapack.dgecon(square, np.linalg.norm(square, 1))[0] > 1e-8:
            return sla.solve_triangular(square, rhs[:-1], check_finite=False), matrix.shape[1]
    solution, _, rank, _ = sla.lstsq(matrix, rhs, cond=CUT, lapack_driver="gelsy", check_finite=False)
    return solution, int(rank)


def _of_one_part(relations: _Relations, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The relations of the unknowns of one part, as no more rows than it has coefficients. No relation joins two parts."""
    own = relations.matrix[:, columns]
    which = np.flatnonzero(np.diff(own.indptr))
    rows = np.column_stack([own[which].toarray(), relations.rhs[which]])
    if len(rows) > len(columns) + 1:
        rows = sla.qr(rows, mode="r", check_finite=False, overwrite_a=True)[0][: len(columns) + 1]
    out = np.zeros((len(rows), relations.matrix.shape[1]))
    out[:, columns] = rows[:, :-1]
    return out, rows[:, -1]


def _lowered(a: _Ansatz, c: np.ndarray, block: _Block) -> np.ndarray:
    """Replace known unknowns by their best approximations of the degree that the equations of the block can match.

    The second derivatives of a displacement of degree n, for example, match a temperature gradient only if the
    temperature has the degree n - 1.
    """
    s, drop = a.s, {}
    if s.parts:
        return np.concatenate([_lowered(p, c[place], block.within(p.s)) for p, place in zip(a.parts, a.ranges)])
    for e in block.interior:
        order = max(a.full_orders(j) @ s.cost for j in e.jets.values() if j.field in block.fields)
        for j in e.jets.values():
            if j.field not in block.fields and j.field not in s.eigen:
                drop[j.field] = max(drop.get(j.field, 0), order - a.full_orders(j) @ s.cost)
    out = c.copy()
    for name, k in drop.items():
        rows = a.members(name)
        if k <= 0 or s.model.fields[name].domain_args != tuple(s.names):
            continue
        powers = a.exps[rows]
        inside = total_degree(len(s.names), a.degree) <= a.degree
        place = np.full(inside.shape, -1)
        count = np.count_nonzero(inside)  # more than the unknown has if a power of one coordinate counts twice
        place[inside] = np.arange(count)
        spread = sparse.csr_matrix((np.ones(len(rows)), (place[tuple(powers.T)], np.arange(len(rows)))), shape=(count, len(rows)))
        for change in _to_legendre(len(s.names), a.degree):
            spread = change @ spread
        spread = spread.toarray()
        if s.on_part:
            spread = s.part_weight(a.degree) @ spread
        low = powers @ s.cost <= a.degree - k
        out[rows] = 0.0
        out[rows[low]] = _least_squares(spread[:, low], spread @ c[rows])[0]
    return out


def _project_block(s: _Setup, a: _Ansatz, extra, boundary: list, c, q, cfg: TaylorConfig, deadline: float):
    """Galerkin's method for equations whose corner functions solve only the leading terms, such as Navier-Stokes.

    All combinations of polynomials and corner functions that satisfy the conditions form the space of solutions, and
    the residual of the equation is orthogonal to that space. Newton's method solves the nonlinear system.
    """
    rows = [_condition_rows(b, a, extra, np.zeros(a.n), np.zeros(extra.n)) for b in boundary]
    matrix = np.vstack([b.project(np.hstack([main, side])) for b, (main, side, _) in zip(boundary, rows)])
    given = np.concatenate([b.project(f) for b, (_, _, f) in zip(boundary, rows)])
    size = np.linalg.norm(matrix, axis=0)
    size[size == 0] = 1.0
    reduced = sla.qr(np.column_stack([matrix / size, given]), mode="r", check_finite=False)[0][: matrix.shape[1] + 1]
    given = reduced[:, -1]
    tick()
    left, values, right = energy.svd(reduced[:, :-1], full_matrices=True)
    tick()
    rank = int(np.count_nonzero(values > ADMITTED * values[0]))
    base = right[:rank].T @ ((left[:, :rank].T @ given) / values[:rank]) / size
    space = right[rank:].T / size[:, None]
    sources = []  # for every equation: its points, the functions of its part and their places among all
    for k, part in enumerate(s.parts or [s]):
        own = (a.parts[k], extra.parts[k]) if s.parts else (a, extra)
        where = np.r_[a.ranges[k], a.n + np.r_[extra.ranges[k]]] if s.parts else np.arange(a.n + extra.n)
        sources += [(b, *own, where.astype(int)) for b in _residual_points(part, a.degree)]
    weights = [b.w / sum(o[0].w.sum() for o in sources) for b, *_ in sources]

    def chunks(source: tuple, jet: Jet, basis: np.ndarray) -> Iterator[np.ndarray]:
        """The derivative of every combination of functions at the points, not all at once to save memory."""
        b, powers, more, where = source
        for first in range(0, len(b.x), 3000):
            tick()
            x = b.x[first : first + 3000]
            yield np.hstack([powers.jet_matrix(jet, x), more.matrix(jet, x)]) @ basis[where]

    # Functions of the space, orthonormal over the part; what remains of size zero is rounding.
    shapes = []
    for b, *_ in sources:
        name = next(j.field for j in b.eq.jets.values() if sum(j.orders) == b.eq.order)
        shapes.append(Jet(name, (0, 0), s.space.field_axes(name)))
    reduced = np.zeros((0, space.shape[1]))
    for source, jet, w in zip(sources, shapes, weights):
        for k, m in enumerate(chunks(source, jet, space)):
            m = np.sqrt(w[3000 * k : 3000 * k + len(m)])[:, None] * m
            reduced = sla.qr(np.vstack([reduced, m]), mode="r", check_finite=False, overwrite_a=True)[0][: space.shape[1]]
    _, sizes, v = energy.svd(reduced, full_matrices=False)
    good = sizes > 1e-8 * sizes[0]
    space = space @ (v[good].T / sizes[good])
    n = space.shape[1]
    x = np.concatenate([c, q])
    known = np.any(x)
    both = np.column_stack([space, base, x])
    tests, y = [], np.zeros(n)
    for source, jet, w in zip(sources, shapes, weights):
        m = np.vstack(list(chunks(source, jet, both)))
        tests.append((w[:, None] * m[:, :n]).T)
        y += tests[-1] @ (m[:, n + 1] - m[:, n]) if known else 0.0
    tables = [[np.vstack(list(chunks(o, j, both[:, : n + 1]))) for j in o[0].eq.jets.values()] for o in sources]

    def linearised(y: np.ndarray | None) -> list[tuple]:
        """For every equation the values of the derivatives, minus the residual and its derivatives for each."""
        out = []
        for (b, *_), table in zip(sources, tables):
            values = [m[:, n] + m[:, :n] @ y if y is not None else np.zeros(len(m)) for m in table]
            f, partials = b.eq.at(b.x, b.normals, values)
            if not (np.all(np.isfinite(f)) and all(np.all(np.isfinite(g)) for g in partials)):
                raise SolveFailure(f"The equation {b.eq.spec.raw_text!r} cannot be evaluated.")
            out.append((values, -f, partials))
        return out

    def matrix_of(k: int, partials: list) -> np.ndarray:
        return sum((tests[k] * g) @ m[:, :n] for g, m in zip(partials, tables[k]) if np.any(g))

    if s.parts:
        factors = _balancing([matrix_of(k, now[2]) for k, now in enumerate(linearised(None))])
        tests = [m * f for m, f in zip(tests, factors)]
    change, iteration, shorter, last, step = np.inf, 0, 0, None, np.zeros(n)
    # Without a start, the nonlinear terms come in step by step, which amounts to raising the Reynolds number.
    shares, rest = [1.0], []
    if not known and not s.linear:
        shares, rest = [0.1, 0.3, 0.6, 1.0], linearised(None)
    while True:
        tick()
        residual, whole = np.zeros(n), np.zeros((n, n))
        present, share = linearised(y), shares[0]
        for k, (values, f, _) in enumerate(present):
            if share < 1.0:
                _, start, slopes = rest[k]
                f = share * f + (1 - share) * (start - sum(g * v for g, v in zip(slopes, values)))
            residual += tests[k] @ f
        now = float(np.linalg.norm(residual))
        if last is not None and not now < 4 * last and shorter < 8:
            shorter += 1
            y = y - step / 2**shorter
            continue
        if len(shares) > 1 and change < 1e-2:
            shares, change, last = shares[1:], np.inf, None
            continue
        if change < max(1e-10, 1e-3 * cfg.tol):
            break
        last, shorter, iteration = now, 0, iteration + 1
        if iteration > 24:
            raise SolveFailure("the Newton iteration for the coefficients did not converge")
        for k, (_, _, partials) in enumerate(present):
            if share < 1.0:
                partials = [share * g + (1 - share) * g0 for g, g0 in zip(partials, rest[k][2])]
            whole += matrix_of(k, partials)
        step = sla.solve(whole, residual, check_finite=False)
        y = y + step
        change = float(np.linalg.norm(step) / max(np.linalg.norm(y), 1e-300))
    x = base + space @ y
    return x[: a.n], x[a.n :], n, 0, iteration, 0.0


def _balancing(blocks: list[np.ndarray]) -> np.ndarray:
    """Factors for the equations of several parts with which the sum of their matrices is as symmetric as possible.

    What flows out of one part flows into the next. In the work of all parts together these terms cancel if every
    equation has the right factor, such as the conductivity of its part, by which the user may have divided it.
    """
    size = np.array([np.linalg.norm(m) for m in blocks])
    skew = [(m - m.T) / n for m, n in zip(blocks, size)]
    gram = np.array([[np.vdot(p, q) for q in skew] for p in skew])
    values, vectors = np.linalg.eigh(gram)
    free = vectors[:, values <= max(10 * values[0], 1e-14)]
    factors = free @ (free.T @ np.array([np.sign(np.trace(m)) for m in blocks]))
    return factors / size / np.abs(factors / size).max()


class _Reduced:
    """A linear condition of which only the few rows are left that differ from zero."""

    def __init__(self, main: np.ndarray, f: np.ndarray) -> None:
        self.rows = main, np.zeros((len(f), 0)), f, 0.0

    def project(self, rows: np.ndarray) -> np.ndarray:
        return rows


def _solve_block(
    s: _Setup,
    a: _Ansatz,
    extra,
    block: _Block,
    boundary: list,
    c,
    q,
    cfg: TaylorConfig,
    deadline: float,
    about=None,
    unsure=None,
    patience: int = 40,
):
    """Coefficients of the unknowns of one block, by Newton's method; one step if the equations are linear in them.

    Functions for holes and corners overlap with the polynomials, so that large coefficients cancel and different ones
    give the same function. Every step then yields the smallest coefficients of the whole solution instead of a
    correction: corrections would add up their rounding errors. For the same reason the first step starts from the
    values of the solution of lower degree, `about`, and not from its coefficients.
    """
    own = np.flatnonzero(np.isin(a.owner, [s.fields.index(n) for n in block.fields]))
    n = len(own)
    weight = a.exps.sum(axis=1)[own]
    axes = {} if block.linear else {f: s.space.field_axes(f) for f in s.fields if f in block.fields}
    shown = [Jet(f, (0,) * len(x), x) for f, x in axes.items()]
    probes = [(a.jet_matrix(j, s.probes[j.field]), extra.matrix(j, s.probes[j.field])) for j in shown]
    norm = misfit = least = None
    dc, dq, shorter, idle = np.zeros(a.n), np.zeros(extra.n), 0, 0
    before = dc, dq
    iteration = 0
    # Linear conditions do not change during Newton's method, so their equations are reduced only once.
    fixed = None
    whole = _coefficient_equations(a, np.zeros(a.n), block) if extra.n and not block.linear else None
    if not block.linear and not extra.n:
        rest = c.copy()
        rest[own] = 0.0
        ready = [b for b in boundary if block.is_linear(b.eq)]
        boundary = [b for b in boundary if not block.is_linear(b.eq)]
        parts = []
        for b in ready:
            main, _, f = _condition_rows(b, a, extra, rest, q, fields=block.fields)
            main, f = b.project(main[:, own]), b.project(f)
            if s.parts:  # as below
                b.basis = None
                main, f = energy.fewer(main, f)
            parts.append(np.column_stack([main, f]))
        if parts:
            fixed = np.vstack(parts)
            if len(fixed) > n + 1:
                fixed = sla.qr(fixed, mode="r", check_finite=False, overwrite_a=True)[0][: n + 1]
    if s.parts and block.linear and not extra.n:  # every condition becomes a few rows at once, or they fill the memory
        ready, boundary = boundary, []
        for b in ready:
            main, _, f = _condition_rows(b, a, extra, c, q, fields=block.fields)
            b.basis = None
            boundary.append(_Reduced(*energy.fewer(b.project(main), b.project(f))))
    while True:
        iteration += 1
        if iteration > patience:
            raise SolveFailure("the Newton iteration for the coefficients did not converge")
        tick()
        if whole:  # functions for holes and corners exist only for equations that are linear inside
            hard, soft = whole[0], _Relations(whole[1].matrix, whole[1].rhs - whole[1].matrix @ c)
        else:
            try:
                hard, soft = _coefficient_equations(a, _lowered(a, c, block) if block.homogeneous else c, block)
            except OverflowError:  # exp of a value far away from any solution
                raise SolveFailure("the Newton iteration for the coefficients diverged") from None
        if n < a.n:
            hard, soft = _Relations(hard.matrix[:, own], hard.rhs), _Relations(soft.matrix[:, own], soft.rhs)
        try:
            rows = [
                b.rows if isinstance(b, _Reduced) else _linearised(b, a, extra, c, q, fields=block.fields, about=about)
                for b in boundary
            ]
        except SolveFailure:  # outside the range of a function such as log
            if misfit is None or shorter >= 6:
                raise
            shorter += 1
            c, q = c - dc / 2**shorter, q - dq / 2**shorter
            continue
        now = sum(np.sum(b.project(f) ** 2) for b, (_, _, f, _) in zip(boundary, rows)) + np.sum(soft.rhs**2)
        if fixed is not None:
            now += np.sum((fixed[:, -1] - fixed[:, :-1] @ c[own]) ** 2)
        now = float(np.sqrt(now))
        if misfit is not None and not now < 1.5 * misfit and shorter < 6:  # the last step was too long
            shorter += 1
            c, q = c - dc / 2**shorter, q - dq / 2**shorter
            continue
        idle = idle + 1 if least is not None and now > 0.98 * least else 0
        least = now if least is None else min(now, least)
        misfit, shorter = now, 0
        if whole:  # the equations for the whole solution instead of its correction
            soft = whole[1]
            rows = [(main, side, f + tangent, 0.0) for main, side, f, tangent in rows]
        c0, z, defect = _general_solution(hard, weight)
        tick()
        blocks, rhs = [], []
        noise = np.zeros(z.shape[1] + extra.n)  # size that rounding alone can give a column
        for b, (main, side, f, _) in zip(boundary, rows):
            main = main[:, own]
            largest = np.abs(np.hstack([main, side])).max(axis=0, initial=0.0)
            noise = np.maximum(noise, np.concatenate([largest[:n] @ np.abs(z), largest[n:]]))
            main = b.project(main)
            blocks.append(np.hstack([main @ z, b.project(side)]))
            rhs.append(b.project(f) - main @ c0)
        if fixed is not None:
            blocks.append(fixed[:, :-1] @ z if len(hard.rhs) else fixed[:, :-1])  # without relations z changes nothing
            rhs.append(fixed[:, -1] - fixed[:, :-1] @ (c[own] + c0))
        if len(soft.rhs) and s.parts and not len(hard.rhs) and not extra.n:
            for part in a.ranges:
                main, f = _of_one_part(soft, np.flatnonzero((own >= part.start) & (own < part.stop)))
                blocks.append(main)
                rhs.append(f)
        elif len(soft.rhs):
            inner = soft.matrix @ z if len(hard.rhs) else soft.matrix.toarray()
            blocks.append(np.hstack([inner, np.zeros((len(soft.rhs), extra.n))]))
            rhs.append(soft.rhs - soft.matrix @ c0)
        matrix, target = np.vstack(blocks), np.concatenate(rhs)
        size = np.linalg.norm(matrix, axis=0)
        used = size > 1e-14 * np.maximum(noise, 1e-300)
        tick()
        step = np.zeros(matrix.shape[1])
        solution, rank = _least_squares(matrix[:, used] / size[used], target)
        step[used] = solution / size[used]
        dc, dq = np.zeros(a.n), step[z.shape[1] :]
        dc[own] = c0 + z @ step[: z.shape[1]]
        if whole:
            dc, dq = dc - c, dq - q
        turn, length = float(dc @ before[0] + dq @ before[1]), np.linalg.norm([*before[0], *before[1]])
        if turn < -0.5 * length**2 and np.linalg.norm([*dc, *dq]) < 1.5 * length:
            dc, dq = 0.5 * dc, 0.5 * dq  # the steps go to and fro across the best place
        before = dc, dq
        c, q = c + dc, q + dq
        if about is not None:  # the step led from another set of functions to this one, so it has no length
            about = misfit = least = None
            continue
        if block.linear:
            break
        if not np.all(np.isfinite(c)) or np.max(np.abs(c), initial=0.0) > 1e12 * max(1.0, abs(cfg.guess)):
            raise SolveFailure("the Newton iteration for the coefficients diverged")
        change = max(np.max(np.abs(p @ dc + e @ dq)) / max(np.max(np.abs(p @ c + e @ q)), 1e-300) for p, e in probes)
        if change < max(1e-11, 1e-3 * cfg.tol) or (norm is not None and change < 1e-6 and change > 0.3 * norm):
            break
        # The least residual of this degree is reached, and steps of the size of the rounding errors remain. How large
        # they are differs between machines; the comparison of two degrees shows what they cost.
        if idle >= 5 and change < (0.05 if s.pointwise else 1e-4) or idle >= 2 and change < 0.1 * cfg.tol:
            break
        norm = change
    if unsure is not None and np.count_nonzero(used) <= 3000:
        tick()
        rest = float(np.linalg.norm(matrix @ step - target))
        show, plain = {}, used[: z.shape[1]]
        for f in s.fields:
            if f in block.fields:
                axes = s.space.field_axes(f)
                # Not on the edges: what is squeezed into a corner violates next to nothing and could have any size there.
                jet, x = Jet(f, (0,) * len(axes), axes), s.probes[f]
                show[f] = (a.jet_matrix(jet, x)[:, own] @ z)[:, plain] / size[: len(plain)][plain]
        # Functions of holes and corners overlap: some sums of them hardly show at any point of the conditions.
        found = _consequences(matrix[:, : len(plain)][:, plain] / size[: len(plain)][plain], show, rest)
        unsure |= {k: (v, rest) for k, v in found.items()}
    return c, q, matrix.shape[1], int(matrix.shape[1] - rank), iteration, defect


def _consequences(matrix: np.ndarray, show: dict[str, np.ndarray], rest: float) -> dict[str, float]:
    """How far the unknowns may be off if the equations and conditions are violated by `rest`, their mean square.

    Of all functions of this degree the one is sought that is largest for what it violates. A layer that the polynomials
    cannot follow, or a front that hardly any condition holds in its place, leaves a remainder whose effect is far larger than
    the remainder itself, and all degrees may agree on the same wrong solution.
    """
    n = matrix.shape[1]
    if not n or not rest or len(matrix) < n:
        return {}
    r = np.triu(sla.qr(matrix, mode="r", check_finite=False)[0][:n])
    diagonal = np.abs(np.diag(r))
    if diagonal.min() <= CUT * diagonal.max():
        r[np.diag_indices(n)] = np.where(diagonal <= CUT * diagonal.max(), CUT * diagonal.max(), np.diag(r))
    out = {}
    for f, v in show.items():
        # The value at a point is v R^-1 (R c), and the norm of v R^-1 the most that it can be for an R c of size one.
        found = sla.solve_triangular(r, v.T, trans="T", check_finite=False)
        largest = float(np.max(np.linalg.norm(found, axis=0), initial=0.0))
        out[f] = largest * rest if np.isfinite(largest) else np.inf
    return out


@limited
def _fit(s: _Setup, degree: int, cfg: TaylorConfig, previous: _Fit | None, deadline: float, plain: bool = False) -> _Fit:
    if s.parts:
        a, extra = _JointAnsatz(s, degree), _JointLaurent(s, 0 if plain else degree)
    else:
        a = energy.Line(_Ansatz(s, degree)) if energy.Line.suits(s, degree) else _Ansatz(s, degree)
        extra = Onset(s, degree) if s.onset else Layers(s) if s.layers else _exact_functions(s, 0 if plain else degree)
    if s.edges and not plain:
        extra = edges.Edges(s, s.edges, s.vertices, degree)
    c, q, about = np.zeros(a.n), np.zeros(extra.n), None
    if not s.linear:
        if previous is None:
            c = _initial_coefficients(a, cfg)
        else:
            about = previous if extra.n else None
            c = _embedded(previous, a)
            if extra.n:
                known = dict(zip(previous.extra.keys(), previous.q))
                q = np.array([known.get(k, 0.0) for k in extra.keys()])
    everything = _boundary(s, degree)
    # In several parts that share values and fluxes the projection is not stable: it may settle nowhere.
    if s.pointwise and s.linear_conditions and not plain and not (s.linear and s.parts):
        numbers = _project_block(s, a, extra, everything, c, q, cfg, deadline)
        return _finish(s, _Fit(a, extra, *numbers[:2], 0.0, numbers[5], numbers[2], 0, numbers[4], "Galerkin"), degree)
    inside = [b for p in s.parts or [s] if p.pointwise for b in _residual_points(p, degree)]
    parameters = nullity = iterations = 0
    defect, unsure = 0.0, {}
    patience = 12 if plain else 40  # a stretch of a chain that takes many steps is better made shorter
    for block in s.blocks:
        boundary = [b for b in everything if any(b.eq is e for e in block.conditions)] + inside
        c, q, *numbers = _solve_block(s, a, extra, block, boundary, c, q, cfg, deadline, about, unsure, patience)
        parameters, nullity = parameters + numbers[0], nullity + numbers[1]
        iterations, defect = max(iterations, numbers[2]), max(defect, numbers[3])
    fit = _Fit(a, extra, c, q, 0.0, defect, parameters, nullity, iterations)
    fit.unsure, fit.rest = {k: v for k, (v, _) in unsure.items()}, {k: r for k, (_, r) in unsure.items()}
    if not plain:  # a stretch of a chain measures what is left of the equations itself
        fit.misses(s, degree)
    return _finish(s, fit, degree)


def _embedded(fit: _Fit, a) -> np.ndarray:
    """The coefficients of a fit among those of a higher degree."""
    c, old = np.zeros(a.n), fit.ansatz
    for k, (f, e) in enumerate(zip(old.owner, old.exps)):
        c[a.index[(int(f), *map(int, e))]] = fit.c[k]
    return c


def _exact_functions(s: _Setup, degree: int) -> Laurent | elastic.Kolosov:
    """The exact functions for holes and corners that suit the equations."""
    return elastic.Kolosov(s, degree) if s.elastic else Laurent(s, degree)


def _checked(s: _Setup, degree: int) -> list[_Boundary]:
    """The conditions at other points than those of the fit, for values on the sides of a box also next to the ends.

    A series is often farthest off in a corner, which quadrature points avoid. Along a line many more points are cheap; the
    few of a low degree would miss the peaks of given values that vary quickly.
    """
    out, seen = _boundary(s, degree, 3), []
    for b in list(out):
        if s.geometry or s.parts or b.eq.order or b.eq.spec.whole or any(b.eq is e for e in seen):
            continue
        seen.append(b.eq)
        free = [k for k in range(b.x.shape[1]) if np.ptp(b.x[:, k]) > 0]
        if not free:
            continue
        ends = [(s.lo[k] + NEAR * (s.hi[k] - s.lo[k]), s.hi[k] - NEAR * (s.hi[k] - s.lo[k])) for k in free]
        x = np.repeat(b.x[:1], 101 if len(free) == 1 else 2 ** len(free), axis=0)
        corners = np.array(np.meshgrid(*ends)).reshape(len(free), -1).T
        x[:, free] = np.linspace(*ends[0], 101)[:, None] if len(free) == 1 else corners
        out.append(_Boundary(b.eq, x, np.repeat(b.normals[:1], len(x), axis=0), np.ones(len(x))))
    return out


def _finish(s: _Setup, fit: _Fit, degree: int) -> _Fit:
    """Measure the error of the conditions at other points than those used for the fit."""
    a, extra, c, q = fit.ansatz, fit.extra, fit.c, fit.q
    for b in _checked(s, degree):
        _, _, f = _condition_rows(b, a, extra, c, q)
        b.basis = None
        if b.eq.spec.whole:
            worst = abs(float(b.project(f)[0]))
        elif (s.corners or s.vertices) and b.eq.order:  # a slope may be infinite in the corner itself
            worst = float(np.sqrt(b.w @ f**2 / b.w.sum()))
        else:
            worst = float(np.max(np.abs(f), initial=0.0))
        fit.breaks(b, worst)
    fit.mismatch = _mismatch(s, fit, degree)
    return fit


def _mismatch(s: _Setup, fit: _Fit, degree: int) -> float:
    """Largest error of a condition on slopes, compared with the largest slope that one of them asks for.

    A weak exchange of heat with the air decides about the temperature of a whole body. Compared with that temperature
    its error looks small although the exchange itself is wrong.
    """
    if not s.linear or s.eigen or s.layers or s.onset or fit.principle != "least squares":
        return 0.0
    errors, sizes = [0.0], [0.0]
    for b in _boundary(s, degree, 3):
        if b.eq.order != 1 or b.eq.spec.whole:
            continue
        _, _, f, linear = _linearised(b, fit.ansatz, fit.extra, fit.c, fit.q, normalise=False)
        b.basis = None
        jets = list(b.eq.jets.values())
        values = [fit.ansatz.jet_matrix(j, b.x) @ fit.c + fit.extra.matrix(j, b.x) @ fit.q for j in jets]
        _, partials = b.eq.at(b.x, b.normals, values)
        lead = sum(np.max(np.abs(g)) for g, j in zip(partials, jets) if sum(j.orders) == 1)
        asked = np.abs(f + linear) + sum(np.abs(g * v) for g, v, j in zip(partials, values, jets) if not sum(j.orders))
        mean = lambda v, w=b.w: float(np.sqrt(w @ v**2 / w.sum()))  # noqa: E731
        errors.append(mean(f) / lead)
        sizes.append(mean(asked) / lead)
    return max(errors) / max(sizes) if max(sizes) else 0.0


def _loose_corners(s: _Setup) -> bool:
    """Whether a plate has a corner that is not held, where a single force could act without breaking any condition.

    The integrals over the edges do not notice such a force, and fits of all degrees may agree on a plate that is bent by it.
    The energy of the plate leaves no place for it.
    """
    for p in s.parts or [s]:
        names = {j.field for e in p.interior if e.order == 4 for j in e.jets.values() if sum(j.orders) == 4}
        if not names or len(p.names) != 2:
            continue
        if not p.outline:
            return True
        for v in p._vertices():
            for name in names:
                on = [e for _, _, patch in v.sides for e in p._conditions_on(name, patch)]
                if abs(v.angle - np.pi) > 1e-6 and not any(e.order == 0 and len(e.jets) == 1 for e in on):
                    return True
    return False


def _increase_degree(model: ModelSpec, problem, cfg: TaylorConfig, impatient: bool = False) -> PolynomialResult:
    """One polynomial per unknown for the whole domain. `impatient` gives up as soon as the last degree looks too low."""
    s = _Regions(model) if len(model.geometries) > 1 else _Setup(model)
    place_probes(s)
    if not s.conditions:
        raise IllPosed("The model has no boundary or initial conditions.", "underdetermined")
    dims = len(s.names)
    ladder = DEGREES.get(dims, (3, 5, 7))
    if s.pointwise:
        ladder = tuple(int(d * (1 + s.cost.max()) / 2) for d in ladder)
    if cfg.degree:
        # Two lower degrees tell how fast the error falls. Of several solutions a nonlinear problem could take a wrong one at a
        # very low degree and stay with it, so it gets one.
        step = max(2, cfg.degree // 5)
        ladder = tuple(sorted({max(2, cfg.degree - k * step) for k in range(3 if s.linear else 2)}))
    deadline = clock.monotonic() + cfg.max_seconds
    halfway = deadline - 0.5 * cfg.max_seconds
    best, previous, old = None, None, None
    degrees, changes = [], []  # of the results since the functions were chosen, and how much each differs from the last
    failure: SolveFailure | None = None
    unique, history, balanced, rival = True, [], False, None
    seeing = 0  # how many of the last degrees could follow the given terms
    loose = energy.possible(s) and _loose_corners(s)
    spent, known = 0.0, 1  # seconds that the last degree took, and its number of coefficients
    steps = list(ladder)

    def ask_energy() -> None:
        """Compare the best fit with the result of the energy method, and take the better one."""
        nonlocal best, rival, balanced
        balanced = True
        found = _by_energy(s, cfg, deadline, previous)
        rival = found if s.minimum else None  # a saddle point, as for waves, may be far off at a low degree
        if rival and best:
            errors = _contradicted(best[2], best[1].at_probes(), rival)
            best = (max(errors.values()), best[1], errors)
        if found and (best is None or found[0] < best[0] or rival and _refuted(s, best[1].at_probes(), rival)):
            best = found

    while steps:
        degree = steps.pop(0)
        reach = MAX_COEFFICIENTS * (1 + all(b.homogeneous for b in s.blocks))
        size = _size(s, degree)
        if size > reach and previous is not None and not cfg.degree:
            if best is None:
                ask_energy()
            break
        expected = spent * (size / known) ** 2
        # A nonlinear law is far better served by its energy, if it has one; the first fit is a good start for it.
        # It has no functions for edges, though, and waits as long as these do well.
        well = bool(s.sharp_edges) or bool(s.edges) and (len(history) < 2 or history[-1] <= 0.5 * history[-2])
        eager = not s.linear and energy.possible(s) and not well
        late = clock.monotonic() + expected > halfway and not well
        if previous is not None and not balanced and not cfg.degree and (eager or late):
            ask_energy()  # while there is time for it, also on a slow computer
            if best is not None and (best[0] <= cfg.tol or eager and best[1].principle == "energy"):
                break
        if best is not None and too_long(expected, deadline):
            if s.edges and best[0] > max(0.01, cfg.tol) and not balanced and not cfg.degree:
                ask_energy()  # the functions for edges did not help; the energy may do better in what is left
            break
        note(degree=degree)
        began = clock.monotonic()
        reserve = 0.0 if balanced or cfg.degree or s.edges or not energy.possible(s) else 0.3 * cfg.max_seconds
        try:
            fit = _fit(s, degree, cfg, previous, deadline - reserve)
        except Stopped as exc:
            failure = exc
            if reserve and clock.monotonic() < deadline:  # the energy method gets the rest, or else the fit once more
                ask_energy()
                if best is None or best[1].principle != "energy" and best[0] > cfg.tol:
                    steps.insert(0, degree)
                    continue
            break
        except SolveFailure as exc:
            failure = exc
            continue
        spent, known = clock.monotonic() - began, size
        if len(degrees) == 1 and (other := _from_start(s, fit, cfg, deadline)):
            fit, previous, old, degrees = other, None, None, []
        fit.before = previous
        if previous is None and fit.nullity and len(s.blocks) > 1:  # some condition links the groups after all
            s.blocks = [_Block(set(s.fields), s.interior, s.conditions)]
            fit = _fit(s, degree, cfg, previous, deadline)
        if previous is None and fit.nullity and s.linear and not s.layers:
            # At a high degree rounding also makes some coefficients meaningless, so a low one decides.
            low = DEGREES.get(dims, (3, 5, 7))[0]
            # Functions for holes and corners overlap with each other, so the polynomials alone are asked.
            again = degree > low or fit.extra.n
            unique = bool(again) and not _fit(s, low, cfg, None, deadline, plain=True).nullity
        values = fit.at_probes()
        if old is not None:
            changes.append(relative_change(old, values, s.same))
            size = max((np.max(np.abs(v)) for v in values.values()), default=1.0) or 1.0
            sizes = sizes_of(values, s.same)
            gaps = fit.violated(sizes)
            # As long as a source is too narrow to be seen, the degrees say nothing about how the error falls.
            seeing = 0 if any(v > cfg.tol * sizes[k] for k, v in fit.missed.items() if k in sizes) else seeing + 1
            errors = {k: max(v, gaps[k]) for k, v in projected([*degrees, degree], changes).items()}
            pace = max(errors.values())  # decides whether higher degrees are worthwhile
            for k, v in fit.unsure.items():
                own = max((np.max(np.abs(values[n])) for n in s.same.get(k, {k})), default=1.0)
                share, change = v / (own if own > 1e-12 * size else size), changes[-1][k]
                if gaps[k] > UNRESOLVED or share > UNDETERMINED:
                    share = min(share, 1.0)  # it may be all wrong
                    if share > USELESS and change < 0.1 * share:  # settled, but not at what the conditions ask for
                        share = 1.0
                else:
                    # The worst case hardly ever happens. The last step shows how much the solution changes for how much less
                    # remains. In a singular corner something always remains, and then the step says all there is to know.
                    rest, before = fit.rest[k], previous.rest.get(k, 0.0)
                    share = min(share, change * min(rest / (before - rest) if rest < before else 20.0, 20.0))
                errors[k] = max(errors[k], share)
            if s.sharp_edges:
                # If the slope is infinite, the best polynomials get closer like the power 2 p of the degree. The mean squares of
                # errors in slopes cost one power of it. As for other rates, a third is taken off.
                power = max((2 * min(p for e in s.sharp_edges for p, _ in e.shapes) - 1) * 2 / 3, 0.25)
                rest = 1 / ((degree / degrees[-1]) ** power - 1)
                errors = {k: max(v, rest * changes[-1][k]) for k, v in errors.items()}
            for edge in s.edges:  # its functions belong to all unknowns around it together, and so do their errors
                for _, factors in edge.shapes:
                    linked = [k for k, f in factors.items() if f]
                    errors |= dict.fromkeys(linked, max(errors[k] for k in linked))
            if best is not None and (best[1].principle != "energy" or max(errors.values()) < best[0]):
                best = reconsidered(best, values, s.same)  # a minimum is only doubted by a fit that claims to be closer
            if rival:  # what the two methods disagree about is an error of the fit, however steady it looks
                errors = _contradicted(errors, values, rival)
                pace = max(pace, *_contradicted(dict.fromkeys(errors, 0.0), values, rival).values())
            worst = max(errors.values())
            history.append(pace)
            useless = best is not None and min(worst, best[0]) > USELESS and best[1].principle != "energy"
            if best is None or cfg.degree or useless or worst < best[0] and not (rival and _refuted(s, values, rival)):
                best = (worst, fit, errors)
            note(error=best[0])
            if worst <= cfg.tol and not balanced and (loose or fit.mismatch > max(10 * cfg.tol, 1e-3)):
                balanced = True
                found = _by_energy(s, cfg, deadline, fit)
                rival = found if s.minimum else None
                if rival:
                    errors = _contradicted(errors, values, rival)
                    worst = max(errors.values())
                    best = found if found[0] < worst else (worst, fit, errors)
                elif found is None:  # nothing confirms the fit, so its worst condition counts
                    errors = {k: max(v, fit.mismatch) for k, v in errors.items()}
                    best = (max(errors.values()), fit, errors)
            if best[0] <= cfg.tol and not (cfg.degree and steps):
                break
            far = bool(s.sharp_edges) or pace > 10 * cfg.tol
            if (s.spare or s.waiting or s.sharp_edges) and (not steps or len(history) >= 2 and pace > 0.1 * history[-2] and far):
                s.add_corners()
                steps, history, previous, old, degrees, changes = list(ladder), [], None, None, [], []
                continue
            if min(len(history), seeing) >= 4 and pace < 1e-3:  # projected errors scatter, so the changes themselves must agree
                moved = [max(c.values()) for c in changes]
                if all(min(v[-2:]) > 0.8 * min(v[:-2]) for v in (history, moved)):
                    break  # rounding or limited smoothness dominates
            slow = len(history) >= 2 and pace > 0.1 * history[-2] and pace > 10 * cfg.tol
            if impatient and len(history) >= 3:
                left = len(ladder) - 1 - len(history)
                if pace * (pace / history[-3]) ** (0.5 * left) > cfg.tol:
                    break
            if slow and not balanced and not cfg.degree and not (s.edges and pace <= 0.5 * history[-2]):
                ask_energy()
                if best[0] <= cfg.tol:
                    break
            if rival and best[1].principle == "energy" and min(len(history), seeing) >= 3 and steps:
                # The error falls by about the same factor with every degree. The first two results do not show it yet.
                factor = (pace / history[-3]) ** (1 / (degree - degrees[-2]))
                if factor > 1 or pace * factor ** (steps[-1] - degree) > best[0]:  # further degrees would not do better
                    break

        previous, old = fit, values
        degrees.append(degree)
        if s.parts and not s.linear:  # the behaviour at junctions depends on the solution
            s._junctions(fit)
            s.corners = {n: c for p in s.parts for n, c in p.corners.items()}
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
    if fit.principle == "Galerkin":
        info["principle"] = "projection (Galerkin)"
    if fit.principle == "energy":
        info = {"principle": "stationary energy (Ritz)", "degree": fit.ansatz.degree, "coefficients": fit.ansatz.n}
    if s.holes:
        info["laurent_centres"] = len(s.holes)
    if s.arcs:
        info["arc_centres"] = len(s.arcs)
    if s.corners and fit.extra.n:
        info["corners"] = len({c.at for found in s.corners.values() for c in found})
    if s.edges and fit.extra.n:
        info["edges"], info["edge_terms"] = len(s.edges), fit.extra.n
    if s.layers:
        info["corner_terms"] = fit.extra.n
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
        fit=fit,
        size=float(fit.ansatz.degree),
        earlier=fit.earlier(model, problem),
    )


def _contradicted(errors: dict[str, float], values: dict[str, np.ndarray], rival: tuple) -> dict[str, float]:
    """Errors of a fit, raised to its distance from the result of the energy less the error of that."""
    gap = relative_change(values, rival[1].at_probes(), rival[1].ansatz.s.same)
    return {k: max(v, gap[k] - rival[2][k]) for k, v in errors.items()}


def _refuted(s: _Setup, values: dict[str, np.ndarray], rival: tuple) -> bool:
    """Whether a fit is farther from the minimum of the energy than what following degrees would still change there.

    Then the minimum is closer to the solution. Unknowns of one group are measured on one scale: a tiny sideways
    displacement says little about which of two results describes a bent bar better.
    """
    there, errors = rival[1].at_probes(), rival[2]
    for block in s.blocks:
        names = [n for n in values if n in block.fields]
        size = {n: float(np.max(np.abs(there[n]), initial=0.0)) for n in names}
        gap = max((float(np.max(np.abs(values[n] - there[n]))) for n in names), default=0.0)
        if gap > max(2 * max((errors[n] * size[n] for n in names), default=0.0), 1e-6 * max(size.values(), default=0.0)):
            return True
    return False


def _by_energy(s: _Setup, cfg: TaylorConfig, deadline: float, start: _Fit | None = None) -> tuple | None:
    """Raise the degree with Ritz's method; the result settles in a regular way even if corners limit its smoothness.

    Newton's method for nonlinear equations begins at the fit `start`.
    """
    if s.whole:
        return None
    everyone = [s, *s.parts]
    dims, usual, s.minimum = len(s.names), [p.cost for p in everyone], True
    ladder = {1: (8, 14, 20, 28), 2: (6, 9, 13, 18, 24, 32), 3: (4, 6, 8, 10, 12, 15)}.get(dims, ())
    if dims == 3 and not s.geometry and not s.parts:
        # What happens next to the end of a slender body spans a distance like its thickness. A polynomial of degree n
        # can follow that if the distance is about 1 / n^2 of the length, so the long direction gets more powers.
        s.cost = np.clip(np.round(np.sqrt(s.half.max() / s.half)), 1, 3)
        ladder = [int(d * (1 + s.cost.max()) / 2) for d in ladder]
    for p in everyone:
        if p.geometry:
            p.cost = np.ones(len(p.names))
    try:
        return _raise_energy(s, ladder, cfg, deadline, start)
    finally:
        for p, cost in zip(everyone, usual):
            p.cost = cost


@limited
def _raise_energy(s: _Setup, ladder, cfg: TaylorConfig, deadline: float, start: _Fit | None = None) -> tuple | None:
    old, best, spent, known = None, None, 0.0, 1
    degrees, changes = [], []
    # The energy satisfies conditions on fluxes approximately, so the largest errors are often on a face.
    faces: dict[str, list[np.ndarray]] = {f: [s.compared(f)] for f in s.fields}
    for b in _boundary(s, 6):
        for f in {j.field for j in b.eq.jets.values()} & set(s.fields):
            faces[f].append(b.x[:: max(1, len(b.x) // 200)])
    points = {f: np.vstack(x) for f, x in faces.items()}
    nonlinear, given = not all(b.linear for b in s.blocks), energy.restricting(s)
    if nonlinear:
        if start is None or start.extra.n:
            return None
        first = start.ansatz.degree
        ladder = [first, *(d for d in ladder if d > first)]
    for degree in ladder:
        a = _JointAnsatz(s, degree) if s.parts else _Ansatz(s, degree)
        together = max(sum(len(a.members(f)) for f in b.fields & set(s.fields)) for b in s.blocks)
        most = 7000 if s.parts else MAX_COEFFICIENTS // 2  # the matrices of joined parts are mostly empty
        if together > most or best is not None and too_long(spent * (a.n / known) ** 2, deadline):
            break
        note(degree=degree)
        began = clock.monotonic()
        extra = _JointLaurent(s, 0) if s.parts else Laurent(s, 0)
        c = _embedded(start, a) if nonlinear else np.zeros(a.n)
        try:
            for block in s.blocks:
                if nonlinear and block.linear:  # its unknowns are computed anew, not corrected
                    c[np.isin(a.owner, [s.fields.index(n) for n in block.fields])] = 0.0
                found = energy.balance(s, a, block, c)
                if found is None:
                    return best
                c = c + found
        except energy.DegreeTooLow:
            continue
        except (Stopped, SolveFailure):
            break
        spent, known = clock.monotonic() - began, a.n
        fit = _Fit(a, extra, c, np.zeros(0), 0.0, 0.0, a.n, 0, 1, "energy")
        fit.misses(s, degree)
        try:
            for b in _checked(s, degree):  # values that are given may be out of reach for this degree and for the one before
                if any(b.eq is e for e in given):
                    fit.breaks(b, float(np.max(np.abs(_condition_rows(b, a, extra, c, fit.q)[2]), initial=0.0)))
                    b.basis = None
        except Stopped:
            break
        fit.before = start if old is not None else None
        start = fit
        values = {f: fit.values(f, x) for f, x in points.items()}
        if old is not None:
            gaps = fit.violated(sizes_of(values, s.same))
            now = relative_change(old, values, s.same)
            closer = bool(changes) and max(now.values()) < (1.0 if s.minimum else 0.8) * max(changes[-1].values())
            changes.append(now)
            errors = {k: max(v, gaps[k]) for k, v in projected([*degrees, degree], changes).items()}
            worst = max(errors.values())
            # Every degree contains the one before, so a minimum gets closer as long as the changes shrink, even if the
            # first error, which knew no trend yet, looked smaller. For waves the changes must shrink clearly.
            if best is None or worst < best[0] or closer:
                best = (worst, fit, errors)
            if worst <= cfg.tol:
                break
        old = values
        degrees.append(degree)
    return best


def _size(s: _Setup, degree: int) -> int:
    """How many coefficients the unknowns have together; some may depend on a few of the coordinates only."""
    return sum(_count(degree, len(s.model.fields[f].domain_args)) for f in s.fields)


def _count(degree: int, dims: int) -> int:
    out = 1
    for k in range(dims):
        out = out * (degree + k + 1) // (k + 1)
    return out


# ------------------------------------------------------------------------------ eigenvalues


def _pencil(s: _Setup, a: _Ansatz, name: str) -> tuple[list[np.ndarray], np.ndarray]:
    """Matrices of (A0 + v A1 + v^2 A2) c = 0: recurrences first, then boundary conditions."""
    boundary = _boundary(s, a.degree)
    zero, none = np.zeros(a.n), Laurent(s, 0)

    def at(value: float) -> np.ndarray:
        s.eigenvalue = value
        _, interior = _coefficient_equations(a, zero, s.blocks[0])
        if np.max(np.abs(interior.rhs), initial=0.0) > 1e-12:
            raise NotApplicable("Eigenvalue problems must be homogeneous in the unknown fields.")
        blocks = [interior.matrix.toarray()]
        for b in boundary:
            main, _, f = _condition_rows(b, a, none, zero, np.zeros(0), normalise=False)
            if np.max(np.abs(f), initial=0.0) > 1e-12:
                raise NotApplicable("Boundary conditions of eigenvalue problems must be homogeneous.")
            blocks.append(b.project(main))
        return np.vstack(blocks)

    m0, one = at(0.0), at(1.0)
    # The other matrices follow from differences. They can be 1e-7 times as large as the first one, whose rounding would then
    # leave them few digits, and all degrees the same wrong eigenvalues. A large enough value of the eigenvalue avoids that.
    size = float(np.clip(np.max(np.abs(m0)) / max(np.max(np.abs(one - m0)), 1e-300), 1.0, 1e12))
    plus, minus, two = at(size), at(-size), at(2 * size)
    a2 = 0.5 * (plus + minus) - m0
    a1 = 0.5 * (plus - minus)
    if np.max(np.abs(m0 + 2 * a1 + 4 * a2 - two)) > 1e-9 * np.max(np.abs(two)):
        raise NotApplicable("The eigenvalue may enter at most quadratically.")
    mats = [m0, a1 / size, a2 / size**2] if np.max(np.abs(a2)) > 1e-14 * np.max(np.abs(two)) else [m0, a1 / size]
    size = np.max(np.abs(np.hstack(mats)), axis=1)
    keep = size > 0
    return [m[keep] / size[keep, None] for m in mats], a.exps.sum(axis=1)


def _projected_eigen(s: _Setup, a: _Ansatz, name: str) -> tuple[np.ndarray, np.ndarray, energy._InLegendre] | None:
    """Eigenvalues within the polynomials that satisfy the boundary conditions, or None if that is not applicable.

    The unknowns are measured by their mean square over the domain. Among functions of size one, those with a
    vanishing boundary error are kept, and the equations are projected onto them. Every equation is tested with
    the unknown that it determines, as in the energy methods of mechanics.
    """
    if any(j.field in s.eigen for e in s.conditions for j in e.jets.values()):
        return None
    if s.geometry and not s.on_part or any(s.model.fields[f].domain_args != tuple(s.names) for f in s.fields):
        return None
    owner = energy.owners(s.fields, s.interior)
    if owner is None or any(energy.vanishes_inside(s, e) for e in s.conditions):
        return None
    zero = np.zeros(a.n)

    a = energy._InLegendre(a)

    def operators(value: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        s.eigenvalue = value
        return a.operators(s.blocks[0], zero)

    at = [operators(v) for v in (0.0, 1.0, -1.0)]
    powers = [m[0] for m in at[0]]
    # Constant, linear and quadratic part in the eigenvalue; taken apart before anything is rounded.
    at = [
        [m[1] for m in at[0]],
        [0.5 * (p[1] - q[1]) for p, q in zip(at[1], at[2])],
        [0.5 * (p[1] + q[1]) - m[1] for m, p, q in zip(*at)],
    ]
    full = energy.spread(s, a, energy.orthonormal(s, a), s.fields)
    none, blocks = Laurent(s, 0), []
    for b in _boundary(s, a.degree):
        main, _, _ = _condition_rows(b, a, none, zero, np.zeros(0))
        block = b.project(main) @ full
        blocks.append(block / max(1.0, float(a.degree) ** (2 * b.eq.order)))
    boundary = np.vstack(blocks)
    _, sizes, right = energy.svd(boundary, full_matrices=True)
    sizes = np.concatenate([sizes, np.zeros(right.shape[0] - len(sizes))])
    kept = right[sizes <= BOUNDARY_NOISE * sizes[0]].T
    if kept.shape[1] < 3:
        return None
    space = full @ kept
    parts = []
    for operator in at:
        parts.append(
            sum(energy.mean_product(s, a, f, space, operator[owner[f]] @ space, powers[owner[f]]) for f in s.fields)
        )
    m0, a1, a2 = parts
    if np.any(a2):
        eye, nil = np.eye(len(m0)), np.zeros_like(m0)
        values, vectors = sla.eig(np.block([[nil, eye], [m0, a1]]), np.block([[eye, nil], [nil, -a2]]))
        vectors = vectors[: len(m0)]
    else:
        values, vectors = sla.eig(m0, -a1)
    ok = np.isfinite(values)
    return values[ok], space @ vectors[:, ok], a


def _polynomial_eigen(mats: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues of a rectangular matrix polynomial, compressed to its dominant row space."""
    n = mats[0].shape[1]
    column = np.linalg.norm(np.vstack(mats), axis=0)
    column[column == 0] = 1.0
    mats = [m / column for m in mats]
    u = energy.svd(np.hstack(mats), full_matrices=False)[0][:, :n]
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


def _rounding(mats: list[np.ndarray], value: complex, vector: np.ndarray) -> float:
    """How far rounding in the equations can move an eigenvalue, relative to its size.

    The conditions at an edge add up large numbers of opposite sign. Their rounding is the same for every degree, as they
    have most columns in common, so that comparing degrees does not show it.
    """
    whole = sum(m * value**k for k, m in enumerate(mats))
    slope = sum(k * m * value ** (k - 1) for k, m in enumerate(mats) if k) @ vector
    rows = np.column_stack([whole, slope])
    size = np.linalg.norm(rows, axis=0)
    size[size == 0] = 1.0
    tells = np.linalg.pinv(np.vstack([rows, np.append(vector.conj(), 0.0)]) / size, rcond=1e-14)[-1, :-1] / size[-1]
    terms = sum(np.abs(m) * abs(value) ** k for k, m in enumerate(mats)) @ np.abs(vector)
    return float(np.finfo(float).eps * (np.abs(tells) @ terms) / max(abs(value), 1e-300))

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
    further = {1: (), 2: (32, 40, 50), 3: (15, 18, 21)}.get(dims, ())  # for the method that did best, if time is left
    if cfg.degree:
        ladder, further = tuple(sorted({max(4, cfg.degree - 6), max(4, cfg.degree - 3), cfg.degree})), ()
    deadline = clock.monotonic() + cfg.max_seconds
    best = None
    # Outlines made of lines and conics admit polynomials that vanish on them, and projection is best. On a
    # free-form outline the least error in all equations together may settle sooner. The better one counts.
    # The energy leads if the equations have one: it needs no polynomials that are free of stress on every free face.
    def by_energy(s, a, name):
        return energy.modes(s, a)

    equations: list[np.ndarray] = []

    def by_powers(s, a, name):
        equations[:] = _pencil(s, a, name)[0]
        return *_polynomial_eigen(equations), a

    methods = [by_energy, _projected_eigen, by_powers]
    if dims == 1:  # the ends are points, so nothing is lost, and rounding does not grow with the degree as in projections
        methods = [by_energy, by_powers, _projected_eigen]
    bounds = None
    results = {m: ([], []) for m in methods}  # eigenvalues and degrees
    needed = dict.fromkeys(methods, (0.0, 1))  # seconds and coefficients of the last degree
    for method, degree in [*((m, d) for m in methods for d in ladder), *((None, d) for d in further)]:
        if best is not None and len(best[1]) == wanted and best[4] <= cfg.tol and (not cfg.degree or degree == ladder[0]):
            break
        if method is None and (best is None or best[0].degree != results[best[6]][1][-1]):
            break  # the last degrees brought nothing
        method = method or best[6]
        previous, degrees = results[method]
        a = _Ansatz(s, degree)
        spent, known = needed[method]
        if best is not None and too_long(spent * (a.n / known) ** 3, deadline):
            break
        note(degree=degree)
        began = clock.monotonic()
        try:
            with until(deadline):
                found = method(s, a, s.eigen[0])
        except Stopped:
            break
        needed[method] = clock.monotonic() - began, a.n
        if found is None:
            continue
        values, vectors, a = found  # not in powers if there is a choice: they lose about 0.4 digits per degree
        order = np.argsort(np.abs(values - target), kind="stable")
        values, vectors = values[order], vectors[:, order]
        degrees.append(degree)
        if previous:
            head = values[: 6 * wanted]
            drift, error = np.array([drift_of(v, degrees, previous) for v in head]).T
            limit = max(1e-3, 10 * cfg.tol)
            good = np.flatnonzero(drift <= limit)[:wanted]
            worst = np.max(error[good]) if len(good) else np.inf
            if method is by_energy and len(good) == wanted:
                bounds = values[good], worst
            elif method is not by_energy and bounds is not None:
                # A mode that the energy finds exists. A list without it may look settled, but has missed it.
                near = [np.min(np.abs(values[good] - v), initial=np.inf) / max(abs(v), 1e-3) for v in bounds[0]]
                if max(near) > 3 * bounds[1] + limit:
                    good = good[:0]
            reach = np.max(np.abs(head[good] - target), initial=0.0)
            open_ = head[(drift > limit) & (drift < max(0.1, 5 * limit)) & (np.abs(head - target) < reach)]
            # A list with gaps, whose missing values have not settled yet, may look more accurate than a complete one.
            better = best is None or (len(good), -len(open_), -worst) > (len(best[1]), -len(best[5]), -best[4])
            if len(good) and (better or cfg.degree and method is best[6]):
                if method is by_powers:
                    error[good] = [max(error[k], _rounding(equations, values[k], vectors[:, k])) for k in good]
                    worst = np.max(error[good])
                best = (a, values[good], vectors[:, good], error[good], worst, open_, method)
                note(error=float(worst))
            if len(good) == wanted and worst <= cfg.tol and (not cfg.degree or degree == ladder[-1]):
                break
        previous.append(values)
    if best is None:
        raise SolveFailure("No eigenvalue settled; raise the degree or change the target.")
    return _modes(model, cfg, s, best, {"degree": best[0].degree, "coefficients": best[0].n})


def _modes(model: ModelSpec, cfg: TaylorConfig, s: _Setup, best: tuple, info: dict, kind: type[_Fit] = _Fit) -> PolynomialResult:
    """Eigenvalues and modes in order, with size one at their largest point, as a result."""
    a, values, vectors, drift, worst, unsettled = best[:6]
    wanted = cfg.n_eigenvalues
    rank = np.lexsort((np.abs(values.imag), values.real))
    values, vectors, drift = values[rank], vectors[:, rank], drift[rank]
    values = np.where(np.abs(values.imag) <= 1e-8 * np.maximum(np.abs(values), 1e-3), values.real, values)
    probes = _inside_points(s, 400)
    none = Laurent(s, 0)
    modes, broken = [], 0.0
    for v, value in zip(vectors.T, values):
        parts = [kind(a, none, p, np.zeros(0), 0, 0, 0, 0, 1) for p in (v.real, v.imag)]
        points = {n: probes[:, k] for k, n in enumerate(s.names)}
        both = [p.evaluate(points) for p in parts]
        both = {n: both[0][n] + 1j * both[1][n] for n in s.fields}
        if not np.imag(value):  # the conditions may contain the eigenvalue
            s.eigenvalue = float(np.real(value))
            for b in _checked(s, a.degree):
                if not b.eq.order:
                    off = [np.max(np.abs(_condition_rows(b, a, none, p.c, p.q)[2]), initial=0.0) for p in parts]
                    parts[0].breaks(b, float(np.hypot(*off)))
            broken = max(broken, *parts[0].violated(sizes_of(both)).values())
        flat = np.concatenate([both[n] for n in s.fields])
        v = v / flat[np.argmax(np.abs(flat))]
        real = np.max(np.abs(v.imag)) < 1e-6 * np.max(np.abs(v.real))
        modes.append([kind(a, none, p, np.zeros(0), 0, 0, 0, 0, 1) for p in ((v.real,) if real else (v.real, v.imag))])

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
        warnings.append(f"Requested tolerance {cfg.tol:g} not reached; the largest estimated error is {worst:.1e}.")
    if broken > cfg.tol:
        warnings.append(f"A mode is off its conditions by {broken:.1e} of its size.")
    if len(unsettled):
        near = ", ".join(f"{v.real:.4g}" for v in np.sort(unsettled)[:5])
        warnings.append(f"The list may have gaps: values near {near} have not settled. Raise --tol to see them.")
    return PolynomialResult(
        model,
        None,
        "converged" if max(worst, broken) <= cfg.tol and len(values) == wanted else "not_converged",
        evaluate,
        {s.eigen[0]: float(worst)},
        info,
        warnings,
        eigenvalues=[complex(v) if v.imag else float(v.real) for v in values],
        eigen_errors=[float(d) for d in drift],
        eigenvalue=s.eigen[0],
        to_sympy=lambda: {f"{n}#{k}": m[0].to_sympy()[n] for k, m in enumerate(modes, start=1) for n in s.fields},
    )
