"""Analyse a parsed model: time, unknowns, conditions and structure.

Decides which coordinate (if any) is integrated as time, which equations are interior
equations, boundary conditions, gauge conditions or initial conditions, and which unknown
each boundary condition closes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
import sympy as sp

from .ast_nodes import EquationSpec, GeometryDecl, ModelSpec
from .jets import Jet, JetSpace, NotApplicable, max_orders
from .structure import DaeStructure, StructuralError, analyse
from .systems import open_cuts


class IllPosed(ValueError):
    """The model has contradictory or missing equations; `status` says which."""

    def __init__(self, message: str, status: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class Row:
    """One lowered equation with the coordinates it runs over and those it pins."""

    expr: sp.Expr
    spec: EquationSpec
    free: frozenset[str]
    fixed: dict[str, list[sp.Expr]]
    field: str = ""
    side: str = ""


@dataclass
class Problem:
    model: ModelSpec
    space: JetSpace
    time: str | None
    axes: list[str]
    geometry: GeometryDecl | None
    unknowns: list[str]
    eigenvalue: str | None
    interior: list[Row]
    boundary: dict[str, list[Row]]
    faces: list[Row]
    gauges: list[Row]
    initial: list[Row]
    start_rows: list[Row]
    structure: DaeStructure
    warnings: list[str] = field(default_factory=list)

    @property
    def time_symbol(self) -> sp.Symbol | None:
        return self.space.axes[self.time] if self.time else None

    @property
    def t0(self) -> float:
        return self.model.domains[self.time].start if self.time else 0.0

    @property
    def t1(self) -> float:
        return self.model.domains[self.time].end if self.time else 0.0

    def field_axes(self, name: str) -> tuple[str, ...]:
        """Spatial axes of a field, in model order."""
        args = self.model.fields[name].domain_args
        return tuple(a for a in self.axes if a in args)

    def time_order(self, jet: Jet) -> int:
        return self.space.order_along(jet, self.time) if self.time else 0

    def levels(self, name: str) -> int:
        """Order in time after index reduction; 0 means algebraic."""
        return self.structure.var[self.unknowns.index(name)]


def _classify(space: JetSpace, eq: EquationSpec) -> Row:
    space.normal_axes = ()
    if eq.manifold_ref is not None:
        geom = space.model.geometries[eq.manifold_ref.geometry_name]
        space.normal_axes = tuple(space.axes[c] for c in geom.coord_names)
    expr = space.lower(eq.residual)
    space.normal_axes = ()

    names = {sym: name for name, sym in space.axes.items()}
    free = {names[s] for s in expr.free_symbols if s in names}
    fixed: dict[str, list[sp.Expr]] = {}
    for _, jet in space.jets_in(expr):
        for arg, p in zip(space.model.fields[jet.field].domain_args, jet.point):
            if p == space.axes[arg]:
                free.add(arg)
            elif p in names:
                raise NotApplicable(f"Evaluation of {jet.field} on the diagonal {arg} = {p} is not supported.")
            elif p not in fixed.setdefault(arg, []):
                fixed[arg].append(p)
    return Row(expr, eq, frozenset(free), {k: v for k, v in fixed.items() if k not in free})


def _is_start(model: ModelSpec, axis: str, value: sp.Expr) -> bool:
    dom = model.domains[axis]
    return abs(float(value) - dom.start) <= 1e-12 * max(1.0, abs(dom.start), dom.end - dom.start)


def _pick_time(model: ModelSpec, space: JetSpace, rows: list[Row], spatial: set[str]) -> str | None:
    """The axis on which every condition sits at the start value is integrated forward."""
    candidates = []
    for axis in model.domains:
        if axis in spatial:
            continue
        # A balance on part of the domain may contain values at its ends, such as the flux out of a particle.
        orders = max_orders(space, [r.expr for r in rows if r.spec.kind == "equation" and axis not in r.fixed], axis)
        total = sum(orders.values())
        values = [(v, r) for r in rows for v in r.fixed.get(axis, [])]
        named = axis in ("t", "time")
        following = named and len(model.domains) == 1 and not values  # algebraic equations at every moment
        if total == 0 and not following or any(not _is_start(model, axis, v) for v, _ in values):
            continue
        n_conditions = sum(1 for r in rows if axis in r.fixed)
        has_initial = any(r.spec.kind in ("initial", "start") for _, r in values)
        if named or has_initial or (n_conditions and n_conditions >= total):
            candidates.append((named, has_initial, axis))
    return max(candidates)[2] if candidates else None


def build_problem(model: ModelSpec, require_boundary: bool = True) -> Problem:
    """Analyse `model`; `require_boundary=False` skips the boundary-condition count."""
    space = JetSpace(model)
    if len(model.geometries) > 1:
        raise NotApplicable("This analysis covers one part; several parts are solved with one polynomial each.")
    geometry = next(iter(model.geometries.values()), None)
    spatial = set(geometry.coord_names) if geometry else set()

    symbols = {s for d in (model.parameters,) for p in d.values() for s in p.value.free_symbols}
    if symbols:
        raise NotApplicable(f"Parameters must be numeric here; still symbolic: {sorted(map(str, symbols))}")

    eigen = [n for n, f in model.fields.items() if f.is_eigenvalue]
    if len(eigen) > 1:
        raise NotApplicable("Only one eigenvalue per model is supported.")
    unknowns = [n for n in model.fields if n not in eigen]

    rows, whole = [], 0
    for eq in model.all_equations:
        row = _classify(space, eq)
        if row.expr == 0:
            continue
        if not space.jets_in(row.expr):
            raise IllPosed(f"Equation can never hold: {eq.raw_text}", "inconsistent")
        if eq.whole:  # one number, whatever its place
            whole += 1
            continue
        rows.append(row)

    time = _pick_time(model, space, rows, spatial)
    axes = [a for a in model.domains if a != time]
    warnings: list[str] = list(model.metadata.get("warnings", []))
    if model.events and (axes or not time):
        raise NotApplicable("when clauses need variables that depend on time only.")

    initial, starts, faces, others = [], [], [], []
    for r in rows:
        if time and time in r.fixed:
            (starts if r.spec.kind == "start" else initial).append(r)
        elif r.spec.manifold_ref is not None:
            faces.append(r)
        elif r.spec.kind == "start":
            continue
        else:
            others.append(r)

    # Interior equations: as many per coordinate set as there are unknowns living on it.
    interior: list[Row] = []
    conditions: list[Row] = []
    wanted: dict[frozenset[str], int] = {}
    for name in unknowns:
        support = frozenset(model.fields[name].domain_args) - {time}
        wanted[support] = wanted.get(support, 0) + 1
    for r in others:
        support = r.free - {time}
        if r.fixed and not (r.spec.kind == "equation" and wanted.get(support, 0) > 0 and support != frozenset(axes)):
            conditions.append(r)
            continue
        if support not in wanted:
            larger = [s for s in wanted if support <= s]
            if not larger:
                raise IllPosed(f"No unknown lives on the coordinates of: {r.spec.raw_text}", "inconsistent")
            support = min(larger, key=len)
        wanted[support] -= 1
        interior.append(r)
        r.free = support | (r.free & {time})
    # A flux such as `q = -k*pder(u, x)(0, t)` may stand among the boundary conditions and yet be what defines q.
    for support in [s for s, missing in wanted.items() if s and missing > 0]:
        own = [n for n in unknowns if frozenset(model.fields[n].domain_args) - {time} == support]
        suited = [r for r in conditions if r.free - {time} == support and {j.field for _, j in space.jets_in(r.expr)} & set(own)]
        suited.sort(key=lambda r: -max(sum(j.orders) for _, j in space.jets_in(r.expr)))  # values close the field itself
        for r in suited[: wanted[support]]:
            wanted[support] -= 1
            conditions.remove(r)
            interior.append(r)
    wanted[frozenset()] = scalars_missing = max(0, wanted.get(frozenset(), 0) - whole)
    for support, missing in wanted.items():
        where = f"on ({', '.join(sorted(support))})" if support else "without coordinates"
        if missing < 0:
            raise IllPosed(f"{-missing} more equation(s) than unknowns {where}.", "inconsistent")
        if missing > 0 and support:
            raise IllPosed(f"{missing} equation(s) missing for the unknowns {where}.", "underdetermined")

    gauges = [r for r in conditions if len(r.fixed) > 1]
    boundary: dict[str, list[Row]] = {a: [] for a in axes}
    surplus: list[Row] = []
    exprs = [r.expr for r in interior]
    for axis in axes:
        rows_here = [r for r in conditions if set(r.fixed) == {axis}]
        capacity = max_orders(space, exprs, axis)
        slots = [n for n in unknowns for _ in range(capacity.get(n, 0))]
        if geometry and rows_here:
            raise NotApplicable("Use on(Geometry.face): conditions on transcluded geometries.")
        matched: dict[int, str] = {}
        if rows_here and slots:
            cost = np.empty((len(rows_here), len(slots)))
            for i, r in enumerate(rows_here):
                touched = {j.field: j for _, j in space.jets_in(r.expr) if j.point}
                for k, name in enumerate(slots):
                    lives = set(model.fields[name].domain_args) - {axis} >= r.free
                    cost[i, k] = (0 if name in touched else 10) + (0 if lives else 1000)
            matched = {i: slots[k] for i, k in zip(*linear_sum_assignment(cost)) if cost[i, k] < 1000}
        for i, r in enumerate(rows_here):
            if i not in matched:
                surplus.append(r)
                continue
            r.field = matched[i]
            dom = model.domains[axis]
            sides = {
                "lo" if abs(float(v) - dom.start) <= abs(float(v) - dom.end) else "hi" for v in r.fixed[axis]
            }
            r.side = sides.pop() if len(sides) == 1 else "both"
            boundary[axis].append(r)
        singular = _singular_ends(space, exprs, axis, capacity)
        crossed = int(axis in open_cuts(model))  # no boundary in space, see `systems`
        needed = sum(max(0, o - singular.get(n, 0) - crossed) for n, o in capacity.items() if o >= 2)
        if require_boundary and not geometry and len(rows_here) < needed:
            text = (
                f"{needed} boundary condition(s) along {axis!r} are needed for the second- and "
                f"higher-order derivatives, but {len(rows_here)} given."
            )
            if len(model.domains) == 1 and not rows_here:
                text += (
                    " Without conditions, --method frobenius gives all solutions near a point and --method wkb "
                    "their asymptotic behaviour."
                )
            # With several unknowns the count is only a heuristic (a second derivative may be a
            # mere definition), but having no condition at all is never well-posed.
            if len(unknowns) == 1 or not rows_here:
                raise IllPosed(text, "underdetermined")
            warnings.append(text)

    # Conditions beyond the differential order determine free scalars (e.g. unknown parameters).
    for r in [*gauges, *surplus]:
        if scalars_missing > 0 and not (r.free - {time}):
            r.free = frozenset(r.free & {time})
            interior.append(r)
            scalars_missing -= 1
            if r in gauges:
                gauges.remove(r)
        elif r not in gauges:
            raise IllPosed(f"More boundary conditions than the equations admit: {r.spec.raw_text}", "inconsistent")
    if scalars_missing > 0:
        raise IllPosed(f"{scalars_missing} scalar unknown(s) lack an equation.", "underdetermined")
    if any(r.free - {time} for r in gauges):
        raise NotApplicable("Conditions on edges (two fixed coordinates, one free) are not supported.")

    structure = _time_structure(space, time, unknowns, interior)
    if eigen and time:
        raise NotApplicable("Eigenvalue models must not contain an initial value problem.")
    return Problem(
        model=model,
        space=space,
        time=time,
        axes=axes,
        geometry=geometry,
        unknowns=unknowns,
        eigenvalue=eigen[0] if eigen else None,
        interior=interior,
        boundary=boundary,
        faces=faces,
        gauges=gauges,
        initial=initial,
        start_rows=starts,
        structure=structure,
        warnings=warnings,
    )


def _singular_ends(space: JetSpace, exprs: list[sp.Expr], axis: str, orders: dict[str, int]) -> dict[str, int]:
    """For every unknown, the number of places where its highest derivative along `axis` drops out of the equations.

    They may be ends of the domain or points inside it. There the equation itself selects the regular solutions, which
    are the only ones a polynomial can describe: on the axis of a cylinder, at the poles of a sphere, or infinitely far
    away in the variable 1/r.
    """
    out: dict[str, int] = {}
    domain = space.model.domains[axis]
    for name, order in orders.items():
        tops = [(e, s) for e in exprs for s, j in space.jets_in(e) if j.field == name and space.order_along(j, axis) == order]
        leads = [sp.diff(e, s) for e, s in tops]
        for end in (domain.start, domain.end):
            if order >= 2 and leads and all(_vanishes(c, space.axes[axis], domain, end) for c in leads):
                out[name] = out.get(name, 0) + 1
        x = space.axes[axis]
        if order >= 2 and len(leads) == 1 and leads[0].is_polynomial(x) and leads[0].free_symbols == {x}:
            near = 1e-6 * (domain.end - domain.start)  # a repeated root comes out as several close ones
            found = np.roots([float(c) for c in sp.Poly(leads[0], x).all_coeffs()])
            roots = {round(float(r.real) / near) * near for r in found if abs(r.imag) < near}
            out[name] = out.get(name, 0) + sum(domain.start + near < r < domain.end - near for r in roots)
    return out


def _vanishes(factor: sp.Expr, x: sp.Symbol, domain, end: float) -> bool:
    """Whether a factor is zero at an end of a coordinate; sin(pi) is so only up to rounding."""
    others = sorted(factor.free_symbols - {x}, key=str)
    some = dict(zip(others, (sp.Float(0.37 + 0.11 * k) for k in range(len(others)))))
    try:
        there, inside = (abs(complex(factor.subs({x: v, **some}))) for v in (end, 0.4 * domain.start + 0.6 * domain.end))
    except (TypeError, ValueError):
        there, inside = 0.0, 0.0
    if there > 1e-6 * inside and there > 0:  # one value that is not zero says enough, and to simplify may take minutes
        return False
    return inside > 0 and there < 1e-14 * inside or sp.simplify(factor.subs(x, sp.nsimplify(end, rational=True))) == 0


def starts_singular(problem: Problem) -> bool:
    """Whether the highest derivative of an unknown drops out at the start, so that no step in time can begin there."""
    space, axis = problem.space, problem.time
    exprs = [r.expr for r in problem.interior]
    jets = [(e, s, j) for e in exprs for s, j in space.jets_in(e)]
    place = {space.axes[axis]: sp.nsimplify(problem.t0, rational=True)}
    for name, order in max_orders(space, exprs, axis).items():
        leads = [sp.diff(e, s) for e, s, j in jets if j.field == name and space.order_along(j, axis) == order]
        if order >= 2 and leads and all(c.free_symbols <= {space.axes[axis]} and c.subs(place) == 0 for c in leads):
            return True
    return False


def _time_structure(space: JetSpace, time: str | None, unknowns: list[str], interior: list[Row]) -> DaeStructure:
    if time is None:
        return DaeStructure([0] * len(interior), [0] * len(unknowns))
    sigma = []
    for r in interior:
        orders = max_orders(space, [r.expr], time)
        sigma.append([orders.get(n) for n in unknowns])
    try:
        return analyse(sigma)
    except StructuralError as exc:
        raise IllPosed(f"Structurally singular system: {exc}", "underdetermined") from None


def differentiate_rows(space: JetSpace, expr: sp.Expr, time: sp.Symbol, count: int) -> list[sp.Expr]:
    """`expr` and its first `count` total time derivatives."""
    out = [expr]
    for _ in range(count):
        out.append(space.differentiate(out[-1], time))
    return out
