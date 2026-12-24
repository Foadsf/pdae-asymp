"""Symbolic STEP geometry & topology kernel for PDE-Modelica transclusion."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree
import sympy as sp

from .expressions import parse_expression
from .lambdas import lambdify
from .step_parser import (
    StepEntity,
    StepEnum,
    StepFile,
    StepRef,
    StepTypedValue,
    UNSET,
    parse_step_file,
)


class GeometryError(ValueError):
    """Raised when a STEP geometry entity or selector cannot be resolved."""


@dataclass
class ManifoldPatch:
    """Symbolic representation of a STEP boundary face (2D) or curve (1D)."""

    name: str
    entity_id: int
    kind: str
    dim: int
    ambient_dim: int
    param_symbols: tuple[sp.Symbol, ...]
    param_ranges: tuple[tuple[float, float], ...]
    param_center: tuple[sp.Expr, ...]
    position: sp.Matrix
    unit_normal: sp.Matrix | None
    implicit_eq: sp.Expr | None
    is_closed: tuple[bool, ...] = ()
    same_sense: bool = True
    apex: sp.Expr | None = None  # second parameter at the tip of a cone
    outline: list[ManifoldPatch] = field(default_factory=list, repr=False)  # edges of a flat face, in its parameters
    _compiled: dict = field(default_factory=dict, repr=False, compare=False)

    def sample_points(
        self, n_per_axis: int = 8
    ) -> tuple[np.ndarray, list[dict[sp.Symbol, sp.Expr]]]:
        """Return parameter grid samples and SymPy substitution dicts along this patch."""
        grids = []
        for (lo, hi), closed in zip(
            self.param_ranges, self.is_closed or (False,) * self.dim
        ):
            if closed:
                grids.append(np.linspace(lo, hi, n_per_axis, endpoint=False))
            else:
                k = np.arange(1, n_per_axis + 1)
                t = 0.5 * (1.0 - np.cos((2 * k - 1) * np.pi / (2 * n_per_axis)))
                grids.append(lo + (hi - lo) * t)

        mesh = np.meshgrid(*grids, indexing="ij")
        flat = [m.ravel() for m in mesh]
        subs_list = [
            {sym: sp.Float(float(flat[j][i])) for j, sym in enumerate(self.param_symbols)}
            for i in range(len(flat[0]))
        ]
        return np.column_stack(flat), subs_list

    def evaluate(
        self,
        params: np.ndarray,
        values: dict[sp.Symbol, float | np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluate positions and unit normals at an (m, dim) array of parameters.

        `values` gives other symbols, such as the time of a moving boundary, one number for all
        points or one per point.

        Unresolved symbols give NaN positions rather than an exception.
        """
        values = values or {}

        def run(vec: sp.Matrix) -> np.ndarray:
            out = np.full((len(params), len(vec)), np.nan)
            more = sorted(vec.free_symbols - set(self.param_symbols), key=str)
            if not set(more) <= set(values):
                return out
            key = tuple(vec)
            if key not in self._compiled:
                self._compiled[key] = lambdify([*self.param_symbols, *more], list(vec), modules="numpy")
            fn = self._compiled[key]
            for j, col in enumerate(fn(*params.T, *(values[m] for m in more))):
                out[:, j] = col
            return out

        normal = run(self.unit_normal) if self.unit_normal is not None else None
        return run(self.position), normal


def _inside_loops(pts: np.ndarray, lines: list[np.ndarray], tol: float) -> np.ndarray:
    """Even-odd rule against closed polylines; points within `tol` of one count as inside."""
    inside = np.zeros(len(pts), dtype=bool)
    a = np.vstack([ln[:-1] for ln in lines])
    b = np.vstack([ln[1:] for ln in lines])
    # Where two curves meet, their end points differ by rounding; a ray must not slip through between them.
    step = 1e-12 * max(np.abs(a).max(), 1e-300)
    a, b = np.round(a / step) * step, np.round(b / step) * step
    seg = b - a
    for start in range(0, len(pts), 2048):
        px, py = pts[start : start + 2048].T
        row, k = np.nonzero((a[:, 1] > py[:, None]) != (b[:, 1] > py[:, None]))
        right = px[row] < a[k, 0] + (py[row] - a[k, 1]) * seg[k, 0] / seg[k, 1]
        inside[start : start + 2048] = np.bincount(row[right], minlength=len(px)) % 2 == 1

    length = np.linalg.norm(seg, axis=1)
    # Chords of a sampled arc sag below it; allow for that when testing "on the boundary".
    reach = tol + 1e-4 * length.max()
    outside = np.flatnonzero(~inside)
    gap, nearest = cKDTree(np.vstack(lines)).query(pts[outside], distance_upper_bound=length.max() + reach)
    close = np.isfinite(gap)
    outside, nearest = outside[close], nearest[close]
    # Vertex v of line m is adjacent to segments v - m - 1 and v - m.
    line_of = np.concatenate([np.full(len(ln), m) for m, ln in enumerate(lines)])
    for shift in (1, 0):
        s = np.clip(nearest - line_of[nearest] - shift, 0, len(a) - 1)
        rel = pts[outside] - a[s]
        t = np.clip((rel * seg[s]).sum(axis=1) / np.maximum(length[s] ** 2, 1e-300), 0.0, 1.0)
        inside[outside[np.linalg.norm(rel - t[:, None] * seg[s], axis=1) <= reach]] = True
    return inside


@dataclass
class StepGeometry:
    """Transcluded parametric STEP domain with symbolic faces, curves, and parameters."""

    name: str
    source_path: Path | None
    coord_names: tuple[str, ...]
    coord_symbols: tuple[sp.Symbol, ...]
    step_parameters: dict[str, sp.Expr]
    patches: list[ManifoldPatch]
    bbox: dict[str, tuple[float, float]]
    centroid: dict[str, sp.Expr]
    metadata: dict[str, Any] = field(default_factory=dict)
    reference_values: dict[sp.Symbol, float] = field(default_factory=dict)

    def resolve_selector(self, selector: str) -> list[ManifoldPatch]:
        """Resolve a face/edge name, `#entity_id`, or `boundary` to matching patches."""
        if selector == "boundary":
            if not self.patches:
                raise GeometryError(
                    f"STEP geometry {self.name!r} contains no boundary patches."
                )
            return list(self.patches)

        if selector.startswith("#"):
            eid = int(selector[1:])
            matches = [p for p in self.patches if p.entity_id == eid]
            if not matches:
                raise GeometryError(
                    f"No boundary patch with STEP id {selector} in {self.name!r}."
                )
            return matches

        matches = [p for p in self.patches if p.name == selector]
        if not matches:
            avail = sorted({p.name for p in self.patches if p.name})
            raise GeometryError(
                f"Boundary selector {selector!r} not found in STEP geometry {self.name!r}. "
                f"Available named patches: {avail}"
            )
        return matches

    @property
    def moving_symbols(self) -> set[sp.Symbol]:
        """Symbols other than the surface parameters, on which the boundary depends."""
        out: set[sp.Symbol] = set()
        for p in self.patches:
            normal = p.unit_normal.free_symbols if p.unit_normal is not None else set()
            out |= (p.position.free_symbols | normal) - set(p.param_symbols)
        return out

    def swept_box(self, symbol: sp.Symbol, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
        """Box around all positions of a boundary that moves with `symbol`."""
        cloud = []
        for t in np.linspace(start, end, 41):
            for p in self.patches:
                grid = np.meshgrid(*(np.linspace(a, b, 73) for a, b in p.param_ranges))
                cloud.append(p.evaluate(np.column_stack([g.ravel() for g in grid]), {symbol: t})[0])
        points = np.vstack(cloud)
        return points.min(axis=0), points.max(axis=0)

    def contains(self, points: Mapping[str, np.ndarray]) -> np.ndarray:
        """Mask of the points inside; a moving boundary is placed where it is at each point's time."""
        coords = np.column_stack([points[c] for c in self.coord_names])
        clock = {s for s in self.moving_symbols if s.name in points}
        if len(clock) != 1:
            return self.contains_points(coords)
        symbol = clock.pop()
        times = np.asarray(points[symbol.name], dtype=float)
        mask = np.zeros(len(coords), dtype=bool)
        for t in np.unique(times):
            now = times == t
            mask[now] = self.contains_points(coords[now], values={symbol: float(t)})
        return mask

    def boundary_polylines(
        self, n: int = 720, values: dict[sp.Symbol, float] | None = None
    ) -> list[np.ndarray] | None:
        """Sampled 2D boundary curves, or None unless they form closed loops.

        `values` places a moving boundary; the default is its position at the start.
        """
        if len(self.coord_names) != 2 or not self.patches:
            return None
        if values is None and "polylines" in self.metadata:
            return self.metadata["polylines"]
        lines: list[np.ndarray] | None = []
        ends: list[np.ndarray] = []
        for patch in self.patches:
            (lo, hi), closed = patch.param_ranges[0], bool(patch.is_closed and patch.is_closed[0])
            pts = patch.evaluate(np.linspace(lo, hi, n + 1)[:, None], values or self.reference_values)[0]
            if not np.all(np.isfinite(pts)):
                lines = None
                break
            lines.append(pts)
            if not closed:
                ends += [pts[0], pts[-1]]
        if lines and ends:
            arr = np.array(ends)
            tol = 1e-6 * max(np.ptp(np.vstack(lines), axis=0).max(), 1e-300)
            dist = np.linalg.norm(arr[:, None] - arr[None], axis=2)
            if np.any((dist <= tol).sum(axis=1) != 2):
                lines = None
        if values is None:
            self.metadata["polylines"] = lines
        return lines

    def contains_points(
        self, coords: np.ndarray, tol: float = 1e-7, values: dict[sp.Symbol, float] | None = None
    ) -> np.ndarray:
        """Return boolean mask for points inside (or on) the transcluded STEP domain.

        Closed 2D outlines are tested by ray parity, so holes and non-convex shapes work.
        3D bodies are tested as the intersection of their analytic face half-spaces.
        """
        lines = self.boundary_polylines(values=values)
        if lines:
            return _inside_loops(np.asarray(coords, dtype=float), lines, tol)
        n = coords.shape[0]
        mask = np.ones(n, dtype=bool)
        for j, cname in enumerate(self.coord_names if values is None else ()):  # the box at the start
            lo, hi = self.bbox[cname]
            mask &= (coords[:, j] >= lo - tol) & (coords[:, j] <= hi + tol)

        allowed = set(self.coord_symbols)
        for patch in self.patches:
            if patch.implicit_eq is None:
                continue
            implicit = patch.implicit_eq.subs(values or {})
            if implicit.free_symbols - allowed:
                continue
            fn = lambdify(self.coord_symbols, implicit, modules="numpy")
            vals = np.broadcast_to(
                np.asarray(
                    fn(*[coords[:, j] for j in range(len(self.coord_symbols))]),
                    dtype=float,
                ),
                (n,),
            )
            mask &= vals <= tol
        return mask


def _outlines(lines: list[np.ndarray]) -> list[list[tuple[int, bool]]]:
    """Which curves form each closed outline, in order, and whether each runs forward."""
    rest, loops = list(range(len(lines))), []
    while rest:
        loop = [(rest.pop(0), True)]
        start, end = lines[loop[0][0]][[0, -1]]
        while rest:
            back = float(np.linalg.norm(end - start))
            gap, k, ahead = min(
                (float(np.linalg.norm(lines[k][at] - end)), k, at == 0) for k in rest for at in (0, -1)
            )
            if back <= gap:
                break
            rest.remove(k)
            loop.append((k, ahead))
            end = lines[k][-1 if ahead else 0]
        loops.append(loop)
    return loops


def _joined(lines: list[np.ndarray], loop: list[tuple[int, bool]]) -> np.ndarray:
    return np.vstack([lines[k] if ahead else lines[k][::-1] for k, ahead in loop])


def _signed_area(ring: np.ndarray) -> float:
    x, y = (ring - ring[0]).T
    return float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])) / 2


def _to_exact(val: Any) -> sp.Expr:
    if isinstance(val, sp.Basic):
        return sp.sympify(val)
    if isinstance(val, int):
        return sp.Integer(val)
    if isinstance(val, float):
        if abs(val - round(val)) < 1e-12:
            return sp.Integer(int(round(val)))
        r = sp.nsimplify(val, rational=True, tolerance=1e-10)
        if abs(float(r.evalf()) - val) < 1e-10 and abs(r.q) <= 10_000:
            return r
        return sp.Float(val)
    if isinstance(val, StepTypedValue):
        return _to_exact(val.value)
    return sp.sympify(val)


def _norm_vec(v: sp.Matrix) -> sp.Matrix:
    nrm = sp.sqrt(sp.simplify((v.T * v)[0]))
    if nrm == 0:
        raise GeometryError("Zero-length direction vector in STEP placement.")
    return sp.simplify(v / nrm)


def _unit_vec(v: sp.Matrix, exact: bool) -> sp.Matrix:
    """Normalise; symbolic simplification is only worthwhile (and affordable) for exact numbers."""
    return _norm_vec(v) if exact else v / sp.sqrt(v.dot(v))


def _spline_point(
    terms: list[tuple[sp.Expr, sp.Expr, sp.Matrix]], rational: bool, back: dict[sp.Symbol, sp.Expr]
) -> tuple[sp.Matrix, bool]:
    """Point sum(w N P) / sum(w N) from (weight, basis, control point), in local parameters.

    `back` maps the local parameters, which start at 0 on each span, to the parameters of the
    file. Decimal data keep the local form, which is better conditioned than its expansion.
    """
    local = list(back)
    num = sum((w * n * p for w, n, p in terms), sp.zeros(3, 1))
    den = sum((w * n for w, n, _ in terms), sp.Integer(0)) if rational else sp.Integer(1)
    exact = not any(e.has(sp.Float) for e in [*num, den, *back.values()])

    def tidy(expr: sp.Expr) -> sp.Expr:
        poly = sp.Poly(sp.expand(expr), *local)
        out = sum(
            (c * sp.prod(back[v] ** k for v, k in zip(local, powers)) for powers, c in poly.terms()), sp.Integer(0)
        )
        return sp.expand(out) if exact else out

    if rational and exact:
        return sp.Matrix([sp.simplify(tidy(e) / tidy(den)) for e in num]), exact
    return sp.Matrix([tidy(e) / tidy(den) if rational else tidy(e) for e in num]), exact


def _cox_de_boor_basis(
    u: sp.Expr,
    knots: list[sp.Expr],
    degree: int,
    span: int,
) -> dict[int, sp.Expr]:
    """Compute symbolic Cox-de Boor B-spline basis functions on the active knot span."""
    n_basis = len(knots) - degree - 1
    prev: dict[int, sp.Expr] = {
        i: (sp.Integer(1) if i == span else sp.Integer(0))
        for i in range(len(knots) - 1)
    }

    for p in range(1, degree + 1):
        curr: dict[int, sp.Expr] = {}
        for i in range(max(span - p, 0), min(span + 1, len(knots) - 1 - p)):
            term1 = sp.Integer(0)
            term2 = sp.Integer(0)
            d1 = knots[i + p] - knots[i]
            if d1 != 0 and prev.get(i, 0) != 0:
                term1 = ((u - knots[i]) / d1) * prev[i]
            d2 = knots[i + p + 1] - knots[i + 1]
            if d2 != 0 and prev.get(i + 1, 0) != 0:
                term2 = ((knots[i + p + 1] - u) / d2) * prev[i + 1]
            curr[i] = sp.expand(term1 + term2)
        prev = curr

    return {i: prev.get(i, sp.Integer(0)) for i in range(n_basis)}


def _expand_knot_vector(multiplicities: list[int], knots: list[Any]) -> list[sp.Expr]:
    expanded: list[sp.Expr] = []
    for mult, kval in zip(multiplicities, knots):
        expanded.extend([_to_exact(kval)] * int(mult))
    return expanded


_SPLINE_CURVES = (
    "B_SPLINE_CURVE_WITH_KNOTS",
    "B_SPLINE_CURVE",
    "BEZIER_CURVE",
    "UNIFORM_CURVE",
    "QUASI_UNIFORM_CURVE",
)
_SPLINE_SURFACES = (
    "B_SPLINE_SURFACE_WITH_KNOTS",
    "B_SPLINE_SURFACE",
    "BEZIER_SURFACE",
    "UNIFORM_SURFACE",
    "QUASI_UNIFORM_SURFACE",
)
_SI_PREFIX = {
    "EXA": 18, "PETA": 15, "TERA": 12, "GIGA": 9, "MEGA": 6, "KILO": 3, "HECTO": 2, "DECA": 1, "DECI": -1,
    "CENTI": -2, "MILLI": -3, "MICRO": -6, "NANO": -9, "PICO": -12, "FEMTO": -15, "ATTO": -18,
}  # fmt: skip


def _default_knots(kind: str, degree: int, count: int) -> tuple[list[int], list[int]]:
    """Multiplicities and knots implied by the entity type (ISO 10303-42, default_b_spline_knots)."""
    if kind.startswith("UNIFORM"):
        n = count + degree + 1
        return [1] * n, [i - degree for i in range(n)]
    inner = degree if kind.startswith("BEZIER") else 1
    spans = (count - 1) // degree if kind.startswith("BEZIER") else count - degree
    return [degree + 1, *[inner] * (spans - 1), degree + 1], list(range(spans + 1))


def _is_false(value: Any) -> bool:
    return isinstance(value, StepEnum) and value.name == "F"


def _knot_spans(knots: list[float], degree: int) -> list[tuple[int, float, float]]:
    """Non-empty knot intervals (index, start, end); the spline is one polynomial on each."""
    return [
        (k, knots[k], knots[k + 1]) for k in range(degree, len(knots) - degree - 1) if knots[k + 1] > knots[k]
    ]


def _as_list(item: ManifoldPatch | list[ManifoldPatch]) -> list[ManifoldPatch]:
    return item if isinstance(item, list) else [item]


# Dimensions that can be changed by their place in the file, such as `#20.radius`.
_DIMENSIONS = {
    "CIRCLE": {"radius": 2},
    "ELLIPSE": {"semi_axis_1": 2, "semi_axis_2": 3},
    "CYLINDRICAL_SURFACE": {"radius": 2},
    "SPHERICAL_SURFACE": {"radius": 2},
    "CONICAL_SURFACE": {"radius": 2, "semi_angle": 3},
    "TOROIDAL_SURFACE": {"major_radius": 2, "minor_radius": 3},
}
_VECTORS = {"CARTESIAN_POINT": "coordinates", "DIRECTION": "direction_ratios"}


class StepGeometryBuilder:
    """Resolves a parsed `StepFile` + parameter bindings into a `StepGeometry`."""

    def __init__(
        self,
        step_file: StepFile,
        name: str,
        coord_names: tuple[str, ...],
        coord_symbols: tuple[sp.Symbol, ...],
        param_overrides: dict[str, sp.Expr] | None = None,
        reference_values: dict[sp.Symbol, float] | None = None,
    ) -> None:
        self.sf = step_file
        self.name = name
        self.coord_names = coord_names
        self.coord_symbols = coord_symbols
        self.ambient_dim = len(coord_names)
        if self.ambient_dim not in (2, 3):
            raise GeometryError(
                "Transcluded STEP geometry requires 2 or 3 spatial coordinates."
            )

        self.param_overrides = dict(param_overrides or {})
        # Values (e.g. t = t0) at which a moving geometry is measured numerically.
        # The coordinates of the part are none of them, although an earlier part may have given them a range.
        self.reference_values = {s: v for s, v in (reference_values or {}).items() if s not in coord_symbols}
        self.step_params: dict[str, sp.Expr] = {}
        self.attr_bindings: dict[tuple[int, str], sp.Expr] = {}
        self.consulted: dict[tuple[int, str], sp.Expr] = {}  # what the shape depends on
        self.moved: dict[int, sp.Matrix] = {}  # vertices that follow a changed dimension

        self._extract_iso10303_108_parameters()
        self._refuse_assemblies()
        self.radian = self._unit("PLANE_ANGLE_UNIT")[0]

    def _records(self, kind: str) -> Iterator[tuple[StepEntity, list[Any]]]:
        """All instances of an entity type, whether written simply or as part of a complex one."""
        for ent in self.sf.entities.values():
            if kind in ent.components:
                yield ent, ent.components[kind]
            elif ent.entity_type == kind and not ent.components:
                yield ent, ent.args

    def _refuse_assemblies(self) -> None:
        for kind in ("MAPPED_ITEM", "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"):
            if any(True for _ in self._records(kind)):
                raise GeometryError(
                    f"The STEP file of {self.name!r} is an assembly with placed components ({kind}); export a single part."
                )

    def _unit(self, kind: str) -> tuple[sp.Expr, str]:
        """Size of the file's length or plane angle unit in metres or radians, and its name."""
        members = {ent.entity_id: ent for ent, _ in self._records(kind)}
        used: dict[sp.Expr, str] = {}
        for _, args in self._records("GLOBAL_UNIT_ASSIGNED_CONTEXT"):
            for ref in args[0] if args and isinstance(args[0], list) else []:
                if isinstance(ref, StepRef) and ref.entity_id in members:
                    factor, label = self._unit_factor(members[ref.entity_id])
                    used[factor] = label
        if len(used) > 1:
            raise GeometryError(f"The STEP file of {self.name!r} mixes units: {sorted(used.values())}.")
        return next(iter(used.items())) if used else (sp.Integer(1), "")

    def _unit_factor(self, ent: StepEntity) -> tuple[sp.Expr, str]:
        if "SI_UNIT" in ent.components:
            prefix, name = ent.components["SI_UNIT"][-2:]
            power = _SI_PREFIX.get(prefix.name, 0) if isinstance(prefix, StepEnum) else 0
            text = (prefix.name if isinstance(prefix, StepEnum) else "") + name.name
            return sp.Integer(10) ** power, text.lower()
        if "CONVERSION_BASED_UNIT" in ent.components:
            label, ref = ent.components["CONVERSION_BASED_UNIT"][:2]
            measure = self._ent(ref)
            args = measure.components.get("MEASURE_WITH_UNIT", measure.args)
            value = _to_exact(args[0])
            if abs(float(value) - np.pi / 180) < 1e-6:
                value = sp.pi / 180  # files carry a rounded decimal
            return value * self._unit_factor(self._ent(args[1]))[0], str(label).lower()
        raise GeometryError(f"Unsupported unit definition #{ent.entity_id} in the STEP file of {self.name!r}.")

    def _basis_curve(self, ref: Any) -> tuple[StepEntity, bool, set[int]]:
        """Follow surface and trimmed curves to the 3D curve; also report its sense and the ids used."""
        sense, ids = True, set()
        ent = self._ent(ref)
        while ent.entity_type in ("SURFACE_CURVE", "SEAM_CURVE", "INTERSECTION_CURVE", "TRIMMED_CURVE"):
            ids.add(ent.entity_id)
            if ent.entity_type == "TRIMMED_CURVE" and _is_false(ent.args[4]):
                sense = not sense
            ent = self._ent(ent.args[1])
        return ent, sense, ids | {ent.entity_id}

    def _ent(self, ref: Any) -> StepEntity:
        if not isinstance(ref, StepRef) or ref.entity_id not in self.sf.entities:
            raise GeometryError(f"Invalid STEP entity reference: {ref!r}")
        return self.sf.entities[ref.entity_id]

    def _extract_iso10303_108_parameters(self) -> None:
        """Extract ISO 10303-108 parameters, measure items, and `@param`/`@bind` pragmas."""
        var_id_to_name: dict[int, str] = {}

        for eid, ent in self.sf.entities.items():
            et = ent.entity_type
            if et == "BOUND_VARIATIONAL_PARAMETER" and len(ent.args) >= 3:
                pname = str(ent.args[0])
                default_val = (
                    _to_exact(ent.args[2])
                    if ent.args[2] is not UNSET
                    else sp.Symbol(pname)
                )
                self.step_params[pname] = self.param_overrides.get(pname, default_val)
                var_id_to_name[eid] = pname
            elif et in (
                "UNBOUND_VARIATIONAL_PARAMETER",
                "REAL_NUMERIC_VARIABLE",
                "INT_NUMERIC_VARIABLE",
            ):
                pname = str(ent.args[0])
                default_val = sp.Symbol(pname)
                if (
                    len(ent.args) >= 3
                    and ent.args[2] is not UNSET
                    and not isinstance(ent.args[2], str)
                ):
                    default_val = _to_exact(ent.args[2])
                self.step_params[pname] = self.param_overrides.get(pname, default_val)
                var_id_to_name[eid] = pname
            elif et == "MEASURE_REPRESENTATION_ITEM" and len(ent.args) >= 2:
                pname = str(ent.args[0])
                if pname:
                    default_val = _to_exact(ent.args[1])
                    self.step_params[pname] = self.param_overrides.get(
                        pname, default_val
                    )
                    var_id_to_name[eid] = pname

        for pname, expr_str in self.sf.pragma_params.items():
            default_val = parse_expression(expr_str, self.step_params)
            self.step_params[pname] = self.param_overrides.get(pname, default_val)

        direct = {k: v for k, v in self.param_overrides.items() if k.startswith("#")}
        unknown = sorted(set(self.param_overrides) - set(self.step_params) - set(direct))
        if unknown:
            raise GeometryError(
                f"STEP parameter(s) {unknown} not found in geometry {self.name!r}. "
                f"Available: {sorted(self.step_params) or 'none'}. Dimensions without a name are set by their "
                "place in the file, such as #20.radius; --inspect-step lists them."
            )

        for ent in self.sf.entities.values():
            if ent.entity_type == "INSTANCE_ATTRIBUTE_REFERENCE" and len(ent.args) >= 3:
                target = ent.args[0]
                attr = str(ent.args[1])
                source = ent.args[2]
                if isinstance(target, StepRef):
                    if isinstance(source, StepRef) and source.entity_id in var_id_to_name:
                        pname = var_id_to_name[source.entity_id]
                        self.attr_bindings[(target.entity_id, attr)] = self.step_params[
                            pname
                        ]
                    elif isinstance(source, str):
                        self.attr_bindings[(target.entity_id, attr)] = parse_expression(
                            source, self.step_params
                        )

        for eid, attr, expr_str in self.sf.pragma_bindings:
            self.attr_bindings[(eid, attr)] = parse_expression(expr_str, self.step_params)

        for key, value in direct.items():
            self.attr_bindings[self._dimension(key)] = sp.sympify(value)
            self.step_params[key] = sp.sympify(value)
        self.direct = direct

    def _dimension(self, key: str) -> tuple[int, str]:
        """Entity and attribute of `#20.radius` or `#7.coordinates[0]`."""
        eid, _, attr = key[1:].partition(".")
        ent = self.sf.entities.get(int(eid))
        if ent is None:
            raise GeometryError(f"There is no entity #{eid} in the STEP file of {self.name!r}.")
        names = list(_DIMENSIONS.get(ent.entity_type, ()))
        if ent.entity_type in _VECTORS:
            names = [f"{_VECTORS[ent.entity_type]}[{i}]" for i in range(3)]
        if attr not in names:
            raise GeometryError(
                f"{key!r} is not a dimension: #{eid} is a {ent.entity_type}"
                + (f" with {', '.join(names)}." if names else ", which has none.")
            )
        return int(eid), attr

    def _dimensions(self) -> dict[str, str]:
        """Everything that can be changed by its place in the file, with the values in use."""
        for key in self.direct:
            if self._dimension(key) not in self.consulted:
                raise GeometryError(f"{key} has no influence on the shape of {self.name!r}; --inspect-step lists what has.")
        out: dict[str, str] = {}
        for (eid, attr), value in sorted(self.consulted.items()):
            kind = self.sf.entities[eid].entity_type
            if attr in _DIMENSIONS.get(kind, ()):
                out[f"#{eid}.{attr}"] = str(value)
            elif kind == "CARTESIAN_POINT" and attr == "coordinates[0]":
                out[f"#{eid}.coordinates"] = str(tuple(self.consulted[eid, f"coordinates[{i}]"] for i in range(3)))
        return out

    # ------------------------------------------------------------------------ vertices

    def _vertex(self, ref: StepRef) -> sp.Matrix:
        ent = self._ent(ref)
        if ent.entity_id in self.moved:
            return self.moved[ent.entity_id]
        known = dict(self.consulted)
        point = self._point_3d(ent.args[1])
        self.consulted = known  # a vertex lies where edges meet; it is no dimension
        return point

    def _move_vertices(self) -> None:
        """A changed dimension moves curves and faces; the vertices go to where these meet now."""
        meeting: dict[int, list[sp.Expr]] = {}
        for ent in list(self.sf.entities.values()):
            if self.ambient_dim == 2 and ent.entity_type == "EDGE_CURVE":
                curve, _, _ = self._basis_curve(ent.args[3])
                patches = _as_list(self._build_curve_patch(curve, "", ent.entity_id, True, []))
                corners = [r for r in ent.args[1:3] if isinstance(r, StepRef)]
            elif self.ambient_dim == 3 and ent.entity_type in ("ADVANCED_FACE", "FACE_SURFACE"):
                patches = _as_list(self._build_surface_patch(self._ent(ent.args[2]), "", ent.entity_id, True, []))
                corners = self._face_vertices(ent)
            else:
                continue
            for ref in corners:
                equations = meeting.setdefault(ref.entity_id, [])
                equations += [p.implicit_eq for p in patches[:1] if p.implicit_eq is not None]
        if meeting and any(sp.sympify(v).free_symbols for v in self.direct.values()):
            raise GeometryError(
                f"A dimension of {self.name!r} that varies in time needs edges without vertices, such as a full circle."
            )
        axes, n = self.coord_symbols, self.ambient_dim
        changed = {self._dimension(k)[0] for k in self.direct}
        for vid, equations in meeting.items():
            point = self._ent(StepRef(vid)).args[1]
            known = dict(self.consulted)
            old = np.array([float(v) for v in self._point_3d(point)])
            self.consulted = known
            if not equations:
                continue
            f = lambdify(axes, equations, "numpy")
            jac = lambdify(axes, [[sp.diff(e, a) for a in axes] for e in equations], "numpy")
            x = old[:n].copy()
            for _ in range(60):
                step = np.linalg.lstsq(np.array(jac(*x), dtype=float), np.array(f(*x), dtype=float), rcond=1e-9)[0]
                x -= step
                if np.linalg.norm(step) <= 1e-14 * max(1.0, np.linalg.norm(x)):
                    break
            slopes = np.linalg.norm(np.array(jac(*x), dtype=float), axis=1)
            gap = np.max(np.abs(np.array(f(*x), dtype=float)) / np.maximum(slopes, 1e-300))
            size = max(1.0, float(np.linalg.norm(old)))
            if not np.isfinite(gap) or gap > 1e-7 * size:
                raise GeometryError(f"With the changed dimensions the edges of {self.name!r} no longer meet near vertex #{vid}.")
            if point.entity_id in changed and np.linalg.norm(x - old[:n]) > 1e-6 * size:
                raise GeometryError(
                    f"#{point.entity_id} is a vertex of {self.name!r} and cannot leave its edges; "
                    "change the radius or the starting point of an edge instead."
                )
            if np.linalg.norm(x - old[:n]) > 1e-9 * size:
                self.moved[vid] = sp.Matrix([sp.Float(v, 17) for v in (*x, *old[n:])])

    def _bound_attr(self, eid: int, attr_name: str, fallback_val: Any) -> sp.Expr:
        value = self.attr_bindings[eid, attr_name] if (eid, attr_name) in self.attr_bindings else _to_exact(fallback_val)
        self.consulted[eid, attr_name] = value
        return value

    def _point_3d(self, ref: StepRef) -> sp.Matrix:
        ent = self._ent(ref)
        if ent.entity_type != "CARTESIAN_POINT":
            raise GeometryError(f"Expected CARTESIAN_POINT, got {ent.entity_type}")
        coords = list(ent.args[1])
        while len(coords) < 3:
            coords.append(0.0)
        vals = [
            self._bound_attr(ent.entity_id, f"coordinates[{i}]", coords[i])
            for i in range(3)
        ]
        return sp.Matrix(vals)

    def _direction_3d(self, ref: StepRef) -> sp.Matrix:
        ent = self._ent(ref)
        if ent.entity_type != "DIRECTION":
            raise GeometryError(f"Expected DIRECTION, got {ent.entity_type}")
        ratios = list(ent.args[1])
        while len(ratios) < 3:
            ratios.append(0.0)
        vals = [
            self._bound_attr(ent.entity_id, f"direction_ratios[{i}]", ratios[i])
            for i in range(3)
        ]
        return _norm_vec(sp.Matrix(vals))

    def _placement_frame(
        self, ref: StepRef
    ) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix, sp.Matrix]:
        """Return `(origin, e1, e2, e3)` for `AXIS2_PLACEMENT_3D` or `AXIS2_PLACEMENT_2D`."""
        ent = self._ent(ref)
        origin = self._point_3d(ent.args[1])

        if ent.entity_type == "AXIS2_PLACEMENT_2D":
            e3 = sp.Matrix([0, 0, 1])
            e1 = (
                self._direction_3d(ent.args[2])
                if len(ent.args) > 2 and ent.args[2] is not UNSET
                else sp.Matrix([1, 0, 0])
            )
            e2 = _norm_vec(e3.cross(e1))
            return origin, e1, e2, e3

        if ent.entity_type != "AXIS2_PLACEMENT_3D":
            raise GeometryError(
                f"Expected AXIS2_PLACEMENT_3D/2D, got {ent.entity_type}"
            )

        e3 = (
            self._direction_3d(ent.args[2])
            if len(ent.args) > 2 and ent.args[2] is not UNSET
            else sp.Matrix([0, 0, 1])
        )
        if len(ent.args) > 3 and ent.args[3] is not UNSET:
            ref_dir = self._direction_3d(ent.args[3])
            ortho = ref_dir - (ref_dir.dot(e3)) * e3
            if sp.simplify((ortho.T * ortho)[0]) == 0:
                ref_dir = None
            else:
                e1 = _norm_vec(ortho)
                e2 = _norm_vec(e3.cross(e1))
                return origin, e1, e2, e3

        cand = sp.Matrix([1, 0, 0])
        if sp.simplify((cand.cross(e3)).norm()) == 0:
            cand = sp.Matrix([0, 1, 0])
        e1 = _norm_vec(cand - (cand.dot(e3)) * e3)
        e2 = _norm_vec(e3.cross(e1))
        return origin, e1, e2, e3

    def _project_vec(self, vec3: sp.Matrix) -> sp.Matrix:
        return vec3[: self.ambient_dim, :]

    def _collect_face_vertices(self, face_ent: StepEntity) -> list[sp.Matrix]:
        return [self._vertex(ref) for ref in self._face_vertices(face_ent)]

    def _face_vertices(self, face_ent: StepEntity) -> list[StepRef]:
        """Traverse FACE_BOUND -> EDGE_LOOP -> ORIENTED_EDGE -> EDGE_CURVE -> VERTEX_POINT."""
        verts: list[StepRef] = []
        bounds = (
            face_ent.args[1]
            if len(face_ent.args) > 1 and isinstance(face_ent.args[1], list)
            else []
        )
        for bref in bounds:
            if not isinstance(bref, StepRef):
                continue
            bent = self._ent(bref)
            if len(bent.args) < 2 or not isinstance(bent.args[1], StepRef):
                continue
            loop = self._ent(bent.args[1])
            if loop.entity_type == "EDGE_LOOP" and len(loop.args) > 1:
                for oeref in loop.args[1]:
                    oe = self._ent(oeref)
                    ec = self._ent(oe.args[3])
                    if ec.entity_type == "EDGE_CURVE":
                        for vref in (ec.args[1], ec.args[2]):
                            if isinstance(vref, StepRef):
                                if self._ent(vref).entity_type == "VERTEX_POINT":
                                    verts.append(vref)
            elif loop.entity_type == "VERTEX_LOOP" and len(loop.args) > 1:
                if self._ent(loop.args[1]).entity_type == "VERTEX_POINT":
                    verts.append(loop.args[1])
        return verts

    def _face_outline(self, face_ent: StepEntity, surf_ent: StepEntity) -> list[ManifoldPatch]:
        """The edges of a flat face as curves in its two parameters; nothing if they are not all known curves."""
        if surf_ent.entity_type != "PLANE" or self.ambient_dim != 3:
            return []
        p0, e1, e2, _ = self._placement_frame(surf_ent.args[1])
        out: dict[int, list[ManifoldPatch]] = {}
        for bound in face_ent.args[1]:
            loop = self._ent(self._ent(bound).args[1])
            if loop.entity_type != "EDGE_LOOP":
                return []
            for oriented in loop.args[1]:
                edge = self._ent(self._ent(oriented).args[3])
                if edge.entity_id in out:  # an edge that is passed twice, once in each direction, bounds nothing
                    del out[edge.entity_id]
                    continue
                try:
                    curve, forward, _ = self._basis_curve(edge.args[3])
                    sense = forward != (len(edge.args) > 4 and _is_false(edge.args[4]))
                    ends = [self._vertex(ref) for ref in edge.args[1:3]]
                    found = _as_list(self._build_curve_patch(curve, "", edge.entity_id, sense, ends))
                except GeometryError:
                    return []
                flat = lambda x: sp.Matrix([sp.simplify((x - p0).dot(e1)), sp.simplify((x - p0).dot(e2))])  # noqa: E731
                out[edge.entity_id] = [
                    replace(c, position=flat(c.position), ambient_dim=2, unit_normal=None, implicit_eq=None, _compiled={})
                    for c in found
                ]
        return [c for found in out.values() for c in found]

    def _eval_vec_numeric(self, vec: sp.Matrix) -> np.ndarray | None:
        vec = vec.subs(self.reference_values)
        if vec.free_symbols:
            return None
        return np.array(vec.evalf(), dtype=float).ravel()

    def _build_surface_patch(
        self,
        surf_ent: StepEntity,
        label: str,
        owner_id: int,
        same_sense: bool,
        face_verts: list[sp.Matrix],
    ) -> ManifoldPatch | list[ManifoldPatch]:
        s, w = sp.symbols("_s _w", real=True)
        sense = sp.Integer(1) if same_sense else sp.Integer(-1)
        x_vec = sp.Matrix(list(self.coord_symbols))
        et = surf_ent.entity_type
        sid = surf_ent.entity_id

        num_verts = [
            v for v in (self._eval_vec_numeric(p) for p in face_verts) if v is not None
        ]

        if et == "PLANE":
            p0, e1, e2, e3 = self._placement_frame(surf_ent.args[1])
            pos3 = p0 + s * e1 + w * e2
            n3 = sense * e3
            p0_a = self._project_vec(p0)
            n_a = self._project_vec(n3)
            implicit = sp.expand((x_vec - p0_a).dot(n_a))

            s_rng, w_rng = (-1.0, 1.0), (-1.0, 1.0)
            p0_n = self._eval_vec_numeric(p0)
            e1_n = self._eval_vec_numeric(e1)
            e2_n = self._eval_vec_numeric(e2)
            if num_verts and p0_n is not None and e1_n is not None and e2_n is not None:
                s_vals = [float(np.dot(v - p0_n, e1_n)) for v in num_verts]
                w_vals = [float(np.dot(v - p0_n, e2_n)) for v in num_verts]
                if max(s_vals) > min(s_vals):
                    s_rng = (min(s_vals), max(s_vals))
                if max(w_vals) > min(w_vals):
                    w_rng = (min(w_vals), max(w_vals))

            return ManifoldPatch(
                name=label,
                entity_id=owner_id,
                kind=et,
                dim=2,
                ambient_dim=self.ambient_dim,
                param_symbols=(s, w),
                param_ranges=(s_rng, w_rng),
                param_center=(sp.Integer(0), sp.Integer(0)),
                position=self._project_vec(pos3),
                unit_normal=n_a,
                implicit_eq=implicit,
                is_closed=(False, False),
                same_sense=same_sense,
            )

        if et == "CYLINDRICAL_SURFACE":
            p0, e1, e2, e3 = self._placement_frame(surf_ent.args[1])
            R = self._bound_attr(sid, "radius", surf_ent.args[2])
            radial = sp.cos(s) * e1 + sp.sin(s) * e2
            pos3 = p0 + R * radial + w * e3
            n3 = sense * radial
            p0_a = self._project_vec(p0)
            e3_a = self._project_vec(e3)
            dx = x_vec - p0_a
            axial = dx.dot(e3_a) * e3_a
            perp = dx - axial
            implicit = sp.expand(sense * (perp.dot(perp) - R**2))

            w_rng = (0.0, 1.0)
            p0_n = self._eval_vec_numeric(p0)
            e3_n = self._eval_vec_numeric(e3)
            if num_verts and p0_n is not None and e3_n is not None:
                w_vals = [float(np.dot(v - p0_n, e3_n)) for v in num_verts]
                if max(w_vals) > min(w_vals):
                    w_rng = (min(w_vals), max(w_vals))

            return ManifoldPatch(
                name=label,
                entity_id=owner_id,
                kind=et,
                dim=2,
                ambient_dim=self.ambient_dim,
                param_symbols=(s, w),
                param_ranges=((0.0, 2.0 * np.pi), w_rng),
                param_center=(sp.Integer(0), _to_exact(0.5 * (w_rng[0] + w_rng[1]))),
                position=self._project_vec(pos3),
                unit_normal=self._project_vec(n3),
                implicit_eq=implicit,
                is_closed=(True, False),
                same_sense=same_sense,
            )

        if et == "SPHERICAL_SURFACE":
            p0, e1, e2, e3 = self._placement_frame(surf_ent.args[1])
            R = self._bound_attr(sid, "radius", surf_ent.args[2])
            unit_r = sp.cos(w) * (sp.cos(s) * e1 + sp.sin(s) * e2) + sp.sin(w) * e3
            pos3 = p0 + R * unit_r
            n3 = sense * unit_r
            dx = x_vec - self._project_vec(p0)
            implicit = sp.expand(sense * (dx.dot(dx) - R**2))

            return ManifoldPatch(
                name=label,
                entity_id=owner_id,
                kind=et,
                dim=2,
                ambient_dim=self.ambient_dim,
                param_symbols=(s, w),
                param_ranges=((0.0, 2.0 * np.pi), (-0.5 * np.pi, 0.5 * np.pi)),
                param_center=(sp.Integer(0), sp.Integer(0)),
                position=self._project_vec(pos3),
                unit_normal=self._project_vec(n3),
                implicit_eq=implicit,
                is_closed=(True, False),
                same_sense=same_sense,
            )

        if et == "CONICAL_SURFACE":
            p0, e1, e2, e3 = self._placement_frame(surf_ent.args[1])
            R = self._bound_attr(sid, "radius", surf_ent.args[2])
            alpha = self._bound_attr(sid, "semi_angle", surf_ent.args[3]) * self.radian
            radial = sp.cos(s) * e1 + sp.sin(s) * e2
            pos3 = p0 + (R + w * sp.sin(alpha)) * radial + w * sp.cos(alpha) * e3
            n3 = sense * (sp.cos(alpha) * radial - sp.sin(alpha) * e3)
            slope = sp.tan(alpha) if alpha.free_symbols else _to_exact(float(sp.tan(alpha)))
            e3_a = self._project_vec(e3)
            dx = x_vec - self._project_vec(p0)
            along = dx.dot(e3_a)
            perp = dx - along * e3_a
            implicit = sp.expand(sense * (perp.dot(perp) - (R + along * slope) ** 2))
            w_rng = (0.0, 1.0)
            p0_n = self._eval_vec_numeric(p0)
            e3_n = self._eval_vec_numeric(e3)
            if num_verts and p0_n is not None and e3_n is not None:
                c_a = float(sp.cos(alpha).evalf()) if not alpha.free_symbols else 1.0
                if abs(c_a) > 1e-12:
                    w_vals = [float(np.dot(v - p0_n, e3_n)) / c_a for v in num_verts]
                    if max(w_vals) > min(w_vals):
                        w_rng = (min(w_vals), max(w_vals))

            return ManifoldPatch(
                name=label,
                entity_id=owner_id,
                kind=et,
                dim=2,
                ambient_dim=self.ambient_dim,
                param_symbols=(s, w),
                param_ranges=((0.0, 2.0 * np.pi), w_rng),
                param_center=(sp.Integer(0), _to_exact(0.5 * (w_rng[0] + w_rng[1]))),
                position=self._project_vec(pos3),
                unit_normal=self._project_vec(n3),
                implicit_eq=implicit,
                apex=-R / sp.sin(alpha),
                is_closed=(True, False),
                same_sense=same_sense,
            )

        if et == "TOROIDAL_SURFACE":
            p0, e1, e2, e3 = self._placement_frame(surf_ent.args[1])
            R_maj = self._bound_attr(sid, "major_radius", surf_ent.args[2])
            r_min = self._bound_attr(sid, "minor_radius", surf_ent.args[3])
            radial = sp.cos(s) * e1 + sp.sin(s) * e2
            pos3 = p0 + (R_maj + r_min * sp.cos(w)) * radial + r_min * sp.sin(w) * e3
            n3 = sense * (sp.cos(w) * radial + sp.sin(w) * e3)
            return ManifoldPatch(
                name=label,
                entity_id=owner_id,
                kind=et,
                dim=2,
                ambient_dim=self.ambient_dim,
                param_symbols=(s, w),
                param_ranges=((0.0, 2.0 * np.pi), (0.0, 2.0 * np.pi)),
                param_center=(sp.Integer(0), sp.Integer(0)),
                position=self._project_vec(pos3),
                unit_normal=self._project_vec(n3),
                implicit_eq=None,
                is_closed=(True, True),
                same_sense=same_sense,
            )

        if et in _SPLINE_SURFACES:
            return self._build_bspline_surface_patch(surf_ent, label, owner_id, same_sense)

        raise GeometryError(f"Unsupported STEP surface entity type: {et!r} (#{sid})")

    def _build_bspline_surface_patch(
        self,
        surf_ent: StepEntity,
        label: str,
        owner_id: int,
        same_sense: bool,
    ) -> list[ManifoldPatch]:
        s, w = sp.symbols("_s _w", real=True)
        sense = sp.Integer(1) if same_sense else sp.Integer(-1)

        if surf_ent.components:
            bs = surf_ent.components["B_SPLINE_SURFACE"]
            u_deg, v_deg = int(bs[0]), int(bs[1])
            cp_grid_refs = bs[2]
            kind = next((k for k in _SPLINE_SURFACES if k in surf_ent.components and k != "B_SPLINE_SURFACE"), "")
            explicit = surf_ent.components.get("B_SPLINE_SURFACE_WITH_KNOTS")
            weights_grid = (
                surf_ent.components["RATIONAL_B_SPLINE_SURFACE"][0]
                if "RATIONAL_B_SPLINE_SURFACE" in surf_ent.components
                else None
            )
        else:
            a = surf_ent.args
            u_deg, v_deg, cp_grid_refs = int(a[1]), int(a[2]), a[3]
            kind, explicit = surf_ent.entity_type, a[8:12]
            weights_grid = None
        if explicit:
            u_mults, v_mults, u_knots_raw, v_knots_raw = explicit[:4]
        else:
            u_mults, u_knots_raw = _default_knots(kind, u_deg, len(cp_grid_refs))
            v_mults, v_knots_raw = _default_knots(kind, v_deg, len(cp_grid_refs[0]))

        u_knots = _expand_knot_vector(u_mults, u_knots_raw)
        v_knots = _expand_knot_vector(v_mults, v_knots_raw)
        u_kn_num = [float(k.evalf()) for k in u_knots]
        v_kn_num = [float(k.evalf()) for k in v_knots]

        patches = []
        for u_span, u_lo, u_hi in _knot_spans(u_kn_num, u_deg):
            for v_span, v_lo, v_hi in _knot_spans(v_kn_num, v_deg):
                du, dv = sp.Dummy(), sp.Dummy()
                Nu = _cox_de_boor_basis(u_knots[u_span] + du, u_knots, u_deg, u_span)
                Nv = _cox_de_boor_basis(v_knots[v_span] + dv, v_knots, v_deg, v_span)
                terms = [
                    (
                        _to_exact(weights_grid[i][j]) if weights_grid is not None else sp.Integer(1),
                        Nu[i] * Nv[j],
                        self._point_3d(cp_grid_refs[i][j]),
                    )
                    for i in Nu
                    for j in Nv
                    if Nu[i] != 0 and Nv[j] != 0
                ]
                back = {du: s - u_knots[u_span], dv: w - v_knots[v_span]}
                pos3, exact = _spline_point(terms, weights_grid is not None, back)
                n3 = sense * _unit_vec(pos3.diff(s).cross(pos3.diff(w)), exact)
                patches.append(
                    ManifoldPatch(
                        name=label,
                        entity_id=owner_id,
                        kind="B_SPLINE_SURFACE_WITH_KNOTS",
                        dim=2,
                        ambient_dim=self.ambient_dim,
                        param_symbols=(s, w),
                        param_ranges=((u_lo, u_hi), (v_lo, v_hi)),
                        param_center=(_to_exact(0.5 * (u_lo + u_hi)), _to_exact(0.5 * (v_lo + v_hi))),
                        position=self._project_vec(pos3),
                        unit_normal=self._project_vec(n3),
                        implicit_eq=None,
                        is_closed=(False, False),
                        same_sense=same_sense,
                    )
                )
        return patches

    def _arc_range(
        self,
        p0: sp.Matrix,
        e1: sp.Matrix,
        e2: sp.Matrix,
        a: Any,
        b: Any,
        end_verts: list[sp.Matrix],
        same_sense: bool,
    ) -> tuple[tuple[float, float], bool, sp.Expr]:
        """Parameter interval of an arc trimmed by its edge vertices (full turn if untrimmed)."""
        full = (0.0, 2.0 * np.pi), True, sp.Integer(0)
        nums = [self._eval_vec_numeric(v) for v in (p0, e1, e2, *end_verts)]
        if len(end_verts) != 2 or any(v is None for v in nums):
            return full
        o, u, w, start, end = nums
        if np.linalg.norm(start - end) <= 1e-9 * max(1.0, np.linalg.norm(start - o)):
            return full
        a, b = (float(sp.sympify(v).subs(self.reference_values)) for v in (a, b))
        angles = [np.arctan2(np.dot(v - o, w) / b, np.dot(v - o, u) / a) for v in (start, end)]
        lo, hi = angles if same_sense else angles[::-1]
        while hi <= lo:
            hi += 2.0 * np.pi
        return (lo, hi), False, _to_exact(0.5 * (lo + hi))

    def _build_curve_patch(
        self,
        curve_ent: StepEntity,
        label: str,
        owner_id: int,
        same_sense: bool,
        end_verts: list[sp.Matrix],
    ) -> ManifoldPatch | list[ManifoldPatch]:
        s = sp.Symbol("_s", real=True)
        sense = sp.Integer(1) if same_sense else sp.Integer(-1)
        x_vec = sp.Matrix(list(self.coord_symbols))
        et = curve_ent.entity_type
        cid = curve_ent.entity_id

        if et == "CIRCLE":
            p0, e1, e2, _ = self._placement_frame(curve_ent.args[1])
            R = self._bound_attr(cid, "radius", curve_ent.args[2])
            radial = sp.cos(s) * e1 + sp.sin(s) * e2
            pos3 = p0 + R * radial
            n3 = sense * radial
            dx = x_vec - self._project_vec(p0)
            implicit = sp.expand(sense * (dx.dot(dx) - R**2))
            rng, closed, center = self._arc_range(p0, e1, e2, 1.0, 1.0, end_verts, same_sense)

            return ManifoldPatch(
                name=label,
                entity_id=owner_id,
                kind=et,
                dim=1,
                ambient_dim=self.ambient_dim,
                param_symbols=(s,),
                param_ranges=(rng,),
                param_center=(center,),
                position=self._project_vec(pos3),
                unit_normal=self._project_vec(n3),
                implicit_eq=implicit,
                is_closed=(closed,),
                same_sense=same_sense,
            )

        if et == "ELLIPSE":
            p0, e1, e2, e3 = self._placement_frame(curve_ent.args[1])
            a_axis = self._bound_attr(cid, "semi_axis_1", curve_ent.args[2])
            b_axis = self._bound_attr(cid, "semi_axis_2", curve_ent.args[3])
            pos3 = p0 + a_axis * sp.cos(s) * e1 + b_axis * sp.sin(s) * e2
            tangent = -a_axis * sp.sin(s) * e1 + b_axis * sp.cos(s) * e2
            n3 = sense * _norm_vec(tangent.cross(e3))
            dx = x_vec - self._project_vec(p0)
            u_c = dx.dot(self._project_vec(e1))
            v_c = dx.dot(self._project_vec(e2))
            implicit = sp.expand(
                sense * ((u_c / a_axis) ** 2 + (v_c / b_axis) ** 2 - 1)
            )
            rng, closed, center = self._arc_range(p0, e1, e2, a_axis, b_axis, end_verts, same_sense)

            return ManifoldPatch(
                name=label,
                entity_id=owner_id,
                kind=et,
                dim=1,
                ambient_dim=self.ambient_dim,
                param_symbols=(s,),
                param_ranges=(rng,),
                param_center=(center,),
                position=self._project_vec(pos3),
                unit_normal=self._project_vec(n3),
                implicit_eq=implicit,
                is_closed=(closed,),
                same_sense=same_sense,
            )

        if et == "LINE":
            p0 = self._point_3d(curve_ent.args[1])
            vec_ent = self._ent(curve_ent.args[2])
            if vec_ent.entity_type == "VECTOR":
                d_dir = self._direction_3d(vec_ent.args[1])
                mag = self._bound_attr(vec_ent.entity_id, "magnitude", vec_ent.args[2])
                d_vec = mag * d_dir
            else:
                d_vec = self._direction_3d(curve_ent.args[2])

            pos3 = p0 + s * d_vec
            e_z = sp.Matrix([0, 0, 1])
            n3 = (
                sense * _norm_vec(d_vec.cross(e_z))
                if self.ambient_dim == 2
                else None
            )
            implicit = (
                sp.expand(
                    (x_vec - self._project_vec(p0)).dot(self._project_vec(n3))
                )
                if n3 is not None
                else None
            )

            s_rng = (0.0, 1.0)
            p0_n = self._eval_vec_numeric(p0)
            d_n = self._eval_vec_numeric(d_vec)
            num_verts = [
                v for v in (self._eval_vec_numeric(p) for p in end_verts) if v is not None
            ]
            if len(num_verts) >= 2 and p0_n is not None and d_n is not None:
                denom = float(np.dot(d_n, d_n))
                if denom > 1e-14:
                    sv = [float(np.dot(v - p0_n, d_n)) / denom for v in num_verts]
                    if max(sv) > min(sv):
                        s_rng = (min(sv), max(sv))

            return ManifoldPatch(
                name=label,
                entity_id=owner_id,
                kind=et,
                dim=1,
                ambient_dim=self.ambient_dim,
                param_symbols=(s,),
                param_ranges=(s_rng,),
                param_center=(_to_exact(0.5 * (s_rng[0] + s_rng[1])),),
                position=self._project_vec(pos3),
                unit_normal=self._project_vec(n3) if n3 is not None else None,
                implicit_eq=implicit,
                is_closed=(False,),
                same_sense=same_sense,
            )

        if et in _SPLINE_CURVES:
            spans = self._build_bspline_curve_patch(curve_ent, label, owner_id, same_sense)
            return self._trim_spline(spans, end_verts, same_sense, label)

        raise GeometryError(f"Unsupported STEP curve entity type: {et!r} (#{cid})")

    def _build_bspline_curve_patch(
        self,
        curve_ent: StepEntity,
        label: str,
        owner_id: int,
        same_sense: bool,
    ) -> list[ManifoldPatch]:
        s = sp.Symbol("_s", real=True)
        sense = sp.Integer(1) if same_sense else sp.Integer(-1)

        if curve_ent.components:
            bc = curve_ent.components["B_SPLINE_CURVE"]
            deg, cp_refs = int(bc[0]), bc[1]
            kind = next((k for k in _SPLINE_CURVES if k in curve_ent.components and k != "B_SPLINE_CURVE"), "")
            explicit = curve_ent.components.get("B_SPLINE_CURVE_WITH_KNOTS")
            weights = (
                curve_ent.components["RATIONAL_B_SPLINE_CURVE"][0]
                if "RATIONAL_B_SPLINE_CURVE" in curve_ent.components
                else None
            )
        else:
            a = curve_ent.args
            deg, cp_refs = int(a[1]), a[2]
            kind, explicit = curve_ent.entity_type, a[6:8]
            weights = None
        mults, knots_raw = explicit[:2] if explicit else _default_knots(kind, deg, len(cp_refs))

        knots = _expand_knot_vector(mults, knots_raw)
        kn_num = [float(k.evalf()) for k in knots]
        patches = []
        for span, lo, hi in _knot_spans(kn_num, deg):
            ds = sp.Dummy()
            basis = _cox_de_boor_basis(knots[span] + ds, knots, deg, span)
            terms = [
                (_to_exact(weights[i]) if weights is not None else sp.Integer(1), n, self._point_3d(cp_refs[i]))
                for i, n in basis.items()
                if n != 0
            ]
            pos3, exact = _spline_point(terms, weights is not None, {ds: s - knots[span]})
            across = pos3.diff(s).cross(sp.Matrix([0, 0, 1]))
            n3 = sense * _unit_vec(across, exact) if self.ambient_dim == 2 else None
            patches.append(
                ManifoldPatch(
                    name=label,
                    entity_id=owner_id,
                    kind="B_SPLINE_CURVE_WITH_KNOTS",
                    dim=1,
                    ambient_dim=self.ambient_dim,
                    param_symbols=(s,),
                    param_ranges=((lo, hi),),
                    param_center=(_to_exact(0.5 * (lo + hi)),),
                    position=self._project_vec(pos3),
                    unit_normal=self._project_vec(n3) if n3 is not None else None,
                    implicit_eq=None,
                    is_closed=(False,),
                    same_sense=same_sense,
                )
            )
        return patches

    def _trim_spline(
        self, spans: list[ManifoldPatch], end_verts: list[sp.Matrix], same_sense: bool, label: str
    ) -> list[ManifoldPatch]:
        """Keep the part of a spline between the vertices of its edge."""
        ends = [self._eval_vec_numeric(self._project_vec(v)) for v in end_verts]
        if len(ends) != 2 or any(e is None for e in ends):
            return spans
        grids = [np.linspace(*p.param_ranges[0], 201) for p in spans]
        curves = [p.evaluate(g[:, None], self.reference_values)[0] for p, g in zip(spans, grids)]
        cloud = np.vstack(curves)
        if not np.all(np.isfinite(cloud)):
            return spans
        size = np.ptp(cloud, axis=0).max()
        if np.linalg.norm(ends[0] - ends[1]) <= 1e-9 * size:
            return spans
        first, last = spans[0].param_ranges[0][0], spans[-1].param_ranges[0][1]
        at = []
        for end in ends:
            k, i = divmod(int(np.argmin(np.linalg.norm(cloud - end, axis=1))), 201)

            def gap(u: float, patch: ManifoldPatch = spans[k], end: np.ndarray = end) -> float:
                return float(np.sum((patch.evaluate(np.array([[u]]), self.reference_values)[0][0] - end) ** 2))

            bounds = (grids[k][max(i - 1, 0)], grids[k][min(i + 1, 200)])
            fit = minimize_scalar(gap, bounds=bounds, method="bounded", options={"xatol": 1e-12 * (last - first)})
            best = min((grids[k][i], *bounds, fit.x), key=gap)
            if gap(best) > (1e-4 * size) ** 2:
                raise GeometryError(f"A vertex of edge {label!r} does not lie on its spline.")
            at.append(best)
        lo, hi = at if same_sense else at[::-1]
        closed = np.linalg.norm(cloud[0] - cloud[-1]) <= 1e-9 * size
        if lo > hi and not closed:
            lo, hi = hi, lo
        tiny = 1e-7 * (last - first)
        out = []
        for a, b in [(lo, hi)] if lo < hi else [(lo, last), (first, hi)]:
            for patch in spans:
                p, q = patch.param_ranges[0]
                p, q = (p if a - p <= tiny else a), (q if q - b <= tiny else b)
                if q - p > tiny:
                    out.append(replace(patch, param_ranges=((p, q),), param_center=(_to_exact(0.5 * (p + q)),)))
        return out

    def build(self) -> StepGeometry:
        patches: list[ManifoldPatch] = []
        used_geom_ids: set[int] = set()
        vertices: list[sp.Matrix] = []
        if self.direct:
            self._move_vertices()

        if self.ambient_dim == 3:
            inward = {
                ref.entity_id
                for _, args in self._records("ORIENTED_CLOSED_SHELL")
                if len(args) > 3 and _is_false(args[3])
                for ref in self._ent(args[2]).args[1]
            }
            for eid, ent in self.sf.entities.items():
                if ent.entity_type in ("ADVANCED_FACE", "FACE_SURFACE"):
                    face_name = (
                        str(ent.args[0])
                        if ent.args and isinstance(ent.args[0], str)
                        else ""
                    )
                    surf_ref = ent.args[2]
                    same_sense = (len(ent.args) > 3 and _is_false(ent.args[3])) == (eid in inward)
                    surf_ent = self._ent(surf_ref)
                    used_geom_ids.add(surf_ent.entity_id)
                    surf_name = (
                        str(surf_ent.args[0])
                        if surf_ent.args and isinstance(surf_ent.args[0], str)
                        else ""
                    )
                    label = face_name or surf_name or f"face_{eid}"
                    fverts = self._collect_face_vertices(ent)
                    vertices += fverts
                    found = _as_list(self._build_surface_patch(surf_ent, label, eid, same_sense, fverts))
                    found[0].outline = self._face_outline(ent, surf_ent)
                    patches += found

            # Without faces, bare surfaces are the boundary; with faces they are construction geometry.
            for eid, ent in self.sf.entities.items():
                if used_geom_ids:
                    break
                if ent.entity_type in (
                    "PLANE",
                    "CYLINDRICAL_SURFACE",
                    "SPHERICAL_SURFACE",
                    "CONICAL_SURFACE",
                    "TOROIDAL_SURFACE",
                    *_SPLINE_SURFACES,
                ):
                    label = (
                        str(ent.args[0])
                        if ent.args and isinstance(ent.args[0], str) and ent.args[0]
                        else f"surf_{eid}"
                    )
                    patches += _as_list(
                        self._build_surface_patch(ent, label, eid, True, [])
                    )
        else:
            for eid, ent in self.sf.entities.items():
                if ent.entity_type == "EDGE_CURVE":
                    edge_name = (
                        str(ent.args[0])
                        if ent.args and isinstance(ent.args[0], str)
                        else ""
                    )
                    v_list = []
                    for vref in (ent.args[1], ent.args[2]):
                        if (
                            isinstance(vref, StepRef)
                            and self._ent(vref).entity_type == "VERTEX_POINT"
                        ):
                            v_list.append(self._vertex(vref))
                    curve_ent, forward, ids = self._basis_curve(ent.args[3])
                    used_geom_ids |= ids
                    same_sense = forward != (len(ent.args) > 4 and _is_false(ent.args[4]))
                    cname = (
                        str(curve_ent.args[0])
                        if curve_ent.args and isinstance(curve_ent.args[0], str)
                        else ""
                    )
                    label = edge_name or cname or f"edge_{eid}"
                    patches += _as_list(
                        self._build_curve_patch(
                            curve_ent, label, eid, same_sense, v_list
                        )
                    )

            for eid, ent in self.sf.entities.items():
                if used_geom_ids:
                    break
                if ent.entity_type in (
                    "CIRCLE",
                    "ELLIPSE",
                    "LINE",
                    *_SPLINE_CURVES,
                ):
                    label = (
                        str(ent.args[0])
                        if ent.args and isinstance(ent.args[0], str) and ent.args[0]
                        else f"curve_{eid}"
                    )
                    patches += _as_list(
                        self._build_curve_patch(ent, label, eid, True, [])
                    )

        corners = [v for v in map(self._eval_vec_numeric, vertices) if v is not None]
        bbox, centroid = self._compute_bbox_and_centroid(patches, corners)
        geom = StepGeometry(
            name=self.name,
            source_path=self.sf.source_path,
            coord_names=self.coord_names,
            coord_symbols=self.coord_symbols,
            step_parameters=self.step_params,
            patches=patches,
            bbox=bbox,
            centroid=centroid,
            metadata={
                "header": self.sf.header,
                "num_entities": len(self.sf.entities),
                "length_unit": self._unit("LENGTH_UNIT")[1],
                "num_solids": sum(1 for k in ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS") for _ in self._records(k)),
                "vertices": corners,
                "dimensions": self._dimensions(),
            },
            reference_values=self.reference_values,
        )
        open_values = set().union(*(sp.sympify(v).free_symbols for v in self.param_overrides.values()))
        if self.param_overrides and open_values <= set(self.reference_values):  # symbols have no size to compare
            self._refuse_crossings(geom)
            self._refuse_turned_outlines(geom)
        self._orient_normals_outward(geom)
        return geom

    def _refuse_crossings(self, geom: StepGeometry) -> None:
        """Changed dimensions may push one edge of a flat part across another, such as a hole through the side."""
        lines = geom.boundary_polylines()
        if not lines:
            return
        size = np.ptp(np.vstack(lines), axis=0).max()
        for i, p in enumerate(lines):
            for j in range(i + 1, len(lines)):
                q = lines[j]
                if np.any(p.max(axis=0) < q.min(axis=0)) or np.any(q.max(axis=0) < p.min(axis=0)):
                    continue
                a, u, b, v = p[:-1, None], np.diff(p, axis=0)[:, None], q[None, :-1], np.diff(q, axis=0)[None]
                cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
                with np.errstate(all="ignore"):
                    s = ((b - a)[..., 0] * v[..., 1] - (b - a)[..., 1] * v[..., 0]) / cross
                    t = ((b - a)[..., 0] * u[..., 1] - (b - a)[..., 1] * u[..., 0]) / cross
                m, k = np.nonzero((s >= 0) & (s <= 1) & (t >= 0) & (t <= 1))
                at = p[m] + s[m, k][:, None] * u[m, 0]
                ends = np.array([p[0], p[-1], q[0], q[-1]])
                if len(at) and np.linalg.norm(at[:, None] - ends, axis=2).min(axis=1).max() > 1e-3 * size:
                    names = " and ".join(repr(geom.patches[n].name or f"#{geom.patches[n].entity_id}") for n in (i, j))
                    raise GeometryError(f"With these dimensions the edges {names} of {self.name!r} cross each other.")

    def _refuse_turned_outlines(self, geom: StepGeometry) -> None:
        """An outline may turn inside out, or a hole may leave the part, although no edges cross."""
        lines = geom.boundary_polylines()
        if len(self.coord_names) != 2:
            return
        try:
            drawn = StepGeometryBuilder(
                self.sf, self.name, self.coord_names, self.coord_symbols, None, self.reference_values
            ).build()
        except GeometryError:  # the file itself has no shape without the given values
            return
        before = drawn.boundary_polylines()
        if not before:
            return
        if not lines or len(before) != len(lines):
            raise GeometryError(f"With these dimensions the edges of {self.name!r} no longer form closed outlines.")
        loops = _outlines(before)
        old, new = ([_joined(source, loop) for loop in loops] for source in (before, lines))
        for i, (p, q) in enumerate(zip(old, new)):
            turned = _signed_area(p) * _signed_area(q) <= 0
            around = [
                [bool(_inside_loops(ring[:1], [other], 0.0)[0]) for k, other in enumerate(rings) if k != i]
                for rings, ring in ((old, p), (new, q))
            ]
            if turned or around[0] != around[1]:
                names = ", ".join(repr(geom.patches[k].name or f"#{geom.patches[k].entity_id}") for k, _ in loops[i])
                raise GeometryError(
                    f"With these dimensions the outline of {self.name!r} made of {names} "
                    + ("turns inside out." if turned else "is no longer on the same side of the others.")
                )

    def _orient_normals_outward(self, geom: StepGeometry) -> None:
        """Flip 2D edge normals that point into the domain (edge direction is arbitrary)."""
        lines = geom.boundary_polylines()
        if not lines:
            return
        scale = np.ptp(np.vstack(lines), axis=0).max()
        for patch in geom.patches:
            if patch.unit_normal is None:
                continue
            lo, hi = patch.param_ranges[0]
            pts, normals = patch.evaluate(np.array([[0.5 * (lo + hi)]]), self.reference_values)
            if not np.all(np.isfinite(normals)):
                continue
            # The step must be small against the narrowest gap and large against the error of the sampled outline.
            for step in (1e-3, 1e-4, 1e-2, 1e-5):
                ahead, back = _inside_loops(np.vstack([pts + step * scale * normals, pts - step * scale * normals]), lines, 0.0)
                if ahead != back:
                    break
            if ahead and not back:
                patch.unit_normal = -patch.unit_normal
                if patch.implicit_eq is not None:
                    patch.implicit_eq = -patch.implicit_eq

    def _compute_bbox_and_centroid(
        self, patches: list[ManifoldPatch], corners: list[np.ndarray]
    ) -> tuple[dict[str, tuple[float, float]], dict[str, sp.Expr]]:
        samples: list[np.ndarray] = []

        # Multiples of four hit the extremes of full circles exactly.
        n = 720 if self.ambient_dim == 2 else 72
        for patch in patches:
            grids = np.meshgrid(*(np.linspace(lo, hi, n + 1) for lo, hi in patch.param_ranges))
            pts, _ = patch.evaluate(
                np.column_stack([m.ravel() for m in grids]), self.reference_values
            )
            if np.all(np.isfinite(pts)):
                samples.append(pts)

        if not samples:
            bbox = {c: (0.0, 1.0) for c in self.coord_names}
            centroid = {c: sp.Integer(0) for c in self.coord_names}
            return bbox, centroid

        pts = np.vstack(samples)
        faces = [p.implicit_eq for p in patches]
        if self.ambient_dim == 3 and None not in faces:  # a face covers only part of its surface
            size = np.ptp(pts, axis=0).max()
            inside = np.ones(len(pts), dtype=bool)
            for face in faces:
                value = lambdify(self.coord_symbols, face.subs(self.reference_values or {}), modules="numpy")
                inside &= np.broadcast_to(value(*pts.T), (len(pts),)) <= 1e-6 * max(size, size**2)
            if inside.any():
                pts = np.vstack([pts[inside], np.reshape(corners, (-1, 3))])
                if any(p.kind != "PLANE" for p in patches):
                    pts = np.vstack([pts, *self._extremes(faces, pts, size)])
        bbox = {}
        centroid = {}
        for j, cname in enumerate(self.coord_names):
            lo, hi = float(np.min(pts[:, j])), float(np.max(pts[:, j]))
            bbox[cname] = (lo, hi)
            mid = 0.5 * (lo + hi)
            centroid[cname] = sp.Integer(0) if abs(mid) < 1e-10 else _to_exact(mid)
        return bbox, centroid


    def _extremes(self, faces: list[sp.Expr], pts: np.ndarray, size: float) -> list[np.ndarray]:
        """The outermost points of a body, which may lie between the samples, for example where two faces meet."""
        from scipy.optimize import minimize

        given = [sp.sympify(f).subs(self.reference_values or {}) for f in faces]
        value = lambdify([self.coord_symbols], given, modules="numpy")
        slope = lambdify([self.coord_symbols], [[sp.diff(f, c) for c in self.coord_symbols] for f in given], modules="numpy")
        rule = {
            "type": "ineq",
            "fun": lambda x: -np.array(value(x), dtype=float) / size,
            "jac": lambda x: -np.array(slope(x), dtype=float) / size,
        }
        out = []
        for direction in (*np.eye(3), *-np.eye(3)):
            start = pts[np.argmax(pts @ direction)]
            goal, down = lambda x, d=direction: -(x @ d) / size, lambda _, d=direction: -d / size
            found = minimize(goal, start, jac=down, constraints=[rule], options={"ftol": 1e-15}).x
            reached = np.all(np.isfinite(found)) and max(np.array(value(found), dtype=float)) <= 1e-9 * max(size, size**2)
            if reached and found @ direction > start @ direction and np.linalg.norm(found - start) < 0.2 * size:
                out.append(found[None])
        return out


def load_step_geometry(
    step_path: str | Path,
    name: str,
    coord_names: tuple[str, ...],
    coord_symbols: tuple[sp.Symbol, ...],
    param_overrides: dict[str, sp.Expr] | None = None,
    reference_values: dict[sp.Symbol, float] | None = None,
) -> StepGeometry:
    """Parse and build a symbolic `StepGeometry` from a STEP Part 21 file."""
    sf = parse_step_file(step_path)
    return StepGeometryBuilder(
        step_file=sf,
        name=name,
        coord_names=coord_names,
        coord_symbols=coord_symbols,
        param_overrides=param_overrides,
        reference_values=reference_values,
    ).build()
