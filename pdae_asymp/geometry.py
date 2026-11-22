"""Symbolic STEP geometry & topology kernel for PDE-Modelica transclusion."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import numpy as np
import sympy as sp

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

    def contains_points(self, coords: np.ndarray, tol: float = 1e-7) -> np.ndarray:
        """Return boolean mask for points inside the transcluded STEP domain."""
        n = coords.shape[0]
        mask = np.ones(n, dtype=bool)
        for j, cname in enumerate(self.coord_names):
            lo, hi = self.bbox[cname]
            mask &= (coords[:, j] >= lo - tol) & (coords[:, j] <= hi + tol)

        allowed = set(self.coord_symbols)
        for patch in self.patches:
            if patch.implicit_eq is None:
                continue
            if patch.implicit_eq.free_symbols - allowed:
                continue
            fn = sp.lambdify(self.coord_symbols, patch.implicit_eq, modules="numpy")
            vals = np.broadcast_to(
                np.asarray(
                    fn(*[coords[:, j] for j in range(len(self.coord_symbols))]),
                    dtype=float,
                ),
                (n,),
            )
            mask &= vals <= tol
        return mask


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


def _cox_de_boor_basis(
    u: sp.Symbol,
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
        for i in range(len(knots) - 1 - p):
            term1 = sp.Integer(0)
            term2 = sp.Integer(0)
            d1 = knots[i + p] - knots[i]
            if d1 != 0 and prev[i] != 0:
                term1 = ((u - knots[i]) / d1) * prev[i]
            d2 = knots[i + p + 1] - knots[i + 1]
            if d2 != 0 and prev[i + 1] != 0:
                term2 = ((knots[i + p + 1] - u) / d2) * prev[i + 1]
            curr[i] = sp.expand(term1 + term2)
        prev = curr

    return {i: prev.get(i, sp.Integer(0)) for i in range(n_basis)}


def _expand_knot_vector(multiplicities: list[int], knots: list[Any]) -> list[sp.Expr]:
    expanded: list[sp.Expr] = []
    for mult, kval in zip(multiplicities, knots):
        expanded.extend([_to_exact(kval)] * int(mult))
    return expanded


def _find_knot_span(knots_num: list[float], degree: int, u_val: float) -> int:
    n = len(knots_num) - degree - 2
    if u_val >= knots_num[n + 1]:
        return n
    if u_val <= knots_num[degree]:
        return degree
    for i in range(degree, n + 1):
        if knots_num[i] <= u_val < knots_num[i + 1]:
            return i
    return degree


class StepGeometryBuilder:
    """Resolves a parsed `StepFile` + parameter bindings into a `StepGeometry`."""

    def __init__(
        self,
        step_file: StepFile,
        name: str,
        coord_names: tuple[str, ...],
        coord_symbols: tuple[sp.Symbol, ...],
        param_overrides: dict[str, sp.Expr] | None = None,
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
        self.step_params: dict[str, sp.Expr] = {}
        self.attr_bindings: dict[tuple[int, str], sp.Expr] = {}

        self._extract_iso10303_108_parameters()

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
            default_val = sp.sympify(expr_str, locals=self.step_params)
            self.step_params[pname] = self.param_overrides.get(pname, default_val)

        for pname, val in self.param_overrides.items():
            self.step_params[pname] = val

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
                        self.attr_bindings[(target.entity_id, attr)] = sp.sympify(
                            source, locals=self.step_params
                        )

        for eid, attr, expr_str in self.sf.pragma_bindings:
            self.attr_bindings[(eid, attr)] = sp.sympify(
                expr_str, locals=self.step_params
            )

    def _bound_attr(self, eid: int, attr_name: str, fallback_val: Any) -> sp.Expr:
        if (eid, attr_name) in self.attr_bindings:
            return self.attr_bindings[(eid, attr_name)]
        return _to_exact(fallback_val)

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
        """Traverse FACE_BOUND -> EDGE_LOOP -> ORIENTED_EDGE -> EDGE_CURVE -> VERTEX_POINT."""
        verts: list[sp.Matrix] = []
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
                                vent = self._ent(vref)
                                if vent.entity_type == "VERTEX_POINT":
                                    verts.append(self._point_3d(vent.args[1]))
            elif loop.entity_type == "VERTEX_LOOP" and len(loop.args) > 1:
                vent = self._ent(loop.args[1])
                if vent.entity_type == "VERTEX_POINT":
                    verts.append(self._point_3d(vent.args[1]))
        return verts

    def _eval_vec_numeric(self, vec: sp.Matrix) -> np.ndarray | None:
        if vec.free_symbols:
            vec = vec.subs({s: 0.0 for s in vec.free_symbols})
        try:
            return np.array([float(c.evalf()) for c in vec], dtype=float)
        except Exception:
            return None

    def _build_surface_patch(
        self,
        surf_ent: StepEntity,
        label: str,
        owner_id: int,
        same_sense: bool,
        face_verts: list[sp.Matrix],
    ) -> ManifoldPatch:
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
            alpha = self._bound_attr(sid, "semi_angle", surf_ent.args[3])
            radial = sp.cos(s) * e1 + sp.sin(s) * e2
            pos3 = p0 + (R + w * sp.sin(alpha)) * radial + w * sp.cos(alpha) * e3
            n3 = sense * (sp.cos(alpha) * radial - sp.sin(alpha) * e3)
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
                implicit_eq=None,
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

        if et in ("B_SPLINE_SURFACE_WITH_KNOTS", "B_SPLINE_SURFACE"):
            return self._build_bspline_surface_patch(surf_ent, label, owner_id, same_sense)

        raise GeometryError(f"Unsupported STEP surface entity type: {et!r} (#{sid})")

    def _build_bspline_surface_patch(
        self,
        surf_ent: StepEntity,
        label: str,
        owner_id: int,
        same_sense: bool,
    ) -> ManifoldPatch:
        s, w = sp.symbols("_s _w", real=True)
        sense = sp.Integer(1) if same_sense else sp.Integer(-1)

        if surf_ent.components:
            bs = surf_ent.components["B_SPLINE_SURFACE"]
            u_deg, v_deg = int(bs[0]), int(bs[1])
            cp_grid_refs = bs[2]
            ks = surf_ent.components["B_SPLINE_SURFACE_WITH_KNOTS"]
            u_mults, v_mults, u_knots_raw, v_knots_raw = ks[0], ks[1], ks[2], ks[3]
            weights_grid = (
                surf_ent.components["RATIONAL_B_SPLINE_SURFACE"][0]
                if "RATIONAL_B_SPLINE_SURFACE" in surf_ent.components
                else None
            )
        else:
            a = surf_ent.args
            u_deg, v_deg, cp_grid_refs = int(a[1]), int(a[2]), a[3]
            u_mults, v_mults, u_knots_raw, v_knots_raw = a[8], a[9], a[10], a[11]
            weights_grid = None

        u_knots = _expand_knot_vector(u_mults, u_knots_raw)
        v_knots = _expand_knot_vector(v_mults, v_knots_raw)
        u_kn_num = [float(k.evalf()) for k in u_knots]
        v_kn_num = [float(k.evalf()) for k in v_knots]

        u_lo, u_hi = u_kn_num[u_deg], u_kn_num[-u_deg - 1]
        v_lo, v_hi = v_kn_num[v_deg], v_kn_num[-v_deg - 1]
        u_mid, v_mid = 0.5 * (u_lo + u_hi), 0.5 * (v_lo + v_hi)

        u_span = _find_knot_span(u_kn_num, u_deg, u_mid)
        v_span = _find_knot_span(v_kn_num, v_deg, v_mid)

        Nu = _cox_de_boor_basis(s, u_knots, u_deg, u_span)
        Nv = _cox_de_boor_basis(w, v_knots, v_deg, v_span)

        num = sp.Matrix([0, 0, 0])
        den = sp.Integer(0)
        for i, row_refs in enumerate(cp_grid_refs):
            if Nu.get(i, 0) == 0:
                continue
            for j, pref in enumerate(row_refs):
                if Nv.get(j, 0) == 0:
                    continue
                pt = self._point_3d(pref)
                wt = (
                    _to_exact(weights_grid[i][j])
                    if weights_grid is not None
                    else sp.Integer(1)
                )
                basis = wt * Nu[i] * Nv[j]
                num += basis * pt
                den += basis

        pos3 = sp.Matrix([sp.simplify(num[k] / den) for k in range(3)])
        ru = pos3.diff(s)
        rv = pos3.diff(w)
        n3 = sense * _norm_vec(ru.cross(rv))

        return ManifoldPatch(
            name=label,
            entity_id=owner_id,
            kind="B_SPLINE_SURFACE_WITH_KNOTS",
            dim=2,
            ambient_dim=self.ambient_dim,
            param_symbols=(s, w),
            param_ranges=((u_lo, u_hi), (v_lo, v_hi)),
            param_center=(_to_exact(u_mid), _to_exact(v_mid)),
            position=self._project_vec(pos3),
            unit_normal=self._project_vec(n3),
            implicit_eq=None,
            is_closed=(False, False),
            same_sense=same_sense,
        )

    def _build_curve_patch(
        self,
        curve_ent: StepEntity,
        label: str,
        owner_id: int,
        same_sense: bool,
        end_verts: list[sp.Matrix],
    ) -> ManifoldPatch:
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

            return ManifoldPatch(
                name=label,
                entity_id=owner_id,
                kind=et,
                dim=1,
                ambient_dim=self.ambient_dim,
                param_symbols=(s,),
                param_ranges=((0.0, 2.0 * np.pi),),
                param_center=(sp.Integer(0),),
                position=self._project_vec(pos3),
                unit_normal=self._project_vec(n3),
                implicit_eq=implicit,
                is_closed=(True,),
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

            return ManifoldPatch(
                name=label,
                entity_id=owner_id,
                kind=et,
                dim=1,
                ambient_dim=self.ambient_dim,
                param_symbols=(s,),
                param_ranges=((0.0, 2.0 * np.pi),),
                param_center=(sp.Integer(0),),
                position=self._project_vec(pos3),
                unit_normal=self._project_vec(n3),
                implicit_eq=implicit,
                is_closed=(True,),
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

        if et in ("B_SPLINE_CURVE_WITH_KNOTS", "B_SPLINE_CURVE"):
            return self._build_bspline_curve_patch(curve_ent, label, owner_id, same_sense)

        raise GeometryError(f"Unsupported STEP curve entity type: {et!r} (#{cid})")

    def _build_bspline_curve_patch(
        self,
        curve_ent: StepEntity,
        label: str,
        owner_id: int,
        same_sense: bool,
    ) -> ManifoldPatch:
        s = sp.Symbol("_s", real=True)
        sense = sp.Integer(1) if same_sense else sp.Integer(-1)

        if curve_ent.components:
            bc = curve_ent.components["B_SPLINE_CURVE"]
            deg, cp_refs = int(bc[0]), bc[1]
            kc = curve_ent.components["B_SPLINE_CURVE_WITH_KNOTS"]
            mults, knots_raw = kc[0], kc[1]
            weights = (
                curve_ent.components["RATIONAL_B_SPLINE_CURVE"][0]
                if "RATIONAL_B_SPLINE_CURVE" in curve_ent.components
                else None
            )
        else:
            a = curve_ent.args
            deg, cp_refs = int(a[1]), a[2]
            mults, knots_raw = a[6], a[7]
            weights = None

        knots = _expand_knot_vector(mults, knots_raw)
        kn_num = [float(k.evalf()) for k in knots]
        lo, hi = kn_num[deg], kn_num[-deg - 1]
        mid = 0.5 * (lo + hi)
        span = _find_knot_span(kn_num, deg, mid)
        N = _cox_de_boor_basis(s, knots, deg, span)

        num = sp.Matrix([0, 0, 0])
        den = sp.Integer(0)
        for i, pref in enumerate(cp_refs):
            if N.get(i, 0) == 0:
                continue
            pt = self._point_3d(pref)
            wt = _to_exact(weights[i]) if weights is not None else sp.Integer(1)
            basis = wt * N[i]
            num += basis * pt
            den += basis

        pos3 = sp.Matrix([sp.simplify(num[k] / den) for k in range(3)])
        n3 = (
            sense * _norm_vec(pos3.diff(s).cross(sp.Matrix([0, 0, 1])))
            if self.ambient_dim == 2
            else None
        )

        return ManifoldPatch(
            name=label,
            entity_id=owner_id,
            kind="B_SPLINE_CURVE_WITH_KNOTS",
            dim=1,
            ambient_dim=self.ambient_dim,
            param_symbols=(s,),
            param_ranges=((lo, hi),),
            param_center=(_to_exact(mid),),
            position=self._project_vec(pos3),
            unit_normal=self._project_vec(n3) if n3 is not None else None,
            implicit_eq=None,
            is_closed=(False,),
            same_sense=same_sense,
        )

    def build(self) -> StepGeometry:
        patches: list[ManifoldPatch] = []
        used_geom_ids: set[int] = set()

        if self.ambient_dim == 3:
            for eid, ent in self.sf.entities.items():
                if ent.entity_type in ("ADVANCED_FACE", "FACE_SURFACE"):
                    face_name = (
                        str(ent.args[0])
                        if ent.args and isinstance(ent.args[0], str)
                        else ""
                    )
                    surf_ref = ent.args[2]
                    same_sense = not (
                        len(ent.args) > 3
                        and isinstance(ent.args[3], StepEnum)
                        and ent.args[3].name == "F"
                    )
                    surf_ent = self._ent(surf_ref)
                    used_geom_ids.add(surf_ent.entity_id)
                    surf_name = (
                        str(surf_ent.args[0])
                        if surf_ent.args and isinstance(surf_ent.args[0], str)
                        else ""
                    )
                    label = face_name or surf_name or f"face_{eid}"
                    fverts = self._collect_face_vertices(ent)
                    patches.append(
                        self._build_surface_patch(
                            surf_ent, label, eid, same_sense, fverts
                        )
                    )

            for eid, ent in self.sf.entities.items():
                if eid in used_geom_ids:
                    continue
                if ent.entity_type in (
                    "PLANE",
                    "CYLINDRICAL_SURFACE",
                    "SPHERICAL_SURFACE",
                    "CONICAL_SURFACE",
                    "TOROIDAL_SURFACE",
                    "B_SPLINE_SURFACE_WITH_KNOTS",
                ):
                    label = (
                        str(ent.args[0])
                        if ent.args and isinstance(ent.args[0], str) and ent.args[0]
                        else f"surf_{eid}"
                    )
                    patches.append(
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
                            v_list.append(self._point_3d(self._ent(vref).args[1]))
                    curve_ent = self._ent(ent.args[3])
                    used_geom_ids.add(curve_ent.entity_id)
                    same_sense = not (
                        len(ent.args) > 4
                        and isinstance(ent.args[4], StepEnum)
                        and ent.args[4].name == "F"
                    )
                    cname = (
                        str(curve_ent.args[0])
                        if curve_ent.args and isinstance(curve_ent.args[0], str)
                        else ""
                    )
                    label = edge_name or cname or f"edge_{eid}"
                    patches.append(
                        self._build_curve_patch(
                            curve_ent, label, eid, same_sense, v_list
                        )
                    )

            for eid, ent in self.sf.entities.items():
                if eid in used_geom_ids:
                    continue
                if ent.entity_type in (
                    "CIRCLE",
                    "ELLIPSE",
                    "LINE",
                    "B_SPLINE_CURVE_WITH_KNOTS",
                ):
                    label = (
                        str(ent.args[0])
                        if ent.args and isinstance(ent.args[0], str) and ent.args[0]
                        else f"curve_{eid}"
                    )
                    patches.append(
                        self._build_curve_patch(ent, label, eid, True, [])
                    )

        bbox, centroid = self._compute_bbox_and_centroid(patches)
        return StepGeometry(
            name=self.name,
            source_path=self.sf.source_path,
            coord_names=self.coord_names,
            coord_symbols=self.coord_symbols,
            step_parameters=self.step_params,
            patches=patches,
            bbox=bbox,
            centroid=centroid,
            metadata={"header": self.sf.header, "num_entities": len(self.sf.entities)},
        )

    def _compute_bbox_and_centroid(
        self, patches: list[ManifoldPatch]
    ) -> tuple[dict[str, tuple[float, float]], dict[str, sp.Expr]]:
        samples: list[np.ndarray] = []

        for patch in patches:
            _, subs_list = patch.sample_points(n_per_axis=9)
            for sub in subs_list:
                pt = patch.position.subs(sub)
                arr = self._eval_vec_numeric(pt)
                if arr is not None:
                    samples.append(arr)

        if not samples:
            bbox = {c: (0.0, 1.0) for c in self.coord_names}
            centroid = {c: sp.Integer(0) for c in self.coord_names}
            return bbox, centroid

        pts = np.vstack(samples)
        bbox = {}
        centroid = {}
        for j, cname in enumerate(self.coord_names):
            lo, hi = float(np.min(pts[:, j])), float(np.max(pts[:, j]))
            bbox[cname] = (lo, hi)
            mid = 0.5 * (lo + hi)
            centroid[cname] = sp.Integer(0) if abs(mid) < 1e-10 else _to_exact(mid)
        return bbox, centroid


def load_step_geometry(
    step_path: str | Path,
    name: str,
    coord_names: tuple[str, ...],
    coord_symbols: tuple[sp.Symbol, ...],
    param_overrides: dict[str, sp.Expr] | None = None,
) -> StepGeometry:
    """Parse and build a symbolic `StepGeometry` from a STEP Part 21 file."""
    sf = parse_step_file(step_path)
    return StepGeometryBuilder(
        step_file=sf,
        name=name,
        coord_names=coord_names,
        coord_symbols=coord_symbols,
        param_overrides=param_overrides,
    ).build()
