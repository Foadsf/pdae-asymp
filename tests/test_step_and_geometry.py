"""Tests for native STEP Part 21 parser, ISO 10303-108 geometry kernel, and transclusion."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import sympy as sp

from pdae_asymp import (
    AsymptoticPdeSolve,
    GeometryError,
    SolveConfig,
    StepParseError,
    parse_modelica_file,
    parse_modelica_source,
)
from pdae_asymp.geometry import StepGeometryBuilder
from pdae_asymp.step_parser import parse_step_source

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_step_parser_entities_and_pragmas() -> None:
    step_txt = """
    ISO-10303-21;
    HEADER;
    FILE_DESCRIPTION(('Test'),'2;1');
    ENDSEC;
    DATA;
    /* @param R = 2.5 */
    /* @bind #20.radius = R */
    #1 = CARTESIAN_POINT('origin', (0.0, 0.0, 0.0));
    #2 = DIRECTION('z', (0.0, 0.0, 1.0));
    #3 = DIRECTION('x', (1.0, 0.0, 0.0));
    #4 = AXIS2_PLACEMENT_3D('frame', #1, #2, #3);
    #20 = CIRCLE('rim', #4, 1.0);
    #30 = MEASURE_REPRESENTATION_ITEM('thick', LENGTH_MEASURE(0.5), $);
    ENDSEC;
    END-ISO-10303-21;
    """
    sf = parse_step_source(step_txt)
    assert sf.pragma_params["R"] == "2.5"
    assert sf.pragma_bindings == [(20, "radius", "R")]
    assert sf.entities[20].entity_type == "CIRCLE"
    x, y = sp.symbols("x y", real=True)
    geom = StepGeometryBuilder(sf, "Omega", ("x", "y"), (x, y)).build()
    assert float(geom.step_parameters["R"]) == pytest.approx(2.5)
    assert geom.step_parameters["thick"] == sp.Rational(1, 2)
    assert len(geom.patches) == 1
    diff_poly = sp.Poly(
        geom.patches[0].implicit_eq - (x**2 + y**2 - sp.Rational(25, 4)), x, y
    )
    assert max(abs(float(c)) for c in diff_poly.coeffs()) == pytest.approx(0.0, abs=1e-12)

    with pytest.raises(StepParseError):
        parse_step_source("DATA; #1 = BAD_CHAR(@); ENDSEC;")


def test_step_geometry_additional_surfaces_and_bsplines() -> None:
    step_txt = """
    ISO-10303-21;
    DATA;
    #1 = CARTESIAN_POINT('o', (0.0, 0.0, 0.0));
    #2 = DIRECTION('z', (0.0, 0.0, 1.0));
    #3 = DIRECTION('x', (1.0, 0.0, 0.0));
    #4 = AXIS2_PLACEMENT_3D('f', #1, #2, #3);
    #10 = SPHERICAL_SURFACE('ball', #4, 2.0);
    #11 = CONICAL_SURFACE('cone', #4, 1.0, 0.25);
    #12 = TOROIDAL_SURFACE('torus', #4, 3.0, 0.5);
    #20 = CARTESIAN_POINT('cp0', (0.0, 0.0, 0.0));
    #21 = CARTESIAN_POINT('cp1', (1.0, 1.0, 0.0));
    #22 = CARTESIAN_POINT('cp2', (2.0, 0.0, 0.0));
    #30 = B_SPLINE_CURVE_WITH_KNOTS('spline', 2, (#20, #21, #22), .UNSPECIFIED., .F., .F., (3, 3), (0.0, 1.0),
        .PIECEWISE_BEZIER_KNOTS.);
    ENDSEC;
    END-ISO-10303-21;
    """
    sf = parse_step_source(step_txt)
    x, y, z = sp.symbols("x y z", real=True)
    geom = StepGeometryBuilder(sf, "S", ("x", "y", "z"), (x, y, z)).build()
    kinds = {p.name: p.kind for p in geom.patches}
    assert kinds["ball"] == "SPHERICAL_SURFACE"
    assert kinds["cone"] == "CONICAL_SURFACE"
    assert kinds["torus"] == "TOROIDAL_SURFACE"
    ball = geom.resolve_selector("ball")[0]
    assert ball.implicit_eq == sp.expand(x**2 + y**2 + z**2 - 4)

    # 2D B-spline curve check
    geom2d = StepGeometryBuilder(sf, "C", ("x", "y"), (x, y)).build()
    spline_patch = geom2d.resolve_selector("spline")[0]
    s_sym = spline_patch.param_symbols[0]
    mid_pt = spline_patch.position.subs(s_sym, sp.Rational(1, 2))
    assert float(mid_pt[0]) == pytest.approx(1.0)
    assert float(mid_pt[1]) == pytest.approx(0.5)

    with pytest.raises(GeometryError):
        geom2d.resolve_selector("nonexistent")


def test_laplace_disk_exact_and_step_param_override() -> None:
    model = parse_modelica_file(EXAMPLES_DIR / "laplace_disk.pmo")
    res = AsymptoticPdeSolve(model, SolveConfig(verify=True))
    assert res.diagnostics.status == "unique"
    x, y = model.domain_symbols
    expected = x**2 + 3 * x * y - y**2 + 1
    diff_coeffs = sp.Poly(res.solutions["u"] - expected, x, y).coeffs()
    assert max(abs(float(c)) for c in diff_coeffs) < 1e-12
    assert res.diagnostics.max_pde_residual is not None
    assert res.diagnostics.max_pde_residual < 1e-12
    assert res.diagnostics.max_bc_residual < 1e-12

    # Override R via CLI-style step_param_overrides and collocation + lsq
    model_r = parse_modelica_file(
        EXAMPLES_DIR / "laplace_disk.pmo",
        step_param_overrides={"R": sp.Rational(3, 4)},
    )
    assert model_r.geometries["Omega"].geometry.bbox["x"] == pytest.approx((-0.75, 0.75), abs=0.05)
    res_coll = AsymptoticPdeSolve(
        model_r, SolveConfig(bc_method="collocation", overdetermined="lsq", verify=True)
    )
    assert res_coll.diagnostics.status in ("unique", "lsq_fitted")
    assert res_coll.diagnostics.max_pde_residual is not None
    assert res_coll.diagnostics.max_pde_residual < 1e-10
    assert res_coll.diagnostics.max_bc_residual < 1e-10


def test_moving_disk_lsq() -> None:
    model = parse_modelica_file(EXAMPLES_DIR / "moving_disk.pmo")
    res = AsymptoticPdeSolve(
        model, SolveConfig(overdetermined="lsq", verify=True)
    )
    assert res.diagnostics.status == "lsq_fitted"
    assert res.diagnostics.solver_used == "pde_exact_bc_lsq"
    assert res.diagnostics.max_pde_residual is not None
    assert res.diagnostics.max_pde_residual < 0.5


def test_heat_cylinder_exact_and_length_override() -> None:
    model = parse_modelica_file(EXAMPLES_DIR / "heat_cylinder.pmo")
    res = AsymptoticPdeSolve(model, SolveConfig(verify=True))
    assert res.diagnostics.status == "unique"
    x, y, z = model.domain_symbols
    assert sp.simplify(res.solutions["T"] - (50 * z + 300)) == 0
    assert res.diagnostics.max_pde_residual == 0.0
    assert res.diagnostics.max_bc_residual < 1e-12

    # Override L=4.0
    model_4 = parse_modelica_file(
        EXAMPLES_DIR / "heat_cylinder.pmo",
        step_param_overrides={"L": sp.Integer(4)},
    )
    res_4 = AsymptoticPdeSolve(model_4, SolveConfig(verify=True))
    assert res_4.diagnostics.status == "unique"
    assert sp.simplify(res_4.solutions["T"] - (25 * z + 300)) == 0

    # Verify contains_points filters points outside the cylinder
    pts = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 0.0, 5.0]])
    mask = model_4.geometries["Omega"].geometry.contains_points(pts)
    assert list(mask) == [True, False, False]


@pytest.mark.parametrize(
    ("part", "exact", "second"),  # volume and integral of x^2
    [
        ("examples/frustum.step", np.pi / 3 * 1.75, np.pi / 20 * (1 - 0.5**5) / 0.5),
        ("examples/cylinder_parametric.step", 2 * np.pi, np.pi / 2),
        ("docs/modules/ROOT/attachments/busbar.step", 600 * np.pi, 6 * np.pi / 16 * (25**4 - 15**4)),
    ],
)
def test_integrals_over_round_bodies_are_exact(part, exact, second) -> None:
    """Slices were not divided where a line touches a face, so the volume of a quarter ring was wrong by 0.1 %."""
    from pdae_asymp.polynomial import _volume_quadrature

    path = (Path(__file__).parents[1] / part).as_posix()
    text = f'model M domain geometry P = transclude("{path}", coords=(x, y, z)); field Real u(P); equation u=0; end M;'
    m = parse_modelica_source(text)
    x, w = _volume_quadrature(m.geometries["P"].geometry, 10)
    assert w.sum() == pytest.approx(exact, rel=1e-9) and w @ x[:, 0] ** 2 == pytest.approx(second, rel=1e-8)
