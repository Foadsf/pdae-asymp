"""Rules of ISO 10303-21 (encoding) and ISO 10303-42 (geometry) that real CAD exports rely on."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import BSpline
import sympy as sp

from pdae_asymp import parse_modelica_source, solve_polynomial
from pdae_asymp.geometry import GeometryError, StepGeometryBuilder
from pdae_asymp.step_parser import parse_step_file, parse_step_source

X, Y, Z = sp.symbols("x y z", real=True)


def build(body: str, dim: int = 2):
    step = parse_step_source(f"ISO-10303-21;HEADER;ENDSEC;DATA;{body}ENDSEC;END-ISO-10303-21;")
    return StepGeometryBuilder(step, "G", ("x", "y", "z")[:dim], (X, Y, Z)[:dim]).build()


def points(coords, first: int = 1) -> str:
    rows = [(*map(float, c), 0.0, 0.0)[:3] for c in coords]
    return "".join(f"#{first + i}=CARTESIAN_POINT('',({a},{b},{c}));" for i, (a, b, c) in enumerate(rows))


def test_string_escapes_and_encodings(tmp_path) -> None:
    text = r"DATA;#1=CARTESIAN_POINT('it''s \X2\00E90394\X0\ \X\E9 \S\i \PG\\S\a a\\b',(1.E-3,-2.,+3.0E+1));ENDSEC;"
    name, coords = parse_step_source(text).entities[1].args
    assert name == "it's é\u0394 é é \u03b1 a\\b"
    assert coords == [1e-3, -2.0, 30.0]
    path = tmp_path / "latin.step"
    path.write_bytes("DATA;#1=CARTESIAN_POINT('Größe',(0.,0.));ENDSEC;".encode("latin-1"))
    assert parse_step_file(path).entities[1].args[0] == "Größe"


def test_edition_3_sections_are_skipped() -> None:
    text = "ISO-10303-21;\nHEADER;\nENDSEC;\nANCHOR;\n<top>=#1;\nENDSEC;\nDATA;\n#1=DIRECTION('',(1.,0.,0.));\nENDSEC;\n"
    assert list(parse_step_source(text).entities) == [1]


@pytest.mark.parametrize("unit", ["radian", "degree"])
def test_cone_angle_uses_the_file_unit(unit: str) -> None:
    angle = 30.0 if unit == "degree" else np.pi / 6
    units = "#20=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));"
    if unit == "degree":
        units += "#21=PLANE_ANGLE_MEASURE_WITH_UNIT(PLANE_ANGLE_MEASURE(0.0174532925),#20);"
        units += "#22=(CONVERSION_BASED_UNIT('DEGREE',#21)NAMED_UNIT(#23)PLANE_ANGLE_UNIT());"
        units += "#23=DIMENSIONAL_EXPONENTS(0.,0.,0.,0.,0.,0.,0.);"
    used = 22 if unit == "degree" else 20
    units += "#24=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));"
    units += f"#25=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#24,#{used}))REPRESENTATION_CONTEXT('',''));"
    geom = build(points([(0, 0, 0)]) + f"#2=AXIS2_PLACEMENT_3D('',#1,$,$);#3=CONICAL_SURFACE('c',#2,1.,{angle});{units}", 3)
    # The radius grows by tan(30 deg) per unit height.
    (px, _, pz), _ = (v[0] if v is not None else None for v in geom.patches[0].evaluate(np.array([[0.0, 1.0]])))
    assert px == pytest.approx(1 + pz * np.tan(np.pi / 6), abs=1e-9)
    assert geom.metadata["length_unit"] == "millimetre"


@pytest.mark.parametrize(
    "kind,degree,knots",
    [
        ("BEZIER_CURVE", 2, [0, 0, 0, 1, 1, 2, 2, 2]),
        ("QUASI_UNIFORM_CURVE", 2, [0, 0, 0, 1, 2, 3, 3, 3]),
        ("UNIFORM_CURVE", 2, [-2, -1, 0, 1, 2, 3, 4, 5]),
    ],
)
def test_splines_with_implied_knots(kind: str, degree: int, knots: list[int]) -> None:
    pts = [(0, 0), (1, 2), (2, -2), (3, 2), (4, 0)]
    geom = build(points(pts) + f"#9={kind}('s',{degree},(#1,#2,#3,#4,#5),.UNSPECIFIED.,.F.,.F.);")
    reference = BSpline(np.array(knots, dtype=float), np.array(pts, dtype=float), degree)
    for patch in geom.patches:
        s = np.linspace(*patch.param_ranges[0], 5)
        np.testing.assert_allclose(patch.evaluate(s[:, None])[0], reference(s), atol=1e-12)


def spline_edge(start: float, end: float, sense: str = "T", wrapper: str = "") -> tuple[str, BSpline]:
    pts = [(0, 0), (1, 2), (2, -2), (3, 2), (4, 0)]
    reference = BSpline(np.array([0, 0, 0, 1, 2, 3, 3, 3.0]), np.array(pts, dtype=float), 2)
    body = points(pts) + points([reference(start), reference(end)], 11)
    body += "#13=VERTEX_POINT('',#11);#14=VERTEX_POINT('',#12);"
    body += "#9=B_SPLINE_CURVE_WITH_KNOTS('',2,(#1,#2,#3,#4,#5),.U.,.F.,.F.,(3,1,1,3),(0.,1.,2.,3.),.U.);"
    return body + wrapper + f"#15=EDGE_CURVE('e',#13,#14,#{16 if wrapper else 9},.{sense}.);", reference


@pytest.mark.parametrize("start,end,sense", [(0.0, 3.0, "T"), (0.4, 2.7, "T"), (2.7, 0.4, "F"), (1.2, 1.6, "T")])
def test_spline_is_trimmed_by_its_edge(start: float, end: float, sense: str) -> None:
    body, _ = spline_edge(start, end, sense)
    ranges = [p.param_ranges[0] for p in build(body).resolve_selector("e")]
    assert ranges[0][0] == pytest.approx(min(start, end), abs=1e-6)
    assert ranges[-1][1] == pytest.approx(max(start, end), abs=1e-6)
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))


def test_curve_on_surface_and_construction_geometry() -> None:
    """The 2D pcurve and an unused axis line must not become boundaries."""
    wrapper = "#16=SURFACE_CURVE('',#9,(#17),.CURVE_3D.);#17=PCURVE('',#90,#18);#18=DEFINITIONAL_REPRESENTATION('',(#19),#91);"
    wrapper += "#19=LINE('',#1,#92);#92=VECTOR('',#93,1.);#93=DIRECTION('',(1.,0.));"
    body, _ = spline_edge(0.0, 3.0, wrapper=wrapper)
    assert {p.name for p in build(body).patches} == {"e"}


def test_vertex_off_the_spline_is_an_error() -> None:
    body, _ = spline_edge(0.0, 3.0)
    with pytest.raises(GeometryError, match="does not lie on its spline"):
        build(body.replace("#12=CARTESIAN_POINT('',(4.0,", "#12=CARTESIAN_POINT('',(5.0,"))


def test_assemblies_are_refused() -> None:
    with pytest.raises(GeometryError, match="assembly"):
        build(points([(0, 0)]) + "#2=MAPPED_ITEM('',#3,#4);")


HOLLOW = (
    points([(0, 0, 0)])
    + "#2=AXIS2_PLACEMENT_3D('',#1,$,$);#3=SPHERICAL_SURFACE('',#2,2.);#4=SPHERICAL_SURFACE('',#2,1.);"
    + "#5=ADVANCED_FACE('outer',(),#3,.T.);#6=ADVANCED_FACE('inner',(),#4,.T.);"
    + "#7=CLOSED_SHELL('',(#5));#8=CLOSED_SHELL('',(#6));#9=ORIENTED_CLOSED_SHELL('',*,#8,.F.);"
    + "#10=BREP_WITH_VOIDS('',#7,(#9));"
)


def test_inner_shell_points_into_the_void() -> None:
    geom = build(HOLLOW, 3)
    at = np.array([[0.0, 0.0]])
    outer, inner = (geom.resolve_selector(n)[0].evaluate(at)[1][0] for n in ("outer", "inner"))
    np.testing.assert_allclose(outer, [1, 0, 0], atol=1e-14)
    np.testing.assert_allclose(inner, [-1, 0, 0], atol=1e-14)
    inside = geom.contains_points(np.array([[1.5, 0, 0], [0.5, 0, 0], [2.5, 0, 0]]))
    assert inside.tolist() == [True, False, False]


def test_hollow_sphere_is_not_oversold(tmp_path) -> None:
    """The exact solution 2 - 2/r is singular in the void, so no polynomial can converge to it."""
    (tmp_path / "hollow.step").write_text(f"ISO-10303-21;DATA;{HOLLOW}ENDSEC;END-ISO-10303-21;")
    model = parse_modelica_source(
        'model M domain geometry O = transclude("hollow.step", coords=(x,y,z)); field Real u(O);'
        "equation pder(u,x,2)+pder(u,y,2)+pder(u,z,2)=0;"
        "boundary equation on(O.outer): u=1; on(O.inner): u=0; end M;",
        base_dir=tmp_path,
    )
    assert solve_polynomial(model).status == "not_converged"


def test_open_outline_is_refused(tmp_path) -> None:
    from pdae_asymp import NotApplicable

    body, _ = spline_edge(0.0, 3.0)
    (tmp_path / "open.step").write_text(f"DATA;{body}ENDSEC;")
    model = parse_modelica_source(
        'model M domain geometry O = transclude("open.step", coords=(x,y)); field Real u(O);'
        "equation pder(u,x,2)+pder(u,y,2)=0; boundary equation on(O): u=1; end M;",
        base_dir=tmp_path,
    )
    with pytest.raises(NotApplicable, match="closed outlines"):
        solve_polynomial(model)
