"""Modelica syntax coverage, input validation and safety."""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from pdae_asymp import GeometryError, ParseError, parse_expression, parse_modelica_source, solve, solve_polynomial
from pdae_asymp.geometry import StepGeometryBuilder
from pdae_asymp.step_parser import parse_step_source


def test_plain_modelica_decay(examples) -> None:
    model = parse_modelica_source((examples / "decay.mo").read_text())
    got = solve_polynomial(model).evaluate({"time": np.array([1.0])})
    assert got["x"][0] == pytest.approx(np.exp(-2), rel=1e-7)


def test_arrays_and_loops(examples) -> None:
    model = parse_modelica_source((examples / "chain.mo").read_text())
    assert list(model.fields) == [f"T[{i}]" for i in range(1, 6)]
    assert len(model.equations) == 5
    final = solve_polynomial(model).evaluate({"time": np.array([2.0])})
    assert 0.5 < final["T[5]"][0] < final["T[1]"][0] < 1


def test_binding_units_conditionals_and_comments() -> None:
    model = parse_modelica_source(
        """model M "d\u00e9monstration"
          /* block
             comment */
          parameter Modelica.Units.SI.Mass m(min=0) = 1e-3 * 2;
          parameter Real k[2] = {1, 2};
          Real y = if x < 0.5 then x else 1 - x;  // binding with if-expression
          Real x(start=0, fixed=true);
        equation
          der(x) = Modelica.Math.cos(0) * k[1] / k[2];
        end M;"""
    )
    assert model.metadata["description"] == "d\u00e9monstration"
    assert model.parameters["m"].value == sp.Rational(1, 500)
    got = solve_polynomial(model).evaluate({"time": np.array([0.5])})
    assert got["y"][0] == pytest.approx(0.25, abs=1e-8)


def test_parameter_override() -> None:
    text = "model M parameter Real k=2; parameter Real d=2*k; Real x; equation x=d; end M;"
    assert parse_modelica_source(text, param_overrides={"k": sp.Integer(5)}).parameters["d"].value == 10
    with pytest.raises(ParseError, match="Unknown parameter"):
        parse_modelica_source(text, param_overrides={"q": sp.Integer(5)})


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("Real x; equation x = y;", "Undeclared identifier 'y'.*line"),
        ("Real x; Real x; equation x = 1;", "declared twice"),
        ("Real x(strat=1); equation x = 1;", "Unknown attribute"),
        ("domain Real x(start=1, end=0); field Real u(x); equation u = 1;", "end > start"),
        ("redeclare Real x; equation x = 1;", "not supported"),
        ("Real x[2]; equation x[3] = 1;", "out of range"),
        ("Real x; equation x = 1", "Expected ';'"),
        ("Real x; equation x = sin(1, 2);", "argument"),
        ("Real x; equation x = 1/0;", "Division by zero"),
    ],
)
def test_errors_name_the_problem(body: str, message: str) -> None:
    with pytest.raises(ParseError, match=message):
        parse_modelica_source(f"model M {body} end M;")


@pytest.mark.parametrize("text", ["__import__('os').getcwd()", "(1).__class__", "open('x')", "lambda: 1", "exit()"])
def test_expressions_never_run_python(text: str) -> None:
    with pytest.raises(ParseError):
        parse_expression(text, allow_free=False)


STEP = """ISO-10303-21; DATA;
/* @param R = {expr} */ /* @bind #20.radius = 2*R */
#1 = CARTESIAN_POINT('o', (0.0, 0.0, 0.0)); #2 = DIRECTION('z', (0.0, 0.0, 1.0));
#3 = DIRECTION('x', (1.0, 0.0, 0.0)); #4 = AXIS2_PLACEMENT_3D('f', #1, #2, #3);
#20 = CIRCLE('rim', #4, 1.0); ENDSEC; END-ISO-10303-21;"""


def _circle(expr: str, **overrides):
    xy = sp.symbols("x y", real=True)
    return StepGeometryBuilder(parse_step_source(STEP.format(expr=expr)), "G", ("x", "y"), xy, overrides).build()


def test_step_formulas_are_complete_and_safe(tmp_path) -> None:
    # A product used to be cut at the `*`, silently giving the wrong radius.
    assert _circle("3*0.5").bbox["x"] == pytest.approx((-3.0, 3.0))
    target = tmp_path / "owned"
    with pytest.raises(ParseError):
        _circle(f"__import__('pathlib').Path({str(target)!r}).touch()")
    assert not target.exists()


def test_unknown_step_parameter_is_an_error() -> None:
    with pytest.raises(GeometryError, match="not found"):
        _circle("1", radius=sp.Integer(2))


def test_non_convex_containment(examples) -> None:
    text = f'''model M domain geometry O = transclude("{(examples / "quarter_annulus.step").as_posix()}", coords=(x,y));
      field Real u(O); equation u = 1; end M;'''
    geom = parse_modelica_source(text).geometries["O"].geometry
    pts = np.array([[1.0, 1.0], [0.5, 0.5], [1.9, 0.1], [1.9, 1.9], [-1.0, 1.0], [1.5, 0.0]])
    assert geom.contains_points(pts).tolist() == [True, False, True, False, False, True]
    for patch in geom.patches:  # normals point out of the domain whatever the edge direction
        lo, hi = patch.param_ranges[0]
        p, n = patch.evaluate(np.array([[(lo + hi) / 2]]))
        assert not geom.contains_points(p + 0.05 * n)[0]
        assert geom.contains_points(p - 0.05 * n)[0]


def test_spline_with_several_knot_spans() -> None:
    """Quadratic uniform spline; only its middle span used to be represented."""
    pts = [(0, 0), (1, 2), (2, -2), (3, 2), (4, 0)]
    text = "DATA;" + "".join(f"#{i + 1}=CARTESIAN_POINT('',({float(a)},{float(b)},0.));" for i, (a, b) in enumerate(pts))
    text += "#9=B_SPLINE_CURVE_WITH_KNOTS('s',2,(#1,#2,#3,#4,#5),.U.,.F.,.F.,(3,1,1,3),(0.,1.,2.,3.),.U.);ENDSEC;"
    geom = StepGeometryBuilder(parse_step_source(text), "G", ("x", "y"), sp.symbols("x y", real=True)).build()
    spans = geom.resolve_selector("s")
    assert len(spans) == 3
    from scipy.interpolate import BSpline

    reference = BSpline([0, 0, 0, 1, 2, 3, 3, 3], np.array(pts, dtype=float), 2)
    for patch in spans:
        s = np.linspace(*patch.param_ranges[0], 5)
        np.testing.assert_allclose(patch.evaluate(s[:, None])[0], reference(s), atol=1e-12)


def _box_face(eid: int, name: str, corners: list[int], point: int, normal: int) -> str:
    base = 100 * eid
    out = f"#{base}=AXIS2_PLACEMENT_3D('',#{point},#{normal},$);#{base + 1}=PLANE('',#{base});"
    n = len(corners)
    for k, c in enumerate(corners):
        nxt = corners[(k + 1) % n]
        out += f"#{base + 10 + k}=EDGE_CURVE('',#{c + 50},#{nxt + 50},$,.T.);"
        out += f"#{base + 30 + k}=ORIENTED_EDGE('',*,*,#{base + 10 + k},.T.);"
    loop = ",".join(f"#{base + 30 + k}" for k in range(n))
    out += f"#{base + 50}=EDGE_LOOP('',({loop}));#{base + 51}=FACE_OUTER_BOUND('',#{base + 50},.T.);"
    return out + f"#{base + 52}=ADVANCED_FACE('{name}',(#{base + 51}),#{base + 1},.T.);"


def test_reentrant_solid_is_refused(tmp_path) -> None:
    """An L-shaped prism is not the intersection of its half-spaces."""
    from pdae_asymp import NotApplicable

    outline = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
    text = "ISO-10303-21;DATA;"
    for k, (a, b) in enumerate(outline):
        for z in (0, 1):
            i = 1 + k + 6 * z
            text += f"#{i}=CARTESIAN_POINT('',({float(a)},{float(b)},{float(z)}));#{i + 50}=VERTEX_POINT('',#{i});"
    for i, d in enumerate([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]):
        text += f"#{80 + i}=DIRECTION('',({float(d[0])},{float(d[1])},{float(d[2])}));"
    side_normals = [83, 80, 82, 80, 82, 81]
    for k, normal in enumerate(side_normals):
        nxt = (k + 1) % 6
        text += _box_face(2 + k, f"side{k}", [k + 1, nxt + 1, nxt + 7, k + 7], k + 1, normal)
    text += _box_face(8, "bottom", [1, 2, 3, 4, 5, 6], 1, 85) + _box_face(9, "top", [7, 8, 9, 10, 11, 12], 7, 84)
    (tmp_path / "l.step").write_text(text + "ENDSEC;END-ISO-10303-21;")
    model = parse_modelica_source(
        'model M domain geometry O = transclude("l.step", coords=(x,y,z)); field Real u(O);'
        "equation pder(u,x,2)+pder(u,y,2)+pder(u,z,2)=0; boundary equation on(O): u=x; end M;",
        base_dir=tmp_path,
    )
    with pytest.raises(NotApplicable, match="re-entrant"):
        solve_polynomial(model)


def _long(join: str, count: int = 1200) -> tuple[str, sp.Expr]:
    """A sum of many terms in one line, and its value."""
    x = sp.Symbol("x", real=True)
    terms = [(k % 7 + 1, k % 5) for k in range(count)]
    text = f" {join} ".join(f"{c}*x^{p}" for c, p in terms)
    signs = [1 if k == 0 or join == "+" else -1 for k in range(count)]
    return text, sp.Add(*(s * c * x**p for s, (c, p) in zip(signs, terms)))


@pytest.mark.parametrize("join", ["+", "-"])
def test_long_sums_need_no_deep_recursion(join: str) -> None:
    text, value = _long(join)
    assert sp.expand(parse_expression(text, allow_free=True) - value) == 0
    source = f"""model Long
      {{extra}}
      domain Real x(start=0, end=1);
      field Real u(x);
    equation
      pder(u, x, 2) = {text};
    boundary equation
      u(0) = 0;  u(1) = 0;
    end Long;"""
    for extra in ("", "import Modelica.Constants.pi;"):  # the second one is read by the other front end
        for units in (False, True):
            model = parse_modelica_source(source.format(extra=extra), check_units=units)
            assert sp.expand(model.equations[0].rhs - value) == 0
    x = sp.Symbol("x", real=True)
    twice = sp.integrate(sp.integrate(sp.expand(value), x), x)
    exact = twice - twice.subs(x, 1) * x
    assert float(solve(model)(x=0.3)["u"]) == pytest.approx(float(exact.subs(x, 0.3)), rel=1e-10)


def test_long_products_and_mixed_chains() -> None:
    x = sp.Symbol("x", real=True)
    assert parse_expression("*".join(["x"] * 1200), allow_free=True) == x**1200
    assert parse_expression("10 - 3 - 2 + x*2/4*3 - x/3/2", allow_free=True) == 5 + sp.Rational(3, 2) * x - x / 6
    text = "2*(x + 1)*3 - " + " - ".join(["1/2/2"] * 1000)
    assert sp.expand(parse_expression(text, allow_free=True)) == 6 * x + 6 - 250


def test_chains_keep_their_order_in_the_other_front_end() -> None:
    model = parse_modelica_source(
        """model M
          import Modelica.Constants.pi;
          domain Real x(start=0, end=1);
          parameter Real a[2] = {1, 2};
          field Real u(x);
        equation
          pder(u, x) = 10 - 3 - (2 - x) + 12/3/2*x - 2^3 + a[1]*3 - x*(1 + 2)*2;
        boundary equation
          u(0) = 0;
        end M;"""
    )
    x = sp.Symbol("x", real=True)
    assert sp.expand(model.equations[0].rhs) == sp.expand(10 - 3 - (2 - x) + 2 * x - 8 + 3 - 6 * x)
