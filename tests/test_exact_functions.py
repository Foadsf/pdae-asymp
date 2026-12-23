"""Exact functions around holes and in corners of elastic parts, of slow flow and of thin plates; integral conditions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pdae_asymp import ParseError, TaylorConfig, parse_modelica_file, parse_modelica_source, solve
from pdae_asymp.jets import NotApplicable
from pdae_asymp.singular import Slit

EXAMPLES = Path(__file__).parents[1] / "examples"
RING = f'domain geometry P = transclude("{(EXAMPLES / "ring.step").as_posix()}", coords=(x, y));'  # radii 1 and 0.3


def _value(expression, x: float, y: float) -> complex:
    return expression.subs({v: {"x": x, "y": y}[str(v)] for v in expression.free_symbols}).evalf()


def test_series_of_a_slit() -> None:
    slit = Slit.of([(0.1 + 0.2j, 0.02), (0.3 + 0.35j, 0.02), (0.5 + 0.5j, 0.02)], np.array([0.52 + 0.5j, 0.3 + 0.38j]))
    assert slit is not None and {slit.a, slit.b} == {0.1 + 0.2j, 0.5 + 0.5j}
    z, k, h = np.array([0.7 + 0.1j, 0.2 + 0.6j, -0.3 - 0.2j]), np.arange(1, 6), 1e-4
    for order in range(1, 5):
        change = (slit.derivatives(z + h, order - 1, k) - slit.derivatives(z - h, order - 1, k)) / (2 * h)
        assert np.allclose(change, slit.derivatives(z, order, k), rtol=1e-5)
    assert Slit.of([(0j, 0.1), (1 + 0j, 0.1), (1 + 1j, 0.1)], z) is None  # a bent hole has no middle line


def test_thin_plate_in_a_box() -> None:
    """A charged plate that is twenty times as long as thick; powers about single points stop at 3e-4."""
    s = solve(parse_modelica_source(f"""model M
      domain geometry P = transclude("{(EXAMPLES / "thin_plate.step").as_posix()}", coords=(x, y)); field Real V(P);
    equation pder(V,x,2) + pder(V,y,2) = 0;
    boundary equation on(P.wall): V = 0; on(P.plate): V = 1; end M;"""), taylor=TaylorConfig(tol=1e-5))  # fmt: skip
    assert s.status == "converged"
    value = float(s(x=0.7, y=0.1)["V"])
    assert value == pytest.approx(0.3824075526, abs=1e-6)
    assert s.integral("on(P.plate): pder(V,n)") == pytest.approx(-s.integral("on(P.wall): pder(V,n)"), rel=1e-4)
    assert abs(complex(_value(s.polynomials()["V"], 0.7, 0.1)) - value) < 1e-9


def test_pressure_in_a_ring() -> None:
    """Lame's solution contains 1/r, in x and y no polynomial at all."""
    nu, a = 0.3, 0.3
    side = "(pder(u,x) + nu*pder(v,y))*pder(x,n) + (1-nu)/2*(pder(u,y) + pder(v,x))*pder(y,n)"
    up = "(pder(v,y) + nu*pder(u,x))*pder(y,n) + (1-nu)/2*(pder(u,y) + pder(v,x))*pder(x,n)"
    s = solve(parse_modelica_source(f"""model M parameter Real nu = {nu}; {RING} field Real u(P); field Real v(P);
    equation pder(u,x,2) + (1-nu)/2*pder(u,y,2) + (1+nu)/2*pder(v,x,1,y,1) = 0;
      pder(v,y,2) + (1-nu)/2*pder(v,x,2) + (1+nu)/2*pder(u,x,1,y,1) = 0;
    boundary equation on(P.outer): u = 0; on(P.outer): v = 0;
      on(P.inner): {side} = -(1-nu^2)*pder(x,n); on(P.inner): {up} = -(1-nu^2)*pder(y,n); end M;"""))  # fmt: skip
    # u_r = A r + B / r with u_r(1) = 0 and sigma_r(a) = -1
    b = -1 / (-(1 + nu) / (1 - nu**2) - (1 - nu) / (1 - nu**2) / a**2)
    r = np.array([0.3, 0.5, 0.9])
    assert s.status == "converged"
    assert np.allclose(s(x=0.6 * r, y=0.8 * r)["u"], 0.6 * b * (1 / r - r), atol=1e-7)


def test_clamped_corners_of_an_elastic_strip() -> None:
    s = solve(parse_modelica_source("""model M parameter Real nu = 0.3;
      domain Real x(start=0, end=2); domain Real y(start=-0.5, end=0.5); field Real u(x, y); field Real v(x, y);
    equation pder(u,x,2) + (1-nu)/2*pder(u,y,2) + (1+nu)/2*pder(v,x,1,y,1) = 0;
      pder(v,y,2) + (1-nu)/2*pder(v,x,2) + (1+nu)/2*pder(u,x,1,y,1) = 0;
    boundary equation at(x=0): u = 0; at(x=0): v = 0;
      at(x=2): pder(u,x) + nu*pder(v,y) = 1 - nu^2; at(x=2): pder(u,y) + pder(v,x) = 0;
      at(y=-0.5): pder(v,y) + nu*pder(u,x) = 0; at(y=-0.5): pder(u,y) + pder(v,x) = 0;
      at(y=0.5): pder(v,y) + nu*pder(u,x) = 0; at(y=0.5): pder(u,y) + pder(v,x) = 0; end M;"""),
              taylor=TaylorConfig(tol=1e-6))  # fmt: skip
    assert s.status == "converged"  # polynomials alone stop at 6e-3
    assert s.raw.info["corners"] == 4
    assert float(s(x=2, y=0)["u"]) == pytest.approx(1.98781630352, abs=1e-8)


def test_slow_flow_around_a_turning_cylinder() -> None:
    """The pressure has one value after one turn only if the vorticity has no net flux out of the cylinder."""
    s = solve(parse_modelica_source(f"""model M {RING} field Real f(P);
    equation pder(f,x,4) + 2*pder(f,x,2,y,2) + pder(f,y,4) = 0;
    boundary equation on(P.outer): f = 0; on(P.outer): pder(f,n) = 0;
      on(P.inner): pder(f,x) = -x; on(P.inner): pder(f,y) = -y;
      on(P.inner): integral(pder(pder(f,x,2) + pder(f,y,2), n)) = 0; end M;"""))  # fmt: skip
    b = -0.09 / (1 - 0.09)
    r = np.array([0.3, 0.65, 0.9])
    assert s.status == "converged"
    assert np.allclose(s(x=0.6 * r, y=0.8 * r)["f"], b * (np.log(r) - 0.5 * (r**2 - 1)), atol=1e-8)


def test_conductor_with_a_given_charge() -> None:
    model = f"""model M {RING} field Real V(P); Real c; equation pder(V,x,2) + pder(V,y,2) = 0;
    boundary equation on(P.outer): V = 0; on(P.inner): V = c; on(P.inner): integral(pder(V,n)) = 1; end M;"""
    s = solve(parse_modelica_source(model))
    assert s.status == "converged"
    assert float(s(x=0.5, y=0.0)["c"]) == pytest.approx(np.log(1 / 0.3) / (2 * np.pi), rel=1e-9)
    with pytest.raises(NotApplicable, match="integral"):
        solve(parse_modelica_source(model), method="series")


def test_integral_conditions_in_boxes() -> None:
    line = """model M domain Real x(start=0, end=2); field Real u(x); Real c; equation pder(u,x,2) = 0;
    boundary equation u(0) = c; u(2) = 5; integral(u) = 6; end M;"""
    s = solve(parse_modelica_source(line))
    assert float(s(x=1.0)["c"]) == pytest.approx(1.0) and float(s(x=1.0)["u"]) == pytest.approx(3.0)
    plane = """model M domain Real x(start=0, end=2); domain Real y(start=0, end=0.5); field Real u(x, y); Real c;
    equation pder(u,x,2) + pder(u,y,2) = 0;
    boundary equation at(x=0): u = c; at(x=0): 2*integral(pder(u,x)) = 3 - c; at(x=2): u = 1;
      at(y=0): pder(u,y) = 0; at(y=0.5): pder(u,y) = 0; end M;"""
    s = solve(parse_modelica_source(plane))  # slope (1 - c) / 2 on a side of length 0.5
    assert float(s(x=1.0, y=0.2)["c"]) == pytest.approx(5.0) and float(s(x=1.0, y=0.2)["u"]) == pytest.approx(3.0)
    faults = {"x*integral(u) = 1": "numbers", "integral(u) = x": "numbers", "integral(u, x) = 1": "one expression"}
    for wrong, reason in faults.items():
        with pytest.raises(ParseError, match=reason):
            parse_modelica_source(line.replace("integral(u) = 6", wrong))
    heat = """model M domain Real x(start=0, end=1); domain Real t(start=0, end=1); field Real u(x, t);
    equation pder(u,t) = pder(u,x,2); boundary equation at(x=0): u = 0; integral(u) = 1; initial equation u(x, 0) = 0; end M;"""
    with pytest.raises(ParseError, match="without time"):
        parse_modelica_source(heat)


def test_hollow_arc_has_its_singular_points_inside() -> None:
    """A quarter of a pulled plate with a hole. The arc got a quarter of its points, and no functions about its centre."""
    path = Path(__file__).parents[1] / "docs/modules/ROOT/attachments/elmer/pulled_plate.pmo"
    s = solve(parse_modelica_file(path), taylor=TaylorConfig(tol=1e-6))
    assert s.status == "converged" and s.raw.info["arc_centres"] == 1 and s.raw.info["degree"] <= 14
    stress = "(pder(u,x) + 0.33*pder(v,y))/(1 - 0.33^2)"
    assert s.integral(f"on(B.west): {stress}") == pytest.approx(5, abs=1e-5)  # the load on the other end
    assert s.evaluate(stress, x=0, y=1) == pytest.approx(3.360116, abs=1e-5)
