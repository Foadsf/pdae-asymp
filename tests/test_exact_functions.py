"""Exact functions around holes and in corners of elastic parts, of slow flow and of thin plates; integral conditions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.special import k0

from pdae_asymp import ParseError, TaylorConfig, energy, parse_modelica_file, parse_modelica_source, solve
from pdae_asymp.jets import NotApplicable
from pdae_asymp.polynomial import _Ansatz, _balancing, _fit, _graded_area, _Regions, _Setup, place_probes
from pdae_asymp.singular import Slit
from pdae_asymp.watch import watching

EXAMPLES = Path(__file__).parents[1] / "examples"
ELMER = Path(__file__).parents[1] / "docs/modules/ROOT/attachments/elmer"
STUDIO = ELMER.parent / "studio"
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


# --------------------------------------------- equations with more terms than the Laplace equation


def test_convection_around_a_hole() -> None:
    """exp(2 x) K0(2 r); the tables of the functions around a hole were wrong as soon as they had 3000 rows."""
    outer, inner = (f"exp(2*x)*{k0(2 * r):.17g}" for r in (1.0, 0.3))
    text = f"""model M domain geometry P = transclude("ring.step", coords=(x, y)); field Real u(P);
    equation pder(u,x,2) + pder(u,y,2) = 4*pder(u,x);
    boundary equation on(P.outer): u = {outer}; on(P.inner): u = {inner}; end M;"""
    s = solve(parse_modelica_source(text, base_dir=EXAMPLES), taylor=TaylorConfig(tol=1e-5))
    r, a = (v.ravel() for v in np.meshgrid(np.linspace(0.3, 1, 8), np.linspace(0, 6, 11)))
    x, y = r * np.cos(a), r * np.sin(a)
    assert s.ok and np.abs(s(x=x, y=y)["u"] - np.exp(2 * x) * k0(2 * r)).max() < 1e-5


def test_disc_electrode_in_a_cylinder() -> None:
    """The current density is infinite at the edge of the disc. The reference is a series of Bessel functions."""
    s = solve(parse_modelica_file(STUDIO / "electrolyte.pmo"), taylor=TaylorConfig(tol=1e-5))
    disc, counter = (2e-3 * np.pi * s.integral(f"on(C.{e}): -sigma*r*pder(V,z)") for e in ("disc", "counter"))
    assert s.ok and s.raw.info["corners"] == 3
    assert disc == pytest.approx(1.0356488e-3, rel=2e-4) and counter == pytest.approx(1.0356488e-3, rel=1e-4)


def test_the_energy_does_not_extend_a_value_along_its_line() -> None:
    """A polynomial that equals U on the disc equals U on the whole floor: the full electrode, not the disc."""
    s = _Setup(parse_modelica_file(STUDIO / "electrolyte.pmo"))
    with watching(TaylorConfig()):
        assert energy.balance(s, _Ansatz(s, 8), s.blocks[0], np.zeros(45)) is None


def test_conductivity_that_varies_with_temperature_at_an_inward_corner() -> None:
    """With k = 1 + T the flow of heat is exactly 1.5 times that with k = 1 (Kirchhoff's transformation)."""
    text = """model M domain geometry P = transclude("angle.step", coords=(x, y)); field Real T(P);
    equation pder((1 + T)*pder(T,x),x) + pder((1 + T)*pder(T,y),y) = 0;
    boundary equation on(P.#44): T = 0; on(P.#92): T = 1; {rest} end M;"""
    rest = " ".join(f"on(P.#{k}): pder(T,n) = 0;" for k in (21, 60, 76, 108))
    s = solve(parse_modelica_source(text.replace("{rest}", rest), base_dir=ELMER), taylor=TaylorConfig(tol=1e-3))
    assert s.ok and s.integral("on(P.#92): (1 + T)*pder(T,n)") == pytest.approx(1.5 * 0.3908505, rel=1e-3)


def test_core_of_a_coil_is_right_on_the_axis() -> None:
    """Coil with an iron core, 1/4000 as stiff as the air. The equations share the factor r^2, which would hide errors near the
    axis, and a projection finds the energy but not the field in the core. The energy is that of Elmer."""
    s = _Regions(parse_modelica_file(STUDIO / "coil.pmo"))
    place_probes(s)
    x = np.array([[0.5, 1.0], [2.0, 3.0]])
    assert s.pointwise and s.interior[0].common(x) == pytest.approx([0.25, 4.0])
    with watching(TaylorConfig(max_seconds=600)):
        fit = _fit(s, 17, TaylorConfig(), None, np.inf)
        x, w = _graded_area(s.parts[1], 10)
    assert w.sum() == pytest.approx(2.0, rel=1e-7)
    assert 4 * np.pi * (w @ (x[:, 0] ** 2 * fit.values("w", x))) == pytest.approx(0.0230, rel=0.02)
    field = fit.values("k", np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [0.0, 2.9]]))
    assert field == pytest.approx([9.86e-4, 9.00e-4, 6.42e-4, 2.02e-4], rel=0.05)  # at degree 32


def test_factor_that_an_equation_has_in_all_terms() -> None:
    text = """model M domain Real r(start=0, end=1); domain Real z(start=0, end=1); field Real u(r, z);
    equation {}; boundary equation u(1, z) = 0; u(r, 0) = 0; u(r, 1) = 0; end M;"""
    x = np.array([[0.5, 0.25], [0.2, 0.5]])
    for equation, factor in (
        ("r^2*pder(u,r,2) + r*pder(u,r) + r^2*pder(u,z,2) = -r", x[:, 0]),
        ("r^2*pder(u,r,2) + r*pder(u,r) + r^2*pder(u,z,2) = -1", None),
        ("r*pder(u,r,2) + r*u*pder(u,r) + r*pder(u,z,2) = 0", None),  # only for linear equations
    ):
        found = _Setup(parse_modelica_source(text.format(equation))).interior[0].common(x)
        assert found is None if factor is None else found == pytest.approx(factor)


def test_factors_that_join_parts() -> None:
    a = np.array([[2.0, 1.0], [0.5, 1.0]])
    factors = _balancing([a, 3 * a.T])
    assert factors[0] == pytest.approx(3 * factors[1], rel=1e-12)
