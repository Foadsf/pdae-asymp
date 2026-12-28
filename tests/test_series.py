"""Ordinary differential equations with patterns, singular points and several solutions."""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from pdae_asymp import TaylorConfig, api, parse_modelica_source, solve
from pdae_asymp.lambdas import with_plain_constants


def test_missing_terms_do_not_hide_the_radius() -> None:
    """The series of this solution lacks the terms that used to decide about the step, which then left the radius."""
    text = """model M domain Real x(start=0, end=2); field Real f(x);
    equation 2*x*f + (x^2+f^2)*pder(f,x) = 0; boundary equation f(0) = 1; end M;"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-10))
    x = np.linspace(0, 2, 50)
    f = s(x=x)["f"]
    assert s.ok and np.abs(f**3 / 3 + x**2 * f - 1 / 3).max() < 1e-12


@pytest.mark.parametrize(
    "equation, conditions, exact",
    [
        ("(x^2-x)*pder(f,x,2) + (5*x-1)*pder(f,x) + 4*f = 0", "f(0) = 1;", lambda x: (1 + x) / (1 - x) ** 3),
        ("x*pder(f,x,2) + (1-2*x^2)*pder(f,x) - 4*x*f = 0", "f(0) = 1;", lambda x: np.exp(x**2)),
    ],
)
def test_singular_point_inside_the_interval(equation: str, conditions: str, exact) -> None:
    """The equation itself selects the regular solution there, so one condition is enough."""
    text = f"""model M domain Real x(start=-0.7, end=0.5); field Real f(x);
    equation {equation}; boundary equation {conditions} end M;"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-10))
    x = np.linspace(-0.7, 0.5, 30)
    assert s.ok and np.abs(s(x=x)["f"] - exact(x)).max() < 1e-9


def test_series_about_a_regular_singular_start() -> None:
    from scipy.special import i0

    text = """model M domain Real x(start=0, end=4); field Real f(x); equation x^2*pder(f,x,2) - x*pder(f,x) + (1-x)*f = 0;
    boundary equation f(0) = 0; at(x=0): pder(f,x) = 1; end M;"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-9))
    x = np.linspace(0, 4, 30)
    assert s.ok and np.abs(s(x=x)["f"] - x * i0(2 * np.sqrt(x))).max() < 1e-7


@pytest.mark.parametrize("slope", [3, -1])
def test_start_values_also_choose_the_slope(slope: int) -> None:
    text = f"""model M domain Real x(start=0, end=2); field Real f(x, start=1 + {slope}*x);
    equation pder(f,x)^2 - 2*pder(f,x) + 1 = 4; boundary equation f(0) = 1; end M;"""
    s = solve(parse_modelica_source(text))
    assert float(s(x=2)["f"]) == pytest.approx(1 + 2 * slope)


def test_layer_of_an_airy_operator() -> None:
    """The solution oscillates on the left and the equation admits growth by e^74 on the right."""
    from scipy.special import airy

    text = """model M domain Real x(start=-5, end=5); field Real u(x); equation 0.01*pder(u,x,2) - x*u = 0;
    boundary equation u(-5) = 1; u(5) = 0; end M;"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-9))
    x = np.linspace(-5, 5, 41)
    scale = 100 ** (1 / 3)
    exact = airy(scale * x)[0] / airy(-5 * scale)[0]
    assert s.ok and np.abs(s(x=x)["u"] - exact).max() < 1e-8
    u = s.raw.to_sympy()["u"]
    assert float(u.subs(u.free_symbols.pop(), sp.Rational(-13, 4))) == pytest.approx(float(s(x=-3.25)["u"]), abs=1e-9)


def test_whether_a_model_is_linear_is_seen_without_multiplying_out(monkeypatch) -> None:
    """For a stiffness with 300 terms this took longer than to solve the model."""
    text = """model M domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real k(x,y) = (1 + x*y)^3 + x;
      field Real u(x,y); equation pder(k*pder(u,x),x) + pder(k*pder(u,y),y) = SOURCE;
      boundary equation u(0,y) = 0; u(1,y) = 0; u(x,0) = 0; u(x,1) = 0; end M;"""
    assert api._shape(parse_modelica_source(text.replace("SOURCE", "u^2"))) == (True, False)
    assert api._shape(parse_modelica_source(text.replace("SOURCE", "(u + 1)^2 - u^2"))) == (True, True)
    assert api._shape(parse_modelica_source(text.replace("SOURCE", "exp(x)"))) == (False, False)
    monkeypatch.setattr(api.sp, "Poly", None)
    assert api._shape(parse_modelica_source(text.replace("SOURCE", "x*u"))) == (True, True)


def test_constants_are_rounded_before_a_series_is_checked() -> None:
    x = sp.Symbol("x", real=True)
    long = sp.Add(*(sp.Rational(k + 1, 3**k) * sp.pi**k for k in range(30))) / (1 + sp.pi**20)
    exact = long * (x - sp.pi / 7) ** 5 + sp.sin(long * x) - sp.Rational(1, 3) * x ** sp.Rational(3, 2)
    plain = with_plain_constants(exact)
    assert sp.count_ops(plain) < 0.2 * sp.count_ops(exact)
    assert plain.has(sp.Rational(3, 2)) and not plain.has(sp.pi)
    assert abs((plain - exact).subs(x, sp.Rational(4, 5)).evalf(30)) < 1e-20
