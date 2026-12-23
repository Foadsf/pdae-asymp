"""Ordinary differential equations with patterns, singular points and several solutions."""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from pdae_asymp import TaylorConfig, parse_modelica_source, solve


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
