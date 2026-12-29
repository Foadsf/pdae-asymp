"""Chains of polynomials in time, singular ends, and the weights and series behind them."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pdae_asymp import IllPosed, PolynomialResult, TaylorConfig, marching, polynomial, solve
from pdae_asymp import parse_modelica_file, parse_modelica_source
from pdae_asymp.tps import FUNCTIONS, Series, total_degree

POOL = Path(__file__).parents[1] / "docs/modules/ROOT/attachments/pool.pmo"
PULSE = """
model Pulse
  domain Real x(start=0, end=1);
  domain Real t(start=0, end=2);
  field Real V(x, t);
equation
  pder(V,t,2) = pder(V,x,2);
initial equation
  V(x,0) = 0;
  pder(V,t)(x,0) = 0;
boundary equation
  V(0,t) = exp(-40*(t - 0.6)^2);
  pder(V,x)(1,t) = 0;
end Pulse;
"""


@pytest.fixture(scope="module")
def pulse():
    return solve(parse_modelica_source(PULSE), taylor=TaylorConfig(tol=2e-3, max_seconds=120))


def exact(x, t):
    shape = lambda s: np.where(s > 0, np.exp(-40 * (s - 0.6) ** 2), 0.0)  # noqa: E731
    return shape(t - x) + shape(t - 2 + x)


def test_a_pulse_needs_several_expansions(pulse) -> None:
    assert pulse.status == "converged"
    assert pulse.raw.info["expansions"] > 1
    x, t = np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 2, 81))
    error = np.abs(pulse(x=x, t=t)["V"] - exact(x, t)).max()
    assert error < pulse.estimated_error * 1.5  # the estimate must not flatter


def test_the_polynomials_join(pulse) -> None:
    x = np.linspace(0, 1, 30)
    for a, b in zip(pulse.raw.chain, pulse.raw.chain[1:]):
        k = a.ansatz.s.names.index("t")
        assert a.ansatz.s.hi[k] == pytest.approx(b.ansatz.s.lo[k])
        points = {"x": x, "t": np.full_like(x, a.ansatz.s.hi[k])}
        np.testing.assert_allclose(a.evaluate(points)["V"], b.evaluate(points)["V"], atol=2e-3)


def test_integrals_and_extremes_run_over_the_whole_chain(pulse) -> None:
    assert pulse.integral("V(0,t)") == pytest.approx(math.sqrt(math.pi / 40), rel=1e-3)
    value, place = pulse.extremes("V(1,t)")[1]
    assert value == pytest.approx(2.0, rel=2e-3)  # an open end doubles the pulse
    assert place["t"] == pytest.approx(1.6, abs=0.01)
    assert place["x"] == 1.0
    x, w = np.polynomial.legendre.leggauss(60)
    x, w = (x + 1) / 2, w / 2
    assert pulse.integral("V(x,1.3)") == pytest.approx(w @ pulse(x=x, t=np.full_like(x, 1.3))["V"], abs=1e-9)
    with pytest.raises(ValueError, match="several"):
        pulse.polynomials()


def test_nonlinear_chain_keeps_its_balance() -> None:
    """Logistic growth with diffusion: without flux at the ends a uniform start stays uniform."""
    text = """
model Growth
  domain Real x(start=0, end=1);
  domain Real t(start=0, end=6);
  field Real u(x, t);
equation
  pder(u,t) = pder(u,x,2) + 3*u*(1 - u);
initial equation
  u(x,0) = 0.01;
boundary equation
  pder(u,x)(0,t) = 0;
  pder(u,x)(1,t) = 0;
end Growth;
"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-4, max_seconds=60))
    assert s.status == "converged"
    t = np.linspace(0, 6, 61)
    truth = 1 / (1 + 99 * np.exp(-3 * t))
    np.testing.assert_allclose(s(x=np.full_like(t, 0.3), t=t)["u"], truth, atol=1e-4)


def test_infinity_needs_no_condition() -> None:
    """The potential of a sphere in the variable s = radius / distance; s = 0 is infinitely far away."""
    text = """
model Outside
  domain Real s(start=0, end=1);
  domain Real m(start=-1, end=1);
  field Real u(s, m);
equation
  s^2*pder(u,s,2) + (1 - m^2)*pder(u,m,2) - 2*m*pder(u,m) = 0;
boundary equation
  at(s=0): u = 0;
  at(s=1): u = m;
end Outside;
"""
    s = solve(parse_modelica_source(text))
    a, m = np.meshgrid(np.linspace(0, 1, 11), np.linspace(-1, 1, 11))
    np.testing.assert_allclose(s(s=a, m=m)["u"], a**2 * m, atol=1e-6)


def test_missing_conditions_at_ordinary_ends_are_still_reported() -> None:
    text = "model M\n  domain Real x(start=0, end=1);\n  field Real u(x);\nequation\n  pder(u,x,2) = u + 1/(2 + x);\nend M;"
    with pytest.raises(IllPosed):
        solve(parse_modelica_source(text), "polynomial")


def test_a_height_can_play_the_part_of_time() -> None:
    """Only the liquid changes along x; its balance contains the flux at the surface of the spheres."""
    text = """
model Bed
  domain Real x(start=0, end=1);
  domain Real r(start=0, end=1);
  field Real c(x, r);
  field Real l(x);
equation
  r*pder(c,r,2) + 2*pder(c,r) = 4*r*c;
  pder(l,x) = 100*(1 - l) - pder(c,r)(x,1);
initial equation
  l(0) = 0;
boundary equation
  at(r=0): pder(c,r) = 0;
  at(r=1): c = l;
end Bed;
"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-6))
    assert s.status == "converged"
    rate = 100 + 2 / math.tanh(2) - 1
    x = np.linspace(0, 1, 50)
    np.testing.assert_allclose(s(x=x, r=np.ones_like(x))["l"], 100 / rate * (1 - np.exp(-rate * x)), atol=2e-6)


@pytest.mark.parametrize("name", ["exp", "log", "sin", "sqrt"])
def test_functions_of_series(name: str) -> None:
    n = 24
    c = np.random.default_rng(1).normal(size=(n + 1, n + 1)) * 0.4 ** total_degree(2, n)
    c[total_degree(2, n) > n] = 0.0
    c[0, 0] = 1.7
    value = lambda s: np.polynomial.polynomial.polyval2d(0.11, -0.13, s.c)  # noqa: E731
    s = Series(c, n)
    assert value(FUNCTIONS[name](s)) == pytest.approx(getattr(math, name)(value(s)), rel=1e-13)


def test_reciprocal_series_is_exact_in_every_power() -> None:
    n = 40
    s = Series(np.array([2.0, 1.0] + [0.0] * (n - 1)), n)  # 1 / (2 + x)
    np.testing.assert_allclose((s**-1).c, 0.5 * (-0.5) ** np.arange(n + 1), rtol=1e-13)


@pytest.mark.parametrize("shape", ["box", "ellipse"])
def test_one_polynomial_gets_the_whole_time_if_no_chain_helps(shape: str, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def attempt(model, problem, cfg, impatient=False):
        calls.append((cfg.max_seconds, impatient))
        return PolynomialResult(model, problem, "not_converged", dict, {"V": 1.0 / len(calls)})

    monkeypatch.setattr(polynomial, "_increase_degree", attempt)
    monkeypatch.setattr(marching, "march", lambda *args: None)
    model = parse_modelica_source(PULSE) if shape == "box" else parse_modelica_file(POOL)
    polynomial.solve_polynomial(model, TaylorConfig(max_seconds=200))
    assert calls[-1][0] > 190 and not calls[-1][1]
    assert len(calls) == (2 if shape == "box" else 1)


def test_an_extreme_at_the_start_is_reported_there() -> None:
    model = parse_modelica_source(PULSE.replace("exp(-40*(t - 0.6)^2)", "0").replace("V(x,0) = 0", "V(x,0) = sin(pi*x/2)"))
    low, high = solve(model, taylor=TaylorConfig(tol=1e-6)).extremes("V(1,t)")
    assert high[1]["t"] == 0.0 and high[0] == pytest.approx(1.0, abs=1e-6)
    assert low[0] == pytest.approx(-1.0, abs=1e-6) and low[1]["t"] == pytest.approx(2.0, abs=1e-3)


def test_products_of_unknowns_keep_their_digits_at_a_high_degree():
    """The powers in T_24 have factors up to 1e8, so a product formed from them has no correct digit left."""
    model = parse_modelica_source(
        "model M domain Real x(start=-1, end=1); domain Real t(start=0, end=1); field Real u(x, t); "
        "equation u*pder(u, x) + u*pder(u, t) = 0; initial equation u(x, 0) = 1; end M;"
    )
    a = polynomial._Ansatz(polynomial._Setup(model), 24)
    c, powers = np.zeros(a.n), np.polynomial.chebyshev.cheb2poly([0] * 24 + [1])
    for k, (i, j) in enumerate(a.exps):
        c[k] = powers[i] if j == 0 else 0.0
    relations = polynomial._coefficient_equations(a, c, a.s.blocks[0])[1]
    # The equation is quadratic in u, so its derivative in the direction of u is twice the residual.
    assert np.linalg.norm(relations.matrix @ c + 2 * relations.rhs) < 1e-5 * np.linalg.norm(relations.rhs)


def test_steep_waves_in_shallow_water_converge_at_the_highest_degree():
    model = parse_modelica_source("""
model Wave
  domain Real x(start=-1, end=1);
  domain Real t(start=0, end=0.05);
  field Real h(x, t);
  field Real v(x, t);
equation
  pder(h,t) + pder((1 - 0.6*x + h)*v, x) = 0;
  pder(v,t) + v*pder(v,x) + pder(h,x) = 0.01*pder(v,x,2);
initial equation
  h(x,0) = 0.2*exp(-20*(x - 0.2)^2);
  v(x,0) = 0;
boundary equation
  v(-1,t) = 0;
  v(1,t) = 0;
end Wave;""")
    s = polynomial._Setup(model)
    s.cost[1] = marching.COST
    s.probes = {f: polynomial._inside_points(s, 400) for f in s.fields}
    fit = polynomial._fit(s, marching.HIGHEST[2], TaylorConfig(tol=1e-3), None, math.inf, plain=True)
    assert fit.iterations <= 6 and fit.boundary < 2e-5

def test_an_unknown_that_another_one_drives_in_time() -> None:
    """In the heat equation a power of t counts twice, so that the known unknown has fewer powers than a full degree."""
    text = """model Pair domain Real x(start=0, end=1); domain Real t(start=0, end=1); field Real u(x, t); field Real c(x, t);
    equation pder(u, t) - pder(u, x, 2) = 3*exp(-t)*cos(2*x);
    pder(c, t) - 0.1*pder(c, x, 2) - 0.01*u = exp(-6*(x - 0.5)^2 - t)*(0.2 - 14.4*(x - 0.5)^2) - 0.01*(3 + exp(-t)*cos(2*x));
    boundary equation u(0, t) = 3 + exp(-t); u(1, t) = 3 + exp(-t)*cos(2); u(x, 0) = 3 + cos(2*x);
    c(0, t) = exp(-1.5 - t); c(1, t) = exp(-1.5 - t); c(x, 0) = exp(-6*(x - 0.5)^2);
    end Pair;"""
    s = solve(parse_modelica_source(text), "polynomial", taylor=TaylorConfig(tol=1e-2))
    x, t = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 21)))
    found = s(x=x, t=t)
    assert s.status == "converged"
    assert np.max(np.abs(found["u"] - 3 - np.exp(-t) * np.cos(2 * x))) < 1e-2
    assert np.max(np.abs(found["c"] - np.exp(-6 * (x - 0.5) ** 2 - t))) < 1e-2


def test_a_ratio_of_rounding_errors_says_nothing(monkeypatch) -> None:
    """Two fits that satisfy all conditions but for rounding: how much each leaves differs between processors."""
    monkeypatch.setattr(marching, "_left", lambda fit: {"u": fit.left})
    fit = lambda rest, unsure, left: SimpleNamespace(rest={"u": rest}, unsure={"u": unsure}, left=left)  # noqa: E731

    def beyond(rests, unsure):
        return marching._beyond(fit(rests[0], 0, 1e-3), fit(rests[1], unsure, 1e-9), {"u": 5e-7}, {"u": 1.0})["u"]

    assert max(beyond(rests, 1e-12) for rests in ((1.5e-15, 1.2e-15), (1.6e-15, 1.2e-15), (1.2e-15, 1.5e-15))) <= 1e-12
    # Where the conditions are really violated the ratio counts: the higher degree is hardly better than the lower one.
    assert beyond((1.1e-6, 1e-6), 1e-3) == pytest.approx(9 * 5e-7)
