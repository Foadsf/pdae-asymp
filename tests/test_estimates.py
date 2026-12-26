"""The reported error against the true one: it must not promise too much, and must not be useless either.

The problems, their exact solutions and the way the true error is measured are those of `benchmarks/estimates.py`, which
runs many more of them.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from pdae_asymp import TaylorConfig, energy, parse_modelica_file, parse_modelica_source, solve
from pdae_asymp.polynomial import DEGREES, _Ansatz, _Setup
from pdae_asymp.quantities import errors_of
from pdae_asymp.results import projected
from pdae_asymp.tps import FUNCTIONS, Series

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("estimates", ROOT / "benchmarks/estimates.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["estimates"] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("power", [0.7, 4 / 3, 2.0, 4.0])
@pytest.mark.parametrize("ladder", [DEGREES[1][:9], DEGREES[2], DEGREES[3], (6, 9, 13, 18, 24, 32)])
def test_errors_that_fall_like_a_power_of_the_degree(power, ladder) -> None:
    """The changes u_n - u_(n-1) of u_n = 1 + n^-p tell what is left, although their ratio grows towards one."""
    errors = [n**-power for n in ladder]
    changes = [{"u": a - b} for a, b in zip(errors, errors[1:])]
    for k in range(3, len(ladder) + 1):  # with two changes or more
        found = projected(list(ladder[:k]), changes[: k - 1])["u"]
        assert errors[k - 1] * 0.999 < max(found, changes[k - 2]["u"]) <= max(2.1 * errors[k - 1], 1.001 * changes[k - 2]["u"])


def test_a_single_small_change_is_no_proof() -> None:
    """The change from 13 to 18 happens to be tiny; the slow progress before it is not forgotten."""
    degrees = [6, 9, 13, 18]
    lucky = projected(degrees, [{"u": 0.05}, {"u": 0.04}, {"u": 0.01}])["u"]
    trend = projected(degrees[:-1], [{"u": 0.05}, {"u": 0.04}])["u"]
    assert 0.01 <= lucky < trend


def test_rounding_errors_are_not_projected() -> None:
    """Changes that go up and down far below the size of the solution do not mean that it is still far away."""
    assert projected([40, 50, 64], [{"u": 1e-9}, {"u": 1.2e-9}])["u"] < 3e-9
    assert projected([8, 14, 20], [{"u": 0.2}, {"u": 0.21}])["u"] > 1  # nothing is resolved yet


# Runs that promised too much, by the factor given, before the estimate looked at edges, corners and the rate of all changes.
BEFORE = {
    ("part:inward corner, fluxes", "energy"): 2.6,
    ("plane:pole", "degree 14"): 2.8,
    ("plane:pole", "degree 6"): 2.2,
    ("line:layer 0.05", "degree 6"): 2.4,
    ("line:layer 0.002", "degree 20"): 5.0,
    ("line:layer 1e-5", "tol 1e-04"): 5.0,
    ("plane:mixed edge", "tol 1e-02"): 6.3,
}


@pytest.mark.parametrize("name", sorted({n for n, _ in BEFORE}))
def test_reported_error_covers_the_true_one(bench, monkeypatch, name) -> None:
    wanted = {r for n, r in BEFORE if n == name}
    monkeypatch.setattr(bench, "runs", lambda p, runs=bench.runs: [r for r in runs(p) if r[0] in wanted])
    rows = bench.run(name)
    assert rows and not any("failed" in r for r in rows)
    for r in rows:
        assert min(r["ratio"].values()) >= 1, r
        assert max(r["ratio"].values()) < 100, r  # nor is it uselessly large


def test_one_wild_pair_does_not_fake_a_trend() -> None:
    """After two large changes a usual one is no sign that the error falls quickly."""
    degrees = [6, 9, 13, 18, 24, 32]
    steady = projected(degrees, [{"u": c} for c in (0.066, 0.049, 0.036, 0.026, 0.02)])["u"]
    wild = projected(degrees, [{"u": c} for c in (0.066, 0.049, 0.28, 0.38, 0.02)])["u"]
    assert wild >= 0.95 * steady > 0.05


def test_growth_of_rounding_shows_between_two_runs() -> None:
    """y' = y - 2 exp(-t) turns the rounding of the start into something 5e8 times as large by t = 20."""
    text = """model M domain Real t(start=0, end=20); field Real y(t); equation der(y) = y - 2*exp(-t);
    initial equation y(0) = 1; end M;"""
    t = np.linspace(0, 20, 201)
    for tol in (1e-3, 1e-6, 1e-9):
        s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=tol))
        assert np.max(np.abs(s(t=t)["y"] - np.exp(-t))) <= s.estimated_error


def test_series_of_known_functions_keep_the_terms_of_long_steps() -> None:
    """A step in time may be longer than one, so that no term may be dropped for being small at one."""
    t = Series(np.eye(1, 31, 1)[0], 30)
    found = FUNCTIONS["exp"](-t).c
    assert np.allclose(found * [float(math.factorial(k)) for k in range(31)], (-1.0) ** np.arange(31), rtol=1e-12)


def test_eigenvalues_of_a_beam_to_twelve_digits() -> None:
    """The matrix of the eigenvalue is far smaller than the stiffness; all degrees shared the same loss of digits."""
    text = """model M eigenvalue Real k; domain Real x(start=0, end=1); field Real w(x); equation pder(w, x, 4) = k*w;
    boundary equation w(0) = 0; pder(w, x)(0) = 0; pder(w, x, 2)(1) = 0; pder(w, x, 3)(1) = 0; end M;"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(degree=28, n_eigenvalues=5))
    exact = np.array([1.875104068711961, 4.694091132974175, 7.854757438237613, 10.995540734875467, 14.13716839104647]) ** 4
    assert np.all(np.abs(np.array(s.eigenvalues) / exact - 1)[1:] < 4e-12)


@pytest.mark.parametrize("degree", [18, 24])
def test_rounding_on_a_curved_edge_is_not_a_condition(bench, tmp_path, degree) -> None:
    """Values on three quarters of a circle fix 2 n + 1 numbers of a polynomial of degree n, and not one more."""
    p = bench.problems()["part:inward corner, fluxes"]
    for file, text in bench.parts()[p.part].items():
        (tmp_path / file).write_text(text)
    s = _Setup(parse_modelica_source(p.text, base_dir=tmp_path))
    a = _Ansatz(s, degree)
    space = energy.system(s, a, s.blocks[0], np.zeros(a.n))[0]
    assert energy.orthonormal(s, energy._InLegendre(a)).shape[1] - space.shape[1] == 2 * degree + 1


def test_derived_quantities_have_their_own_error() -> None:
    """The slope at the wall of a thin layer is far less accurate than the unknown."""
    text = """model M domain Real x(start=0, end=1); field Real u(x); field Real q(x) = -pder(u, x);
    equation 0.0004*pder(u, x, 2) - u = -1; boundary equation u(0) = 0; u(1) = 0; end M;"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-2))
    exact = np.tanh(25) / 0.02
    wrong = abs(float(s.evaluate("pder(u, x)", x=0.0)) / exact - 1)
    told = s.error_of("pder(u, x)", x=0.0) / exact
    assert told >= wrong and told > 3 * s.estimated_error
    assert s.error_of(lambda s: s.integral("u")) >= abs(s.integral("u") - (1 - 0.04 * np.tanh(25)))


def test_stress_of_an_accurate_displacement_is_not_called_unknown() -> None:
    """Its last changes, 1.4 % and 0.8 %, look slow by chance; the displacements they come from fell 27 times faster."""
    model = parse_modelica_file(ROOT / "docs/modules/ROOT/attachments/plate_sizes.pmo", param_overrides={"R": 0.8, "H": 5})
    s = solve(model, taylor=TaylorConfig(tol=1e-3))
    along = "on(Plate.#21): (pder(v,y) + nu*pder(u,x))/(1 - nu^2)"
    low, high = errors_of(s, lambda s: [v for v, _ in s.extremes(along)])
    assert abs(s.extremes(along)[1][0] - 3.7478266) <= high < 0.1
    assert abs(s.extremes(along)[0][0] - 0.7953108) <= low < 0.1


def test_smallest_and_largest_value_have_their_own_errors() -> None:
    """The slope at the wall of a layer says nothing about the slope far away from it."""
    text = """model M domain Real x(start=0, end=1); field Real u(x);
    equation 0.0004*pder(u, x, 2) - u = -1; boundary equation u(0) = 0; pder(u, x)(1) = 0; end M;"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-2))

    def slopes(s):
        return s.evaluate("pder(u, x)", x=np.array([1.0, 0.0]))

    far, wall = errors_of(s, slopes)
    assert abs(slopes(s)[0]) <= far < wall
    assert abs(slopes(s)[1] - 50) <= wall
    assert s.error_of(slopes) == pytest.approx(wall)
