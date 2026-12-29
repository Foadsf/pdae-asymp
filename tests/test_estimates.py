"""The reported error against the true one: it must not promise too much, and must not be useless either.

The problems, their exact solutions and the way the true error is measured are those of `benchmarks/estimates.py`, which
runs many more of them.
"""

from __future__ import annotations

from collections.abc import Callable
import importlib.util
import math
from pathlib import Path
import sys
import time

import numpy as np
import pytest
import sympy as sp

from pdae_asymp import IllPosed, TaylorConfig, basis_more, basis_solver, energy, parse_modelica_file
from pdae_asymp import parse_modelica_source, polynomial, solve
from pdae_asymp.polynomial import DEGREES, _Ansatz, _by_energy, _Fit, _Setup, place_probes
from pdae_asymp.quantities import errors_of
from pdae_asymp.results import projected
from pdae_asymp.singular import Laurent
from pdae_asymp.tps import FUNCTIONS, Series
from pdae_asymp.watch import Stopped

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
    ("chain:moving pulse", "tol 1e-02"): 4e4,  # judged by the size of an attempt that had failed
    ("chain:root", "tol 1e-02"): 2.5,  # both chains had most of the error in common
    ("chain:logistic growth", "tol 1e-04"): 6.0,
    ("plane:large and small", "tol 1e-01"): 2.1,  # and by the size of another unknown
    ("series:chebyshev large and small", "tol 3e-02"): 10,
    ("time:large and small", "tol 1e-10"): 1,
}


@pytest.mark.parametrize("name", sorted({n for n, _ in BEFORE}))
def test_reported_error_covers_the_true_one(bench, monkeypatch, name) -> None:
    wanted = {r for n, r in BEFORE if n == name}
    monkeypatch.setattr(bench, "runs", lambda p, runs=bench.runs: [r for r in runs(p) if r[0] in wanted])
    rows = bench.run(name)
    assert rows and not any("failed" in r for r in rows)
    for r in rows:
        assert min(r["ratio"].values()) >= 1, r
        assert min(r["ratio"].values()) < 100, r  # nor is it uselessly large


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


@pytest.mark.parametrize("k, tol, reached", [(40, 1e-2, True), (40, 1e-4, True), (640, 1e-2, False)])
def test_a_pulse_that_moves_through_its_source(k, tol, reached) -> None:
    """The powers in the source of the first pulse reach 2755 before they fall. The second one is too narrow for a few seconds."""
    text = f"""model Pulse domain Real x(start=0, end=1); domain Real t(start=0, end=1); field Real u(x, t);
    equation pder(u, t) - 0.1*pder(u, x, 2) =
      exp(-{k}*(x - 0.2 - 0.5*t)^2)*({k}*(x - 0.2 - 0.5*t) + {0.2 * k} - {0.4 * k * k}*(x - 0.2 - 0.5*t)^2);
    boundary equation u(0, t) = exp(-{k}*(0.2 + 0.5*t)^2); u(1, t) = exp(-{k}*(0.8 - 0.5*t)^2); u(x, 0) = exp(-{k}*(x - 0.2)^2);
    end Pulse;"""
    s = solve(parse_modelica_source(text), "polynomial", taylor=TaylorConfig(tol=tol, max_seconds=60 if reached else 15))
    x, t = (v.ravel() for v in np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101)))
    true = np.max(np.abs(s(x=x, t=t)["u"] - np.exp(-k * (x - 0.2 - t / 2) ** 2)))
    assert (s.status == "converged") == reached
    assert true <= s.estimated_error
    if tol == 1e-4:
        s = solve(parse_modelica_source(text), "polynomial", taylor=TaylorConfig(tol=tol, basis="chebyshev"))
        assert s.status == "converged" and s.estimated_error < tol


def _box(exact: dict, axes: dict, equations: list, conditions: list) -> tuple[str, Callable]:
    """A model with the given left-hand sides, whose loads follow from the exact solution, and its largest relative error."""
    names = sp.symbols(list(axes))
    write = lambda e: str(sp.sympify(e)).replace("**", "^")  # noqa: E731
    text = "".join(f"domain Real {n}(start={lo}, end={hi}); " for n, (lo, hi) in axes.items())
    text += "".join(f"field Real {f}({', '.join(axes)}); " for f in exact)
    text += "equation " + " ".join(f"{left} = {write(right)};" for left, right in equations)
    text += " boundary equation " + " ".join(f"at({n}={at}): {f} = {write(exact[f].subs(n, at))};" for f, n, at in conditions)

    def error(s) -> float:
        points = [v.ravel() for v in np.meshgrid(*[np.linspace(lo, hi, 101) for lo, hi in axes.values()])]
        found = s(**dict(zip(axes, points)))
        wanted = {f: sp.lambdify(names, e, "numpy")(*points) for f, e in exact.items()}
        return max(np.max(np.abs(found[f] - w)) / np.max(np.abs(w)) for f, w in wanted.items())

    return f"model Box {text} end Box;", error


def _sides(field: str, axes: dict, without: tuple = ()) -> list:
    return [(field, n, at) for n, ends in axes.items() for at in ends if (n, at) not in without]


SQUARE = {"x": (-1, 1), "y": (-1, 1)}
X, Y, T = sp.symbols("x y t")
RUNGE = 1 / (1 + 25 * X**2)
HUMP = sp.exp(-20 * ((X - sp.Rational(2, 5)) ** 2 + Y**2))
SOURCE = 1 / (1 + 6 * (X - sp.Rational(3, 10)) ** 2 + T)
HEAD = 1 / (1 + 3 * (X - sp.Rational(1, 5)) ** 2 + 2 * Y**2)
POTENTIAL = {"p": HEAD, "q": -HEAD.diff(X), "r": -HEAD.diff(Y)}
LAPLACE = "pder(u, x, 2) + pder(u, y, 2)"


@pytest.mark.parametrize(
    "exact, axes, equations, conditions, tol",
    [
        ({"u": RUNGE}, {"x": (-1, 1)}, [("pder(u, x, 2)", RUNGE.diff(X, 2))], [("u", "x", -1), ("u", "x", 1)], 1e-5),
        ({"u": RUNGE}, {"x": (-1, 1)}, [("pder(u, x, 2) - u", RUNGE.diff(X, 2) - RUNGE)], [("u", "x", -1), ("u", "x", 1)], 1e-5),
        ({"u": HUMP}, SQUARE, [(LAPLACE, HUMP.diff(X, 2) + HUMP.diff(Y, 2))], _sides("u", SQUARE), 1e-2),
        ({"u": HEAD}, SQUARE, [(f"{LAPLACE} - u^2", HEAD.diff(X, 2) + HEAD.diff(Y, 2) - HEAD**2)], _sides("u", SQUARE), 1e-2),
        (
            {"u": SOURCE},
            {"x": (0, 1), "t": (0, 1)},
            [("pder(u, t) - pder(u, x, 2)", SOURCE.diff(T) - SOURCE.diff(X, 2))],
            _sides("u", {"x": (0, 1), "t": (0, 1)}, (("t", 1),)),
            1e-5,
        ),
        (
            POTENTIAL,
            SQUARE,
            [("q + pder(p, x)", 0), ("r + pder(p, y)", 0), ("pder(q, x) + pder(r, y)", -HEAD.diff(X, 2) - HEAD.diff(Y, 2))],
            _sides("p", SQUARE),
            1e-2,
        ),
    ],
    ids=["line", "line with u", "hump", "nonlinear", "heat", "three unknowns"],
)
def test_loads_whose_taylor_series_ends_inside_the_box(exact, axes, equations, conditions, tol) -> None:
    """The load has a pole or grows so fast beside the box that its Taylor series is useless at the ends."""
    text, error = _box(exact, axes, equations, conditions)
    s = solve(parse_modelica_source(text), "polynomial", taylor=TaylorConfig(tol=tol, max_seconds=60))
    assert s.status == "converged"
    assert error(s) <= s.estimated_error <= tol


def test_a_plate_whose_load_has_a_pole_near_its_edge() -> None:
    """Supported at x = 0 and y = 0, clamped at x = 1 and y = 1. The report said 1.8e-3 where 2.1e-3 was true."""
    w = 1 / (1 + 2 * (X - sp.Rational(3, 10)) ** 2 + sp.Rational(4, 3) * Y**2)
    axes = {"x": (0, 1), "y": (0, 1)}
    load = w.diff(X, 4) + 2 * w.diff(X, 2, Y, 2) + w.diff(Y, 4)
    text, error = _box({"w": w}, axes, [("pder(w,x,4) + 2*pder(w,x,2,y,2) + pder(w,y,4)", load)], _sides("w", axes))
    held = [
        ("x=0", "pder(w,x,2) + 3/10*pder(w,y,2)", (w.diff(X, 2) + sp.Rational(3, 10) * w.diff(Y, 2)).subs(X, 0)),
        ("y=0", "pder(w,y,2) + 3/10*pder(w,x,2)", (w.diff(Y, 2) + sp.Rational(3, 10) * w.diff(X, 2)).subs(Y, 0)),
        ("x=1", "pder(w,x)", w.diff(X).subs(X, 1)),
        ("y=1", "pder(w,y)", w.diff(Y).subs(Y, 1)),
    ]
    more = " ".join(f"at({at}): {left} = {right};" for at, left, right in held).replace("**", "^")
    text = text.replace(" end Box;", f" {more} end Box;")
    s = solve(parse_modelica_source(text), "polynomial", taylor=TaylorConfig(tol=1e-2))
    assert s.status == "converged"
    assert error(s) <= s.estimated_error


@pytest.mark.parametrize("more", ["", " - u"])
@pytest.mark.parametrize("tol", [1e-2, 1e-3])
def test_a_source_too_narrow_for_the_degree(more, tol) -> None:
    """All low degrees miss the spot and agree with each other, so their difference says nothing about it."""
    u = X + Y + sp.exp(-1000 * ((X - sp.Rational(3, 5)) ** 2 + (Y - sp.Rational(2, 5)) ** 2)) / 50
    axes = {"x": (0, 1), "y": (0, 1)}
    load = u.diff(X, 2) + u.diff(Y, 2) - (u if more else 0)
    text, error = _box({"u": u}, axes, [(LAPLACE + more, load)], _sides("u", axes))
    s = solve(parse_modelica_source(text), "polynomial", taylor=TaylorConfig(tol=tol, max_seconds=10))
    assert error(s) <= s.estimated_error


def test_the_search_goes_on_until_a_short_wave_is_seen() -> None:
    text = """model Wave domain Real x(start=0, end=1); field Real u(x); equation pder(u, x, 2) = 2 - sin(80*x);
    boundary equation u(0) = 0; u(1) = 1 + sin(80)/6400; end Wave;"""
    s = solve(parse_modelica_source(text), "polynomial", taylor=TaylorConfig(tol=1e-5))
    x = np.linspace(0, 1, 2001)
    assert s.status == "converged"
    assert np.max(np.abs(s(x=x)["u"] - x**2 - np.sin(80 * x) / 6400)) <= s.estimated_error


def test_every_condition_counts_for_the_unknowns_in_it() -> None:
    """The size of a large unknown says nothing about a condition on a small one."""
    fit = _Fit(None, None, None, None, 0.0, 0.0, 0, 0, 1, broken=[(1e-3, {"p": 1.0}), (0.5, {"T": 0.9, "p": 0.1})])
    found = fit.violated({"T": 1000.0, "p": 0.01})
    assert found["p"] == pytest.approx(0.1) and found["T"] == pytest.approx(0.5 / 900.001)


def test_stretches_of_a_chain_must_join(monkeypatch) -> None:
    """The start values of a stretch are conditions too, although they are not in the model."""
    text = """model M domain Real x(start=0, end=1); domain Real t(start=0, end=6); field Real u(x, t);
    equation pder(u, t, 2) = pder(u, x, 2);
    boundary equation u(0, t) = sin(9*t); u(1, t) = sin(9*t + 9); u(x, 0) = sin(9*x); pder(u, t)(x, 0) = 9*cos(9*x);
    end M;"""

    def solved():
        return solve(parse_modelica_source(text), "polynomial", taylor=TaylorConfig(tol=1e-4, basis="chebyshev"))

    monkeypatch.setattr(basis_solver, "MAX_TOTAL", 300)  # one expansion is not enough
    assert solved().status == "converged"
    onwards = basis_more._continue

    def torn(*args):
        rows, guess = onwards(*args)
        bump = 1e-3 * np.array([-1, 0, 5**-0.5])  # a parabola that is zero at both ends, in Legendre polynomials
        return [(m, v + np.pad(bump, (0, len(v) - 3))) for m, v in rows], guess

    monkeypatch.setattr(basis_more, "_continue", torn)
    s = solved()
    assert s.status == "not_converged" and s.estimated_error > 1e-3


def test_error_of_the_start_values_is_not_lost() -> None:
    """All runs begin with the same values. Those of b were as uncertain as rounding makes a derivative of 5e7."""
    text = """model M domain Real t(start=0, end=1); field Real a(t); field Real b(t);
    equation der(a) = -50*a; b^2 = 2e-10*exp(-2*t); initial equation a(0) = 1e6; end M;"""
    s = solve(parse_modelica_source(text), "polynomial", taylor=TaylorConfig(tol=1e-10))
    assert s.status == "converged"
    assert s(t=0.0)["b"] == pytest.approx(math.sqrt(2e-10), rel=1e-13)


def test_an_equation_without_a_solution_is_not_hidden_by_a_large_unknown() -> None:
    text = """model M domain Real t(start=0, end=1); field Real P(t); field Real b(t);
    equation P = 1e9*(1 + t); b^2 + 0.1*cosh(b) = 0; end M;"""
    with pytest.raises(IllPosed, match="No consistent state"):
        solve(parse_modelica_source(text), "polynomial")


def test_a_small_unit_is_not_rounding() -> None:
    """A series that is off by 5 % passed as exact because all its terms were below 1e-13."""
    text = "model M domain Real x(start=0, end=2); field Real u(x);"
    text += " equation pder(u, x) = u; boundary equation u(0) = 1e-14; end M;"
    s = solve(parse_modelica_source(text))
    assert s(x=2.0)["u"] == pytest.approx(1e-14 * math.exp(2), rel=1e-8, abs=0)


def test_modes_of_a_high_degree_keep_to_their_edges() -> None:
    """Written in powers they lost 0.4 digits per degree; this cantilever was off its clamp by 1.6 % at degree 50."""
    s = _Setup(parse_modelica_file(ROOT / "docs/modules/ROOT/attachments/studio/strip_modes.pmo"))
    values, vectors, functions = energy.modes(s, _Ansatz(s, 32))
    mode = _Fit(functions, Laurent(s, 0), vectors[:, 0], np.zeros(0), 0.0, 0.0, 0, 0, 1)
    y = np.linspace(-0.025, 0.025, 101)
    clamp, tip = (np.column_stack([np.full(101, x), y]) for x in (0.0, 1.0))
    assert values[0] == pytest.approx(0.0025684405, rel=1e-6)
    assert np.max(np.abs(mode.values("v", clamp))) < 1e-13 * np.max(np.abs(mode.values("v", tip)))


def test_time_that_runs_out_during_the_check_keeps_the_last_result(monkeypatch) -> None:
    s = _Setup(parse_modelica_source("""model M domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real u(x, y);
    equation pder(u, x, 2) + pder(u, y, 2) = -1; boundary equation u(0, y) = 0; u(1, y) = 0; u(x, 0) = 0; u(x, 1) = 0; end M;"""))
    place_probes(s)
    checked, calls = polynomial._checked, []

    def late(*args):
        calls.append(args)
        if len(calls) == 4:
            raise Stopped("time limit reached")
        return checked(*args)

    monkeypatch.setattr(polynomial, "_checked", late)
    _, fit, _ = _by_energy(s, TaylorConfig(tol=1e-12), time.monotonic() + 60)
    assert fit.ansatz.degree == 13 and len(calls) == 4  # the third of 6, 9, 13, 18, ...
