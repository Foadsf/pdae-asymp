"""Series other than powers, for the coordinates that the user names."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import special
import sympy as sp

from pdae_asymp import basis_choice, basis_solver, commands
from pdae_asymp.api import solve
from pdae_asymp.bases import Circle, Expansion, Family, Interval
from pdae_asymp.basis_solver import _matrix, _Multiplier
from pdae_asymp.cli import main
from pdae_asymp.expressions import ParseError
from pdae_asymp.jets import NotApplicable
from pdae_asymp.parser import parse_modelica_source as parse
from pdae_asymp.polynomial import solve_polynomial
from pdae_asymp.results import TaylorConfig

WALL = """model Wall domain Real x(start=0, end=1); domain Real t(start=0, end=1); field Real u(x, t);
  equation pder(u, t) = 0.05*pder(u, x, 2);
  boundary equation u(0, t) = cos(2*pi*t); pder(u, x)(1, t) = 0; u(x, 0) = u(x, 1); {} end Wall;"""
STRING = """model String domain Real x(start=0, end=1); domain Real t(start=0, end={}); field Real u(x, t);
  equation pder(u, t, 2) = pder(u, x, 2);
  boundary equation u(0, t) = 0; u(1, t) = 0; u(x, 0) = sin(pi*x) + 0.3*sin(3*pi*x); pder(u, t)(x, 0) = 0; end String;"""
PLAIN = """model Plain domain Real x(start=0, end=1); field Real u(x);
  equation pder(u, x, 2) + 9*u = exp(x); boundary equation u(0) = 0; u(1) = 1; end Plain;"""


def helmholtz(k: float) -> str:
    a, b = 0.6 * k, 0.8 * k
    return f"""model H domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real u(x, y);
      equation pder(u, x, 2) + pder(u, y, 2) + {k}^2*u = 0;
      boundary equation u(0, y) = cos({b}*y); u(1, y) = cos({a} + {b}*y); u(x, 0) = cos({a}*x); u(x, 1) = cos({a}*x + {b});
      end H;"""


def wall(x, t):
    k = np.sqrt(2j * np.pi / 0.05)
    return np.real(np.exp(2j * np.pi * t) * np.cosh(k * (1 - x)) / np.cosh(k))


def string(x, t):
    return np.sin(np.pi * x) * np.cos(np.pi * t) + 0.3 * np.sin(3 * np.pi * x) * np.cos(3 * np.pi * t)


def run(text: str, basis: dict | None = None, **options):
    return solve(parse(text), taylor=TaylorConfig(basis=basis, max_seconds=100, **options))


def error(solution, exact, name: str = "u") -> float:
    rng = np.random.default_rng(4)
    points = {n: d.start + (d.end - d.start) * rng.random(500) for n, d in solution.model.domains.items()}
    return float(np.max(np.abs(solution(**points)[name] - exact(*points.values()))))


# ----------------------------------------------------------------------------- the algebra


@pytest.mark.parametrize("space", [Interval(0, 1, 70), Circle(0, 2, 60)])
def test_products_of_series_are_exact(space):
    f = Expansion.of(lambda x: 1 + np.cos(np.pi * x) ** 2, [space])
    g = Expansion.of(lambda x: np.sin(np.pi * x), [space])
    both = Expansion.of(lambda x: np.sin(np.pi * x) * (1 + np.cos(np.pi * x) ** 2), [space])
    assert np.max(np.abs((f * g).c - both.c)) < 1e-13
    assert np.max(np.abs((g / f * f).c - g.c)) < 1e-12
    root = Expansion.of(lambda x: np.exp(np.sqrt(1 + np.cos(np.pi * x) ** 2)), [space])
    assert np.max(np.abs((f**0.5).through(np.exp).c - root.c)) < 1e-10


@pytest.mark.parametrize("space", [Interval(-1, 3, 30), Circle(0, 2, 14)])
def test_factors_give_the_same_rows_in_every_way(space):
    family = Family("fourier", 0, 2, 5) if isinstance(space, Circle) else Family("chebyshev", -1, 3, 10)
    table = family.table(space, 1)
    g = Expansion.of(lambda x: np.exp(np.sin(np.pi * x)) if isinstance(space, Circle) else np.cos(x) + x**3, [space])
    times = _Multiplier(space, np.eye(space.size))
    whole = times.whole(table, g.c)
    assert np.allclose(whole, sum(g.c[a] * times.one(table, a) for a in range(space.size)), atol=1e-12)
    single = [(g * Expansion(table[:, k], [space])).c for k in range(table.shape[1])]
    assert np.allclose(whole, np.stack(single, axis=1), atol=1e-12)


def test_product_with_a_wave_of_many_terms_in_space_and_few_in_time():
    """One product per term in time gives the same matrix as one per term in space, also for chosen rows and columns."""
    spaces, families = [Interval(0, 1, 40), Interval(0, 2, 9)], [Family("chebyshev", 0, 1, 12), Family("chebyshev", 0, 2, 3)]
    wave = Expansion.of(lambda x, t: np.exp(-60 * (x - 0.5) ** 2) * (1 + 0.3 * t), spaces)
    tables, times = [f.table(s, 0) for f, s in zip(families, spaces)], [_Multiplier(s, np.eye(s.size)) for s in spaces]
    inside, keep = np.arange(0, 40 * 9, 7), np.arange(1, families[0].count * families[1].count, 3)
    pairs = np.ndindex(*wave.c.shape)
    direct = sum(np.kron(times[0].one(tables[0], a), times[1].one(tables[1], b)) * wave.c[a, b] for a, b in pairs)
    found = _matrix(wave, tables, times, inside, keep).toarray()
    assert found.shape == (len(inside), len(keep)) and np.allclose(found, direct[np.ix_(inside, keep)], atol=1e-12)


def test_front_that_runs_through_the_domain(monkeypatch):
    """Exact solution of Burgers' equation, a front of width 0.08 that moves with speed 1.

    High degrees in space are needed at every degree in time. Without them the stretches of time were too long for the
    front, and the last coefficients in time did not show it.
    """
    text = """model M domain Real x(start=0, end=1.5); domain Real t(start=0, end=0.15); field Real u(x, t);
      equation pder(u, t) + u*pder(u, x) = 0.02*pder(u, x, 2);
      initial equation u(x, 0) = 1 - tanh((x - 0.4)/0.04);
      boundary equation u(0, t) = 1 - tanh((-0.4 - t)/0.04); u(1.5, t) = 1 - tanh((1.1 - t)/0.04); end M;"""
    monkeypatch.setattr(basis_solver, "MAX_TOTAL", 160)  # one series for all the time ends early, and the chain begins
    s = solve(parse(text), taylor=TaylorConfig(tol=1e-3, basis="chebyshev", max_seconds=900))
    x, t = np.meshgrid(np.linspace(0, 1.5, 151), np.linspace(0, 0.15, 16))
    wrong = np.abs(s(x=x.ravel(), t=t.ravel())["u"] - 1 + np.tanh((x - t - 0.4).ravel() / 0.04)).max() / 2
    assert s.ok and len(s.raw.chain) > 1 and wrong < s.estimated_error < 1e-3
    a = s.raw.chain[0].ansatz
    assert a.n == np.prod(a.shapes["u"])  # all degrees in space at every degree in time


@pytest.mark.parametrize("kind", ["chebyshev", "fourier", "sine", "cosine", "sine-cosine", "cosine-sine"])
@pytest.mark.parametrize("powers", [0, 4])
def test_derivatives_and_formulas_of_a_family(kind, powers):
    family = Family(kind, -0.5, 1.5, 3, 0 if kind == "chebyshev" else powers)
    x, at = sp.Symbol("x", real=True), np.array([-0.3, 0.2, 1.1])
    assert np.linalg.matrix_rank(family.values(np.linspace(-0.5, 1.5, 60))) == family.count
    for k, term in enumerate(family.terms(x)):
        for order in (0, 1, 2):
            exact = [float(sp.diff(term, x, order).subs(x, float(v))) for v in at]
            assert np.allclose(family.values(at, order)[:, k], exact, atol=1e-9)


# ------------------------------------------------------------------------ chosen by the user


def test_nothing_changes_without_a_choice():
    s = run(WALL.format(""))
    assert "series" not in s.raw.info and "degree" in s.raw.info


def test_a_day_that_repeats():
    s = run(WALL.format(""), {"t": "fourier"}, tol=1e-9)
    assert s.status == "converged" and error(s, wall) < 1e-12
    assert s.raw.info["coefficients"] < 400
    assert "t: Fourier series" in s.raw.info["series"][1] and "x: powers" in s.raw.info["series"][0]


def test_annotation_of_the_model():
    s = run(WALL.format('annotation(__pdae(series(t = "Fourier")), Icon(graphics = {}));'))
    assert "t: Fourier series" in s.raw.info["series"][1]
    again = run(WALL.format('annotation(__pdae(series(t = "Fourier")));'), {"t": "chebyshev"})  # an option counts more
    assert "t: Chebyshev" in again.raw.info["series"][1]
    with pytest.raises(ParseError, match="must be a text"):
        parse(WALL.format("annotation(__pdae(series(t = Fourier)));"))


def test_every_unknown_can_have_its_own_waves():
    text = """model Pipe domain Real x(start=0, end=1); domain Real t(start=0, end=2); field Real p(x, t); field Real v(x, t);
      equation pder(p, t) + pder(v, x) = 0; pder(v, t) + pder(p, x) = 0;
      boundary equation v(0, t) = 0; v(1, t) = 0; p(x, 0) = cos(2*pi*x); v(x, 0) = 0;
      annotation(__pdae(series(p(x = "cosine"), v(x = "sine")))); end Pipe;"""
    s = run(text)
    assert s.status == "converged" and error(s, lambda x, t: np.cos(2 * np.pi * x) * np.cos(2 * np.pi * t), "p") < 1e-9
    assert "p in cosines, 4 waves (chosen in the model); v in sines" in s.raw.info["series"][0]


def test_sines_and_exponentials_follow_a_string_for_long():
    s = run(STRING.format(200), {"x": "sine", "t": "exponential"})
    assert s.status == "converged" and error(s, string) < min(1e-10, 1.3 * s.estimated_error)
    assert s.integral("u^2") == pytest.approx(200 * 0.25 * 1.09, rel=1e-9)
    assert s.raw.info["coefficients"] < 40
    x, t = sp.symbols("x t", real=True)
    assert float(s.polynomials()["u"].subs({x: 0.3, t: 123.4})) == pytest.approx(float(string(0.3, 123.4)), abs=1e-10)


def test_exponentials_with_powers_in_space_and_damping():
    text = """model D domain Real x(start=0, end=1); domain Real t(start=0, end=30); field Real u(x, t);
      equation pder(u, t, 2) + 0.1*pder(u, t) = pder(u, x, 2);
      boundary equation u(0, t) = u(1, t); pder(u, x)(0, t) = pder(u, x)(1, t);
      u(x, 0) = exp(sin(2*pi*x)); pder(u, t)(x, 0) = 1; end D;"""
    mean = special.iv(0, 1) + 10 * (1 - np.exp(-3))
    assert run(text, {"x": "fourier", "t": "exponential"}).integral("u(x, 30)") == pytest.approx(mean, rel=1e-9)


@pytest.mark.parametrize("basis", [{"x": "chebyshev"}, {"x": "plane-waves", "y": "plane-waves"}])
def test_short_waves(basis):
    s = run(helmholtz(30.3), basis, tol=1e-7)
    assert s.status == "converged"
    assert error(s, lambda x, y: np.cos(0.6 * 30.3 * x + 0.8 * 30.3 * y)) < 1e-9


def test_polar_coordinates():
    text = """model P domain Real r(start=0.5, end=1); domain Real p(start=0, end=2*pi); field Real u(r, p);
      equation r^2*pder(u, r, 2) + r*pder(u, r) + pder(u, p, 2) = 0;
      boundary equation u(1, p) = exp(cos(p))*cos(sin(p)); u(0.5, p) = exp(0.5*cos(p))*cos(0.5*sin(p));
      u(r, 0) = u(r, 2*pi); pder(u, p)(r, 0) = pder(u, p)(r, 2*pi); end P;"""
    s = run(text, {"p": "fourier"})
    assert s.status == "converged" and error(s, lambda r, p: np.exp(r * np.cos(p)) * np.cos(r * np.sin(p))) < 1e-10


def test_limit_cycle_with_unknown_period():
    """Van der Pol's oscillator with mu = 1; the period 6.6632868593 is from the literature."""
    text = """model V domain Real s(start=0, end=1); field Real u(s, start=2*cos(2*pi*s)); Real T(start=6.5);
      equation pder(u, s, 2) - T*(1 - u^2)*pder(u, s) + T^2*u = 0;
      boundary equation u(0) = u(1); pder(u, s)(0) = pder(u, s)(1); pder(u, s)(0) = 0; end V;"""
    s = run(text, {"s": "fourier"}, tol=1e-7)
    assert s.status == "converged" and float(s(s=0.0)["T"]) == pytest.approx(6.6632868593, abs=1e-6)


def test_functions_of_the_unknown():
    text = """model E domain Real t(start=0, end=1); field Real u(t);
      equation pder(u, t, 2)/(2*pi)^2 + 0.5*u + 0.2*exp(u) = 0.5*cos(2*pi*t);
      boundary equation u(0) = u(1); pder(u, t)(0) = pder(u, t)(1); end E;"""
    s = run(text, {"t": "fourier"}, tol=1e-9)
    t, u = sp.Symbol("t", real=True), s.polynomials()["u"]
    rest = sp.lambdify(t, sp.diff(u, t, 2) / (4 * sp.pi**2) + u / 2 + sp.exp(u) / 5 - sp.cos(2 * sp.pi * t) / 2)
    assert s.status == "converged" and np.max(np.abs(rest(np.linspace(0, 1, 40)))) < 1e-10


def test_a_chain_in_time_goes_on_from_its_own_values(monkeypatch):
    text = """model B domain Real x(start=0, end=2*pi); domain Real t(start=0, end=2); field Real u(x, t);
      equation pder(u, t) + u*pder(u, x) = 0.2*pder(u, x, 2);
      boundary equation u(0, t) = u(2*pi, t); pder(u, x)(0, t) = pder(u, x)(2*pi, t); u(x, 0) = sin(x); end B;"""
    from pdae_asymp import basis_choice

    model, cfg = parse(text), TaylorConfig(tol=1e-5, max_seconds=100, basis={"x": "fourier"})
    whole = solve_polynomial(model, cfg)
    refine = basis_choice.refine
    # One expansion for the whole time may use six functions only, so that the chain has to do it.
    monkeypatch.setattr(basis_choice, "refine", lambda s, make, n, _, end, __: refine(s, make, n, TaylorConfig(degree=6), end))
    parts = solve_polynomial(model, cfg)
    assert parts.info["expansions"] > 1 and parts.status == "converged"
    points = {"x": np.linspace(0, 6, 30), "t": np.linspace(0, 2, 30)}
    assert np.max(np.abs(parts.evaluate(points)["u"] - whole.evaluate(points)["u"])) < 1e-5


# ---------------------------------------------------------------------------- eigenvalues


def test_mathieu():
    text = """model M domain Real x(start=0, end=2*pi); eigenvalue Real a; field Real u(x);
      equation -pder(u, x, 2) + 50*cos(2*x)*u = a*u;
      boundary equation u(0) = u(2*pi); pder(u, x)(0) = pder(u, x)(2*pi); end M;"""
    exact = sorted([special.mathieu_a(k, 25) for k in range(6)] + [special.mathieu_b(k, 25) for k in range(1, 6)])[:6]
    s = run(text, {"x": "fourier"}, eigen_target=-40.0)
    assert s.status == "converged" and np.allclose(np.real(s.eigenvalues), exact, rtol=1e-9)


def test_the_last_digit_of_a_cosine_does_not_matter(monkeypatch):
    """u(0) = u(L) holds by itself for waves; what the rounding of another processor leaves of it is no condition."""
    exact = Family.values

    def rounded(self, x, order=0):
        out = exact(self, x, order)
        noise = np.random.default_rng(out.size + order + int(1e3 * abs(np.ravel(x)[0]))).integers(-1, 2, out.shape)
        return out * (1 + 2.3e-16 * noise)

    monkeypatch.setattr(Family, "values", rounded)
    test_mathieu()


def test_modes_of_a_round_membrane():
    text = """model D domain Real r(start=0, end=1); domain Real p(start=0, end=2*pi); eigenvalue Real L; field Real u(r, p);
      equation r^2*pder(u, r, 2) + r*pder(u, r) + pder(u, p, 2) + L*r^2*u = 0;
      boundary equation u(1, p) = 0; u(r, 0) = u(r, 2*pi); pder(u, p)(r, 0) = pder(u, p)(r, 2*pi); end D;"""
    one, two = special.jn_zeros(1, 1)[0] ** 2, special.jn_zeros(2, 1)[0] ** 2
    exact = [special.jn_zeros(0, 1)[0] ** 2, one, one, two, two, special.jn_zeros(0, 2)[1] ** 2]
    assert np.allclose(np.real(run(text, {"p": "fourier"}).eigenvalues), exact, rtol=1e-8)


def test_picture_of_modes(tmp_path):
    from pdae_asymp.report import plot

    pytest.importorskip("matplotlib")
    text = """model M domain Real x(start=0, end=1); eigenvalue Real k; field Real u(x);
      equation pder(u, x, 2) + k*u = 0; boundary equation u(0) = 0; u(1) = 0; end M;"""
    for basis in (None, {"x": "sine"}):
        s = run(text, basis, n_eigenvalues=2)
        assert np.allclose(np.real(s.eigenvalues), np.pi**2 * np.array([1, 4]), rtol=1e-8)
        plot(s, tmp_path / "modes.png")
        assert (tmp_path / "modes.png").stat().st_size


def test_plane_waves_on_a_step_part():
    examples = Path(__file__).parents[1] / "examples"
    text = (examples / "laplace_disk.pmo").read_text(encoding="utf-8")
    for old, new in {"pder(u, y, 2) = 0": "pder(u, y, 2) + 400*u = 0", "u := x^2 - y^2 + 3*x*y + 1": "u := 1"}.items():
        assert old in text
        text = text.replace(old, new)
    both = {"x": "plane-waves", "y": "plane-waves"}
    s = solve(parse(text, base_dir=examples), taylor=TaylorConfig(basis=both))
    x = np.linspace(-1.3, 1.3, 25)
    assert np.max(np.abs(s(x=x, y=0.5 * x)["u"] - special.j0(20 * np.hypot(x, 0.5 * x)) / special.j0(40))) < 1e-7
    flux = -20 * special.j1(40) / special.j0(40) * 4 * np.pi
    assert s.integral("on(Omega.rim): pder(u, n)") == pytest.approx(flux, rel=1e-7)
    with pytest.raises(NotApplicable, match="On STEP parts"):
        solve(parse(text, base_dir=examples), taylor=TaylorConfig(basis={"x": "chebyshev"}))


# --------------------------------------------------------------------- where it does not fit


def test_waves_that_do_not_suit_the_problem_are_reported():
    s = solve(parse(PLAIN), taylor=TaylorConfig(basis={"x": "fourier"}, max_seconds=10))
    assert s.status == "not_converged" and any("+powers" in w for w in s.warnings)
    helped = run(PLAIN, {"x": "sine + powers(4)"}, tol=1e-7)
    assert helped.status == "converged"
    x = np.linspace(0, 1, 30)
    assert np.max(np.abs(helped(x=x)["u"] - run(PLAIN, tol=1e-10)(x=x)["u"])) < 1e-6


def test_a_fast_source_is_not_overlooked():
    """Among a few slow waves the source leaves no trace, and u = 0 would look like a settled solution."""
    text = """model F domain Real x(start=0, end=1); field Real u(x);
      equation pder(u, x, 2) - u = -(1 + 4*pi^2*2500)*sin(100*pi*x);
      boundary equation u(0) = u(1); pder(u, x)(0) = pder(u, x)(1); end F;"""
    s = run(text, {"x": "fourier"})
    assert s.status == "converged" and error(s, lambda x: np.sin(100 * np.pi * x)) < 1e-8


@pytest.mark.parametrize(
    "basis, message",
    [
        ({"t": "fourrier"}, "Unknown series"),
        ({"z": "fourier"}, "the coordinates are x, t"),
        ({"t": "sine(3)"}, "Only a Fourier series has a period"),
        ({"t": "fourier(-1)"}, "must be positive"),
        ({"t": "fourier(two)"}, "is not a number"),
        ({"t": "fourier(size=3)"}, "there are period and terms"),
        ({"t": "fourier(terms=2.5)"}, "whole number"),
        ({"t": "exponential(terms=4)"}, "follows from the problem"),
        ({"t": "chebyshev+powers"}, "sines and cosines only"),
        ({"x": "plane-waves"}, "all coordinates at once"),
        ({"x": "plane-waves", "t": "plane-waves"}, "Plane waves solve only"),
        ({"t": "exponential"}, "start values"),
    ],
)
def test_wrong_choices_are_refused(basis, message):
    with pytest.raises(ValueError, match=message):
        run(WALL.format(""), basis)


def test_exponentials_need_a_linear_equation_without_sources():
    text = STRING.format(1).replace("= pder(u, x, 2)", "= pder(u, x, 2) + 1")
    with pytest.raises(NotApplicable, match="without sources"):
        run(text, {"t": "exponential"})


def test_events_are_refused():
    text = "model E Real x; equation der(x) = 1; when x > 0.5 then reinit(x, 0); end when; initial equation x = 0; end E;"
    with pytest.raises(NotApplicable, match="when clauses"):
        run(text, {"time": "fourier"})


def test_no_other_method_with_a_choice(tmp_path, capsys):
    file = tmp_path / "wall.pmo"
    file.write_text(WALL.format(""), encoding="utf-8")
    assert main([str(file), "--basis", "t=fourier", "-m", "series"]) == 1
    assert "always uses powers" in capsys.readouterr().err


def test_command_line(tmp_path, capsys):
    file, table, picture = tmp_path / "wall.pmo", tmp_path / "wall.csv", tmp_path / "wall.png"
    file.write_text(WALL.format(""), encoding="utf-8")
    pytest.importorskip("matplotlib")
    options = ["--integral", "u^2", "--range", "u", "--export-csv", str(table), "--plot", str(picture), "--eval", "x=0.3,t=0.2"]
    assert main([str(file), "--basis", "t=fourier,x=chebyshev", *options]) == 0
    out = capsys.readouterr().out
    assert "Series        : x: Chebyshev polynomials" in out and "t: Fourier series" in out
    assert "u = 0.0402913570" in out and table.stat().st_size and picture.stat().st_size
    assert main([str(file), "--basis", "t=fourier", "--format", "json"]) == 0
    assert "Fourier" in json.loads(capsys.readouterr().out)["info"]["series"][1]
    assert main([str(file), "--basis", "t=fourier", "--format", "latex"]) == 0
    assert r"\cos" in capsys.readouterr().out


# ------------------------------------------------------------------------- what the user can choose


def chosen(annotation: str = "", basis=None) -> dict:
    text = """model Two domain Real x(start=0, end=1); domain Real t(start=0, end=1); field Real u(x, t); field Real v(x);
      equation pder(u, t) = pder(u, x, 2); pder(v, x, 2) = 0; {} boundary equation u(x, 0) = 0; end Two;"""
    found = basis_choice.requested(parse(text.format(annotation)), TaylorConfig(basis=basis))
    return {f"{f}.{n}": (s.kind, s.source) for (f, n), s in found.items()}


def test_the_smaller_choice_counts_more():
    model, option = "in the model", "as an option"
    assert chosen() == {}
    assert set(chosen('annotation(__pdae(series = "Chebyshev"));').values()) == {("chebyshev", model)}
    assert set(chosen(basis="chebyshev").values()) == {("chebyshev", option)}
    found = chosen('annotation(__pdae(series(u = "Chebyshev", x = "sine", v(x = "cosine"))));', {"u.t": "fourier"})
    assert found == {"u.x": ("sine", model), "u.t": ("fourier", option), "v.x": ("cosine", model)}
    assert chosen('annotation(__pdae(series(v(x = "cosine"))));', {"x": "sine"})["v.x"] == ("sine", option)
    assert chosen(basis={"u": "chebyshev"}) == {"u.x": ("chebyshev", option), "u.t": ("chebyshev", option), "v.x": ("taylor", "")}


def test_reading_a_series():
    read = basis_choice.Series.read
    assert read("Fourier(period = 2.5, terms = 12) + powers(3)", "x") == basis_choice.Series("fourier", 2.5, 4, 12)
    assert read("legendre(degree=20)", "x") == basis_choice.Series("chebyshev", terms=20)
    parse_basis = commands._parse_basis
    assert parse_basis(["x=fourier(period=2,terms=9),t=sine", "u.x = cosine"]) == {
        "x": "fourier(period=2,terms=9)", "t": "sine", "u.x": "cosine"}  # fmt: skip
    assert parse_basis(["chebyshev(degree=9)"]) == {"": "chebyshev(degree=9)"} and parse_basis(None) is None


def test_a_fixed_number_of_terms():
    """The number is kept, also if it is too small, and then the error is reported as it is."""
    enough = run(WALL.format(""), {"t": "fourier(terms=3)"})
    assert enough.status == "converged" and "3 waves" in enough.raw.info["series"][1] and error(enough, wall) < 1e-6
    exact = run(PLAIN, tol=1e-10)
    for degree in range(4, 10):
        few = run(PLAIN, {"x": f"chebyshev(degree={degree})"}, tol=1e-12)
        assert few.status == "not_converged" and few.raw.info["coefficients"] == degree + 1
        assert few.estimated_error > error(few, lambda x: exact(x=x)["u"]) / 4.55
    text = STRING.format(1).replace("pder(u, t, 2)", "k*u").replace("domain Real t(start=0, end=1);", "")
    text = text.replace("u(x, t)", "u(x); eigenvalue Real k").replace("(0, t)", "(0)").replace("(1, t)", "(1)")
    text = text.split("u(x, 0)")[0] + "end String;"
    modes = run(text, {"x": "chebyshev(degree=25)"}, n_eigenvalues=2)
    assert sorted(v.real for v in modes.eigenvalues) == pytest.approx([-4 * np.pi**2, -np.pi**2])
    assert modes.raw.info["coefficients"] == 26


def test_check_names_who_chose(tmp_path, capsys):
    file = tmp_path / "wall.pmo"
    file.write_text(WALL.format('annotation(__pdae(series(t = "Fourier")));'), encoding="utf-8")
    assert main([str(file), "--check", "--basis", "x=chebyshev(degree=30)"]) == 0
    out = capsys.readouterr().out
    assert "x: Chebyshev polynomials, 30 terms (chosen as an option)" in out and "t: Fourier series (chosen in the model)" in out
    file.write_text(WALL.format(""), encoding="utf-8")
    assert main([str(file), "--check"]) == 0 and "Series" not in capsys.readouterr().out


def test_an_integral_fixes_the_mean_of_periodic_waves():
    """Poisson's equation with periodic sides leaves a constant free; a condition with an integral once was refused."""
    solution = run(
        """model P domain Real x(start=0, end=2*pi); domain Real y(start=0, end=2*pi); field Real f(x, y);
        equation pder(f, x, 2) + pder(f, y, 2) = exp(sin(x))*sin(y)*(cos(x)^2 - sin(x) - 1);
        boundary equation f(0, y) = f(2*pi, y); pder(f, x)(0, y) = pder(f, x)(2*pi, y);
        f(x, 0) = f(x, 2*pi); pder(f, y)(x, 0) = pder(f, y)(x, 2*pi); integral(f - 1) = 0; end P;""",
        "fourier",
        tol=1e-9,
    )
    x, y = np.meshgrid(np.linspace(0, 6, 31), np.linspace(0, 6, 31))
    assert solution.ok and np.abs(solution(x=x, y=y)["f"] - np.exp(np.sin(x)) * np.sin(y) - 1).max() < 1e-9
