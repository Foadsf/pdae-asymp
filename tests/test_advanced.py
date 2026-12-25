"""Harder problems with exact solutions or published values, most of them used in the tutorials."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest
from scipy.integrate import trapezoid

from pdae_asymp import ParseError, SolveFailure, TaylorConfig, parse_modelica_file, parse_modelica_source, solve

FILES = Path(__file__).parents[1] / "docs/modules/ROOT/attachments"
RNG = np.random.default_rng(5)


def load(name: str, **options):
    return solve(parse_modelica_file(FILES / name), taylor=TaylorConfig(**options))


# ------------------------------------------------------------------- residual over the domain


def test_natural_convection_matches_benchmark() -> None:
    """De Vahl Davis (1983), Ra = 1000: u_max = 3.649, v_max = 3.697, Nu = 1.118 (published to 3-4 digits)."""
    s = load("convection.pmo", degree=15)
    x, y = (s.model.domains[n].symbol for n in "xy")
    p = s.polynomials()
    line = np.linspace(0, 1, 401)
    at = lambda e, a, b: np.array([float(e.subs({x: u, y: v})) for u, v in zip(a, b)])  # noqa: E731
    assert max(at(p["psi"].diff(y), 0 * line[::20] + 0.5, line[::20])) == pytest.approx(3.649, rel=0.01)
    assert s(x=0.5, y=0.5)["psi"] == pytest.approx(-1.174, rel=2e-3)
    wall = np.linspace(0, 1, 41)
    assert -trapezoid(at(p["T"].diff(x), 0 * wall, wall), wall) == pytest.approx(1.118, rel=3e-3)


def test_heat_through_a_slot_in_a_wall() -> None:
    """Conducted, carried and total heat; reference: Chebyshev collocation with 28 x 28 points, and pi/(2 Xi) at rest."""
    s = load("slot_convection.pmo", degree=20)
    conducted, carried = s.integral("at(xi=0): -pder(T, xi)"), s.integral("at(xi=0): pder(psi, eta)*(T - 0.5)")
    assert conducted == pytest.approx(0.7696565, rel=2e-4) and carried == pytest.approx(0.02813458, rel=5e-3)
    assert s.integral("at(xi=-Xi): -pder(T, xi)") == pytest.approx(conducted + carried, rel=2e-4)
    assert conducted > 1.005 * np.pi / (2 * np.arccosh(4))  # at rest: 0.76125


def test_solution_singular_just_outside_the_part(examples: Path) -> None:
    """1/r^2 on a quarter annulus: Newton on the exact outline, with a pole inside the bounding box."""
    text = """model M domain geometry O = transclude("quarter_annulus.step", coords=(x, y)); field Real u(O, start=0.5);
    equation pder(u, x, 2) + pder(u, y, 2) = 4*u^2; boundary equation on(O): u = 1/(x^2 + y^2); end M;"""
    s = solve(parse_modelica_source(text, base_dir=examples), taylor=TaylorConfig(degree=18))
    r, a = 1 + RNG.random(500), RNG.random(500) * np.pi / 2
    assert np.max(np.abs(s(x=r * np.cos(a), y=r * np.sin(a))["u"] - 1 / r**2)) < 1e-4


def test_newton_stops_at_the_rounding_errors_of_any_machine(monkeypatch) -> None:
    """Steps that stay at a few 1e-6 because of rounding are the end of the iteration, not a failure."""
    from pdae_asymp import polynomial

    exact = polynomial._least_squares

    def rough(matrix, rhs):
        x, rank = exact(matrix, rhs)
        return x + 1e-5 * np.linalg.norm(rhs0) * RNG.standard_normal(len(x)) / np.sqrt(len(x)), rank

    rhs0 = np.ones(1)
    monkeypatch.setattr(polynomial, "_least_squares", rough)
    text = """model M domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real u(x, y, start=0.5);
    equation pder(u, x, 2) + pder(u, y, 2) = 4*u^2;
    boundary equation u(0, y) = 1/(1 + y)^2; u(1, y) = 1/(2 + y)^2; u(x, 0) = 1/(1 + x)^2; u(x, 1) = 1/(2 + x)^2; end M;"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(degree=10))
    assert np.isfinite(s(x=0.5, y=0.5)["u"])


def test_thin_layer() -> None:
    text = """model L domain Real x(start=0, end=1); field Real u(x); equation 0.002*pder(u, x, 2) + pder(u, x) = 0;
    boundary equation u(0) = 0; u(1) = 1; end L;"""
    s = solve(parse_modelica_source(text))
    x = np.linspace(0, 1, 2001)
    assert s.ok and np.max(np.abs(s(x=x)["u"] + np.expm1(-x / 0.002))) < 1e-8


def test_parameters_as_coordinates() -> None:
    s = load("heat_spreader.pmo", degree=9)
    v = {n: d.start + (d.end - d.start) * RNG.random(1000) for n, d in s.model.domains.items()}
    x, z, h, r = (v[n] for n in ("x", "z", "H", "R"))
    k = np.pi
    top = np.sinh(k * h * (1 - z)) + k * r * np.cosh(k * h * (1 - z))
    exact = r + h * (1 - z) + np.cos(k * x) / k * top / (np.cosh(k * h) + k * r * np.sinh(k * h))
    assert np.max(np.abs(s(**v)["T"] - exact)) < 4e-3 * exact.max()


# ------------------------------------------------------------------------------- eigenvalues


def test_onset_of_convection() -> None:
    s = load("onset.pmo")
    assert s.ok and s.eigenvalues[0].real == pytest.approx(1707.762, abs=2e-3)


def test_tunnel_splitting() -> None:
    """Compared with a Hermite function expansion of the same Hamiltonian."""
    n = 160
    x = np.diag(np.sqrt(np.arange(1, n) / 2), 1)
    x = (x + x.T) / 1.4  # length scale of the basis
    d = np.diag(np.sqrt(np.arange(1, n) / 2), 1) * 1.4
    d = d - d.T
    well = x @ x - 4 * np.eye(n)
    levels = np.linalg.eigvalsh(-0.5 * d @ d + 0.25 * well @ well)[:4]
    s = load("double_well.pmo")
    assert s.ok and [v.real for v in s.eigenvalues[:4]] == pytest.approx(levels, rel=2e-5)


# ---------------------------------------------------------------------- contradictory corners


def test_start_and_boundary_values_disagree() -> None:
    s = load("hot_and_cold.pmo")
    x, t = RNG.random(400), 10 ** RNG.uniform(-5, np.log10(0.5), 400)
    n = np.arange(1, 4000)[:, None]
    modes = 2 / (n * np.pi) * (-70 - 30 * (-1.0) ** n) * np.sin(n * np.pi * x) * np.exp(-((n * np.pi) ** 2) * t)
    exact = 100 * (1 - x) + modes.sum(axis=0)
    assert s.status == "converged" and np.max(np.abs(s(x=x, t=t)["T"] - exact)) < 1e-9
    a, b = (s.model.domains[k].symbol for k in "xt")
    assert float(s.polynomials()["T"].subs({a: 0.3, b: 0.01})) == pytest.approx(float(s(x=0.3, t=0.01)["T"]), abs=1e-9)


@pytest.mark.parametrize(
    "condition, exact",
    [
        # Constant flux into a half-space-like rod: sqrt(4 t) ierfc(x / sqrt(4 t)), while the far end is not reached.
        ("pder(u, x)(0, t) = -1", lambda x, t, bell, tail: 2 * np.sqrt(t / np.pi) * bell - x * tail),
        ("u(0, t) = t", lambda x, t, bell, tail: (t + x**2 / 2) * tail - x * np.sqrt(t / np.pi) * bell),
    ],
)
def test_other_corner_jumps(condition: str, exact) -> None:
    from scipy.special import erfc

    text = f"""model C domain Real x(start=0, end=1); domain Real t(start=0, end=0.004); field Real u(x, t);
    equation pder(u, t) = pder(u, x, 2); initial equation u(x, 0) = 0; boundary equation {condition}; u(1, t) = 0; end C;"""
    s = solve(parse_modelica_source(text))
    x, t = RNG.random(300), 0.004 * RNG.random(300) + 1e-9
    bell, tail = np.exp(-(x**2) / 4 / t), erfc(x / 2 / np.sqrt(t))
    assert np.max(np.abs(s(x=x, t=t)["u"] - exact(x, t, bell, tail))) < 1e-9


# ------------------------------------------------------------------------- time dependent DAEs


def test_crane_inverse_dynamics() -> None:
    """Forces found from the path (index 5) must reproduce the path in an ordinary simulation."""
    from scipy.integrate import solve_ivp

    s = load("crane.mo", tol=1e-9)
    assert s.ok and s.raw.info["structural_index"] == 5

    def rhs(t, z):
        x, y, trolley, rope, vx, vy, vs, vl = z
        v = s(time=min(t, 6.0))
        # Accelerations and rope force from Newton's laws and the twice differentiated rope length.
        a = np.zeros((5, 5))
        a[0, 0], a[0, 4], a[1, 1], a[1, 4] = 100, (x - trolley) / rope, 100, y / rope
        a[2, 2], a[2, 4], a[3, 3], a[3, 4] = 10, -(x - trolley) / rope, 1.0, 0.1
        a[4, :4] = x - trolley, y, -(x - trolley), -rope
        b = [0, 981, float(v["F"]), float(v["M"]), vl**2 - vy**2 - (vx - vs) ** 2]
        return [vx, vy, vs, vl, *np.linalg.solve(a, b)[:4]]

    out = solve_ivp(rhs, (0, 6), [0, 4, 0, 4, 0, 0, 0, 0], rtol=1e-9, atol=1e-10, t_eval=[3, 6])
    assert out.y[:2, 0] == pytest.approx([2.5, 2.0], abs=1e-4)
    assert out.y[:4, 1] == pytest.approx([5, 4, 5, 4], abs=1e-3)


def test_slack_rope_is_reported() -> None:
    model = parse_modelica_file(FILES / "crane.mo", param_overrides={"T": 3})
    with pytest.raises(SolveFailure, match=r"time = 1\.3"):
        solve(model)


def test_given_start_values_stay_exact() -> None:
    """Near the Moon the derivatives are huge, and rounding in them must not reach the start. The orbit would amplify it."""
    text = re.sub("StopTime *= *[0-9.]+", "StopTime = 0.01", (FILES / "moon_orbit.mo").read_text())
    for k in range(7):
        x = 0.994 + k * np.spacing(0.994)
        at = solve(parse_modelica_source(text.replace("start = 0.994", f"start = {x:.20f}")))(time=0.0)
        assert (at["x"], at["y"], at["vx"]) == (x, 0.0, 0.0)


@pytest.mark.parametrize("degree", [None, 24])
def test_error_estimate_compares_different_runs(degree) -> None:
    """At the finest tolerance the same run was repeated, and its perfect agreement was reported as an error of 0."""
    text = """model M Real x(start=1); Real y(start=0); equation der(x) = y; der(y) = -sin(x);
    annotation(experiment(StopTime=200)); end M;"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-13, degree=degree))
    assert s.estimated_error > 0


def test_moon_orbit_closes() -> None:
    s = load("moon_orbit.mo", tol=1e-10)
    assert s.estimated_error > 1e-14
    end = s(time=s.model.domains["time"].end)
    assert abs(end["x"] - 0.994) < 1e-10 and abs(end["y"]) < 1e-10


# ------------------------------------------------------------------------------------ language


def test_openmodelica_pde_syntax() -> None:
    text = """model A
      parameter DomainLineSegment1D omega(L = 2, x0 = -1, N = 100) "domain";
      field Real u(domain = omega) "field";
      Real total(start = 0, fixed = true);
    initial equation
      u = sin(omega.x) "IC";
    equation
      der(u) + pder(u, x) = 0 indomain omega "PDE";
      u = sin(omega.x - time) indomain omega.left "BC";
      u = extrapolateField(u) indomain omega.right "extrapolation";
      der(total) = 1;
    end A;"""
    model = parse_modelica_source(text)
    assert model.fields["u"].domain_args == ("x", "time") and model.fields["total"].domain_args == ("time",)
    s = solve(model)
    x, t = 2 * RNG.random(50) - 1, RNG.random(50)
    v = s(x=x, time=t)
    assert np.allclose(v["u"], np.sin(x - t), atol=1e-6) and np.allclose(v["total"], t, atol=1e-6)


def test_heat_diffusion_against_difference_formula() -> None:
    from scipy.integrate import solve_ivp

    n, h = 201, 1 / 200
    x = np.linspace(0, 1, n)
    a = (np.diag(np.ones(n - 1), 1) - 2 * np.eye(n) + np.diag(np.ones(n - 1), -1)) * 4 / h**2
    a[0], a[-1, -2] = 0, 8 / h**2

    def f(t, u):
        d = a @ u
        d[0] = 20 * np.pi / 12 * np.cos(np.pi / 12 * t)
        return d

    out = solve_ivp(f, (0, 0.2), 20 * np.sin(np.pi / 2 * x), method="BDF", jac=a, t_eval=[0.01, 0.2], rtol=1e-8, atol=1e-9)
    s = load("heat_diffusion.mo")
    assert s.ok
    for k, t in enumerate(out.t):
        assert np.allclose(s(x=x, time=0 * x + t)["u"], 300 + out.y[:, k], atol=1e-4)


def test_arrays_in_any_order() -> None:
    text = """model M
      import SI = Modelica.SIunits;
      Real[N + 1] u(start = u0, each fixed = true);
      parameter Real u0[N + 1] = array(sin(pi*x[i]/2) for i in 1:N + 1);
      parameter SI.Length x[N + 1] = linspace(0, 1, N + 1);
      parameter Real w[2, 2] = {{i + 10*j for j in 1:2} for i in 1:2};
      parameter Real rate[N + 1] = -2*fill(0.5, N + 1);
      parameter Integer N = 2;
    equation
      for i in 1:size(u, 1) loop der(u[i]) = rate[i]*u[i]*(w[2, 1] - 11); end for;
    end M;"""
    v = solve(parse_modelica_source(text))(time=1.0)
    assert [float(v[f"u[{k}]"]) for k in (1, 2, 3)] == pytest.approx([0, np.sqrt(0.5) / np.e, 1 / np.e], abs=1e-6)


def test_if_equations() -> None:
    text = """model M
      parameter Boolean up = true; parameter Integer n = 1;
      Real a(start = 1, fixed = true), b;
    equation
      if up then der(a) = a; else der(a) = -a; end if;
      if time < 0.5 then b = 1; elseif time < 0.75 then b = 2; else b = 3; end if;
      if n > 1 then a = 7; b = 7; end if;
    end M;"""
    s = solve(parse_modelica_source(text))
    v = s(time=[0.25, 0.6, 1.0])
    assert v["b"].tolist() == [1, 2, 3] and v["a"][-1] == pytest.approx(np.e, rel=1e-6)
    down = solve(parse_modelica_source(text, param_overrides={"up": parse_false()}))
    assert down(time=1.0)["a"] == pytest.approx(1 / np.e, rel=1e-6)
    with pytest.raises(ParseError, match="else branch"):
        parse_modelica_source("model M Real a; equation if time < 1 then a = 1; end if; end M;")


def parse_false():
    import sympy as sp

    return sp.false


def test_undeclared_names_are_still_errors() -> None:
    with pytest.raises(ParseError, match="'missing'"):
        parse_modelica_source("model M parameter Real a = missing; Real x = a; end M;")


def test_points_in_a_notch_are_outside() -> None:
    part = parse_modelica_file(FILES / "plate_with_hole.pmo").geometries["Plate"].geometry
    points = np.array([[0, 0], [0.5, 0], [0, 0.5], [0.7, 0.7], [1.5, 0], [0, 1.5], [0.72, 0.72], [2, 3]])
    assert part.contains_points(points).tolist() == [False] * 4 + [True] * 4


def test_stress_concentration() -> None:
    """4.6172 from quadratic finite elements on the same plate (three meshes, extrapolated to the hole)."""
    s = load("plate_with_hole.pmo", degree=30)
    x, y = (s.model.domains[n].symbol for n in "xy")
    p, at = s.polynomials(), {"x": 1.0, "y": 0.0}
    stress = (p["v"].diff(y) + 0.3 * p["u"].diff(x)) / (1 - 0.3**2)
    assert float(stress.subs({x: at["x"], y: at["y"]})) == pytest.approx(4.6172, rel=0.01)


def test_help_does_not_load_sympy() -> None:
    import subprocess
    import sys

    code = "import sys; sys.argv = ['x', '--version']; from pdae_asymp.cli import main\ntry: main()\nexcept SystemExit: pass\n"
    code += "print('sympy' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.splitlines()[-1] == "False"
