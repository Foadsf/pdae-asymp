"""Corners, contradicting data, several parts and slender bodies: exact solutions, and the cases of the Elmer tutorials."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from pdae_asymp import TaylorConfig, integrate, parse_modelica_file, parse_modelica_source, solve
from pdae_asymp.cli import main
from pdae_asymp.polynomial import _far_from_start, _Setup, place_probes

FILES = Path(__file__).parents[1] / "docs/modules/ROOT/attachments/elmer"


def load(name: str, overrides: dict | None = None, **options):
    return solve(parse_modelica_file(FILES / f"{name}.pmo", param_overrides=overrides or {}), taylor=TaylorConfig(**options))


def inside_angle(n: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.random.default_rng(2).uniform(0, 2, (2, n))
    keep = (x < 1) | (y < 1)
    return x[keep], y[keep]


# ----------------------------------------------------------------------------------- corners


def test_right_angles_are_exact(examples: Path) -> None:
    """An error of 5e-7 in the angle once turned the power 7 into 7.0000035 and spoiled the fit."""
    vertices = _Setup(parse_modelica_file(examples / "annulus.pmo"))._vertices()
    assert [v.angle for v in vertices] == [np.pi / 2] * 4


def test_inward_corner_against_exact_solution() -> None:
    """r^(2/3) cos(2 phi/3) in an L-shape: infinite slope in the corner."""
    along, across = "(-(x-1)-(y-1))/sqrt(2)", "((x-1)-(y-1))/sqrt(2)"
    exact = f"((x-1)^2+(y-1)^2)^(1/3)*cos(2/3*atan2({across}, {along}))"
    text = f"""model M domain geometry O = transclude("angle.step", coords=(x, y)); field Real u(O);
    equation pder(u,x,2) + pder(u,y,2) = 0; boundary equation on(O): u = {exact}; end M;"""
    s = solve(parse_modelica_source(text, base_dir=FILES), taylor=TaylorConfig(tol=1e-6))
    x, y = inside_angle()
    r, phi = np.hypot(x - 1, y - 1), np.arctan2((x - y) / np.sqrt(2), -(x + y - 2) / np.sqrt(2))
    assert s.ok and np.abs(s(x=x, y=y)["u"] - r ** (2 / 3) * np.cos(2 * phi / 3)).max() < 1e-6


def test_heated_angle() -> None:
    """Elmer GUI tutorial 2 prints 0.14925 on its finest mesh."""
    s = load("angle")
    value, place = s.extremes("T")[1]
    assert s.ok and value == pytest.approx(0.1494124, abs=2e-6)
    assert place["x"] == pytest.approx(place["y"], abs=1e-4)


def test_clamped_square_plate() -> None:
    """Deflection of a clamped square plate in its middle: 0.00126532 q a^4 / D (Taylor and Govindjee, 2004)."""
    text = """model P domain geometry O = transclude("square.step", coords=(x, y)); field Real w(O);
    equation pder(w,x,4) + 2*pder(w,x,2,y,2) + pder(w,y,4) = 1;
    boundary equation on(O): w = 0; on(O): pder(w, n) = 0; end P;"""
    s = solve(parse_modelica_source(text, base_dir=FILES))
    assert s.ok and s(x=0.5, y=0.5)["w"] == pytest.approx(0.00126532, abs=2e-8)


def test_driven_cavity() -> None:
    """Ghia, Ghia and Shin (1982), Re = 100: the stream function has its minimum -0.103423 at (0.6172, 0.7344)."""
    s = load("driven_cavity", {"Re": "100"}, degree=20)
    value, place = s.extremes("f")[0]
    assert value == pytest.approx(-0.1035, abs=5e-4)
    assert (place["x"], place["y"]) == (pytest.approx(0.616, abs=0.005), pytest.approx(0.737, abs=0.005))


# ------------------------------------------------------------------- start values that jump


def test_intrusion_against_fourier_series() -> None:
    s = load("intrusion", tol=1e-9)
    x, t = np.meshgrid(np.linspace(-8, -4, 41), np.linspace(5, 200, 20))
    z, w = np.polynomial.legendre.leggauss(200)
    z = -6 + 0.5 * z
    exact, a = 320 - 40 * (x + 8), 2.5 / (2800 * 1250) * 3.15576e10 / 1e6
    for n in range(1, 200):
        k = n * np.pi / 4
        b = 0.5 * np.sum(0.5 * w * (580 + 40 * (z + 8)) * np.sin(k * (z + 8)))
        exact = exact + b * np.sin(k * (x + 8)) * np.exp(-a * k * k * t)
    assert np.abs(s(x=x, t=t)["T"] - exact).max() < 1e-8


# ----------------------------------------------------------------- parts of different materials


def test_wire_in_air_against_bessel_functions() -> None:
    from scipy.special import iv

    s = load("wire", tol=1e-8)
    omega, mu = 1e5, 4e-7 * np.pi * 59.59e6 * 1e-6
    k = np.sqrt(1j * omega * mu)
    outer = s.model.geometries["Air"].geometry.bbox["x"][1]
    c = 1000 / (1j * omega)
    d = -c / (iv(0, k) + k * iv(1, k) * np.log(outer))
    r = np.linspace(0, 1, 50)
    v = s(x=r * 0.6, y=r * 0.8)
    exact = c + d * iv(0, k * r)
    assert np.abs(v["a"] + 1j * v["b"] - exact).max() < 1e-9 * np.abs(exact).max()


# ----------------------------------------------------------------------- energy: slender bodies


@pytest.mark.parametrize("exact_corners", [True, False])
def test_beam_bends_by_the_right_amount(exact_corners, monkeypatch) -> None:
    """Elmer GUI tutorial 6 prints 57.55 mm. The least boundary error alone gave a twentieth of that.

    Either the exact functions of the clamped corners are there, or the energy decides.
    """
    from pdae_asymp import elastic

    if not exact_corners:
        monkeypatch.setattr(elastic, "constants", lambda setup: None)
    s = load("beam2d", tol=1e-3)
    assert s.ok and ("Ritz" in s.raw.info.get("principle", "")) != exact_corners
    assert s.extremes("sqrt(u^2+v^2)")[1][0] * 1e10 / 193e9 == pytest.approx(57.55, abs=0.1)


def test_modes_of_a_beam_from_its_energy() -> None:
    """Elmer non-GUI tutorial 1 prints 0.38998; the energy approaches the true value from above."""
    s = load("beam_modes", degree=10, n_eigenvalues=1, tol=1e-2)
    assert 0.378 < s.eigenvalues[0] < 0.38998


def test_no_method_may_hide_a_mode_that_the_energy_found(monkeypatch) -> None:
    """A list that lacks the lowest mode may look more settled than the right one."""
    from pdae_asymp import polynomial

    monkeypatch.setattr(polynomial, "_projected_eigen", lambda s, a, name: None)
    monkeypatch.setattr(polynomial, "_polynomial_eigen", lambda mats: (np.array([49.7]), np.ones((mats[0].shape[1], 1))))
    s = load("beam_modes", degree=10, n_eigenvalues=1, tol=1e-2)
    assert s.eigenvalues[0] < 0.4


def test_prescribed_values_may_not_reach_into_the_part() -> None:
    from pdae_asymp.energy import vanishes_inside

    inward = _Setup(parse_modelica_file(FILES / "angle.pmo"))
    assert any(vanishes_inside(inward, e) for e in inward.conditions)
    convex = _Setup(parse_modelica_file(FILES / "driven_cavity.pmo"))
    assert not any(vanishes_inside(convex, e) for e in convex.conditions)


# ------------------------------------------------------------------ several solutions, quantities


def test_distance_from_the_start_values() -> None:
    text = """model M domain Real x(start=2, end=3); domain Real y(start=-1, end=5); field Real u(x, y, start=sin(3*x) + y);
    equation pder(u,x,2) + pder(u,y,2) = u^2; boundary equation u(2,y) = 0; u(3,y) = 0; u(x,-1) = 0; u(x,5) = 0; end M;"""
    s = _Setup(parse_modelica_source(text))
    place_probes(s)
    x, y = s.compared("u").T
    start = np.sin(3 * x) + y
    assert _far_from_start(s, ["u"], {"u": start}) == pytest.approx(0, abs=1e-24)
    assert _far_from_start(s, ["u"], {"u": 0 * start}) == pytest.approx(1)


def test_start_values_choose_the_solution() -> None:
    """Fluid at rest solves the equations as well, but the start values describe a roll."""
    s = load("benard", degree=12)
    assert s.extremes("f")[0][0] < -5
    # Degree 6 slips to the fluid at rest. All higher degrees would stay there and agree about it.
    free = load("benard", tol=1e-4)
    assert free.ok and free.raw.info["degree"] > 12 and free.extremes("f")[0][0] == pytest.approx(-7.0701, rel=1e-3)
    model = parse_modelica_file(FILES / "benard.pmo")
    model.fields = {n: replace(f, start=None) for n, f in model.fields.items()}
    rest = solve(model)
    assert rest.status == "converged" and any("other solutions may exist" in n for n in rest.notes)

def test_integral_and_range(capsys) -> None:
    assert main([str(FILES / "poisson1d.pmo"), "--integral", "u", "--range", "u"]) == 0
    out = capsys.readouterr().out
    assert "u = 0.0833333333" in out and "max u = 0.125 at x=0.5" in out


def test_flux_balance() -> None:
    s = load("heater", tol=1e-5)
    assert s.integral("on(Box.wall): pder(T,n)") == pytest.approx(-s.integral("on(Box.heater): pder(T,n)"), rel=1e-4)


def test_integrate_without_closed_form() -> None:
    x = sp.Symbol("x", real=True)
    f = sp.Float(1.5) * sp.log(sp.sqrt(x**2 + 0.25)) * sp.cos(sp.Float(0.7) * sp.atan2(0.5, x))
    z, w = np.polynomial.legendre.leggauss(60)
    numbers = sp.lambdify(x, f, "numpy")(0.5 + 0.5 * z)
    assert float(integrate(f, (x, 0, 1))) == pytest.approx(0.5 * w @ numbers, abs=1e-12)


def test_a_nonlinear_junction_does_not_depend_on_rounding() -> None:
    """The powers at a junction change a little with every degree. Large coefficients that belong to the old ones must
    not leak into the next start: the result then changed by 1e-3 with the number of threads."""
    out = load("bedrock", tol=1e-3)
    assert out.status == "converged" and out.raw.info["boundary_error"] < 5e-4  # the largest one, next to a corner
    assert out.raw.info["newton_iterations"] <= 8
    # reference: the same model with --tol 1e-5
    rock = out(x=[-2, 0.25, 2.5, 7], y=[-2, -0.4, -1.2, -2])["R"]
    assert rock == pytest.approx([4.581347, -4.502687, 5.315120, 12.972606], abs=5e-4)
    assert out(x=[0.25, 2.5, 4.75], y=[0.4] * 3)["U"] == pytest.approx([1.0545841, 1.0288402, 1.0217263], abs=1e-5)


LID = """model M domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real f(x,y);
equation pder(f,x,4) + 2*pder(f,x,2,y,2) + pder(f,y,4) = 0;
boundary equation f(0,y) = 0; f(1,y) = 0; f(x,0) = 0; f(x,1) = 0; at(x=0): pder(f,x) = 0; at(x=1): pder(f,x) = 0;
at(y=0): pder(f,y) = 0; at(y=1): pder(f,y) = SPEED; end M;"""


@pytest.mark.parametrize("speed, order", [("1", 1), ("x*(1-x)", 2), ("x^2*(1-x)^2", 4)])
def test_how_far_the_data_of_a_corner_agree(speed: str, order: int) -> None:
    corners = _Setup(parse_modelica_source(LID.replace("SPEED", speed)))._plate_corners()["f"]
    assert {(c.at.imag, c.start) for c in corners} == {(0.0, 4), (1.0, order)}


def test_a_corner_without_a_jump_of_the_velocity() -> None:
    """The parabola at the inlet ends at zero, but functions like r^2 log(r)^2 came in and spoiled the third derivatives."""
    model = parse_modelica_file(FILES.parent / "studio/benchmark.pmo")
    for corner in _Setup(model)._plate_corners()["f"]:
        assert corner.start == 4 and min(m + complex(p).real for m, p, *_ in corner.terms(16)) > 3.7
