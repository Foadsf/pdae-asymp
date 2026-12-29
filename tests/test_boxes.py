"""Boxes whose solution is not smooth: corners of rectangles, contradicting start values and slender bodies."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq

from pdae_asymp import TaylorConfig, parse_modelica_source, polynomial, solve
from pdae_asymp.onset import along_wall, later_wall, repeated_erfc, wall_functions, wall_terms
from pdae_asymp.watch import limited

HELD = "u(0,y) = 0; u(1,y) = 0; u(x,0) = 0; u(x,1) = 0;"
PLATE = "pder(u,x,4) + 2*pder(u,x,2,y,2) + pder(u,y,4) = 1;"


def square(equation: str, conditions: str, tol: float = 1e-8):
    text = f"""model M domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real u(x,y);
    equation {equation} boundary equation {conditions} end M;"""
    return solve(parse_modelica_source(text), taylor=TaylorConfig(tol=tol))


def torsion(x: float, y: float) -> float:
    k = np.arange(1, 20001, 2) * np.pi
    ratio = (np.exp(-k * y) + np.exp(-k * (1 - y))) / (1 + np.exp(-k))
    return float(np.sum(4 / k**3 * np.sin(k * x) * (1 - ratio)))


def test_poisson_equation_on_a_square() -> None:
    """Close to a corner the solution contains r^2 log r; polynomials alone stop at an error of 3e-5."""
    s = square("pder(u,x,2) + pder(u,y,2) = -1;", HELD)
    assert s.ok and s.raw.info["corners"] == 4
    for x, y in ((0.5, 0.5), (0.02, 0.03), (0.9, 0.4)):
        assert float(s(x=x, y=y)["u"]) == pytest.approx(torsion(x, y), abs=1e-9)


def test_jumping_boundary_values() -> None:
    s = square("pder(u,x,2) + pder(u,y,2) = 0;", HELD.replace("u(x,1) = 0", "u(x,1) = 1"))
    k = np.arange(1, 200, 2) * np.pi
    exact = np.sum(4 / k * np.sin(0.3 * k) * np.sinh(0.7 * k) / np.sinh(k))
    assert s.ok and float(s(x=0.3, y=0.7)["u"]) == pytest.approx(exact, abs=1e-8)


def test_convection_in_corners() -> None:
    """Heat balance of a square with a hot, a cold and two convecting sides."""
    s = square(
        "pder(u,x,2) + pder(u,y,2) = 0;",
        "u(0,y) = 1; u(x,0) = 0; at(x=1): pder(u,x) = -3*u; at(y=1): pder(u,y) = -u;",
    )
    assert s.ok
    # Green's identity with v = x y: the integral of v du/dn - u dv/dn over the outline vanishes.
    right = s.integral("at(x=1): y*pder(u,x) - u*y")
    top = s.integral("at(y=1): x*pder(u,y) - u*x")
    left = s.integral("at(x=0): u*y")
    assert left + right + top == pytest.approx(0.0, abs=1e-7)


def test_plates_with_clamped_and_supported_edges() -> None:
    """Timoshenko: 0.00126532 for clamped edges and 0.00406235 for simply supported ones."""
    clamped = "at(x=0): pder(u,x) = 0; at(x=1): pder(u,x) = 0; at(y=0): pder(u,y) = 0; at(y=1): pder(u,y) = 0;"
    supported = clamped.replace("pder(u,x)", "pder(u,x,2)").replace("pder(u,y)", "pder(u,y,2)")
    m, n = np.meshgrid(np.arange(1, 300, 2), np.arange(1, 300, 2))
    navier = np.sum(16 / np.pi**6 * np.sin(m * np.pi / 2) * np.sin(n * np.pi / 2) / (m * n * (m**2 + n**2) ** 2))
    for conditions, exact, near in ((clamped, 0.00126531908, 1e-10), (supported, navier, 1e-11)):
        s = square(PLATE, HELD + conditions)
        assert s.ok and float(s(x=0.5, y=0.5)["u"]) == pytest.approx(exact, abs=near)


def test_smooth_boxes_keep_their_polynomial() -> None:
    s = square("pder(u,x,2) + pder(u,y,2) = 4;", "u(0,y) = y^2; u(1,y) = 1+y^2; u(x,0) = x^2; u(x,1) = 1+x^2;")
    assert s.ok and "corners" not in (getattr(s.raw, "info", None) or {})


def test_repeated_integrals_of_erfc() -> None:
    import mpmath

    z = np.array([0.0, 0.5, 0.75, 3.0, 9.0])
    for n, row in enumerate(repeated_erfc(14, z)):
        for v, found in zip(z, row):
            u = mpmath.hyperu(mpmath.mpf(n + 1) / 2, 0.5, v * v)
            assert found == pytest.approx(float(mpmath.exp(-v * v) * u / (2**n * mpmath.sqrt(mpmath.pi))), rel=1e-10)


@pytest.mark.parametrize("biot", [0.2, 5.0])
def test_quenched_sphere(biot: float) -> None:
    """The start value contradicts the convection; the coefficients of the equation depend on the radius."""
    text = f"""model M domain Real r(start=0, end=1); domain Real t(start=0, end=0.5); field Real T(r,t);
    equation r*pder(T,t) = r*pder(T,r,2) + 2*pder(T,r); initial equation T(r,0) = 1;
    boundary equation at(r=1): pder(T,r) = -{biot}*T; end M;"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-6))
    roots = [brentq(lambda k: 1 - k / np.tan(k) - biot, n * np.pi + 1e-9, (n + 1) * np.pi - 1e-9) for n in range(60)]
    k = np.array(roots)
    a = 4 * (np.sin(k) - k * np.cos(k)) / (2 * k - np.sin(2 * k))
    for r, t in ((1.0, 0.01), (0.5, 0.05), (1e-6, 0.1), (1.0, 0.5)):
        exact = np.sum(a * np.exp(-(k**2) * t) * np.sin(k * r) / (k * r))
        assert float(s(r=r, t=t)["T"]) == pytest.approx(exact, abs=2e-6)
    assert s.ok


@pytest.mark.parametrize("slow", [(), (5, 5), (0, 1000)])
def test_pulled_bar_is_not_judged_by_steady_steps(slow, monkeypatch) -> None:
    """The fit of conditions settles at half the true elongation here, in small steps; the energy exposes that.

    On a slow computer the fits once used up the time, and the energy was never asked.
    """
    if slow:  # a clock on which every fit takes so many seconds, or until its limit
        now, true, fit = [0.0], time.monotonic, polynomial._fit

        @limited
        def slowly(s, degree, cfg, previous, deadline, **kwargs):
            now[0] += min(slow[previous is not None], max(deadline - time.monotonic(), 0) + 0.1)
            polynomial.tick()
            return fit(s, degree, cfg, previous, deadline, **kwargs)

        monkeypatch.setattr(time, "monotonic", lambda: true() + now[0])
        monkeypatch.setattr(polynomial, "_fit", slowly)
    lame, m = 0.3 / (1.3 * 0.4), 1 / 2.6
    free = "".join(
        f"at({n}={v}): {lame + 2 * m}*pder({c},{n}) + {lame}*({o}) = 0; at({n}={v}): pder(u,{n}) + pder({c},x) = 0; "
        f"at({n}={v}): pder(v,z) + pder(w,y) = 0;"
        for n, c, o, size in (("y", "v", "pder(u,x)+pder(w,z)", 0.05), ("z", "w", "pder(u,x)+pder(v,y)", 0.1))
        for v in (0, size)
    )
    text = f"""model M domain Real x(start=0,end=1); domain Real y(start=0,end=0.05); domain Real z(start=0,end=0.1);
    field Real u(x,y,z); field Real v(x,y,z); field Real w(x,y,z); equation
    {lame + 2 * m}*pder(u,x,2) + {m}*(pder(u,y,2)+pder(u,z,2)) + {lame + m}*(pder(v,x,1,y,1)+pder(w,x,1,z,1)) = 0;
    {lame + 2 * m}*pder(v,y,2) + {m}*(pder(v,x,2)+pder(v,z,2)) + {lame + m}*(pder(u,x,1,y,1)+pder(w,y,1,z,1)) = 0;
    {lame + 2 * m}*pder(w,z,2) + {m}*(pder(w,x,2)+pder(w,y,2)) + {lame + m}*(pder(u,x,1,z,1)+pder(v,y,1,z,1)) = 0;
    boundary equation u(0,y,z) = 0; v(0,y,z) = 0; w(0,y,z) = 0; {free}
    at(x=1): {lame + 2 * m}*pder(u,x) + {lame}*(pder(v,y)+pder(w,z)) = 1;
    at(x=1): pder(u,y)+pder(v,x) = 0; at(x=1): pder(u,z)+pder(w,x) = 0; end M;"""
    s = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-2, max_seconds=25))
    assert s.raw.info["principle"].startswith("stationary energy")
    assert float(s(x=1, y=0.025, z=0.05)["u"]) == pytest.approx(0.996, abs=4e-3)


def test_functions_at_a_wall_satisfy_the_equation() -> None:
    """A u_t = B u_dd + C u_d + D u, where A starts with 1.5 d as the velocity next to a wall does."""
    rows = np.zeros((4, 14))
    rows[0, 1:4], rows[1, :3], rows[2, :2], rows[3, 0] = (1.5, -0.7, 0.2), (0.3, 0.05, 0.02), (0.1, 0.2), -0.4
    a, t = rows[1, 0] / rows[0, 1], 1e-3
    width = np.cbrt(9 * a * t)
    d = np.linspace(0, 3, 16) * width
    for order in (0, 1, 4):
        terms = wall_terms(order, 12, rows)
        shapes = wall_functions(12, d / width)[order]
        slope = along_wall(terms, order)
        parts = [later_wall(terms, order, a), along_wall(slope, order), slope, terms]
        values = [sum(v * width ** float(i) * (d / width) ** m * shapes[k] for (i, m, k), v in f.items()) for f in parts]
        sizes = [np.polynomial.polynomial.polyval(d, row) * v for row, v in zip(rows, values)]
        assert np.abs(sizes[0] - sum(sizes[1:])).max() < 1e-10 * np.abs(sizes[1]).max()


def test_cooled_pipe_with_parabolic_flow() -> None:
    """The temperature jumps where the cold wall begins, and the velocity is zero at the wall (Graetz)."""
    model = parse_modelica_source(
        """model M domain Real r(start=0, end=1); domain Real z(start=0, end=0.6); field Real T(r,z);
        equation r*(1 - r^2)*pder(T,z) = r*pder(T,r,2) + pder(T,r);
        initial equation T(r,0) = 1; boundary equation at(r=0): pder(T,r) = 0; at(r=1): T = 0; end M;"""
    )
    s = solve(model, taylor=TaylorConfig(tol=1e-6))
    # The first stretch is not halved for a small excess: the next one would begin with a thinner layer and end near 1e-6.
    assert s.ok and s.estimated_error < 3e-7
    # Far behind the start only the slowest shape is left, with the rate 2.70436^2.
    late = s(r=[0.0, 0.0], z=[0.5, 0.6])["T"]
    assert np.log(late[0] / late[1]) / 0.1 == pytest.approx(2.7043644199**2, abs=1e-4)
    # Close to the start the wall looks flat (Leveque).
    d, z = 1e-4, 1e-6
    from scipy.special import gammainc

    assert float(s(r=1 - d, z=z)["T"]) == pytest.approx(gammainc(1 / 3, 2 * d**3 / (9 * z)), rel=0.02)


def test_first_stretch_gets_shorter_until_newton_converges() -> None:
    """A reaction whose rate levels off at 1/72 of the final concentration, which the liquid passes at once."""
    model = parse_modelica_source(
        """model M domain Real t(start=0, end=1); domain Real r(start=0, end=1); field Real c(t,r); field Real l(t);
        equation pder(c,r,2)*(1 + 72*c) = 20*c; pder(l,t) = 139*(1 - l) - 2*pder(c,r)(t,1);
        initial equation l(0) = 0; boundary equation at(r=0): pder(c,r) = 0; at(r=1): c = l; end M;"""
    )
    s = solve(model, taylor=TaylorConfig(tol=1e-4, max_seconds=200))
    assert s.ok
    assert float(s(t=1.0, r=1.0)["l"]) == pytest.approx(0.996064, abs=1e-4)


def test_minimum_of_the_energy_refutes_a_fit() -> None:
    """The bar is twice as long as the fit says. That the tiny sideways displacement is not settled does not matter."""
    lengthens, narrows = np.linspace(0, 1, 5), np.linspace(0, 1e-3, 5)
    energy = SimpleNamespace(at_probes=lambda: {"u": lengthens, "v": narrows})
    s = SimpleNamespace(blocks=[SimpleNamespace(fields={"u", "v"})])
    rival = (1.2, energy, {"u": 5e-4, "v": 1.2})
    assert polynomial._refuted(s, {"u": 0.5 * lengthens, "v": narrows}, rival)
    assert not polynomial._refuted(s, {"u": 1.0005 * lengthens, "v": 0.5 * narrows}, rival)


def test_the_energy_measures_its_error_on_the_edges_too() -> None:
    """Heat enters through a short piece of one side; there the series is farthest from the solution, not inside."""
    text = """model M domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real u(x,y);
    equation pder(u,x,2) + pder(u,y,2) = u; boundary equation at(x=0): pder(u,x) = -exp(-((y - 0.5)/0.04)^2);
    at(x=1): pder(u,x) = 0; at(y=0): pder(u,y) = 0; at(y=1): pder(u,y) = 0; end M;"""
    s = polynomial._Setup(parse_modelica_source(text))
    s.probes = {"u": polynomial._inside_points(s, 400)}
    k = np.arange(2, 90, 2)
    waves = 2 * 0.04 * np.sqrt(np.pi) * np.exp(-((0.04 * k * np.pi / 2) ** 2))  # even cosines, up to sign, are 1 at 0.5
    size = np.sqrt(1 + (k * np.pi) ** 2)
    exact = 0.04 * np.sqrt(np.pi) / np.tanh(1) + np.sum(waves / size / np.tanh(size))
    error, fit, _ = polynomial._by_energy(s, TaylorConfig(tol=5e-3), time.monotonic() + 60)
    assert error > abs(float(fit.values("u", np.array([[0.0, 0.5]]))[0]) / exact - 1)

def test_fits_that_grow_worse_end_the_search() -> None:
    """Runge's function has poles at +-0.2i, so the fits drift away while the energy settles. That ended in an OverflowError."""
    model = parse_modelica_source(
        """model M domain Real x(start=-1, end=1); field Real u(x); equation pder(u,x,2) = (3750*x^2 - 50)/(1 + 25*x^2)^3;
        boundary equation u(-1) = 1/26; u(1) = 1/26; end M;"""
    )
    s, x = solve(model, "polynomial", taylor=TaylorConfig(tol=1e-2)), np.linspace(-1, 1, 401)
    error = np.abs(s(x=x)["u"] - 1 / (1 + 25 * x**2)).max()
    assert error < s.estimated_error < 0.05


def test_first_two_results_do_not_end_the_search() -> None:
    """The energy is right first, but reaches 1.2e-3 only. The fits start far off and are better from degree 21 on."""
    given = " ".join(f"at({a}={v}): u = 1/sqrt((x - 1.4)^2 + (y - 0.4)^2 + (z - 0.6)^2);" for a in "xyz" for v in (0, 1))
    model = parse_modelica_source(
        f"""model M domain Real x(start=0, end=1); domain Real y(start=0, end=1); domain Real z(start=0, end=1);
        field Real u(x,y,z); equation pder(u,x,2) + pder(u,y,2) + pder(u,z,2) = 0; boundary equation {given} end M;"""
    )
    s = solve(model, taylor=TaylorConfig(tol=1e-3))
    assert s.ok
    x = np.linspace(0, 1, 9)
    assert np.abs(s(x=x, y=0.4, z=0.6)["u"] - 1 / (1.4 - x)).max() < 1e-3 * 2.5
