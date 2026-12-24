"""Boxes whose solution is not smooth: corners of rectangles, contradicting start values and slender bodies."""

from __future__ import annotations

import time

import numpy as np
import pytest
from scipy.optimize import brentq

from pdae_asymp import TaylorConfig, parse_modelica_source, polynomial, solve
from pdae_asymp.onset import repeated_erfc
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
