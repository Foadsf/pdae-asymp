"""Expressions at points, progress reports, time limits, large whole numbers, and the outward normal."""

from __future__ import annotations

from math import pi
from pathlib import Path
import time

import numpy as np
import pytest
from scipy.optimize import brentq
import sympy as sp

import pdae_asymp
from pdae_asymp import Cancelled, NotApplicable, SolveConfig, SolveFailure, TaylorConfig, parse_modelica_source, solve
from pdae_asymp.lambdas import lambdify
from pdae_asymp.parser import parse_modelica_file

EXAMPLES = Path(__file__).parents[1] / "examples"
X = np.linspace(0, 1, 7)
SQUARE = "domain Real x(start=0,end=1); domain Real y(start=0,end=1); field Real u(x,y);"


def run(text: str, method: str = "auto", series: SolveConfig | None = None, **options):
    return solve(parse_modelica_source(f"model M {text} end M;"), method, series=series, taylor=TaylorConfig(**options))


def geometry(name: str, coords: str) -> str:
    return f'domain geometry P = transclude("{(EXAMPLES / name).as_posix()}", coords=({coords})); field Real u(P);'


# ------------------------------------------------------------------------------------ evaluate


def test_expression_of_one_polynomial() -> None:
    s = run(f"""{SQUARE} equation pder(u,x,2) + pder(u,y,2) = 0; boundary equation
      at(x=0): u=0; at(x=1): u=sin(1)*exp(y); at(y=0): u=sin(x); at(y=1): u=sin(x)*exp(1);""", tol=1e-10)  # fmt: skip
    exact = (np.cos(X) + 0.6 * np.sin(X)) * np.exp(0.3)
    assert np.allclose(s.evaluate("pder(u,x) + 2*y*u", x=X, y=0.3), exact, atol=1e-9)
    assert np.allclose(s.evaluate("pder(u,x)", x=X[:, None], y=X), np.cos(X)[:, None] * np.exp(X), atol=1e-8)
    assert s.evaluate("u(0.5, y)", y=1 + 1e-12) == pytest.approx(np.sin(0.5) * np.e, abs=1e-9)  # rounding put it outside
    assert s.evaluate("x^2", x=0.5) == 0.25
    with pytest.raises(ValueError, match="also needs y"):
        s.evaluate("u", x=0.5)
    with pytest.raises(ValueError, match="extrapolated"):
        s.evaluate("u", x=1.01, y=0)
    with pytest.raises(ValueError, match="Unknown coordinates"):
        s.evaluate("u", x=1, y=0, z=2)


def test_expression_of_a_chain_in_time() -> None:
    s = run("""domain Real x(start=0,end=1); domain Real t(start=0,end=1); field Real u(x,t); equation pder(u,t) = pder(u,x,2);
      boundary equation at(x=0): u=0; at(x=1): u=0; at(t=0): u=sin(pi*x);""")  # fmt: skip
    assert len(s.raw.chain) > 1
    t = np.array([0.0, 0.1, 0.35, 0.9, 1.0])[:, None]
    exact = -(pi**2) * np.sin(pi * X) * np.exp(-(pi**2) * t)
    assert np.allclose(s.evaluate("pder(u,t)", x=X, t=t), exact, atol=1e-5)
    assert np.allclose(s.evaluate("pder(u,x)(0,t) - u", x=0.5, t=t), (pi - 1) * np.exp(-(pi**2) * t), atol=1e-5)


def test_expression_of_walls_that_share_a_coordinate() -> None:
    s = run("""domain Real x(start=0,end=1); domain Real y(start=1,end=3); field Real u(x); field Real v(y);
      equation pder(u,x,2) = -exp(x); 5*pder(v,y,2) = 0;
      boundary equation u(0)=0; v(3)=1; u(1)=v(1); pder(u,x)(1) = 5*pder(v,y)(1);""", method="polynomial")  # fmt: skip
    assert s.raw.shared
    flux = s.evaluate("5*pder(v,y)", y=[1, 2, 3])
    assert np.allclose(flux, flux[0]) and s.evaluate("pder(u,x)(1)") == pytest.approx(flux[0])
    assert np.allclose(s.evaluate("pder(u,x) + exp(x)", x=X), flux[0] + np.e)
    assert np.allclose(s.evaluate("u + v", x=0.0, y=[3.0]), 1.0)  # each with its own coordinate


def test_expression_of_an_ode_and_of_an_exact_series() -> None:
    t = np.array([0.0, 1.0, 9.0])
    s = run("""domain Real t(start=0,end=9); field Real a(t); field Real b(t);
      equation der(a)=-a; b=2*a; boundary equation a(0)=1;""")
    assert np.allclose(s.evaluate("der(a) + b*t", t=t), (2 * t - 1) * np.exp(-t), atol=1e-6)
    s = run(f"""{SQUARE} equation pder(u,x,2) + pder(u,y,2) = 0; boundary equation
      at(x=0): u=-y^2; at(x=1): u=1-y^2; at(y=0): u=x^2; at(y=1): u=x^2-1;""")  # fmt: skip
    assert s.method == "series" and np.allclose(s.evaluate("pder(u,x)*u", x=X, y=0.5), 2 * X * (X**2 - 0.25))


def test_expression_on_a_drawn_part() -> None:
    s = run(f"""{geometry("ring.step", "x, y")} equation pder(u,x,2) + pder(u,y,2) = 0;
      boundary equation on(P.outer): u=0; on(P.inner): u=1;""")
    r = np.array([0.0, 0.3, 0.6, 1.0])
    slope = s.evaluate("pder(u,x)", x=r, y=0)
    assert np.isnan(slope[0]) and np.allclose(slope[1:], 1 / (np.log(0.3) * r[1:]), rtol=1e-5)
    with pytest.raises(NotApplicable, match="integral"):
        s.evaluate("on(P.outer): pder(u,n)", x=r, y=0)


def test_expressions_and_integral_conditions_in_polar_coordinates() -> None:
    """The mean of `integral(...)` is over true lengths and areas; places can be given as x, y or r, phi."""
    s = run("""domain Real r(start=0,end=2); domain Real phi(start=0,end=2*pi); coordinates (x, y) = polar(r, phi);
      field Real u(r, phi); equation laplacian(u) = 4; boundary equation at(r=2): pder(u,n) = 4; at(r=2): integral(u) = 4*pi;""",
      method="polynomial", tol=1e-8)  # fmt: skip
    assert s.evaluate("u", r=2, phi=1.0) == pytest.approx(1) and s.evaluate("u", x=0.6, y=0.8) == pytest.approx(-2, abs=1e-6)
    assert s.evaluate("pder(u, r)", x=0.6, y=0.8) == pytest.approx(2, abs=1e-6)


# ------------------------------------------------------------------------- progress and time limits

# The solution has a singular corner function at (0, 0), which powers follow slowly.
SLOW = f"""{SQUARE} equation pder(u,x,2) + pder(u,y,2) + (1+x*y)*u = 0; boundary equation
  at(x=0): u=0; at(x=1): u=sqrt(y+1e-4); at(y=0): pder(u,y)=0; at(y=1): u=x;"""


def test_progress_is_reported() -> None:
    seen = []
    s = run(SLOW, method="polynomial", degree=14, tol=1e-12, progress=seen.append)
    assert [p.degree for p in seen if p.error is not None][-1] == 14 and seen[-1].error == pytest.approx(s.estimated_error)
    assert all(a.seconds <= b.seconds for a, b in zip(seen, seen[1:]))


def test_cancelling_keeps_the_best_result() -> None:
    errors = []

    def stop(p) -> bool | None:
        errors.append(p.error)
        return p.error is None

    s = run(SLOW, method="polynomial", tol=1e-12, progress=stop)
    assert s.status == "not_converged" and any("cancelled" in w for w in s.warnings)
    assert s.estimated_error == next(e for e in errors if e is not None) and errors[-1] == s.estimated_error


@pytest.mark.parametrize("method", ["auto", "polynomial"])
def test_cancelling_before_any_result(method) -> None:
    with pytest.raises(Cancelled):
        run(SLOW, method=method, progress=lambda p: False)
    assert run(SLOW, method="polynomial", degree=6, tol=1e-12).estimated_error > 0  # the next run is not affected


def test_cancelling_an_ode() -> None:
    seen = []
    with pytest.raises(Cancelled):
        run("domain Real t(start=0,end=900); field Real a(t); equation der(a)=cos(t)*a; boundary equation a(0)=1;",
            progress=lambda p: seen.append(p.expansions) or (p.expansions or 0) < 1)  # fmt: skip
    assert len(seen) < 20


def test_time_limit_within_a_degree(monkeypatch) -> None:
    """The limit was looked at between two degrees only, so one that took a minute could not be ended."""
    from pdae_asymp import polynomial

    inner = polynomial._general_solution
    monkeypatch.setattr(polynomial, "_general_solution", lambda *a: time.sleep(0.4) or inner(*a))
    text = f"""{SQUARE} equation pder(u,x,2) + pder(u,y,2) = 0.1*u^3; boundary equation
      at(x=0): u=0; at(x=1): u=sqrt(y+1e-4); at(y=0): pder(u,y)=0; at(y=1): u=x;"""  # fmt: skip
    begin = time.monotonic()
    with pytest.raises(SolveFailure, match="time limit"):
        run(text, method="polynomial", max_seconds=0.6)
    assert time.monotonic() - begin < 2.5


def test_time_limit_is_named() -> None:
    s = run(SLOW, method="polynomial", tol=1e-13, max_seconds=4)
    assert s.status == "not_converged"
    assert any("max_seconds" in w for w in s.warnings) or s.raw.info["degree"] > 20


# --------------------------------------------------------------------------- large whole numbers


def test_large_whole_numbers_in_expressions() -> None:
    """NumPy has no `sqrt` for whole numbers beyond 64 bits, and parts that cancel must do so exactly."""
    x = sp.Symbol("x")
    big = sp.Integer(10) ** 45 + 7
    assert lambdify(x, x * sp.sqrt(big), modules="numpy")(np.array([2.0])) == pytest.approx(2 * 10**22.5)
    small = (sp.Integer(10) ** 30 + 1) / sp.Integer(10) ** 30 - 1  # SymPy works this out itself
    assert lambdify(x, x + small, modules="numpy")(0.0) == pytest.approx(1e-30)
    apart = sp.Add(sp.sqrt(big * big + 1), -big, evaluate=False)
    assert lambdify(x, x + apart, modules="numpy")(0.0) == pytest.approx(float(sp.N(apart, 30)), rel=1e-12)


RADIATION = f"""{SQUARE.replace("u(x,y)", "u(x,y)START")} equation 2*(pder(u,x,2) + pder(u,y,2)) = 0;
  boundary equation at(x=0): u = 400; at(x=1): -2*pder(u,x) = 0.8*5.670374419e-8*(u^4 - 300^4);
  at(y=0): pder(u,y) = 0; at(y=1): pder(u,y) = 0;"""


@pytest.mark.parametrize("fails", [False, True])
def test_radiation(fails, monkeypatch) -> None:
    """The exact series contains roots of whole numbers with 45 digits."""
    if fails:  # an exact expression that cannot be evaluated is no reason to give up
        from pdae_asymp import api

        def broken(*args):
            raise TypeError("loop of ufunc does not support argument 0 of type int")

        monkeypatch.setattr(api, "_series_solve", broken)
    s = run(RADIATION.replace("START", ""), guess=350)
    far = brentq(lambda T: 2 * (400 - T) - 0.8 * 5.670374419e-8 * (T**4 - 300**4), 0, 400)
    assert s.ok and s.method == ("polynomial" if fails else "series")
    assert s(x=1, y=0.3)["u"] == pytest.approx(far, rel=1e-6)


def test_start_value_chooses_the_branch_of_an_exact_series() -> None:
    low = run(RADIATION.replace("START", "(start=-400)"), method="series", series=SolveConfig(verify=True))
    assert low(x=1, y=0.3)["u"] == pytest.approx(-463.55019435)
    high = run(RADIATION.replace("START", "(start=350)"), method="series", series=SolveConfig(verify=True))
    assert high(x=1, y=0.3)["u"] == pytest.approx(326.371674697)


# ------------------------------------------------------------------------------ outward normal


def closed(s, expression: str, faces: str) -> float:
    return sum(s.integral(f"on(P.{f}): {expression}") for f in faces.split())


@pytest.mark.parametrize(
    ("name", "faces", "area"),
    [("ring.step", "outer inner", pi * (1 - 0.09)), ("wedge.step", "bottom slope left", 1.0)],
)
def test_normal_on_curved_and_inclined_edges(name, faces, area) -> None:
    """`pder(x, n)` is the component of the outward normal along x. Gauss's theorem gives the area from it."""
    s = run(f"""{geometry(name, "x, y")} equation pder(u,x,2) + pder(u,y,2) = 0; boundary equation
      {" ".join(f"on(P.{f}): pder(u,n) + u = 2*x*pder(x,n) - 2*y*pder(y,n) + x^2 - y^2;" for f in faces.split())}""")  # fmt: skip
    assert s.evaluate("u", x=0.5, y=0.2) == pytest.approx(0.21, abs=1e-8)
    assert closed(s, "x*pder(x,n)", faces) == pytest.approx(area)
    assert closed(s, "y*pder(y,n)", faces) == pytest.approx(area)
    assert closed(s, "pder(x,n)", faces) == pytest.approx(0, abs=1e-9)
    for f in faces.split():
        assert s.integral(f"on(P.{f}): pder(x,n)^2 + pder(y,n)^2") == pytest.approx(s.integral(f"on(P.{f}): 1 + 0*u"))
    if name == "wedge.step":  # the slope rises from (2, 0) to (0, 1)
        assert s.integral("on(P.slope): pder(x,n)") == pytest.approx(1)
        assert s.integral("on(P.slope): pder(y,n)") == pytest.approx(2)


def test_normal_on_a_cone() -> None:
    faces = "side bottom top"
    s = run(f"""{geometry("frustum.step", "x, y, z")} equation pder(u,x,2) + pder(u,y,2) + pder(u,z,2) = 0; boundary equation
      {" ".join(f"on(P.{f}): pder(u,n) + u = 2*x*pder(x,n) - 2*z*pder(z,n) + x^2 - z^2;" for f in faces.split())}""")  # fmt: skip
    assert s.evaluate("u", x=0.5, y=0.2, z=0.4) == pytest.approx(0.09, abs=1e-7)
    volume = pi / 3 * (1 + 0.5 + 0.25)
    for c in "xyz":
        assert closed(s, f"{c}*pder({c},n)", faces) == pytest.approx(volume)
    assert s.integral("on(P.side): pder(z,n)") == pytest.approx(pi * (1 - 0.25))
    assert s.integral("on(P.bottom): pder(z,n)") == pytest.approx(-pi)


def test_names_are_public() -> None:
    assert pdae_asymp.Progress(1.0).error is None and issubclass(pdae_asymp.Cancelled, pdae_asymp.SolveFailure)


# ------------------------------------------------------------------------------------ extremes on faces


def test_extremes_reach_the_ends_of_an_edge() -> None:
    s = solve(parse_modelica_file(EXAMPLES / "annulus.pmo"))
    edge = next(p for p in s.model.geometries["Omega"].geometry.patches if p.kind == "LINE")
    low, high = s.extremes(f"on(Omega.#{edge.entity_id}): x + y")
    ends = edge.evaluate(np.array(edge.param_ranges[0])[:, None])[0].sum(axis=1)
    assert (low[0], high[0]) == pytest.approx((ends.min(), ends.max()), abs=1e-12)


def test_extremes_reach_the_outline_of_a_flat_face() -> None:
    """The end of half a round rod: the sum is largest on the arc and smallest in a corner."""
    file = EXAMPLES.parent / "docs/modules/ROOT/attachments/elmer/pipe_in.step"
    s = run(f"""domain geometry P = transclude("{file.as_posix()}", coords=(x, y, z)); field Real u(P);
      equation pder(u,x,2) + pder(u,y,2) + pder(u,z,2) = 0; boundary equation on(P.start): u = 0; on(P.stop): u = 3;
      on(P.wall): pder(u,n) = 0; on(P.middle): pder(u,n) = 0;""")  # fmt: skip
    (low, corner), (high, place) = s.extremes("on(P.stop): u + x + y")
    assert (low, high) == pytest.approx((2, 3 + 2**0.5), abs=1e-9)
    assert (corner["x"], corner["y"]) == pytest.approx((-1, 0), abs=1e-9)
    assert (place["x"], place["y"], place["z"]) == pytest.approx((0.5**0.5, 0.5**0.5, 3), abs=1e-4)


def test_extremes_reach_the_outline_of_a_joined_part_without_fields() -> None:
    """On joined parts, an expression with no field names still picks the named part's face outline."""
    elmer = EXAMPLES.parent / "docs/modules/ROOT/attachments/elmer"
    s = run(f"""domain geometry A = transclude("{(elmer / 'pipe_in.step').as_posix()}", coords=(x, y, z));
      domain geometry B = transclude("{(elmer / 'pipe_out.step').as_posix()}", coords=(x, y, z));
      field Real u(A); field Real v(B);
      equation pder(u,x,2) + pder(u,y,2) + pder(u,z,2) = 0; pder(v,x,2) + pder(v,y,2) + pder(v,z,2) = 0;
      boundary equation on(A.start): u = 0; on(A.stop): u = 1; on(A.wall): pder(u,n) = 0; on(A.middle): pder(u,n) = 0;
      on(B.start): v = 0; on(B.stop): v = 2; on(B.wall): pder(v,n) = 0; on(B.middle): pder(v,n) = 0;""")  # fmt: skip
    (low, corner), (high, place) = s.extremes("on(B.stop): x + y")
    assert (low, high) == pytest.approx((-1.0, 2**0.5), abs=1e-9)
    assert (corner["x"], corner["y"]) == pytest.approx((-1, 0), abs=1e-9)
    assert (place["x"], place["y"]) == pytest.approx((0.5**0.5, 0.5**0.5), abs=1e-4)
