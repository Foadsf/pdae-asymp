"""Symbolic methods against published expansions."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import airy, j0, y0
import sympy as sp

from pdae_asymp import (
    AsymptoticPdeSolve,
    NotApplicable,
    SolveConfig,
    exact,
    frobenius,
    integrate,
    parse_modelica_file,
    parse_modelica_source,
    solve,
    solve_perturbation,
    taylor_in_time,
    wkb,
)

x = sp.Symbol("x", real=True)
t = sp.Symbol("t", real=True)


def ode(eq: str, bc: str = "", lo: float = 0, hi: float = 1, params: str = "", **kw):
    tail = f"boundary equation {bc}" if bc else ""
    text = f"model M {params} domain Real x(start={lo},end={hi}); field Real y(x); equation {eq} {tail} end M;"
    return parse_modelica_source(text, **kw)


def test_forced_linear_series() -> None:
    model = ode("pder(y,x,2) - x*der(y) + sin(x) = 0;", "y(0)=0; pder(y,x)(0)=1;")
    got = AsymptoticPdeSolve(model, SolveConfig(orders={"x": 9})).solutions["y"]
    assert sp.expand(got - (x + x**5 / 120 + x**7 / 1260 + sp.Rational(29, 362880) * x**9)) == 0


def test_riccati_series_is_tan() -> None:
    model = ode("der(y) = 1 + y^2;", "y(0)=0;")
    got = AsymptoticPdeSolve(model, SolveConfig(orders={"x": 9})).solutions["y"]
    assert sp.expand(got - sp.series(sp.tan(x), x, 0, 10).removeO()) == 0


def test_sparse_kernel_equals_general_path(examples) -> None:
    """`projection='full'` bypasses the sparse kernel; on an exact polynomial both must agree."""
    model = parse_modelica_file(examples / "wave_1d.pmo")
    fast = AsymptoticPdeSolve(model, SolveConfig()).solutions["u"]
    general = AsymptoticPdeSolve(model, SolveConfig(projection="full")).solutions["u"]
    assert sp.expand(fast - general) == 0


def test_all_algebraic_branches() -> None:
    model = parse_modelica_source("model M Real a; Real b; equation a^2+b^2=5; a-b=1; end M;")
    found = {(int(s["a"]), int(s["b"])) for s in AsymptoticPdeSolve(model).branches}
    assert found == {(2, 1), (-1, -2)}


def test_taylor_keeps_exact_space_dependence() -> None:
    model = parse_modelica_source(
        "model M domain Real x; domain Real t; field Real u(x,t); equation pder(u,t)=pder(u,x,2);"
        "initial equation u(x,0)=sin(pi*x); end M;"
    )
    got = taylor_in_time(model, 5).solutions["u"]
    ref = sp.sin(sp.pi * x) * sp.series(sp.exp(-sp.pi**2 * t), t, 0, 6).removeO()
    assert sp.simplify(got - ref) == 0


def test_taylor_from_the_axis_of_a_round_body() -> None:
    """At r = 0 the factor of the highest derivative is zero, so the value alone decides."""
    model = parse_modelica_source(
        "model M domain Real r; domain Real z; field Real u(r,z); equation r*pder(u,r,2) + pder(u,r) + r*pder(u,z,2) = 0;"
        "initial equation u(0,z)=cos(z); end M;"
    )
    r, z = sp.symbols("r z", real=True)
    ref = sp.cos(z) * (1 + r**2 / 4 + r**4 / 64 + r**6 / 2304)
    assert sp.simplify(taylor_in_time(model, 6).solutions["u"] - ref) == 0


def test_taylor_with_roots_of_different_sums() -> None:
    """Two rings of current: a common denominator of the two roots would grow with every derivative."""
    model = parse_modelica_source(
        "model M domain Real r; domain Real z; field Real u(r,z); equation r*pder(u,r,2) + pder(u,r) + r*pder(u,z,2) = 0;"
        "initial equation u(0,z)=(1 + (z - 1/2)^2)^(-3/2) + (1 + (z + 1/2)^2)^(-3/2); end M;"
    )
    r, z = sp.symbols("r z", real=True)
    found = taylor_in_time(model, 8).solutions["u"]
    # The field of a ring close to its axis, from elliptic integrals.
    assert float(found.subs({r: 0.2, z: 0.1})) == pytest.approx(1.431982533, abs=1e-6)


def test_taylor_solves_index_3_dae(examples) -> None:
    sol = taylor_in_time(parse_modelica_file(examples / "pendulum.mo"), 6).solutions
    time = sp.Symbol("time", real=True)
    constraint = sp.expand(sol["x"] ** 2 + sol["y"] ** 2 - 1)
    assert all(constraint.coeff(time, k) == 0 for k in range(7))


def test_frobenius_bessel() -> None:
    result = frobenius(ode("x^2*pder(y,x,2) + x*der(y) + x^2*y = 0;"), 12, 0)
    at = 0.7
    first, second = (float(b.subs(x, at)) for b in result.basis)
    assert result.info["indicial_roots"] == ["0", "0"]
    assert first == pytest.approx(j0(at), rel=1e-12)
    # Y0 = (2/pi) (y2 + (gamma - log 2) J0)
    assert 2 / np.pi * (second + (np.euler_gamma - np.log(2)) * first) == pytest.approx(y0(at), rel=1e-12)


@pytest.mark.parametrize(
    ("equation", "point"),
    [
        ("x^2*pder(y,x,2) + x*der(y) + (x^2-1)*y = 0;", 0),  # integer difference, logarithm
        ("x^2*pder(y,x,2) + x*der(y) + (x^2-1/4)*y = 0;", 0),  # integer difference, no logarithm
        ("x*pder(y,x,2) + (2-x)*der(y) - y = 0;", 0),  # Kummer
        ("2*x*pder(y,x,2) + der(y) + y = 0;", 0),  # roots 0 and 1/2
        ("(1-x^2)*pder(y,x,2) - 2*x*der(y) + 2*y = 0;", 1),  # Legendre at its singular point
        ("pder(y,x,2) + y = 0;", 0),  # ordinary point
    ],
)
def test_frobenius_residual_order(equation: str, point: int) -> None:
    """Every basis function must satisfy the equation up to the truncation order."""
    model = ode(equation)
    lhs = model.equations[0].residual.doit()
    y = sp.Function("y")

    def defect(order: int, s: sp.Rational) -> float:
        basis = frobenius(model, order, sp.Integer(point)).basis
        assert len(basis) == 2
        return max(
            abs(complex(sp.N(lhs.replace(y, sp.Lambda(x, b)).doit().subs(x, point + s), 30))) for b in basis
        )

    # Halving the distance must reduce the defect like a power near the truncation order.
    coarse, fine = defect(6, sp.Rational(1, 5)), defect(6, sp.Rational(1, 10))
    assert fine < coarse / 2**4 or fine < 1e-25


def test_irregular_point_is_refused() -> None:
    with pytest.raises(NotApplicable, match="irregular"):
        frobenius(ode("pder(y,x,2) - x*y = 0;"), 4, sp.oo)


def test_wkb_airy() -> None:
    basis = wkb(ode("pder(y,x,2) - x*y = 0;", lo=1, hi=10), 3).basis
    decaying = float(basis[1].subs(x, 6)) / (2 * np.sqrt(np.pi))
    assert decaying == pytest.approx(airy(6)[0], rel=1e-4)


def test_perturbation_orders() -> None:
    model = ode("der(y) = -y + eps*y^2;", "y(0)=1;", params="parameter Real eps=0.1;", symbolic_params=["eps"])
    hierarchy, _ = solve_perturbation(model, "eps", 2, method="polynomial")
    at = np.linspace(0, 1, 7)
    got = hierarchy(x=at)
    np.testing.assert_allclose(got["y__0"], np.exp(-at), atol=1e-8)
    np.testing.assert_allclose(got["y__1"], np.exp(-at) - np.exp(-2 * at), atol=1e-8)


def test_singular_perturbation_is_diagnosed() -> None:
    model = ode(
        "eps*pder(y,x,2) + der(y) = 0;",
        "y(0)=0; y(1)=1;",
        params="parameter Real eps=0.1;",
        symbolic_params=["eps"],
    )
    with pytest.raises(NotApplicable, match="Singular perturbation"):
        solve_perturbation(model, "eps", 1)


def test_exact() -> None:
    assert exact(ode("der(y)=1+y^2;", "y(0)=0;")).solutions["y"] == sp.tan(x)
    assert exact(ode("pder(y,x,2)+4*y=0;", "y(0)=0; pder(y,x)(0)=2;")).solutions["y"] == sp.sin(2 * x)


def test_auto_prefers_exact_series_and_falls_back() -> None:
    exact_case = solve(ode("pder(y,x,2) = 2;", "y(0)=0; y(1)=1;"))
    assert exact_case.method == "series"
    assert sp.expand(exact_case.expressions["y"] - x**2) == 0
    general = solve(ode("der(y) = -y;", "y(0)=1;", hi=10))
    assert general.method == "polynomial"
    assert float(general(x=10.0)["y"]) == pytest.approx(np.exp(-10), abs=1e-7)
    with pytest.raises(ValueError, match="extrapolate"):
        general(x=11.0)


def test_sympy_front_end() -> None:
    """The call form requested in sympy issue 15015."""
    a, b = sp.symbols("x1 x2")
    u = sp.Function("u")
    eqs = [
        sp.Eq(u(a, b).diff(a, 2), u(a, b).diff(b, 2)),
        sp.Eq(u(a, 0), a**2 + a),
        sp.Eq(u(a, b).diff(b).subs(b, 0), 2 * a + 1),
    ]
    got = AsymptoticPdeSolve(eqs, [u(a, b)], [a, b], (4, 4))[u(a, b)]
    assert sp.expand(got - (a**2 + 2 * a * b + a + b**2 + b)) == 0


def test_integrate_shifted_powers() -> None:
    x, y = sp.symbols("x y", real=True)
    expr = 3 + 2 * (x - 1) ** 5 * y - x + (0.5 * x - 1) ** 3 + 1 / x + sp.sin(x)
    for limits in ((x, 1, 3), (x, 1, y + 2)):
        gap = integrate(expr, limits) - sp.integrate(expr, limits)
        assert abs(gap.subs(y, 0.7).evalf()) < 1e-12


def test_overrides_given_as_text(examples) -> None:
    model = parse_modelica_file(examples / "laplace_disk.pmo", param_overrides={"R_disk": "2*pi"})
    assert model.geometries["Omega"].geometry.bbox["x"][1] == pytest.approx(2 * np.pi)
