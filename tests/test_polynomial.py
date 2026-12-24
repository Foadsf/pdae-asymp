"""Taylor polynomials against closed-form solutions: the *true* error is checked, not the estimate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import jn_zeros
import sympy as sp

from pdae_asymp import (
    IllPosed,
    NotApplicable,
    SolveFailure,
    TaylorConfig,
    parse_modelica_file,
    parse_modelica_source,
    solve,
    solve_polynomial,
)
from pdae_asymp.polynomial import _area_quadrature, _Setup
from pdae_asymp.report import sample_grid
from pdae_asymp.tps import total_degree

PI = np.pi
X = "domain Real x(start=0, end=1); "
Y = "domain Real y(start=0, end=1); "
LAPLACE = "pder(u,x,2) + pder(u,y,2)"


def build(decl: str, eq: str, bc: str = "", ic: str = ""):
    text = f"model M {decl} equation {eq} "
    text += f"boundary equation {bc} " if bc else ""
    text += f"initial equation {ic} " if ic else ""
    return parse_modelica_source(text + "end M;")


def t(end: float) -> str:
    return f"domain Real t(start=0, end={end}); "


def true_error(result, exact, n: int = 300) -> float:
    rng = np.random.default_rng(1)
    pts = {a: rng.uniform(d.start, d.end, n) for a, d in result.model.domains.items()}
    for g in result.model.geometries.values():
        inside = g.geometry.contains_points(np.column_stack([pts[c] for c in g.coord_names]))
        pts = {a: v[inside] for a, v in pts.items()}
    got = result.evaluate(pts)
    worst = 0.0
    for name, fn in exact.items():
        ref = fn(**pts)
        worst = max(worst, float(np.max(np.abs(got[name] - ref)) / np.max(np.abs(ref))))
    return worst


CASES = {
    "decay": (t(10) + "field Real y(t);", "der(y) = -y;", "", "y(0)=1;", {"y": lambda t: np.exp(-t)}),
    "oscillator": (
        t(10) + "field Real y(t);",
        "pder(y,t,2) = -y;",
        "",
        "y(0)=0; pder(y,t)(0)=1;",
        {"y": lambda t: np.sin(t)},
    ),
    "dae_index_1": (
        t(2) + "field Real y(t); field Real z(t);",
        "der(y) = -z; z = y;",
        "",
        "y(0)=1;",
        {"y": lambda t: np.exp(-t), "z": lambda t: np.exp(-t)},
    ),
    "dae_index_3": (
        t(2) + "field Real x(t); field Real v(t); field Real f(t);",
        "der(x)=v; der(v)=f; x=sin(t);",
        "",
        "",
        {"x": lambda t: np.sin(t), "v": lambda t: np.cos(t), "f": lambda t: -np.sin(t)},
    ),
    "fourth_order": (
        X + "field Real w(x);",
        "pder(w,x,4) = 24;",
        "w(0)=0; w(1)=0; pder(w,x)(0)=0; pder(w,x)(1)=0;",
        "",
        {"w": lambda x: x**2 * (1 - x) ** 2},
    ),
    "first_order_system": (
        X + "field Real u(x); field Real v(x);",
        "pder(u,x)=v; pder(v,x)=-pi^2*u;",
        "u(0)=0; v(1)=-pi;",
        "",
        {"u": lambda x: np.sin(PI * x)},
    ),
    "both_conditions_on_one_unknown": (
        X + "field Real u(x); field Real v(x);",
        "pder(u,x)=v; pder(v,x)=u;",
        "u(0)=1; u(1)=exp(1);",
        "",
        {"u": lambda x: np.exp(x), "v": lambda x: np.exp(x)},
    ),
    "periodic": (
        X + "field Real u(x);",
        "pder(u,x,2) - u = -(4*pi^2+1)*cos(2*pi*x);",
        "u(0)=u(1); pder(u,x)(0)=pder(u,x)(1);",
        "",
        {"u": lambda x: np.cos(2 * PI * x)},
    ),
    "unknown_parameter": (
        X + "field Real u(x); Real k(start=9);",
        "pder(u,x,2) + k*u = 0;",
        "u(0)=0; u(1)=0; pder(u,x)(0)=1;",
        "",
        {"u": lambda x: np.sin(PI * x) / PI, "k": lambda x: PI**2 + 0 * x},
    ),
    "bratu": (
        X + "field Real u(x);",
        "pder(u,x,2) + exp(u) = 0;",
        "u(0)=0; u(1)=0;",
        "",
        {"u": lambda x: -2 * np.log(np.cosh((x - 0.5) * 1.5171645990507543 / 2) / np.cosh(1.5171645990507543 / 4))},
    ),
    "heat": (
        X + t(0.2) + "field Real u(x,t);",
        "pder(u,t) = pder(u,x,2);",
        "u(0,t)=0; u(1,t)=0;",
        "u(x,0)=sin(pi*x);",
        {"u": lambda x, t: np.sin(PI * x) * np.exp(-(PI**2) * t)},
    ),
    "wave": (
        X + t(1.3) + "field Real u(x,t);",
        "pder(u,t,2) = pder(u,x,2);",
        "u(0,t)=0; u(1,t)=0;",
        "u(x,0)=sin(2*pi*x); pder(u,t)(x,0)=0;",
        {"u": lambda x, t: np.sin(2 * PI * x) * np.cos(2 * PI * t)},
    ),
    "advection": (
        X + t(1) + "field Real u(x,t);",
        "pder(u,t) + pder(u,x) = 0;",
        "u(0,t)=sin(-3*t);",
        "u(x,0)=sin(3*x);",
        {"u": lambda x, t: np.sin(3 * (x - t))},
    ),
    "pde_with_ode": (
        X + t(1) + "field Real u(x,t); field Real c(t);",
        "pder(u,t) = pder(u,x,2); der(c) = -c;",
        "u(0,t)=c; u(1,t)=c*cos(1);",
        "u(x,0)=cos(x); c(0)=1;",
        {"u": lambda x, t: np.cos(x) * np.exp(-t), "c": lambda x, t: np.exp(-t)},
    ),
    "poisson_2d": (
        X + Y + "field Real u(x,y);",
        f"{LAPLACE} = -2*pi^2*sin(pi*x)*sin(pi*y);",
        "u(0,y)=0; u(1,y)=0; u(x,0)=0; u(x,1)=0;",
        "",
        {"u": lambda x, y: np.sin(PI * x) * np.sin(PI * y)},
    ),
    "neumann_with_gauge": (
        X + Y + "field Real u(x,y);",
        f"{LAPLACE} = -2*pi^2*cos(pi*x)*cos(pi*y);",
        "pder(u,x)(0,y)=0; pder(u,x)(1,y)=0; pder(u,y)(x,0)=0; pder(u,y)(x,1)=0; u(0,0)=1;",
        "",
        {"u": lambda x, y: np.cos(PI * x) * np.cos(PI * y)},
    ),
    "poisson_3d": (
        X + Y + "domain Real z(start=0,end=1); field Real u(x,y,z);",
        f"{LAPLACE} + pder(u,z,2) = 3*exp(x+y+z);",
        " ".join(f"at({a}={v}): u=exp(x+y+z);" for a in "xyz" for v in (0, 1)),
        "",
        {"u": lambda x, y, z: np.exp(x + y + z)},
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_matches_closed_form(name: str) -> None:
    decl, eq, bc, ic, exact = CASES[name]
    result = solve_polynomial(build(decl, eq, bc, ic))
    assert result.status == "converged"
    assert result.estimated_error <= 1e-6
    assert true_error(result, exact) <= 1e-6


def test_navier_stokes_kovasznay(examples) -> None:
    result = solve_polynomial(parse_modelica_file(examples / "kovasznay.pmo"))
    lam = 20 - np.sqrt(400 + 4 * PI**2)
    exact = {
        "u": lambda x, y: 1 - np.exp(lam * x) * np.cos(2 * PI * y),
        "v": lambda x, y: lam / (2 * PI) * np.exp(lam * x) * np.sin(2 * PI * y),
        "p": lambda x, y: 0.5 * (1 - np.exp(2 * lam * x)),
    }
    assert true_error(result, exact) < 1e-9


def test_pendulum_index_3(examples) -> None:
    result = solve_polynomial(parse_modelica_file(examples / "pendulum.mo"))
    times = np.linspace(0, 3, 100)
    got = result.evaluate({"time": times})
    ref = solve_ivp(lambda _, s: [s[1], -9.81 * np.cos(s[0])], (0, 3), [0, 0], t_eval=times, rtol=1e-12, atol=1e-13)
    assert result.info["structural_index"] == 3
    assert result.info["degrees_of_freedom"] == 2
    np.testing.assert_allclose(got["x"], np.cos(ref.y[0]), atol=1e-10)
    np.testing.assert_allclose(got["y"], np.sin(ref.y[0]), atol=1e-10)
    np.testing.assert_allclose(got["x"] ** 2 + got["y"] ** 2, 1, atol=1e-12)


@pytest.mark.parametrize("scale", [1e-15, 1.0, 1e12])
def test_result_does_not_depend_on_units(scale: float) -> None:
    decl = X + t(0.1) + f"parameter Real c = {scale!r}; field Real u(x,t);"
    result = solve_polynomial(build(decl, "pder(u,t)=pder(u,x,2);", "u(0,t)=0; u(1,t)=0;", "u(x,0)=c*sin(pi*x);"))
    assert true_error(result, {"u": lambda x, t: scale * np.sin(PI * x) * np.exp(-(PI**2) * t)}) < 1e-6


def test_square_root_right_hand_side() -> None:
    result = solve_polynomial(build(t(1) + "field Real y(t);", "der(y)=2*sqrt(y);", "", "y(0)=1;"))
    assert true_error(result, {"y": lambda t: (1 + t) ** 2}) < 1e-7


def test_clamped_plate() -> None:
    f = "8*(3*x^2*(1-x)^2+3*y^2*(1-y)^2+(6*x^2-6*x+1)*(6*y^2-6*y+1))"
    bc = "w(0,y)=0; w(1,y)=0; w(x,0)=0; w(x,1)=0; pder(w,x)(0,y)=0; pder(w,x)(1,y)=0; pder(w,y)(x,0)=0; pder(w,y)(x,1)=0;"
    model = build(X + Y + "field Real w(x,y);", f"pder(w,x,4)+2*pder(w,x,2,y,2)+pder(w,y,4)={f};", bc)
    assert true_error(solve_polynomial(model), {"w": lambda x, y: (x * (1 - x) * y * (1 - y)) ** 2}) < 1e-10


def test_quadratic_eigenvalue_with_complex_pair() -> None:
    # u'' = s u + s^2 u with u(0) = u(1) = 0: s^2 + s + pi^2 = 0.
    model = build("eigenvalue Real s; " + X + "field Real u(x);", "pder(u,x,2) = s*u + s^2*u;", "u(0)=0; u(1)=0;")
    values = solve_polynomial(model, TaylorConfig(n_eigenvalues=2)).eigenvalues
    expected = -0.5 + 1j * np.sqrt(PI**2 - 0.25)
    assert min(abs(v - expected) for v in values) < 1e-8
    assert min(abs(v - expected.conjugate()) for v in values) < 1e-8


def test_step_domain_nonlinear_robin(examples) -> None:
    model = parse_modelica_source(
        'model M domain geometry O = transclude("disk_parametric.step", coords=(x,y), params=(R=1.5));'
        "field Real u(O); equation pder(u,x,2)+pder(u,y,2)-u^3 = -sin(x)-sin(x)^3;"
        "boundary equation on(O.rim): pder(u,n)+u = cos(x)*x/1.5+sin(x); end M;",
        base_dir=examples,
    )
    result = solve_polynomial(model, TaylorConfig(tol=1e-4))
    assert true_error(result, {"u": lambda x, y: np.sin(x)}, 1000) < 1e-4


ILL_POSED = {
    "too many conditions": (X + "field Real u(x);", "pder(u,x)=0;", "u(0)=1; u(1)=2;", "", "inconsistent"),
    "too few conditions": (X + "field Real u(x);", "pder(u,x,2)=0;", "u(0)=1;", "", "underdetermined"),
    "no initial value": (t(1) + "field Real y(t);", "der(y)=-y;", "", "", "underdetermined"),
    "contradictory start": (
        t(1) + "field Real y(t); field Real z(t);",
        "der(y)=-z; z=y;",
        "",
        "y(0)=1; z(0)=2;",
        "inconsistent",
    ),
    "missing equation": (t(1) + "field Real y(t); field Real z(t);", "der(y)=-z;", "", "y(0)=1;", "underdetermined"),
    "structurally singular": (
        t(1) + "field Real y(t); field Real z(t);",
        "der(y)=1; y=t;",
        "",
        "y(0)=0;",
        "underdetermined",
    ),
}


@pytest.mark.parametrize("name", ILL_POSED)
def test_ill_posed_models_are_rejected(name: str) -> None:
    decl, eq, bc, ic, status = ILL_POSED[name]
    with pytest.raises(IllPosed) as info:
        solve_polynomial(build(decl, eq, bc, ic))
    assert info.value.status == status


def test_non_unique_solution_is_not_reported_as_converged() -> None:
    result = solve_polynomial(build(X + "field Real u(x);", "pder(u,x,2)=0;", "pder(u,x)(0)=0; pder(u,x)(1)=0;"))
    assert result.status == "underdetermined"


def test_blow_up_reports_its_time() -> None:
    with pytest.raises(SolveFailure, match="singular") as info:
        solve_polynomial(build(t(2) + "field Real y(t);", "der(y)=1+y^2;", "", "y(0)=0;"))
    assert info.value.at == pytest.approx(PI / 2, abs=1e-6)


def test_unsupported_delay_is_refused() -> None:
    with pytest.raises(NotApplicable, match="delay"):
        solve_polynomial(build(t(2) + "field Real y(t);", "der(y)=-y(t-1);", "", "y(0)=1;"))


def test_no_domain_is_discretised() -> None:
    """The method is a power series; mesh, grid and node based solvers do not belong here."""
    import pdae_asymp

    names = {p.stem for p in Path(pdae_asymp.__file__).parent.glob("*.py")}
    assert not names & {"numeric", "meshless", "grids", "discrete", "integrate"}


def test_result_satisfies_the_equation_identically(examples) -> None:
    result = solve_polynomial(parse_modelica_file(examples / "annulus.pmo"), TaylorConfig(degree=10))
    (u,) = result.to_sympy().values()
    x, y = (d.symbol for d in result.model.domains.values())
    radius, angle = np.meshgrid(np.linspace(1.1, 1.9, 9), np.linspace(0.1, 1.4, 9))
    at = radius * np.cos(angle), radius * np.sin(angle)
    second = [sp.lambdify((x, y), sp.diff(u, v, 2), "numpy")(*at) for v in (x, y)]
    assert np.abs(second[0] + second[1]).max() < 1e-9 * np.abs(second[0]).max()


def test_quarter_annulus_from_step(examples) -> None:
    result = solve_polynomial(parse_modelica_file(examples / "annulus.pmo"))
    assert result.status == "converged"
    assert result.info["free_coefficients"] < 100
    assert true_error(result, {"u": lambda x, y: np.log(np.hypot(x, y)) / np.log(2)}, 2000) < 1e-6


def test_drum_from_step(examples) -> None:
    result = solve_polynomial(parse_modelica_file(examples / "drum.pmo"))
    zeros = [jn_zeros(0, 1)[0], *[jn_zeros(1, 1)[0]] * 2, *[jn_zeros(2, 1)[0]] * 2, jn_zeros(0, 2)[1]]
    np.testing.assert_allclose([v.real for v in result.eigenvalues], np.square(zeros), rtol=1e-6)


def test_modes_of_a_hemisphere(examples) -> None:
    """The map of a hemisphere on a disc gives it a density that is no polynomial; the first modes are 2 and twice 6."""
    text = (examples / "drum.pmo").read_text(encoding="utf-8")
    assert text.count("mu * u") == 1
    text = text.replace("mu * u", "mu*4/(1 + x^2 + y^2)^2*u")
    model = parse_modelica_source(text, base_dir=examples)
    result = solve_polynomial(model, TaylorConfig(n_eigenvalues=3))
    np.testing.assert_allclose([v.real for v in result.eigenvalues], [2, 6, 6], rtol=1e-6)


@pytest.mark.parametrize("name", ["drum.pmo", "annulus.pmo"])
@pytest.mark.parametrize("sharp", [False, True])
def test_mean_squares_over_parts_with_arcs(examples, name, sharp) -> None:
    """The weights of a part against integration over its area; a full circle once got the points of a single arc."""
    s = _Setup(parse_modelica_file(examples / name))
    n = 16
    x, w = _area_quadrature(s.geometry, 3 * n)
    powers = np.argwhere(total_degree(2, n) <= n)
    tables = [np.polynomial.legendre.legvander(v, n) * np.sqrt(2 * np.arange(n + 1) + 1) for v in ((x - s.centre) / s.half).T]
    values = tables[0][:, powers[:, 0]] * tables[1][:, powers[:, 1]] * np.sqrt(w / w.sum())[:, None]
    weight = s.part_weight(n, sharp)
    np.testing.assert_allclose(weight.T @ weight, values.T @ values, atol=1e-8)


def test_cantilever_frequencies(examples) -> None:
    result = solve_polynomial(parse_modelica_file(examples / "cantilever_modes.pmo"), TaylorConfig(n_eigenvalues=4))
    roots = np.array([1.875104068711961, 4.694091132974175, 7.854757438237613, 10.995540734875467])
    np.testing.assert_allclose([v.real for v in result.eigenvalues], roots**4, rtol=1e-9)


def test_mixed_derivative_orders_converge_early() -> None:
    """No polynomial satisfies eps u'' + u' = 0 in every power, so only the complete powers may be exact."""
    text = "model M domain Real x(start=0, end=1); field Real u(x); equation 0.1*pder(u,x,2) + pder(u,x) = 0;"
    model = parse_modelica_source(text + " boundary equation u(0) = 0; u(1) = 1; end M;")
    x = np.linspace(0, 1, 101)
    result = solve_polynomial(model, TaylorConfig(degree=24, tol=1e-12))
    np.testing.assert_allclose(result.evaluate({"x": x})["u"], np.expm1(-10 * x) / np.expm1(-10), atol=1e-8)


def test_thin_boundary_layer() -> None:
    text = "model M domain Real x(start=0, end=1); field Real u(x); equation 0.01*pder(u,x,2) + pder(u,x) = 0;"
    model = parse_modelica_source(text + " boundary equation u(0) = 0; u(1) = 1; end M;")
    x = np.linspace(0, 1, 501)
    result = solve_polynomial(model)
    assert result.status == "converged"
    np.testing.assert_allclose(result.evaluate({"x": x})["u"], np.expm1(-100 * x) / np.expm1(-100), atol=1e-6)


def test_moving_boundary(examples) -> None:
    """Heat conduction in a disk whose radius oscillates; the rim data come from exp(-2t) cos x cos y."""
    result = solve_polynomial(parse_modelica_file(examples / "breathing_disk.pmo"))
    x, y, time = np.array([0, 0.5, -0.6]), np.array([0, 0.3, 0.4]), np.array([0.3, 0.6, 0.9])
    got = result.evaluate({"x": x, "y": y, "t": time})["u"]
    np.testing.assert_allclose(got, np.exp(-2 * time) * np.cos(x) * np.cos(y), atol=1e-6)
    # The part grows beyond its size at the start; grids and point checks follow it.
    solution = solve(parse_modelica_file(examples / "breathing_disk.pmo"), taylor=TaylorConfig(degree=8, tol=0.1))
    assert solution(x=1.25, y=0, t=0.8)["u"] == pytest.approx(np.exp(-1.6) * np.cos(1.25), abs=1e-3)
    grid = sample_grid(solution, 9)
    radius = np.hypot(grid["x"], grid["y"])
    assert radius.max() > 1.05 and np.all(radius <= 1 + 0.3 * np.sin(2 * grid["t"]) + 1e-6)


def test_holes_need_laurent_terms(tmp_path) -> None:
    """Full annulus: log(r) and 1/r terms are not polynomials."""
    (tmp_path / "ring.step").write_text(
        "DATA;#1=CARTESIAN_POINT('',(0.,0.,0.));#2=AXIS2_PLACEMENT_3D('',#1,$,$);"
        "#3=CIRCLE('outer',#2,2.);#4=CIRCLE('inner',#2,1.);ENDSEC;"
    )
    model = parse_modelica_source(
        'model M domain geometry O = transclude("ring.step", coords=(x,y)); field Real u(O);'
        "equation pder(u,x,2)+pder(u,y,2)=0; boundary equation on(O.inner): u=x; on(O.outer): u=1; end M;",
        base_dir=tmp_path,
    )
    result = solve_polynomial(model)
    # u = log(r)/log(2) + cos(phi) (4/r - r)/3
    exact = lambda x, y: np.log(np.hypot(x, y)) / np.log(2) + x * (4 / (x**2 + y**2) - 1) / 3  # noqa: E731
    assert result.info["laurent_centres"] == 1
    assert true_error(result, {"u": exact}, 2000) < 1e-9


def test_layer_is_not_oversold() -> None:
    """exp(-100000 x) is out of reach of one polynomial; the status must say so."""
    model = build(X + "field Real u(x);", "0.00001*pder(u,x,2) + pder(u,x) = 0;", "u(0)=0; u(1)=1;")
    assert solve_polynomial(model).status == "not_converged"


def test_stiff_problem_reports_how_far_it_got() -> None:
    model = build(t(1) + "field Real y(t);", "der(y) = -1e6*(y-cos(t)) - sin(t);", "", "y(0)=1;")
    with pytest.raises(SolveFailure, match="stiff"):
        solve_polynomial(model, TaylorConfig(max_seconds=2))


def test_functions_without_a_series_are_refused() -> None:
    model = build(X + Y + "field Real u(x,y);", f"{LAPLACE} = abs(x-0.3);", "u(0,y)=0; u(1,y)=0; u(x,0)=0; u(x,1)=0;")
    with pytest.raises(NotApplicable, match="not analytic"):
        solve_polynomial(model)


def test_branches_switch_at_the_exact_moment() -> None:
    """y' = -1 until y reaches 0.3, then y' = 2; and |y| in an oscillator."""
    result = solve_polynomial(
        build(t(2) + "field Real y(t);", "der(y) = if t < 0.7 then -1 else 2;", "", "y(0)=1;"), TaylorConfig(tol=1e-10)
    )
    time = np.array([0.5, 0.7, 1.0, 2.0])
    np.testing.assert_allclose(result.evaluate({"t": time})["y"], [0.5, 0.3, 0.9, 2.9], atol=1e-13)
    bounce = solve_polynomial(
        build(t(5) + "field Real y(t); field Real v(t);", "der(y)=v; der(v)=-abs(y);", "", "y(0)=1; v(0)=0;")
    )
    # cos t until pi/2, then y'' = y with y' = -1: y = -sinh(t - pi/2)
    assert bounce.evaluate({"t": np.array([5.0])})["y"][0] == pytest.approx(-np.sinh(5 - PI / 2), rel=1e-9)


def test_initial_equation_without_explicit_time() -> None:
    model = parse_modelica_source(
        "model M Real x[2]; equation der(x[1])=x[2]; der(x[2])=-x[1]; initial equation x[1]=0; x[2]=1;"
        "annotation(experiment(StopTime=2)); end M;"
    )
    assert solve_polynomial(model).evaluate({"time": np.array([2.0])})["x[1]"][0] == pytest.approx(np.sin(2), abs=1e-10)
