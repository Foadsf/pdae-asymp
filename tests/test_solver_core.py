"""Tests for core asymptotic PDE/ODE/DAE solver, recurrences, and Padé."""

from __future__ import annotations

import math
from pathlib import Path
import sympy as sp

from pdae_asymp import AsymptoticPdeSolve, SolveConfig, parse_modelica_file, parse_modelica_source

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_wave_1d_exact_and_recurrence() -> None:
    model = parse_modelica_file(EXAMPLES_DIR / "wave_1d.pmo")
    res = AsymptoticPdeSolve(
        model, SolveConfig(show_recurrence=True, verify=True)
    )
    assert res.diagnostics.status == "unique"
    assert res.diagnostics.solver_used == "triangular_elimination"
    x1, x2 = model.domain_symbols
    expected = x1**2 + 2 * x1 * x2 + x1 + x2**2 + x2
    assert sp.simplify(res.solutions["u"] - expected) == 0
    assert res.diagnostics.max_pde_residual == 0.0
    assert res.diagnostics.max_bc_residual == 0.0
    assert len(res.recurrences) == 1
    rec = res.recurrences[0]
    i, j = rec.index_symbols
    a = sp.IndexedBase("a")
    expected_rel = (i + 1) * (i + 2) * a[i + 2, j] - (j + 1) * (j + 2) * a[i, j + 2]
    assert sp.simplify(rec.relation.lhs - expected_rel) == 0


def test_burgers_nonlinear_symbolic() -> None:
    model = parse_modelica_file(EXAMPLES_DIR / "burgers_nonlinear.pmo")
    res = AsymptoticPdeSolve(model, SolveConfig(verify=True))
    assert res.diagnostics.status == "unique"
    assert res.diagnostics.system_type == "nonlinear (triangular)"
    x, t = model.domain_symbols
    expected = x * (1 - t + t**2 - t**3 + t**4)
    assert sp.simplify(res.solutions["u"] - expected) == 0
    assert res.diagnostics.max_bc_residual == 0.0
    assert res.diagnostics.max_pde_residual is not None
    # Truncation error of order 5 series at |t| <= 0.25
    assert res.diagnostics.max_pde_residual < 0.02
    r_t = res.diagnostics.estimated_convergence_radii["u"]["t"]
    assert r_t == math.inf or (r_t is not None and abs(r_t - 1.0) < 0.2)


def test_coupled_pdae_exact() -> None:
    model = parse_modelica_file(EXAMPLES_DIR / "coupled_pdae.pmo")
    # Weighted degree (t counts double) closes the parabolic system completely.
    auto = AsymptoticPdeSolve(model, SolveConfig(verify=True))
    assert auto.diagnostics.status == "unique"
    t_sym = model.domain_symbols[1]
    slope = sp.diff(auto.solutions["u"], t_sym).subs(t_sym, 0)
    assert sp.expand(slope + (1 + model.domain_symbols[0]) ** 2) == 0  # u_t = u_xx/2 - u^2

    res = AsymptoticPdeSolve(model, SolveConfig(truncation="total", verify=True))
    # Plain total degree on a parabolic (2nd-order x, 1st-order t) PDE leaves
    # degree-4 mixed/time modes undetermined while solving orders <= 3 exactly.
    assert res.diagnostics.status == "underdetermined"
    assert len(res.diagnostics.free_parameters) == 4
    x, t = model.domain_symbols
    # At t=0, u = 1+x and q(x,0) = (1+x)^2 are free-parameter-free and exact
    u0 = sp.simplify(res.solutions["u"].subs(t, 0))
    q0 = sp.simplify(res.solutions["q"].subs(t, 0))
    assert sp.simplify(u0 - (1 + x)) == 0
    assert sp.simplify(q0 - (1 + x) ** 2) == 0


def test_riccati_ode_with_pade() -> None:
    model = parse_modelica_file(EXAMPLES_DIR / "riccati_ode.pmo")
    res = AsymptoticPdeSolve(model, SolveConfig(pade_order=(3, 3), verify=True))
    assert res.diagnostics.status == "unique"
    t = model.domain_symbols[0]
    # Exact tan(t) up to t^5: t + t^3/3 + 2*t^5/15
    expected_taylor = t + sp.Rational(1, 3) * t**3 + sp.Rational(2, 15) * t**5
    assert sp.simplify(res.solutions["y"] - expected_taylor) == 0
    assert "y" in res.pade_approximants
    pade_val = float(res.pade_approximants["y"].subs(t, 1.0).evalf())
    assert abs(pade_val - math.tan(1.0)) < 2e-3


def test_coupled_linear_bvp_uses_linsolve() -> None:
    src = """
    model CoupledBVP
      domain Real x(start=0, end=1, center=0, order=4);
      field Real u(x);
    equation
      pder(u, x, 2) - u = 0;
    boundary equation
      u(0) = 1;
      u(1) = 2;
    end CoupledBVP;
    """
    m = parse_modelica_source(src)
    res = AsymptoticPdeSolve(m, SolveConfig(verify=True))
    assert res.diagnostics.status == "unique"
    assert res.diagnostics.solver_used == "sympy.linsolve"
    assert res.diagnostics.max_pde_residual is not None
    assert res.diagnostics.max_pde_residual < 0.05


def test_nonlinear_algebraic_symbolic_and_numeric() -> None:
    src = """
    model NonlinearAlg
      Real x;
      Real y;
    equation
      x^2 + y^2 = 5;
      x - y = 1;
    end NonlinearAlg;
    """
    m = parse_modelica_source(src)
    res_sym = AsymptoticPdeSolve(m, SolveConfig(solver="symbolic", verify=True))
    assert res_sym.diagnostics.status == "unique"
    assert res_sym.diagnostics.max_pde_residual == 0.0

    res_num = AsymptoticPdeSolve(
        m, SolveConfig(solver="numeric", initial_guess=1.5, verify=True)
    )
    assert res_num.diagnostics.status == "numeric_converged"
    assert res_num.diagnostics.max_pde_residual is not None
    assert res_num.diagnostics.max_pde_residual < 1e-9


def test_tensor_underdetermined_and_inconsistent() -> None:
    wave = parse_modelica_file(EXAMPLES_DIR / "wave_1d.pmo")
    res_tensor = AsymptoticPdeSolve(
        wave, SolveConfig(truncation="tensor", orders={"x1": 4, "x2": 4})
    )
    assert res_tensor.diagnostics.status == "underdetermined"
    assert len(res_tensor.diagnostics.free_parameters) > 0

    inconsistent_src = """
    model BadModel
      domain Real x(order=2);
      field Real u(x);
    equation
      pder(u, x) = 0;
    boundary equation
      u(0) = 1;
      u(1) = 2;
    end BadModel;
    """
    bad = parse_modelica_source(inconsistent_src)
    res_bad = AsymptoticPdeSolve(bad)
    assert res_bad.diagnostics.status == "inconsistent"
