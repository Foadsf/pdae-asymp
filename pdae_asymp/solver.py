"""Core AsymptoticPdeSolve engine with STEP manifold projection & diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
import math
from typing import Literal
import numpy as np
from scipy.optimize import least_squares
import sympy as sp

from .ansatz import (
    FieldAnsatz,
    TruncationMode,
    build_multivariate_ansatz,
    expand_residual_to_shifted_poly,
    substitute_ansatz,
)
from .ast_nodes import EquationSpec, ModelSpec, NormalDerivative
from .geometry import StepGeometry
from .jets import JetSpace, NotApplicable
from .lambdas import lambdify, with_plain_constants
from .recurrence import RecurrenceRelation, extract_general_recurrences
from .sparse_series import SeriesKernel, Unsupported, eliminate, to_expr

SolverMode = Literal["auto", "symbolic", "numeric"]
ProjectionMode = Literal["strict", "full"]
BcMethod = Literal["auto", "pullback", "collocation"]
OverdeterminedMode = Literal["error", "lsq"]


@dataclass
class SolveConfig:
    """Configuration options for `AsymptoticPdeSolve`."""

    orders: dict[str, int] = field(default_factory=dict)
    default_order: int = 4
    centers: dict[str, sp.Expr] = field(default_factory=dict)
    truncation: TruncationMode = "auto"
    projection: ProjectionMode = "strict"
    bc_method: BcMethod = "auto"
    bc_points: int = 8
    overdetermined: OverdeterminedMode = "error"
    solver: SolverMode = "auto"
    initial_guess: float = 0.0
    show_recurrence: bool = False
    pade_order: tuple[int, int] | None = None
    verify: bool = False
    verbose: bool = False


@dataclass
class Diagnostics:
    """Solver metadata, residuals, convergence estimates, and warnings."""

    num_unknown_coeffs: int
    num_algebraic_equations: int
    system_type: str
    solver_used: str
    status: str
    free_parameters: list[sp.Basic] = field(default_factory=list)
    max_pde_residual: float | None = None
    max_bc_residual: float | None = None
    l2_pde_residual: float | None = None
    # Worst residual over the whole declared domain, relative to the size of the terms.
    domain_residual: float | None = None
    estimated_convergence_radii: dict[str, dict[str, float | None]] = field(
        default_factory=dict
    )
    warnings: list[str] = field(default_factory=list)


@dataclass
class SolveResult:
    """Complete result returned by `AsymptoticPdeSolve`."""

    model: ModelSpec
    solutions: dict[str, sp.Expr]
    coeff_values: dict[sp.Basic, sp.Expr]
    ansatze: dict[str, FieldAnsatz]
    algebraic_equations: list[sp.Expr]
    recurrences: list[RecurrenceRelation]
    pade_approximants: dict[str, sp.Expr]
    diagnostics: Diagnostics
    branches: list[dict[str, sp.Expr]] = field(default_factory=list)


def _expand_normal_derivatives(
    expr: sp.Expr,
    coord_symbols: tuple[sp.Symbol, ...],
    unit_normal: sp.Matrix | None,
) -> sp.Expr:
    """Replace `NormalDerivative(f)` with `grad(f) . unit_normal`."""
    if not expr.has(NormalDerivative):
        return expr
    if unit_normal is None:
        raise ValueError(
            "pder(..., n) used on a STEP manifold without a defined unit normal."
        )

    def _replace_nd(nd_expr: sp.Expr) -> sp.Expr:
        inner = nd_expr.args[0]
        return sp.Add(
            *(
                sp.Derivative(inner, sym) * unit_normal[k]
                for k, sym in enumerate(coord_symbols)
            )
        )

    return expr.replace(lambda e: isinstance(e, NormalDerivative), _replace_nd)


def _compute_equation_deriv_orders(
    eq: EquationSpec,
    domain_symbols: list[sp.Symbol],
    weights: dict[sp.Symbol, int],
) -> tuple[dict[sp.Symbol, int], int]:
    per_var: dict[sp.Symbol, int] = {s: 0 for s in domain_symbols}
    max_total = 0

    for deriv in eq.residual.atoms(sp.Derivative):
        local_total = 0
        for sym, count in deriv.variable_count:
            if sym in per_var:
                per_var[sym] = max(per_var[sym], int(count))
            local_total += int(count) * weights.get(sym, 1)
        max_total = max(max_total, local_total)

    if eq.residual.has(NormalDerivative):
        max_total = max(max_total, 1)

    return per_var, max_total


def _extract_monomial_equations(
    expanded_xi: sp.Expr,
    xi_map: dict[sp.Symbol, sp.Symbol],
    max_per_var: dict[sp.Symbol, int],
    max_total: int,
    truncation: TruncationMode,
    projection: ProjectionMode,
    weights: dict[sp.Symbol, int] | None = None,
) -> list[sp.Expr]:
    if expanded_xi == 0:
        return []

    xi_syms = list(xi_map.values())
    inv_xi = {xi: orig for orig, xi in xi_map.items()}

    if not xi_syms:
        return [expanded_xi]

    poly = sp.Poly(expanded_xi, *xi_syms)
    eqs: list[sp.Expr] = []

    for monom, coeff in poly.terms():
        if coeff == 0:
            continue

        if projection == "strict":
            if truncation in ("total", "weighted"):
                w = [(weights or {}).get(inv_xi[xi], 1) for xi in xi_syms]
                if sum(k * m for k, m in zip(w, monom)) > max_total:
                    continue
            else:
                if any(
                    deg > max_per_var.get(inv_xi[xi], 0)
                    for xi, deg in zip(xi_syms, monom)
                ):
                    continue

        eqs.append(sp.expand(coeff))

    return eqs


def _project_step_manifold_equation(
    eq: EquationSpec,
    model: ModelSpec,
    ansatze: dict[str, FieldAnsatz],
    resolved_orders: dict[str, int],
    resolved_centers: dict[str, sp.Expr],
    cfg: SolveConfig,
) -> list[sp.Expr]:
    """Project a STEP boundary equation onto algebraic equations over series coefficients."""
    assert eq.manifold_ref is not None
    gdecl = model.geometries[eq.manifold_ref.geometry_name]
    sgeom: StepGeometry = gdecl.geometry
    patches = sgeom.resolve_selector(eq.manifold_ref.selector)

    spatial_syms = sgeom.coord_symbols
    spatial_set = set(spatial_syms)
    other_syms = [s for s in model.domain_symbols if s not in spatial_set]
    spatial_order = max(resolved_orders[c] for c in sgeom.coord_names)
    if cfg.truncation == "tensor":
        spatial_order = max(0, spatial_order - 1)

    method = cfg.bc_method
    if method == "auto":
        method = "pullback"

    eqs_out: list[sp.Expr] = []
    for patch in patches:
        res_with_n = _expand_normal_derivatives(
            eq.residual, spatial_syms, patch.unit_normal
        )
        subbed = substitute_ansatz(res_with_n, ansatze).doit()
        pullback_subs = [
            (sym, patch.position[k]) for k, sym in enumerate(spatial_syms)
        ]
        pulled = subbed.subs(pullback_subs, simultaneous=True)

        if method == "collocation":
            n_pts = max(
                cfg.bc_points,
                2 * spatial_order + 1 if any(patch.is_closed) else spatial_order + 1,
            )
            _, pt_subs = patch.sample_points(n_per_axis=n_pts)
            for psub in pt_subs:
                at_pt = pulled.subs(psub, simultaneous=True)
                if not other_syms:
                    val = sp.expand(at_pt)
                    if val != 0:
                        eqs_out.append(val)
                else:
                    o_per_var = {
                        s: (
                            resolved_orders[s.name]
                            if cfg.truncation == "total"
                            else max(0, resolved_orders[s.name] - 1)
                        )
                        for s in other_syms
                    }
                    o_total = max(o_per_var.values(), default=0)
                    exp_xi, xi_map = expand_residual_to_shifted_poly(
                        at_pt,
                        other_syms,
                        resolved_centers,
                        o_per_var,
                        cfg.truncation,
                        o_total,
                    )
                    eqs_out.extend(
                        _extract_monomial_equations(
                            exp_xi,
                            xi_map,
                            o_per_var,
                            o_total,
                            cfg.truncation,
                            cfg.projection,
                        )
                    )
            continue

        active_syms = list(patch.param_symbols) + other_syms
        local_centers = {
            **{ps.name: pc for ps, pc in zip(patch.param_symbols, patch.param_center)},
            **{s.name: resolved_centers[s.name] for s in other_syms},
        }

        is_closed_1d = (
            patch.dim == 1 and bool(patch.is_closed) and patch.is_closed[0]
        )
        surf_deg = (2 * spatial_order) if is_closed_1d else spatial_order

        max_per_var: dict[sp.Symbol, int] = {
            ps: surf_deg for ps in patch.param_symbols
        }
        for s in other_syms:
            max_per_var[s] = (
                resolved_orders[s.name]
                if cfg.truncation == "total"
                else max(0, resolved_orders[s.name] - 1)
            )
        max_total = max(max_per_var.values(), default=0)

        trunc_mode: TruncationMode = (
            "tensor" if (is_closed_1d and other_syms) else cfg.truncation
        )
        exp_xi, xi_map = expand_residual_to_shifted_poly(
            expr=pulled,
            domain_symbols=active_syms,
            centers=local_centers,
            max_per_var=max_per_var,
            truncation=trunc_mode,
            max_total_degree=max_total,
        )
        eqs_out.extend(
            _extract_monomial_equations(
                expanded_xi=exp_xi,
                xi_map=xi_map,
                max_per_var=max_per_var,
                max_total=max_total,
                truncation=trunc_mode,
                projection=cfg.projection,
            )
        )

    return eqs_out


def _tidy(expr: sp.Expr) -> sp.Expr:
    """Simplify only when there is something to simplify; plain numbers pass through."""
    return sp.simplify(expr) if expr.free_symbols or expr.has(sp.Function) else expr


def _axis_weights(model: ModelSpec) -> dict[str, int]:
    """Degree weights that make every equation close: t counts double in u_t = u_xx."""
    orders = {}
    for name, dom in model.domains.items():
        orders[name] = max(
            (
                int(count)
                for eq in model.equations
                for deriv in eq.residual.atoms(sp.Derivative)
                for sym, count in deriv.variable_count
                if sym == dom.symbol
            ),
            default=0,
        )
    top = math.lcm(*(o for o in orders.values() if o), 1)
    return {name: top // o if o else 1 for name, o in orders.items()}


def _iterative_triangular_eliminate(
    eqs: list[sp.Expr],
    unknowns: set[sp.Basic],
) -> tuple[dict[sp.Basic, sp.Expr], list[sp.Expr], set[sp.Basic]]:
    solved: dict[sp.Basic, sp.Expr] = {}
    remaining_eqs = [sp.expand(e) for e in eqs if e != 0]
    remaining_unknowns = set(unknowns)

    while True:
        progress = False
        new_subs: dict[sp.Basic, sp.Expr] = {}

        for eq in remaining_eqs:
            if eq == 0:
                continue
            present = eq.atoms(sp.Indexed, sp.Symbol) & remaining_unknowns
            if len(present) == 1:
                u = next(iter(present))
                if u in new_subs:
                    continue
                poly_u = sp.Poly(eq, u) if eq.is_polynomial(u) else None
                if poly_u is not None and poly_u.degree() == 1:
                    a1, a0 = poly_u.all_coeffs()
                    if a1 != 0 and u not in a1.free_symbols:
                        new_subs[u] = _tidy(-a0 / a1)
                        progress = True

        if not progress:
            break

        for u in new_subs:
            remaining_unknowns.discard(u)

        for k in list(solved.keys()):
            if solved[k].atoms(sp.Indexed, sp.Symbol) & new_subs.keys():
                solved[k] = _tidy(solved[k].subs(new_subs))
        solved.update(new_subs)

        remaining_eqs = [
            subbed
            for eq in remaining_eqs
            if (subbed := sp.expand(eq.subs(new_subs))) != 0
        ]

    return solved, remaining_eqs, remaining_unknowns


def _symbolically_tractable(eqs: list[sp.Expr], unknowns: list[sp.Basic]) -> bool:
    """`sympy.solve` can run for hours on larger nonlinear systems; keep it to small ones."""
    if len(unknowns) > 4 or not all(e.is_polynomial(*unknowns) for e in eqs):
        return False
    return math.prod(sp.Poly(e, *unknowns).total_degree() for e in eqs) <= 24


def _is_linear_system(eqs: list[sp.Expr], unknowns: list[sp.Basic]) -> bool:
    if not unknowns:
        return True
    for eq in eqs:
        if not eq.is_polynomial(*unknowns):
            return False
        if sp.Poly(eq, *unknowns).total_degree() > 1:
            return False
    return True


def _solve_pde_exact_bc_lsq(
    pde_eqs: list[sp.Expr],
    bc_eqs: list[sp.Expr],
    all_unknowns: list[sp.Basic],
) -> tuple[dict[sp.Basic, sp.Expr], bool]:
    """Solve interior PDE equations identically, then least-squares fit BCs."""
    if pde_eqs:
        pde_sol_set = sp.linsolve(pde_eqs, all_unknowns)
        if not pde_sol_set:
            return {}, False
        pde_tuple = next(iter(pde_sol_set))
        pde_map = dict(zip(all_unknowns, pde_tuple))
    else:
        pde_map = {u: u for u in all_unknowns}

    free_vars = sorted(
        {
            v
            for expr in pde_map.values()
            for v in (expr.atoms(sp.Indexed, sp.Symbol) & set(all_unknowns))
        },
        key=str,
    )
    if not free_vars:
        return pde_map, True

    reduced_bc = [sp.expand(e.subs(pde_map)) for e in bc_eqs]
    reduced_bc = [e for e in reduced_bc if e != 0]
    if not reduced_bc:
        return pde_map, True

    A, b = sp.linear_eq_to_matrix(reduced_bc, free_vars)
    if A.free_symbols or b.free_symbols:
        AtA = A.T * A
        Atb = A.T * b
        sol_set = sp.linsolve((AtA, Atb), free_vars)
        if not sol_set:
            return {}, False
        fit_map = dict(zip(free_vars, next(iter(sol_set))))
    else:
        A_np = np.array(A.evalf(), dtype=float)
        b_np = np.array(b.evalf(), dtype=float).ravel()
        x_np, *_ = np.linalg.lstsq(A_np, b_np, rcond=None)
        fit_map = {
            v: sp.Integer(0) if abs(val) < 1e-12 else sp.Float(val, 12)
            for v, val in zip(free_vars, x_np)
        }

    final_map = {k: sp.simplify(v.subs(fit_map)) for k, v in pde_map.items()}
    return final_map, True


def _from_start(model: ModelSpec, ansatze: dict, known: dict, branch: dict) -> float:
    """How far a branch is from the `start` values of the unknowns, in the middle of the domain."""
    middle = {d.symbol: sp.Float((d.start + d.end) / 2) for d in model.domains.values()}
    total = 0.0
    for name, ans in ansatze.items():
        if (start := model.fields[name].start) is None:
            continue
        gap = sp.N((ans.expr.subs(known).subs(branch) - start).subs(middle))
        total += abs(complex(gap)) if gap.is_number else 0.0
    return total


def _solve_numeric_least_squares(
    eqs: list[sp.Expr],
    unknowns: list[sp.Basic],
    initial_guess: float,
) -> tuple[dict[sp.Basic, sp.Expr], bool, float]:
    dummies = [sp.Dummy(f"u_{i}") for i in range(len(unknowns))]
    sub_map = dict(zip(unknowns, dummies))
    eqs_d = [e.subs(sub_map) for e in eqs]

    res_vec = sp.Matrix(eqs_d)
    jac_mat = res_vec.jacobian(dummies)
    f_res = lambdify([dummies], res_vec, modules="numpy")
    f_jac = lambdify([dummies], jac_mat, modules="numpy")

    def fun(x: np.ndarray) -> np.ndarray:
        return np.asarray(f_res(x), dtype=float).ravel()

    def jac(x: np.ndarray) -> np.ndarray:
        return np.asarray(f_jac(x), dtype=float)

    best_sol = None
    best_cost = float("inf")
    for guess_val in (initial_guess, 0.1, 1.0, -0.5):
        x0 = np.full(len(unknowns), guess_val, dtype=float)
        try:
            opt = least_squares(
                fun,
                x0,
                jac=jac,
                method="lm" if len(eqs) >= len(unknowns) else "trf",
                xtol=1e-12,
                ftol=1e-12,
            )
            max_err = float(np.max(np.abs(opt.fun))) if opt.fun.size else 0.0
            if max_err < best_cost:
                best_cost = max_err
                best_sol = opt.x
            if max_err < 1e-10:
                break
        except Exception:
            continue

    if best_sol is None:
        return {}, False, float("inf")

    result_map = {
        u: sp.Integer(0) if abs(v) < 1e-12 else sp.Float(v, 12)
        for u, v in zip(unknowns, best_sol)
    }
    return result_map, best_cost < 1e-7, best_cost


def _estimate_convergence_radii(
    ansatze: dict[str, FieldAnsatz],
    coeff_values: dict[sp.Basic, sp.Expr],
) -> dict[str, dict[str, float | None]]:
    estimates: dict[str, dict[str, float | None]] = {}
    for fname, ans in ansatze.items():
        if ans.field.is_algebraic_scalar:
            continue
        axis_radii: dict[str, float | None] = {}
        n_dims = len(ans.domain_symbols)

        for axis_idx, sym in enumerate(ans.domain_symbols):
            roots: list[float] = []
            last_nonzero = 0
            for multi_idx, c_sym in ans.coeff_map.items():
                if any(multi_idx[k] != 0 for k in range(n_dims) if k != axis_idx):
                    continue
                n = multi_idx[axis_idx]
                if n == 0:
                    continue
                val = coeff_values.get(c_sym, c_sym)
                if val.free_symbols or val.atoms(sp.Indexed):
                    continue
                mag = abs(complex(val.evalf()))
                if mag > 1e-14:
                    roots.append(mag ** (1.0 / n))
                    last_nonzero = max(last_nonzero, n)

            top = max((i[axis_idx] for i in ans.coeff_map), default=0)
            if not roots or last_nonzero <= top - 2:
                # The axis series terminates: a polynomial converges everywhere.
                axis_radii[sym.name] = float("inf")
            else:
                limsup_est = max(roots[-3:])
                axis_radii[sym.name] = (
                    (1.0 / limsup_est) if limsup_est > 0 else float("inf")
                )

        estimates[fname] = axis_radii
    return estimates


def _compute_pade_1d(
    expr: sp.Expr,
    var: sp.Symbol,
    center: sp.Expr,
    m: int,
    n: int,
) -> sp.Expr | None:
    """Compute the [m/n] Padé rational approximant of a univariate polynomial."""
    xi = sp.Dummy("xi")
    shifted = sp.expand(expr.subs(var, center + xi))
    if not shifted.is_polynomial(xi):
        return None
    poly = sp.Poly(shifted, xi)
    max_needed = m + n
    coeffs = [poly.nth(k) for k in range(max_needed + 1)]

    q_syms = sp.symbols(f"q1:{n + 1}")
    q_poly = 1 + sum(q_syms[k - 1] * xi**k for k in range(1, n + 1))
    taylor_poly = sum(coeffs[k] * xi**k for k in range(max_needed + 1))
    prod_poly = sp.Poly(sp.expand(q_poly * taylor_poly), xi)

    q_eqs = [prod_poly.nth(k) for k in range(m + 1, m + n + 1)]
    if n > 0:
        sol_set = sp.linsolve(q_eqs, q_syms)
        if not sol_set:
            return None
        q_vals = dict(zip(q_syms, next(iter(sol_set))))
        # Default any underdetermined denominator coefficients to 0 (minimal-degree Padé)
        free_q = {qs: sp.Integer(0) for qs in q_syms}
        q_vals = {k: v.subs(free_q) for k, v in q_vals.items()}
    else:
        q_vals = {}

    q_final = q_poly.subs(q_vals)
    prod_final = sp.Poly(sp.expand(q_final * taylor_poly), xi)
    p_final = sum(prod_final.nth(k) * xi**k for k in range(m + 1))
    return sp.cancel((p_final / q_final).subs(xi, var - center))


def _verify_residuals(
    model: ModelSpec,
    solutions: dict[str, sp.Expr],
    centers: dict[str, sp.Expr],
) -> tuple[float | None, float | None, float | None]:
    free_allowed = set(model.domain_symbols)
    for sol in solutions.values():
        if (sol.free_symbols - free_allowed) or sol.atoms(sp.Indexed):
            return None, None, None

    eval_ansatz = {
        fname: FieldAnsatz(
            field=model.fields[fname],
            domain_symbols=tuple(
                model.domains[d].symbol for d in model.fields[fname].domain_args
            ),
            centers=tuple(centers[d] for d in model.fields[fname].domain_args),
            dims=(),
            coeff_base=None,
            coeff_map={},
            expr=sol,
            truncation="total",
            total_degree=0,
        )
        for fname, sol in solutions.items()
    }

    dom_syms = model.domain_symbols
    n_dom = len(dom_syms)
    rng = np.random.default_rng(42)

    n_samples = 40
    cand_pts = np.zeros((n_samples * 4, n_dom))
    for k, dname in enumerate(model.domain_names):
        d = model.domains[dname]
        c_val = float(centers[dname].evalf())
        lo = max(d.start, c_val - 0.35 * max(1.0, d.end - d.start))
        hi = min(d.end, c_val + 0.35 * max(1.0, d.end - d.start))
        if hi <= lo:
            lo, hi = c_val - 0.25, c_val + 0.25
        cand_pts[:, k] = rng.uniform(lo, hi, size=cand_pts.shape[0])

    mask = np.ones(cand_pts.shape[0], dtype=bool)
    for gdecl in model.geometries.values():
        sgeom: StepGeometry = gdecl.geometry
        col_idx = [model.domain_names.index(c) for c in sgeom.coord_names]
        mask &= sgeom.contains_points(cand_pts[:, col_idx])

    sample_pts = cand_pts[mask][:n_samples]
    if sample_pts.shape[0] == 0:
        sample_pts = cand_pts[:n_samples]

    pde_errs: list[float] = []
    for eq in model.equations:
        res_expr = substitute_ansatz(eq.residual, eval_ansatz).doit()
        if not dom_syms:
            pde_errs.append(abs(complex(res_expr.evalf())))
            continue
        fn = lambdify(dom_syms, res_expr, modules="numpy")
        vals = fn(*[sample_pts[:, k] for k in range(n_dom)])
        arr = np.broadcast_to(np.asarray(vals, dtype=complex), (sample_pts.shape[0],))
        pde_errs.extend(np.abs(arr).tolist())

    bc_errs: list[float] = []
    for eq in model.boundary_equations + model.initial_equations:
        if eq.manifold_ref is not None:
            gdecl = model.geometries[eq.manifold_ref.geometry_name]
            sgeom = gdecl.geometry
            other_syms = [s for s in dom_syms if s not in set(sgeom.coord_symbols)]
            for patch in sgeom.resolve_selector(eq.manifold_ref.selector):
                res_n = _expand_normal_derivatives(
                    eq.residual, sgeom.coord_symbols, patch.unit_normal
                )
                subbed = substitute_ansatz(res_n, eval_ansatz).doit()
                pulled = subbed.subs(
                    [
                        (sym, patch.position[k])
                        for k, sym in enumerate(sgeom.coord_symbols)
                    ],
                    simultaneous=True,
                )
                _, pt_subs = patch.sample_points(n_per_axis=6)
                for psub in pt_subs:
                    expr_p = pulled.subs(psub, simultaneous=True)
                    if not other_syms:
                        bc_errs.append(abs(complex(expr_p.evalf())))
                    else:
                        t_sub = {
                            s: float(centers[s.name].evalf()) + 0.1
                            for s in other_syms
                        }
                        bc_errs.append(abs(complex(expr_p.subs(t_sub).evalf())))
        else:
            res_expr = substitute_ansatz(eq.residual, eval_ansatz).doit()
            if not dom_syms:
                bc_errs.append(abs(complex(res_expr.evalf())))
            else:
                fn = lambdify(dom_syms, res_expr, modules="numpy")
                vals = fn(*[sample_pts[:, k] for k in range(n_dom)])
                arr = np.broadcast_to(
                    np.asarray(vals, dtype=complex), (sample_pts.shape[0],)
                )
                bc_errs.extend(np.abs(arr).tolist())

    max_pde = float(max(pde_errs)) if pde_errs else None
    l2_pde = float(np.sqrt(np.mean(np.square(pde_errs)))) if pde_errs else None
    max_bc = float(max(bc_errs)) if bc_errs else None
    return max_pde, max_bc, l2_pde


def relative_domain_residual(model: ModelSpec, solutions: dict[str, sp.Expr]) -> float | None:
    """Largest equation or condition defect over the declared domain, relative to its terms."""
    space = JetSpace(model)
    names = list(model.domains)
    rng = np.random.default_rng(7)
    pts = np.column_stack(
        [np.concatenate([[d.start, d.end], rng.uniform(d.start, d.end, 298)]) for d in model.domains.values()]
        or [np.zeros((1, 0))]
    )

    for gdecl in model.geometries.values():
        pts = pts[gdecl.geometry.contains({n: pts[:, k] for k, n in enumerate(names)})]
    found = []  # the defect and the largest term of every equation at every place
    axes = [space.axes[n] for n in names]
    for eq in model.all_equations:
        where = [(pts, None)]
        if eq.manifold_ref is not None:
            gdecl = model.geometries[eq.manifold_ref.geometry_name]
            space.normal_axes = tuple(space.axes[c] for c in gdecl.coord_names)
            cols = [names.index(c) for c in gdecl.coord_names]
            where = []
            for patch in gdecl.geometry.resolve_selector(eq.manifold_ref.selector):
                params, _ = patch.sample_points(8)
                pos, normal = patch.evaluate(params, gdecl.geometry.reference_values)
                if normal is None or not np.all(np.isfinite(pos)) or patch.position.free_symbols - set(
                    patch.param_symbols
                ):
                    return None
                moved = pts[rng.integers(0, len(pts), len(pos))].copy()
                moved[:, cols] = pos
                where.append((moved, normal))
        try:
            lowered = space.lower(eq.residual)
        except NotApplicable:
            return None
        terms = [space.to_expr(t, solutions) for t in sp.Add.make_args(sp.expand(lowered))]
        normals = list(space.normals[: len(space.normal_axes)])
        fn = lambdify([*axes, *normals], terms, modules=["numpy", "scipy"])
        for p, normal in where:
            extra = list(normal.T) if normal is not None else []
            with np.errstate(all="ignore"):
                vals = [np.broadcast_to(np.asarray(v, dtype=complex), (len(p),)) for v in fn(*p.T, *extra)]
            total, size = np.abs(sum(vals)), max(np.max(np.abs(v)) for v in vals)
            found.append((float(np.max(total)), float(size)))
        space.normal_axes = ()
    # Terms far below all others are rounding errors. Terms that are small because of their unit are not.
    noise = 1e-13 * min(1.0, max((size for _, size in found if np.isfinite(size)), default=1.0))
    defects = [total / size if np.isfinite(total / size) else float("inf") for total, size in found if not size <= noise]
    return max(defects, default=0.0)


def AsymptoticPdeSolve(
    model: ModelSpec,
    config: SolveConfig | None = None,
) -> SolveResult:
    """Solve a parsed PDE-Modelica system via multivariate asymptotic power series."""
    cfg = config or SolveConfig()
    warnings: list[str] = []

    resolved_orders: dict[str, int] = {}
    resolved_centers: dict[str, sp.Expr] = {}
    for dname, ddecl in model.domains.items():
        if dname in cfg.orders:
            resolved_orders[dname] = cfg.orders[dname]
        elif ddecl.order is not None:
            resolved_orders[dname] = ddecl.order
        else:
            resolved_orders[dname] = cfg.default_order
        resolved_centers[dname] = cfg.centers.get(dname, ddecl.center)

    axis_weights = {name: 1 for name in model.domains}
    if cfg.truncation == "auto":
        # Total degree leaves the top time coefficients of parabolic equations undetermined.
        weights = _axis_weights(model)
        uneven = len(set(weights.values())) > 1 and not model.geometries
        cfg = replace(cfg, truncation="weighted" if uneven else "total")
    if cfg.truncation == "weighted":
        axis_weights = _axis_weights(model)
    sym_weights = {model.domains[d].symbol: w for d, w in axis_weights.items()}

    use_short = len(model.fields) == 1
    ansatze: dict[str, FieldAnsatz] = {}
    all_unknowns: list[sp.Basic] = []
    for fname, fdecl in model.fields.items():
        ans = build_multivariate_ansatz(
            field_decl=fdecl,
            model=model,
            orders=resolved_orders,
            centers=resolved_centers,
            truncation=cfg.truncation,
            use_short_coeff_name=use_short,
            weights=axis_weights,
        )
        ansatze[fname] = ans
        all_unknowns.extend(ans.coeff_map.values())

    dom_syms = model.domain_symbols
    global_max_total = max(resolved_orders.values()) if resolved_orders else 0
    if cfg.truncation == "weighted":
        global_max_total = max(resolved_orders[d] * w for d, w in axis_weights.items())
    if cfg.truncation == "tensor":
        global_max_total = sum(max(v - 1, 0) for v in resolved_orders.values())

    pde_alg_eqs: list[sp.Expr] = []
    bc_alg_eqs: list[sp.Expr] = []

    space = JetSpace(model)
    try:
        kernel = SeriesKernel(
            space,
            dom_syms,
            {model.domains[d].symbol: c for d, c in resolved_centers.items()},
            {
                f: {idx: all_unknowns.index(c) for idx, c in ans.coeff_map.items()}
                for f, ans in ansatze.items()
            },
        )
    except Unsupported:
        kernel = None
    sparse: list[dict] | None = []  # every equation in exact sparse form, or None

    for eq in model.all_equations:
        if eq.manifold_ref is not None:
            sparse = None
            eq_monoms = _project_step_manifold_equation(
                eq=eq,
                model=model,
                ansatze=ansatze,
                resolved_orders=resolved_orders,
                resolved_centers=resolved_centers,
                cfg=cfg,
            )
            bc_alg_eqs.extend(eq_monoms)
            continue

        deriv_per_var, deriv_total = _compute_equation_deriv_orders(eq, dom_syms, sym_weights)
        valid_per_var: dict[sp.Symbol, int] = {}
        for dname, ddecl in model.domains.items():
            max_deg_axis = (
                resolved_orders[dname]
                if cfg.truncation == "total"
                else resolved_orders[dname] - 1
            )
            valid_per_var[ddecl.symbol] = max(
                0, max_deg_axis - deriv_per_var[ddecl.symbol]
            )
        valid_total = max(0, global_max_total - deriv_total)

        if kernel is not None and cfg.projection == "strict":
            if cfg.truncation == "tensor":
                caps = [valid_per_var[s] for s in dom_syms]

                def keep(m: tuple[int, ...], caps=caps) -> bool:
                    return all(i <= cap for i, cap in zip(m, caps))
            else:
                scale = [sym_weights[s] for s in dom_syms]

                def keep(m: tuple[int, ...], scale=scale, top=valid_total) -> bool:
                    return sum(i * w for i, w in zip(m, scale)) <= top

            try:
                rows = kernel.project(space.lower(eq.residual), keep)
            except (Unsupported, NotApplicable):
                rows = None
            if rows is not None:
                exprs = [to_expr(row, all_unknowns) for row in rows]
                (pde_alg_eqs if eq.kind == "equation" else bc_alg_eqs).extend(exprs)
                if sparse is not None:
                    sparse.extend(rows)
                continue
        sparse = None
        substituted = substitute_ansatz(eq.residual, ansatze).doit()
        expanded_xi, xi_map = expand_residual_to_shifted_poly(
            expr=substituted,
            domain_symbols=dom_syms,
            centers=resolved_centers,
            max_per_var=valid_per_var,
            truncation=cfg.truncation,
            max_total_degree=valid_total,
            weights=sym_weights,
        )
        eq_monoms = _extract_monomial_equations(
            expanded_xi=expanded_xi,
            xi_map=xi_map,
            max_per_var=valid_per_var,
            max_total=valid_total,
            truncation=cfg.truncation,
            projection=cfg.projection,
            weights=sym_weights,
        )
        if eq.kind == "equation":
            pde_alg_eqs.extend(eq_monoms)
        else:
            bc_alg_eqs.extend(eq_monoms)

    pde_alg_eqs = [e for e in pde_alg_eqs if e != 0]
    bc_alg_eqs = [e for e in bc_alg_eqs if e != 0]
    algebraic_eqs = pde_alg_eqs + bc_alg_eqs

    if sparse is not None:
        originally_linear = all(len(key) <= 1 for row in sparse for key in row)
        found, left = eliminate(sparse)
        solved_map = {all_unknowns[u]: sp.Rational(v.numerator, v.denominator) for u, v in found.items()}
        rem_eqs = [to_expr(row, all_unknowns) for row in left]
        rem_unknowns_set = set(all_unknowns) - set(solved_map)
    else:
        originally_linear = _is_linear_system(algebraic_eqs, all_unknowns)
        solved_map, rem_eqs, rem_unknowns_set = _iterative_triangular_eliminate(
            algebraic_eqs, set(all_unknowns)
        )
    rem_unknowns = [u for u in all_unknowns if u in rem_unknowns_set]

    inconsistent = any(
        len(e.atoms(sp.Indexed, sp.Symbol) & rem_unknowns_set) == 0
        and sp.simplify(e) != 0
        for e in rem_eqs
    )

    system_type = "linear" if originally_linear else "nonlinear"
    branches: list[dict[sp.Basic, sp.Expr]] = []
    before_branching = dict(solved_map)
    solver_used = "triangular_elimination"
    status = "unique"

    if inconsistent:
        if originally_linear and cfg.overdetermined == "lsq":
            solver_used = "pde_exact_bc_lsq"
            lsq_map, ok = _solve_pde_exact_bc_lsq(
                pde_alg_eqs, bc_alg_eqs, all_unknowns
            )
            if ok:
                solved_map = lsq_map
                status = "lsq_fitted"
                warnings.append(
                    "Overdetermined boundary conditions solved via PDE-exact nullspace least squares."
                )
            else:
                status = "inconsistent"
                warnings.append(
                    "Interior PDE/algebraic equations themselves are inconsistent."
                )
        else:
            status = "inconsistent"
            warnings.append(
                "System is inconsistent at the chosen expansion point/order. "
                "For multi-face or global curved STEP boundaries, retry with --overdetermined lsq."
            )
    elif not rem_eqs:
        if not originally_linear:
            system_type = "nonlinear (triangular)"
        status = "underdetermined" if rem_unknowns else "unique"
    else:
        rem_linear = _is_linear_system(rem_eqs, rem_unknowns)
        if rem_linear:
            solver_used = "sympy.linsolve"
            if not originally_linear:
                system_type = "nonlinear (reduced to linear)"
            sol_set = sp.linsolve(rem_eqs, rem_unknowns)
            if not sol_set:
                if originally_linear and cfg.overdetermined == "lsq":
                    solver_used = "pde_exact_bc_lsq"
                    lsq_map, ok = _solve_pde_exact_bc_lsq(
                        pde_alg_eqs, bc_alg_eqs, all_unknowns
                    )
                    if ok:
                        solved_map = lsq_map
                        status = "lsq_fitted"
                        warnings.append(
                            "Overdetermined linear system solved via PDE-exact nullspace least squares."
                        )
                    else:
                        status = "inconsistent"
                else:
                    status = "inconsistent"
                    warnings.append(
                        "Linear coefficient system has no exact solution (try --overdetermined lsq)."
                    )
            else:
                lin_map = dict(zip(rem_unknowns, next(iter(sol_set))))
                for k in list(solved_map.keys()):
                    solved_map[k] = sp.simplify(solved_map[k].subs(lin_map))
                solved_map.update(lin_map)
        else:
            system_type = "nonlinear (coupled)"
            solved_core = False
            if cfg.solver == "symbolic" or (
                cfg.solver == "auto" and _symbolically_tractable(rem_eqs, rem_unknowns)
            ):
                try:
                    solver_used = "sympy.solve"
                    sym_sols = sp.solve(rem_eqs, rem_unknowns, dict=True)
                    if sym_sols:
                        real = [s for s in sym_sols if all(v.is_real is not False for v in s.values())]
                        key = None
                        if any(model.fields[f].start is not None for f in ansatze):
                            key = partial(_from_start, model, ansatze, before_branching)
                            real.sort(key=key)
                        sym_sols = real + [s for s in sym_sols if s not in real]
                        chosen = sym_sols[0]
                        branches = sym_sols
                        if len(sym_sols) > 1:
                            which = "first branch" if key is None else "one closest to the start values"
                            warnings.append(f"Nonlinear system yielded {len(sym_sols)} solution branches; selecting the {which}.")
                        for k in list(solved_map.keys()):
                            solved_map[k] = sp.simplify(solved_map[k].subs(chosen))
                        solved_map.update(chosen)
                        solved_core = True
                    elif cfg.solver == "symbolic":
                        status = "inconsistent"
                except Exception as exc:
                    warnings.append(f"Symbolic nonlinear solver fallback: {exc}")

            if not solved_core and cfg.solver in ("auto", "numeric"):
                solver_used = "scipy.optimize.least_squares"
                num_map, ok, err = _solve_numeric_least_squares(
                    rem_eqs, rem_unknowns, cfg.initial_guess
                )
                if num_map:
                    for k in list(solved_map.keys()):
                        solved_map[k] = sp.simplify(solved_map[k].subs(num_map))
                    solved_map.update(num_map)
                status = "numeric_converged" if ok else "numeric_failed"
                if not ok:
                    warnings.append(
                        f"Numeric nonlinear solver max residual = {err:.3e}."
                    )

    solutions: dict[str, sp.Expr] = {}
    free_params_set: set[sp.Basic] = set()
    unknown_set = set(all_unknowns)
    for fname, ans in ansatze.items():
        sol_expr = sp.expand(ans.expr.subs(solved_map))
        solutions[fname] = sol_expr
        free_params_set |= sol_expr.atoms(sp.Indexed, sp.Symbol) & unknown_set

    free_params = sorted(free_params_set, key=str)
    if free_params and status == "unique":
        status = "underdetermined"
        warnings.append(
            f"{len(free_params)} free series coefficient(s) remain undetermined."
        )

    recurrences = extract_general_recurrences(model) if cfg.show_recurrence else []
    pade_map: dict[str, sp.Expr] = {}
    if cfg.pade_order is not None:
        m_p, n_p = cfg.pade_order
        for fname, ans in ansatze.items():
            if len(ans.domain_symbols) == 1:
                pade_expr = _compute_pade_1d(
                    solutions[fname],
                    ans.domain_symbols[0],
                    ans.centers[0],
                    m_p,
                    n_p,
                )
                if pade_expr is not None:
                    pade_map[fname] = pade_expr
            else:
                warnings.append(
                    f"Padé approximant skipped for {fname!r} (requires 1D domain variable)."
                )

    max_pde = max_bc = l2_pde = domain_residual = None
    conv_radii: dict[str, dict[str, float | None]] = {}
    if cfg.verify and status != "inconsistent":
        plain = {name: with_plain_constants(sol) for name, sol in solutions.items()}
        max_pde, max_bc, l2_pde = _verify_residuals(model, plain, resolved_centers)
        conv_radii = _estimate_convergence_radii(ansatze, solved_map)
        if status != "underdetermined":
            domain_residual = relative_domain_residual(model, plain)
        if domain_residual is not None and domain_residual <= 1e-10:
            conv_radii = {f: dict.fromkeys(axes, float("inf")) for f, axes in conv_radii.items()}
        if domain_residual is not None and domain_residual > 1e-3:
            warnings.append(
                f"The series is only a local approximation: over the full domain the equations are "
                f"violated by up to {domain_residual:.1e} (relative). Use --method polynomial for a "
                "global solution."
            )

    return SolveResult(
        model=model,
        solutions=solutions,
        coeff_values=solved_map,
        ansatze=ansatze,
        algebraic_equations=algebraic_eqs,
        recurrences=recurrences,
        pade_approximants=pade_map,
        diagnostics=Diagnostics(
            num_unknown_coeffs=len(all_unknowns),
            num_algebraic_equations=len(algebraic_eqs),
            system_type=system_type,
            solver_used=solver_used,
            status=status,
            free_parameters=free_params,
            max_pde_residual=max_pde,
            max_bc_residual=max_bc,
            l2_pde_residual=l2_pde,
            domain_residual=domain_residual,
            estimated_convergence_radii=conv_radii,
            warnings=warnings,
        ),
        branches=[
            {f: sp.expand(ans.expr.subs(before_branching).subs(b)) for f, ans in ansatze.items()}
            for b in branches
        ],
    )
