"""Multivariate power-series ansatz generation and Taylor projection utilities."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Literal
import sympy as sp

from .ast_nodes import FieldDecl, ModelSpec

TruncationMode = Literal["auto", "total", "tensor", "weighted"]


@dataclass
class FieldAnsatz:
    """Symbolic truncated power-series ansatz for a single dependent field or scalar."""

    field: FieldDecl
    domain_symbols: tuple[sp.Symbol, ...]
    centers: tuple[sp.Expr, ...]
    dims: tuple[int, ...]
    coeff_base: sp.IndexedBase | None
    coeff_map: dict[tuple[int, ...], sp.Basic]
    expr: sp.Expr
    truncation: TruncationMode
    total_degree: int


def build_multivariate_ansatz(
    field_decl: FieldDecl,
    model: ModelSpec,
    orders: dict[str, int],
    centers: dict[str, sp.Expr],
    truncation: TruncationMode = "total",
    use_short_coeff_name: bool = False,
    weights: dict[str, int] | None = None,
) -> FieldAnsatz:
    """Generate a symbolic multivariate power-series polynomial ansatz."""
    if field_decl.is_algebraic_scalar:
        sym = sp.Symbol(field_decl.name)
        return FieldAnsatz(
            field=field_decl,
            domain_symbols=(),
            centers=(),
            dims=(),
            coeff_base=None,
            coeff_map={(): sym},
            expr=sym,
            truncation=truncation,
            total_degree=0,
        )

    dom_syms = tuple(model.domains[d].symbol for d in field_decl.domain_args)
    dom_centers = tuple(centers[d] for d in field_decl.domain_args)
    dims = tuple(orders[d] for d in field_decl.domain_args)

    if truncation == "weighted":
        w = tuple((weights or {}).get(d, 1) for d in field_decl.domain_args)
        # The same weighted degree for every field, set by the most demanding axis.
        total_deg = max(orders[d] * (weights or {}).get(d, 1) for d in orders)
        ranges = [range(total_deg // k + 1) for k in w]
        indices = [p for p in product(*ranges) if sum(k * i for k, i in zip(w, p)) <= total_deg]
    elif truncation == "total":
        total_deg = max(dims)
        ranges = [range(d + 1) for d in dims]
        indices = [p for p in product(*ranges) if sum(p) <= total_deg]
    else:
        total_deg = sum(max(d - 1, 0) for d in dims)
        indices = list(product(*map(range, dims)))

    coeff_name = "a" if use_short_coeff_name else f"a_{field_decl.name}"
    base = sp.IndexedBase(coeff_name)

    shifted_vars = [v - c for v, c in zip(dom_syms, dom_centers)]
    coeff_map: dict[tuple[int, ...], sp.Basic] = {}
    terms: list[sp.Expr] = []

    for multi_idx in indices:
        coeff = base[multi_idx[0]] if len(multi_idx) == 1 else base[multi_idx]
        coeff_map[multi_idx] = coeff
        monomial = sp.Mul(*(sv**deg for sv, deg in zip(shifted_vars, multi_idx)))
        terms.append(coeff * monomial)

    poly_expr = sp.Add(*terms) if terms else sp.Integer(0)

    return FieldAnsatz(
        field=field_decl,
        domain_symbols=dom_syms,
        centers=dom_centers,
        dims=dims,
        coeff_base=base,
        coeff_map=coeff_map,
        expr=poly_expr,
        truncation=truncation,
        total_degree=total_deg,
    )


def substitute_ansatz(
    expr: sp.Expr,
    ansatz_map: dict[str, FieldAnsatz],
) -> sp.Expr:
    """Substitute power-series ansätze into `expr`, evaluating derivatives before `Subs`."""
    if isinstance(expr, sp.Subs):
        inner = substitute_ansatz(expr.expr, ansatz_map).doit()
        pts = [substitute_ansatz(p, ansatz_map) for p in expr.point]
        subs_pairs = [(v, p) for v, p in zip(expr.variables, pts) if v != p]
        return inner.subs(subs_pairs, simultaneous=True)

    if isinstance(expr, sp.Derivative):
        inner = substitute_ansatz(expr.expr, ansatz_map)
        return sp.diff(inner, *expr.variable_count)

    if isinstance(expr, sp.Function):
        fname = expr.func.__name__
        if fname in ansatz_map:
            ans = ansatz_map[fname]
            args = [substitute_ansatz(a, ansatz_map) for a in expr.args]
            subs_pairs = [(v, a) for v, a in zip(ans.domain_symbols, args) if v != a]
            return ans.expr.subs(subs_pairs, simultaneous=True)

    if isinstance(expr, sp.Symbol) and expr.name in ansatz_map:
        ans = ansatz_map[expr.name]
        if ans.field.is_algebraic_scalar:
            return ans.expr

    if not expr.args:
        return expr

    new_args = [substitute_ansatz(a, ansatz_map) for a in expr.args]
    return expr.func(*new_args)


def expand_residual_to_shifted_poly(
    expr: sp.Expr,
    domain_symbols: list[sp.Symbol],
    centers: dict[str, sp.Expr],
    max_per_var: dict[sp.Symbol, int],
    truncation: TruncationMode,
    max_total_degree: int,
    weights: dict[sp.Symbol, int] | None = None,
) -> tuple[sp.Expr, dict[sp.Symbol, sp.Symbol]]:
    """Rewrite `expr` in shifted coordinates `xi_k = x_k - c_k` via exact/Taylor expansion."""
    xi_map: dict[sp.Symbol, sp.Symbol] = {}
    fwd_subs: dict[sp.Symbol, sp.Expr] = {}
    present_syms = [s for s in domain_symbols if s in expr.free_symbols]

    for sym in present_syms:
        xi = sp.Dummy(f"xi_{sym.name}", real=True)
        xi_map[sym] = xi
        fwd_subs[sym] = centers[sym.name] + xi

    shifted = expr.subs(fwd_subs, simultaneous=True)
    xi_syms = list(xi_map.values())

    if not xi_syms:
        return sp.expand(shifted), xi_map

    if shifted.is_polynomial(*xi_syms):
        return sp.expand(shifted), xi_map

    if truncation in ("total", "weighted"):
        tau = sp.Dummy("tau", positive=True)
        weights = weights or {}
        scaled = shifted.subs(
            {xi: tau ** weights.get(sym, 1) * xi for sym, xi in xi_map.items()}, simultaneous=True
        )
        # Repeated differentiation is far faster here than sympy.series, which searches for
        # the leading behaviour of every undetermined coefficient.
        terms, current = [], scaled
        for k in range(max_total_degree + 1):
            terms.append(sp.expand(current.subs(tau, 0)) / sp.factorial(k))
            if k < max_total_degree:
                current = sp.diff(current, tau)
        if any(t.has(sp.zoo, sp.nan, sp.oo) for t in terms):
            raise ValueError(
                "The equations are singular at the expansion centre; choose another center or use "
                "--method frobenius."
            )
        return sp.expand(sp.Add(*terms)), xi_map

    res = shifted
    for sym, xi in xi_map.items():
        deg = max_per_var.get(sym, 0)
        res = sp.series(res, xi, 0, deg + 1).removeO()
    return sp.expand(res), xi_map
