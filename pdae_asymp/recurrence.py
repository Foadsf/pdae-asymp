"""Symbolic general-term recurrence extractor for linear PDEs/ODEs."""

from __future__ import annotations

from dataclasses import dataclass
import sympy as sp

from .ast_nodes import ModelSpec


@dataclass
class RecurrenceRelation:
    """Symbolic recurrence relation over power-series multi-indices."""

    equation_raw: str
    index_symbols: tuple[sp.Symbol, ...]
    relation: sp.Eq


def extract_general_recurrences(model: ModelSpec) -> list[RecurrenceRelation]:
    """Derive symbolic recurrence relations on general power-series coefficients."""
    if len(model.fields) != 1:
        return []

    field_decl = next(iter(model.fields.values()))
    if field_decl.is_algebraic_scalar:
        return []

    dom_syms = [model.domains[d].symbol for d in field_decl.domain_args]
    centers = [model.domains[d].center for d in field_decl.domain_args]
    m = len(dom_syms)

    if m <= 3:
        idx_names = ["i", "j", "k"][:m]
    else:
        idx_names = [f"k{r + 1}" for r in range(m)]
    idx_syms = tuple(sp.Symbol(n, integer=True, nonnegative=True) for n in idx_names)

    a = sp.IndexedBase("a")
    a_term = a[idx_syms[0]] if m == 1 else a[idx_syms]

    xi_syms = tuple(sp.Dummy(f"xi_{s.name}", positive=True) for s in dom_syms)
    generic_term = a_term * sp.Mul(
        *((s - c) ** idx for s, c, idx in zip(dom_syms, centers, idx_syms))
    )

    u_func = field_decl.symbol_or_func
    recurrences: list[RecurrenceRelation] = []

    for eq in model.equations:
        try:
            replaced = eq.residual.replace(
                u_func, sp.Lambda(tuple(dom_syms), generic_term)
            ).doit()
            in_xi = replaced.subs(
                {s: c + xi for s, c, xi in zip(dom_syms, centers, xi_syms)}
            )
            simplified = sp.expand(sp.powsimp(in_xi, combine="exp"))

            add_terms = sp.Add.make_args(simplified)
            shifted_coeffs: list[sp.Expr] = []
            valid = True

            for term in add_terms:
                if term.has(a_term**2) or len(term.atoms(sp.Indexed)) > 1:
                    valid = False
                    break

                shifts: dict[sp.Symbol, sp.Expr] = {}
                coeff = term
                for xi, idx in zip(xi_syms, idx_syms):
                    exp_val = _extract_exponent(term, xi)
                    if exp_val is None:
                        valid = False
                        break
                    shift = sp.simplify(exp_val - idx)
                    if not shift.is_integer:
                        valid = False
                        break
                    shifts[idx] = idx - shift
                    coeff = sp.simplify(coeff / (xi**exp_val))
                if not valid:
                    break

                shifted_coeffs.append(sp.factor(coeff.subs(shifts, simultaneous=True)))

            if valid and shifted_coeffs:
                total = sp.expand(sp.Add(*shifted_coeffs))
                rel_expr = sp.Add(*(sp.factor(total.coeff(a)) * a for a in sorted(total.atoms(sp.Indexed), key=str)))
                recurrences.append(
                    RecurrenceRelation(
                        equation_raw=eq.raw_text,
                        index_symbols=idx_syms,
                        relation=sp.Eq(rel_expr, 0),
                    )
                )
        except Exception:
            continue

    return recurrences


def _extract_exponent(term: sp.Expr, sym: sp.Symbol) -> sp.Expr | None:
    """Extract the exponent of `sym` in a multiplicative `term`."""
    if not term.has(sym):
        return sp.Integer(0)
    total_exp = sp.Integer(0)
    for factor in sp.Mul.make_args(term):
        if factor == sym:
            total_exp += 1
        elif isinstance(factor, sp.Pow) and factor.base == sym:
            total_exp += factor.exp
        elif factor.has(sym):
            return None
    return total_exp
