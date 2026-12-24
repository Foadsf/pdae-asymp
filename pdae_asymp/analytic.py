"""Symbolic methods beyond the plain power series.

* `taylor_in_time` - Cauchy-Kovalevskaya expansion with exact functions of space as coefficients
* `frobenius`      - generalised series at ordinary and regular singular points (or infinity)
* `wkb`            - Liouville-Green / WKB expansion of second-order linear equations
* `exact`          - closed forms through `sympy.dsolve`
* `perturbation_model` - regular expansion in a small parameter, as a new model
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import comb, factorial

import sympy as sp

from .ast_nodes import EquationSpec, FieldDecl, ModelSpec
from .jets import Jet, JetSpace, NotApplicable, max_orders
from .problem import IllPosed, build_problem, differentiate_rows
from .watch import tick


@dataclass
class SymbolicResult:
    """Closed-form or truncated symbolic solution."""

    model: ModelSpec
    method: str
    solutions: dict[str, sp.Expr]
    status: str = "unique"
    basis: list[sp.Expr] = field(default_factory=list)
    constants: list[sp.Symbol] = field(default_factory=list)
    info: dict[str, object] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _tidy(expr: sp.Expr) -> sp.Expr:
    """The shortest of a few equal forms: roots of different sums, for example, grow when they are expanded."""
    flat = sp.expand(expr)
    forms = [flat, expr, *([sp.simplify(flat)] if sp.count_ops(flat) < 200 else [])]
    return min(forms, key=sp.count_ops)


# ------------------------------------------------------------------------ Taylor in time


def taylor_in_time(model: ModelSpec, order: int = 6) -> SymbolicResult:
    """Expand in the evolution coordinate only; works for nonlinear PDEs and DAEs.

    Each time derivative at the start follows algebraically from lower ones, so initial
    data such as sin(pi x) stay exact and no spatial truncation occurs.
    """
    if order < 1:
        raise ValueError("order must be at least 1")
    problem = build_problem(model, require_boundary=False)
    if problem.time is None:
        raise NotApplicable("Taylor-in-time needs an initial value problem.")
    if problem.geometry is not None:
        raise NotApplicable("Taylor-in-time does not use boundary geometry; use --method polynomial.")
    space, time = problem.space, problem.time_symbol
    t0 = sp.nsimplify(problem.t0, rational=True)
    known: dict[tuple[str, int], sp.Expr] = {}

    def value(jet: Jet) -> sp.Expr | None:
        """Jet at t0 in terms of known coefficient functions; None if not yet known."""
        r = problem.time_order(jet)
        if (jet.field, r) not in known:
            return None
        axes = space.field_axes(jet.field)
        wrt = [(a, o) for a, o in zip(axes, jet.orders) if o and a != time]
        base = known[jet.field, r]
        base = sp.diff(base, *wrt) if wrt else base
        moved = {a: p for a, p in zip(axes, jet.point) if a not in (p, time)}
        return base.subs(moved, simultaneous=True) if moved else base

    def solve_stage(exprs: list[sp.Expr], what: str) -> None:
        unknown: dict[tuple[str, int], sp.Symbol] = {}
        equations = []
        for expr in exprs:
            subs = {}
            for sym, jet in space.jets_in(expr):
                val = value(jet)
                if val is None:
                    r = problem.time_order(jet)
                    if sum(jet.orders) != r:
                        raise NotApplicable(
                            f"{what} couples spatial derivatives of {jet.field!r} at the same time level "
                            "(an elliptic constraint); use --method polynomial."
                        )
                    val = unknown.setdefault((jet.field, r), sp.Symbol(f"_u_{len(unknown)}"))
                subs[sym] = val
            eq = _tidy(expr.subs(subs, simultaneous=True).subs(time, t0))
            if eq != 0:
                equations.append(eq)
        # At a regular singular point, such as the axis r = 0, the factor of the highest derivative is zero: what it
        # multiplies follows from a later stage.
        unknown = {key: sym for key, sym in unknown.items() if any(e.has(sym) for e in equations) or not equations}
        syms = list(unknown.values())
        stray = [e for e in equations if not e.free_symbols & set(syms)]
        if any(sp.simplify(e) != 0 for e in stray):
            raise IllPosed(f"{what}: the initial data are inconsistent with the equations.", "inconsistent")
        equations = [e for e in equations if e not in stray]
        if not syms:
            return
        if len(equations) == len(syms) == 1 and not (slope := sp.diff(equations[0], syms[0])).has(syms[0]) and slope != 0:
            sols = [{syms[0]: -equations[0].subs(syms[0], 0) / slope}]
        else:
            sols = sp.solve(equations, syms, dict=True) if equations else []
        if not sols:
            raise IllPosed(f"{what}: initial data missing for {sorted(k[0] for k in unknown)}.", "underdetermined")
        if len(sols) > 1:
            warnings.append(f"{what}: {len(sols)} solution branches exist; the first is followed.")
        for key, sym in unknown.items():
            if sym not in sols[0] or sols[0][sym].free_symbols & set(syms):
                raise IllPosed(f"{what}: {key[0]!r} is not determined.", "underdetermined")
            known[key] = _tidy(sols[0][sym])

    warnings = list(problem.warnings)
    for row in [*problem.initial, *problem.start_rows]:
        solve_stage([row.expr], "Initial condition")
    c, d = problem.structure.eq, problem.structure.var
    series = [differentiate_rows(space, r.expr, time, ci + order) for r, ci in zip(problem.interior, c)]
    for k in range(-max(c, default=0), order + 1):
        tick()
        stage = [s[ci + k] for s, ci in zip(series, c) if ci + k >= 0]
        solve_stage(stage, f"Stage {k}")
        if d and k + min(d) >= order and all((n, r) in known for n in problem.unknowns for r in range(order + 1)):
            break

    solutions = {}
    for name in problem.unknowns:
        terms = []
        for r in range(order + 1):
            if (name, r) in known:
                terms.append(known[name, r] * (time - t0) ** r / factorial(r))
        solutions[name] = sp.Add(*terms)
    return SymbolicResult(model, "taylor", solutions, info={"order": order, "variable": problem.time}, warnings=warnings)


# ------------------------------------------------------------- linear ordinary equations


def _linear_ode(model: ModelSpec) -> tuple[str, sp.Symbol, list[sp.Expr], sp.Expr, list[sp.Expr]]:
    """Field, variable, coefficients p_0..p_n, forcing and conditions of a linear ODE."""
    names = list(model.fields)
    if len(names) != 1 or len(model.fields[names[0]].domain_args) != 1:
        raise NotApplicable("This method needs exactly one unknown of one variable.")
    space = JetSpace(model)
    name = names[0]
    x = space.field_axes(name)[0]
    interior, conditions = [], []
    for eq in model.all_equations:
        expr = space.lower(eq.residual)
        running = [j for _, j in space.jets_in(expr) if j.point == (x,)]
        (interior if running else conditions).append(expr)
    if len(interior) != 1:
        raise NotApplicable("This method needs exactly one differential equation.")
    expr = sp.expand(interior[0])
    jets = {j.orders[0]: s for s, j in space.jets_in(expr)}
    if not jets or max(jets) < 1:
        raise NotApplicable("No derivative found.")
    coeffs = [sp.diff(expr, jets[k]) if k in jets else sp.Integer(0) for k in range(max(jets) + 1)]
    if any(c.free_symbols & set(jets.values()) for c in coeffs):
        raise NotApplicable("This method needs a linear equation.")
    forcing = sp.simplify(-expr.subs({s: 0 for s in jets.values()}))
    conds = [space.to_expr(c) for c in conditions]
    return name, x, [sp.together(c) for c in coeffs], forcing, conds


def _fit_constants(name: str, x: sp.Symbol, general: sp.Expr, constants, conditions) -> tuple[sp.Expr, list]:
    """Determine the constants of a general solution from pointwise conditions."""
    if not conditions:
        return general, list(constants)
    func = sp.Function(name)
    equations = [c.replace(func, sp.Lambda(x, general)).doit() for c in conditions]
    if any(e.has(sp.zoo, sp.nan, sp.oo) for e in equations):
        raise NotApplicable("A condition is imposed at a point where the expansion is singular.")
    sol = sp.solve(equations, constants, dict=True)
    if not sol:
        raise IllPosed("The conditions cannot be met by this expansion.", "inconsistent")
    fitted = general.subs(sol[0])
    left = [c for c in constants if fitted.has(c)]
    return fitted, left


def _falling(rho: sp.Expr, k: int) -> sp.Expr:
    return sp.Mul(*[rho - i for i in range(k)])


def frobenius(model: ModelSpec, order: int = 6, center: sp.Expr | None = None) -> SymbolicResult:
    """All independent series solutions at a point, including logarithmic ones."""
    name, x, p, forcing, conditions = _linear_ode(model)
    if forcing != 0:
        raise NotApplicable("The Frobenius method needs a homogeneous equation; use series for a forced one.")
    dom = model.domains[model.fields[name].domain_args[0]]
    x0 = dom.center if center is None else sp.sympify(center)
    s = sp.Symbol("_s", positive=True)
    n = len(p) - 1
    if x0 in (sp.oo, -sp.oo):
        # y(x) with x = 1/s: repeated d/dx = -s^2 d/ds.
        g = [sp.Integer(0)] * (n + 1)
        rows = [[sp.Integer(1)]]
        for _ in range(n):
            prev = rows[-1]
            new = [sp.Integer(0)] * (len(prev) + 1)
            for i, c in enumerate(prev):
                new[i] += -(s**2) * sp.diff(c, s)
                new[i + 1] += -(s**2) * c
            rows.append(new)
        for k, row in enumerate(rows):
            for i, c in enumerate(row):
                g[i] += p[k].subs(x, 1 / s) * c
        p, local = g, 1 / x
    else:
        p, local = [c.subs(x, x0 + s) for c in p], x - x0
    p = [sp.together(sp.simplify(c)) for c in p]

    vals = [_valuation(c, s) - k if c != 0 else sp.oo for k, c in enumerate(p)]
    shift = min(vals)
    if vals[n] != shift:
        raise NotApplicable(
            f"{x} = {x0} is an irregular singular point: no Frobenius series exists. Use --method wkb."
        )
    q = []
    for k, c in enumerate(p):
        scaled = sp.expand(sp.simplify(c * s ** (-k - shift)))
        ser = sp.series(scaled, s, 0, order + 1).removeO() if scaled.has(s) else scaled
        q.append([sp.simplify(sp.expand(ser).coeff(s, j)) for j in range(order + 1)])
    rho = sp.Symbol("_rho")

    def f(j: int, r: sp.Expr) -> sp.Expr:
        return sp.Add(*[q[k][j] * _falling(r, k) for k in range(n + 1)])

    indicial = sp.factor(sp.expand(f(0, rho)))
    roots = sp.roots(sp.Poly(indicial, rho))
    if sum(roots.values()) != n:
        raise NotApplicable(f"The indicial equation {indicial} = 0 has no closed-form roots.")

    log = sp.log(local)
    basis = []
    for root, multiplicity in sorted(roots.items(), key=lambda kv: -sp.re(kv[0]).evalf()):
        above = sum(
            m for r, m in roots.items() if (d := sp.simplify(r - root)).is_Integer and 0 < d <= order
        )
        a = [(rho - root) ** above]
        for m in range(1, order + 1):
            rhs = -sp.Add(*[f(j, rho + m - j) * a[m - j] for j in range(1, m + 1)])
            a.append(sp.cancel(sp.together(rhs / f(0, rho + m))) if rhs != 0 else sp.Integer(0))
        for extra in range(multiplicity):
            deriv = above + extra
            terms = []
            for m, coeff in enumerate(a):
                for power in range(deriv + 1):
                    c = sp.cancel(sp.diff(coeff, rho, deriv - power)).subs(rho, root)
                    terms.append((power, m, sp.simplify(comb(deriv, power) * c)))
            nonzero = [t for t in terms if t[2] != 0]
            top = max(t[0] for t in nonzero)
            lead = next(t[2] for t in sorted(nonzero, key=lambda t: (-t[0], t[1])) if t[0] == top)
            series = sp.Add(*[sp.simplify(c / lead) * log**power * local**m for power, m, c in nonzero])
            basis.append(local**root * sp.expand(series))
    constants = list(sp.symbols(f"C1:{n + 1}"))
    general = sp.Add(*[c * b for c, b in zip(constants, basis)])
    solution, left = _fit_constants(name, x, general, constants, conditions)
    regular = set(roots) == set(map(sp.Integer, range(n))) and not any(b.has(sp.log) for b in basis)
    kind = "ordinary" if regular else "regular singular"
    return SymbolicResult(
        model,
        "frobenius",
        {name: solution},
        status="underdetermined" if left else "unique",
        basis=basis,
        constants=left,
        info={
            "point": str(x0),
            "point_type": kind,
            "indicial_equation": str(sp.Eq(indicial.subs(rho, sp.Symbol("r")), 0)),
            "indicial_roots": [str(r) for r, m in roots.items() for _ in range(m)],
            "order": order,
        },
    )


def _valuation(c: sp.Expr, s: sp.Symbol) -> sp.Expr:
    """Order of the leading power of `s` at 0."""
    if not c.has(s):
        return sp.Integer(0)
    lead = sp.powsimp(sp.expand_power_base(c.as_leading_term(s)))
    if lead.has(sp.log):
        raise NotApplicable("Logarithmic coefficients are not supported by the Frobenius method.")
    exponent = sp.simplify(s * sp.diff(lead, s) / lead)
    if exponent.has(s) or not exponent.is_Integer:
        raise NotApplicable("The coefficients are not analytic (fractional powers) at the expansion point.")
    return exponent


def wkb(model: ModelSpec, order: int = 2) -> SymbolicResult:
    """WKB approximation of p2 y'' + p1 y' + p0 y = 0, two exponential solutions.

    With y = exp(S0 + S1 + ...), S0' = +-sqrt(Q) and each further term follows from the
    previous ones. The result is asymptotic when the leading coefficient is small or for
    large |x|, away from turning points Q = 0.
    """
    name, x, p, forcing, conditions = _linear_ode(model)
    if len(p) != 3 or forcing != 0:
        raise NotApplicable("WKB needs a homogeneous linear equation of second order.")
    if order < 1:
        raise ValueError("WKB order must be at least 1")
    a, b = sp.simplify(p[1] / p[2]), sp.simplify(p[0] / p[2])
    q = sp.simplify(a**2 / 4 + sp.diff(a, x) / 2 - b)
    if q == 0:
        raise NotApplicable("Q vanishes identically; the equation is solvable exactly.")
    y = sp.Symbol(x.name, positive=True)  # lets sqrt and powers combine; restored below
    q = sp.factor(q.subs(x, y))
    decay = sp.integrate(a.subs(x, y) / 2, y)
    basis = []
    for sign in (1, -1):
        root = sp.sqrt(q) if not sp.simplify(-q).is_positive else sp.I * sp.sqrt(-q)
        slopes = [sign * sp.simplify(root)]
        for k in range(1, order + 1):
            acc = sp.diff(slopes[k - 1], y) + sp.Add(*[slopes[j] * slopes[k - j] for j in range(1, k)])
            slopes.append(sp.simplify(-acc / (2 * slopes[0])))
        phase = sp.integrate(slopes[0], y)
        amplitude = q ** sp.Rational(-1, 4)
        higher = sp.Add(*[sp.integrate(sl, y) for sl in slopes[2:]])
        term = amplitude * sp.exp(phase - decay) * sp.exp(higher)
        if term.has(sp.Integral):
            raise NotApplicable("The phase integral of sqrt(Q) has no closed form.")
        basis.append(term.subs(y, x))
    warnings = []
    dom = model.domains[model.fields[name].domain_args[0]]
    for zero in sp.solveset(q.subs(y, x), x, sp.Interval(dom.start, dom.end)) if q.is_rational_function(y) else ():
        warnings.append(f"Turning point at {x} = {zero}: the WKB form is invalid near it.")
    constants = list(sp.symbols("C1:3"))
    general = constants[0] * basis[0] + constants[1] * basis[1]
    solution, left = _fit_constants(name, x, general, constants, conditions)
    return SymbolicResult(
        model,
        "wkb",
        {name: solution},
        status="underdetermined" if left else "unique",
        basis=basis,
        constants=left,
        info={"Q": str(q.subs(y, x)), "order": order},
        warnings=warnings,
    )


# ------------------------------------------------------------------------- closed forms


def exact(model: ModelSpec) -> SymbolicResult:
    """Closed-form solution of ordinary equations with `sympy.dsolve`, then verified."""
    axes = {d for f in model.fields.values() for d in f.domain_args}
    if len(axes) != 1 or any(f.is_algebraic_scalar for f in model.fields.values()):
        raise NotApplicable("Closed forms are available for ordinary differential equations only.")
    space = JetSpace(model)
    x = space.axes[axes.pop()]
    interior, conditions = [], []
    for eq in model.all_equations:
        lowered = space.lower(eq.residual)
        running = any(j.point == (x,) for _, j in space.jets_in(lowered))
        (interior if running else conditions).append(space.to_expr(lowered))
    funcs = [f.symbol_or_func(x) for f in model.fields.values()]
    try:
        raw = sp.dsolve(interior[0] if len(interior) == 1 else interior, funcs[0] if len(funcs) == 1 else funcs)
    except (NotImplementedError, ValueError, TypeError) as exc:
        raise NotApplicable(f"SymPy found no closed form: {exc}") from None
    candidates = raw if len(funcs) == 1 and isinstance(raw, list) else [raw]
    failure = "no explicit solution was returned"
    for cand in candidates:
        eqs = cand if isinstance(cand, (list, tuple)) else [cand]
        general = {e.lhs.func.__name__: e.rhs for e in eqs if isinstance(e, sp.Equality) and e.lhs in funcs}
        if len(general) != len(funcs):
            continue
        constants = sorted(
            {s for g in general.values() for s in g.free_symbols if s.name.startswith("C") and s != x}, key=str
        )

        def insert(expr: sp.Expr, sols: dict[str, sp.Expr]) -> sp.Expr:
            return space.to_expr(space.lower(expr), sols).doit()

        if conditions:
            found = sp.solve([insert(c, general) for c in conditions], constants, dict=True)
            if not found:
                failure = "the conditions cannot be met"
                continue
            general = {k: sp.simplify(v.subs(found[0])) for k, v in general.items()}
        if any(sp.simplify(insert(e, general)) != 0 for e in interior):
            failure = "the candidate failed verification"
            continue
        left = [c for c in constants if any(g.has(c) for g in general.values())]
        return SymbolicResult(
            model, "exact", general, "underdetermined" if left else "unique", constants=left, info={"verified": True}
        )
    raise NotApplicable(f"SymPy found no closed form: {failure}.")


# ------------------------------------------------------------------ parameter expansion


def perturbation_model(model: ModelSpec, parameter: str, order: int) -> tuple[ModelSpec, sp.Symbol]:
    """Model for the coefficients u_k of u = sum eps^k u_k, k = 0..order.

    `model` must have been parsed with `symbolic_params={parameter}`. Unknown `u` becomes
    `u__0 ... u__order`; any solver can then treat the resulting linear hierarchy.
    """
    if parameter not in model.parameters:
        raise ValueError(f"Unknown parameter {parameter!r}")
    eps = model.parameters[parameter].value
    if not isinstance(eps, sp.Symbol):
        raise ValueError(f"Parameter {parameter!r} must be kept symbolic while parsing.")
    if order < 0:
        raise ValueError("Perturbation order must be non-negative.")
    if model.geometries:
        raise NotApplicable("Perturbation expansion on STEP geometries is not supported.")
    old = JetSpace(model)
    new = ModelSpec(
        name=f"{model.name}_perturbed",
        parameters={k: v for k, v in model.parameters.items() if k != parameter},
        domains=dict(model.domains),
        metadata={**model.metadata, "perturbation": (parameter, order)},
    )
    for name, decl in model.fields.items():
        if decl.is_eigenvalue:
            raise NotApplicable("Perturbation of eigenvalues is not supported; sweep the parameter instead.")
        for k in range(order + 1):
            label = f"{name}__{k}"
            start = None
            if decl.start is not None:
                start = sp.diff(decl.start, eps, k).subs(eps, 0) / factorial(k)
            new.fields[label] = FieldDecl(
                name=label,
                domain_args=decl.domain_args,
                symbol_or_func=sp.Function(label) if decl.domain_args else sp.Symbol(label),
                is_algebraic_scalar=decl.is_algebraic_scalar,
                description=f"order {k} in {parameter}",
                start=start,
            )
    target = JetSpace(new)

    lowered = [(eq, old.lower(eq.residual)) for eq in model.all_equations]
    interior = [e for eq, e in lowered if eq.kind == "equation"]
    for axis in model.domains:
        full = max_orders(old, interior, axis)
        reduced = max_orders(old, [e.subs(eps, 0) for e in interior], axis)
        lost = [n for n, o in full.items() if reduced.get(n, 0) < o]
        if lost:
            raise NotApplicable(
                f"Singular perturbation: at {parameter} = 0 the equations lose the highest "
                f"{axis}-derivative of {', '.join(lost)}, so a regular expansion cannot meet all "
                "conditions. Use --method wkb (linear, second order)."
            )
    groups = {
        "equation": new.equations,
        "boundary": new.boundary_equations,
        "initial": new.initial_equations,
        "start": new.start_equations,
    }
    for eq, expr in lowered:
        subs = {}
        for sym, jet in old.jets_in(expr):
            subs[sym] = sp.Add(
                *[eps**k * target.symbol(Jet(f"{jet.field}__{k}", jet.orders, jet.point)) for k in range(order + 1)]
            )
        expanded = expr.subs(subs, simultaneous=True)
        for k in range(order + 1):
            part = sp.expand((sp.diff(expanded, eps, k) if k else expanded).subs(eps, 0) / factorial(k))
            if part.has(sp.zoo, sp.nan):
                raise NotApplicable(f"The equations are singular at {parameter} = 0.")
            if part == 0:
                continue
            raised = target.to_expr(part)
            groups[eq.kind].append(
                EquationSpec(raised, sp.Integer(0), eq.kind, raw_text=f"{raised} = 0", line=eq.line)
            )
    return new, eps


def recombine(solutions: dict[str, sp.Expr], eps: sp.Expr) -> dict[str, sp.Expr]:
    """Sum the orders `u__k` back into `u`."""
    out: dict[str, sp.Expr] = {}
    for label, value in solutions.items():
        name, k = label.rsplit("__", 1)
        out[name] = out.get(name, sp.Integer(0)) + eps ** int(k) * value
    return out


__all__ = [
    "SymbolicResult",
    "exact",
    "frobenius",
    "perturbation_model",
    "recombine",
    "taylor_in_time",
    "wkb",
]
