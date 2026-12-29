"""One entry point for all methods, and construction of models from SymPy objects."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import sympy as sp

from . import cli as _cli
from .analytic import (
    SymbolicResult,
    exact,
    frobenius,
    perturbation_model,
    recombine,
    taylor_in_time,
    wkb,
)
from .ast_nodes import DomainDecl, EquationSpec, FieldDecl, ModelSpec
from .jets import JetSpace, NotApplicable
from .lambdas import lambdify
from .polynomial import solve_polynomial
from .problem import IllPosed
from .results import PolynomialResult, SolveFailure, TaylorConfig
from .solver import AsymptoticPdeSolve as _series_solve
from .solver import SolveConfig, SolveResult
from .systems import refuse_cuts
from .watch import note, watching

METHODS = _cli.METHODS
EXACT_RESIDUAL = 1e-10


@dataclass
class Solution:
    """Result of `solve`, whichever method produced it."""

    model: ModelSpec
    method: str
    status: str
    raw: SolveResult | PolynomialResult | SymbolicResult | None = None
    expressions: dict[str, sp.Expr] = field(default_factory=dict)
    estimated_error: float | None = None
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status in ("converged", "unique", "lsq_fitted", "numeric_converged", "underdetermined") and (
            self.status != "underdetermined" or not isinstance(self.raw, PolynomialResult) and self.raw is not None
        )

    def polynomials(self) -> dict[str, sp.Expr]:
        """The solution as SymPy expressions, ready to differentiate or integrate."""
        if self.expressions:
            return self.expressions
        if isinstance(self.raw, PolynomialResult) and self.raw.to_sympy:
            return self.raw.to_sympy()
        raise ValueError("This solution consists of several Taylor polynomials; evaluate it instead.")

    @property
    def eigenvalues(self) -> list[complex]:
        return self.raw.eigenvalues if isinstance(self.raw, PolynomialResult) else []

    def __call__(self, **coordinates: float | np.ndarray) -> dict[str, np.ndarray]:
        """Evaluate every unknown: `solution(x=0.5, t=[0, 1])` (arrays broadcast)."""
        names = list(self.model.domains)
        system = self.model.metadata.get("system")
        if system and set(system.cartesian) <= set(coordinates) and not set(system.cartesian) <= set(names):
            return self._in_space(system, coordinates)
        unknown = sorted(set(coordinates) - set(names))
        missing = sorted(set(names) - set(coordinates))
        if unknown or missing:
            raise ValueError(f"Expected coordinates {names}; missing {missing}, unknown {unknown}.")
        arrays = np.broadcast_arrays(*(np.asarray(coordinates[n], dtype=float) for n in names)) if names else []
        shape = arrays[0].shape if arrays else ()
        points = {n: a.ravel() for n, a in zip(names, arrays)}
        self._check_inside(points)
        if isinstance(self.raw, PolynomialResult):
            values = self.raw.evaluate(points)
        else:
            values = {}
            size = next(iter(points.values())).size if points else 1
            for name, expr in self.expressions.items():
                axes = [self.model.domains[n].symbol for n in names]
                stray = expr.free_symbols - set(axes) | expr.atoms(sp.Indexed)
                if stray:
                    raise ValueError(f"{name!r} still contains free parameters: {sorted(map(str, stray))[:6]}")
                fn = lambdify(axes, expr, modules=["numpy", "scipy"])
                with np.errstate(all="ignore"):
                    out = np.asarray(fn(*points.values()))
                values[name] = np.broadcast_to(out, (size,)).copy()
        out = {k: v.reshape(shape) for k, v in values.items()}
        for name, (decl, _) in self.model.metadata.get("defined", {}).items():
            out[name] = self.evaluate(name, **{n: coordinates[n] for n in decl.domain_args}) + np.zeros(shape)
        return out

    def _in_space(self, system, coordinates: Mapping[str, float | np.ndarray]) -> dict[str, np.ndarray]:
        """The unknowns at places x, y (and z), for a model in other coordinates."""
        arrays = dict(zip(coordinates, np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in coordinates.values()))))
        shape = next(iter(arrays.values())).shape
        found = system.from_cartesian({n: arrays[n] for n in system.cartesian})
        others = {n: v for n, v in arrays.items() if n not in system.cartesian}
        return self(**others, **{n: v.reshape(shape) for n, v in found.items() if n not in system.hidden})

    def evaluate(self, expression: str, /, **coordinates: float | np.ndarray) -> np.ndarray:
        """Values of an expression at many points, such as `evaluate("k*pder(T, x)", x=[0, 1], y=0.5)`.

        It may contain derivatives, several unknowns and values at fixed places. Coordinates on which it does not
        depend may be left out. Outside a drawn part the values are NaN.
        """
        from .quantities import evaluate

        return evaluate(self, expression, coordinates)

    def integral(self, expression: str) -> float:
        """Integral over a face, `on(Part.face): pder(T, n)`, or over the domain, `u^2 + v^2`."""
        from .quantities import integral

        return integral(self, expression)

    def extremes(self, expression: str) -> tuple[tuple[float, dict[str, float]], tuple[float, dict[str, float]]]:
        """Smallest and largest value of an expression over a face or the domain, each with its place."""
        from .quantities import extremes

        return extremes(self, expression)

    def error_of(self, quantity: str | Callable[[Solution], float | np.ndarray], /, **coordinates) -> float | None:
        """Estimated error of a quantity that is computed from the solution, in the unit of the quantity.

        `error_of("k*pder(T, x)", x=..., y=...)` is the largest error of an expression over the given points.
        `error_of(lambda s: s.integral("on(Part.face): pder(T, n)"))` works for whatever can be computed from a solution.
        `estimated_error` describes the unknowns only; slopes, fluxes and stresses are less accurate. None if the solution
        is exact or there is nothing to compare it with.
        """
        from .quantities import error_of

        if isinstance(quantity, str):
            text = quantity
            return error_of(self, lambda s: s.evaluate(text, **coordinates))
        return error_of(self, quantity)

    def _check_inside(self, points: Mapping[str, np.ndarray]) -> None:
        for name, values in points.items():
            dom = self.model.domains[name]
            slack = 1e-9 * (dom.end - dom.start)
            if isinstance(self.raw, PolynomialResult) and (
                np.any(values < dom.start - slack) or np.any(values > dom.end + slack)
            ):
                raise ValueError(
                    f"{name} must lie in [{dom.start:g}, {dom.end:g}]; a fitted polynomial must not be extrapolated."
                )


def integrate(expr: sp.Expr, limits: tuple[sp.Symbol, sp.Expr | float, sp.Expr | float]) -> sp.Expr:
    """Definite integral of a solution over one variable, for limits (x, from, to).

    The terms of a solution are powers of shifted coordinates. Their integral is known, whereas
    `sympy.integrate` would expand every power first, which is slow and loses digits.
    """
    x, lo, hi = limits
    total, others = [], []
    for term in sp.Add.make_args(expr):
        factor, power = term.as_independent(x, as_Add=False)
        base, exponent = power.as_base_exp() if power != 1 else (x, sp.Integer(0))
        slope = base.diff(x)
        if exponent.has(x) or slope.has(x) or exponent == -1:
            others.append(term)
            continue
        whole = base ** (exponent + 1) / (slope * (exponent + 1))
        total.append(factor * (whole.subs(x, hi) - whole.subs(x, lo)))
    rest = sp.Add(*others)
    if rest.atoms(sp.Float) and rest.free_symbols <= {x} and sp.sympify(lo).is_number and sp.sympify(hi).is_number:
        # Logarithms and fractional powers of holes and corners, with rounded coefficients: there is no closed form to find.
        from scipy.integrate import quad

        numeric = lambdify(x, rest, modules="numpy")
        total.append(sp.Float(quad(numeric, float(lo), float(hi), epsabs=1e-14, epsrel=1e-13, limit=400)[0]))
    elif others:
        total.append(sp.integrate(rest, (x, lo, hi)))
    return sp.Add(*total)


def _wrap(raw: SolveResult | PolynomialResult | SymbolicResult) -> Solution:
    if isinstance(raw, SolveResult):
        d = raw.diagnostics
        return Solution(raw.model, "series", d.status, raw, dict(raw.solutions), d.domain_residual, d.warnings)
    if isinstance(raw, SymbolicResult):
        return Solution(raw.model, raw.method, raw.status, raw, dict(raw.solutions), None, raw.warnings)
    return Solution(raw.model, "polynomial", raw.status, raw, {}, raw.estimated_error, raw.warnings)


def _shape(model: ModelSpec) -> tuple[bool, bool]:
    """Whether the equations are polynomial in the coordinates and unknowns, and whether they are linear in the unknowns."""
    linear = True
    space = JetSpace(model)
    axes = list(space.axes.values())
    try:
        for eq in model.all_equations:
            if eq.manifold_ref is not None:
                space.normal_axes = tuple(
                    space.axes[c] for c in model.geometries[eq.manifold_ref.geometry_name].coord_names
                )
            expr = space.lower(eq.residual)
            jets = [s for s, _ in space.jets_in(expr)]
            if not expr.is_polynomial(*axes, *jets):
                return False, False
            # If no derivative contains an unknown it is linear. To multiply everything out may take longer than to solve it.
            simple = not any(expr.diff(j).free_symbols & set(jets) for j in jets)
            linear = linear and (simple or sp.Poly(expr, *jets).total_degree() <= 1)
    except NotApplicable:
        return False, False
    return True, linear


def solve(
    model: ModelSpec,
    method: str = "auto",
    *,
    order: int | None = None,
    series: SolveConfig | None = None,
    taylor: TaylorConfig | None = None,
    center: sp.Expr | None = None,
) -> Solution:
    """Solve a model.

    `auto` returns the exact power series when it satisfies every equation over the whole
    domain. Otherwise it determines Taylor polynomials whose degree grows until the
    requested tolerance is met, with an error estimate. Ill-posed models raise `IllPosed`.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose one of {', '.join(METHODS)}.")
    if model.events:
        if method not in ("auto", "polynomial"):
            raise NotApplicable(f"--method {method} cannot follow when clauses; use polynomial.")
        method = "polynomial"
    if taylor and taylor.basis or model.metadata.get("series"):
        method = "polynomial" if method == "auto" else method  # the user chose the series, so nothing else is tried
    else:
        refuse_cuts(model)
    if any(e.whole for e in model.all_equations):
        if method not in ("auto", "polynomial"):
            raise NotApplicable(f"--method {method} cannot follow conditions with integral(...); use polynomial.")
        method = "polynomial"
    if method == "series":
        return _wrap(_series_solve(model, series))
    if method == "polynomial":
        return _wrap(solve_polynomial(model, taylor))
    if method == "taylor":
        return _wrap(taylor_in_time(model, order or 6))
    if method == "frobenius":
        return _wrap(frobenius(model, order or 6, center))
    if method == "wkb":
        return _wrap(wkb(model, order or 2))
    if method == "exact":
        return _wrap(exact(model))
    with watching(taylor):  # the time for an exact series counts too
        return _solve_auto(model, series or SolveConfig(), taylor)


def _solve_auto(model: ModelSpec, series: SolveConfig, taylor: TaylorConfig | None) -> Solution:
    notes: list[str] = []
    eigen = any(f.is_eigenvalue for f in model.fields.values())
    size = len(model.fields) ** 2  # symbolic elimination becomes slow with the number of coupled unknowns
    for d in model.domains.values():
        size *= (series.orders.get(d.name) or d.order or series.default_order) + 1
    # Exact series on spline outlines would need symbolic integrals over every knot span: slow and rarely successful.
    splines = any("SPLINE" in p.kind for g in model.geometries.values() for p in g.geometry.patches)
    polynomial, linear = _shape(model) if not eigen and not splines and size <= 400 else (False, False)
    # A nonlinear problem can have several solutions; start values choose one, and only Newton's method follows them.
    guided = not linear and any(f.start is not None for f in model.fields.values() if f.domain_args)
    note()
    if polynomial and not guided:
        try:
            trial = _wrap(_series_solve(model, replace(series, verify=True, solver="auto")))
            defect = trial.estimated_error
            if trial.status in ("unique", "lsq_fitted") and defect is not None and defect <= EXACT_RESIDUAL:
                trial.notes.append("The series satisfies all equations over the whole domain.")
                if not linear and trial.status == "unique":
                    trial.status = "converged"
                    trial.notes.append("The equations are nonlinear: other solutions may exist, and start= values lead to them.")
                return trial
        except (ValueError, NotApplicable, ArithmeticError, TypeError) as exc:  # the last two if it cannot be evaluated
            notes.append(f"Exact power series not found: {exc}")
    try:
        out = _wrap(solve_polynomial(model, taylor))
    except NotApplicable as exc:
        reason = f"Global polynomial not available, showing the local series: {exc}"
        fallback = _series_solve(model, replace(series, verify=True))
        out = _wrap(fallback)
        out.warnings.insert(0, reason)
    except IllPosed as exc:
        if exc.status != "underdetermined" or "boundary condition" not in str(exc):
            raise
        # Without boundary data an initial value problem still has a local solution.
        try:
            out = _wrap(taylor_in_time(model, 6))
        except (NotApplicable, IllPosed):
            raise exc from None
        out.warnings.insert(0, f"{exc} Returning the local Taylor expansion in time instead.")
    out.notes = notes + out.notes
    return out


def solve_perturbation(
    model: ModelSpec,
    parameter: str,
    expansion_order: int = 2,
    method: str = "auto",
    **options,
) -> tuple[Solution, dict[str, sp.Expr] | None]:
    """Expand in `parameter`; returns the hierarchy's solution and, if symbolic, u(eps)."""
    hierarchy, eps = perturbation_model(model, parameter, expansion_order)
    out = solve(hierarchy, method, **options)
    return out, recombine(out.expressions, eps) if out.expressions else None


# ------------------------------------------------------------------------ SymPy front end


def model_from_sympy(
    eqns: Sequence[sp.Expr | sp.Equality],
    fs: Sequence[sp.Expr],
    vars: Sequence[sp.Symbol | tuple],
    name: str = "Model",
) -> ModelSpec:
    """Build a model from SymPy equations.

    `vars` holds symbols or tuples `(x, start, end)`; `fs` holds applied functions such as
    `u(x, t)`, or plain symbols for scalar unknowns. An equation in which every unknown is
    evaluated at a fixed value of some variable is a boundary or initial condition.
    """
    ranges = [v if isinstance(v, (tuple, list, sp.Tuple)) else (v, 0, 1) for v in vars]
    renamed = {sp.sympify(v[0]): sp.Symbol(str(v[0]), real=True) for v in ranges}
    model = ModelSpec(name=name)
    for v in ranges:
        if len(v) != 3:
            raise ValueError("Variables must be symbols or (symbol, start, end) tuples.")
        start, end = float(v[1]), float(v[2])
        if not start < end:
            raise ValueError(f"Variable {v[0]}: start must be below end.")
        center = sp.Integer(0) if start <= 0 <= end else sp.nsimplify((start + end) / 2, rational=True)
        model.domains[str(v[0])] = DomainDecl(str(v[0]), renamed[sp.sympify(v[0])], start, end, center)
    for f in fs:
        if isinstance(f, sp.Symbol):
            model.fields[f.name] = FieldDecl(f.name, (), sp.Symbol(f.name), True)
            renamed[f] = sp.Symbol(f.name)
            continue
        args = tuple(str(a) for a in f.args)
        if not args or any(a not in model.domains for a in args):
            raise ValueError(f"{f} must depend on the declared variables only.")
        label = f.func.__name__
        model.fields[label] = FieldDecl(label, args, sp.Function(label))
        renamed[f.func] = sp.Function(label)

    space = JetSpace(model)
    for eq in eqns:
        lhs, rhs = (eq.lhs, eq.rhs) if isinstance(eq, sp.Equality) else (sp.sympify(eq), sp.Integer(0))
        for old, new in renamed.items():
            if isinstance(old, sp.Symbol):
                lhs, rhs = lhs.subs(old, new), rhs.subs(old, new)
            else:
                lhs, rhs = lhs.replace(old, new), rhs.replace(old, new)
        jets = [j for _, j in space.jets_in(space.lower(lhs - rhs))]
        pinned = any(p not in space.axes.values() for j in jets for p in j.point)
        running = any(all(p in space.axes.values() for p in j.point) for j in jets)
        kind = "boundary" if pinned and not running else "equation"
        target = model.boundary_equations if kind == "boundary" else model.equations
        target.append(EquationSpec(lhs, rhs, kind, raw_text=f"{lhs} = {rhs}"))
    return model


def AsymptoticPdeSolve(eqns, fs=None, vars=None, D=None, **options):
    """Power-series solution of a PDAE system.

    Two call forms are supported::

        AsymptoticPdeSolve(model, config)            # parsed PDE-Modelica model -> SolveResult
        AsymptoticPdeSolve(eqns, fs, vars, D)        # SymPy objects -> {function: polynomial}

    In the second form `D` is the truncation order, one integer or one per variable. Extra
    keyword arguments are fields of `SolveConfig`.
    """
    if isinstance(eqns, ModelSpec):
        config = fs if fs is not None else options.pop("config", None)
        if options:
            config = replace(config or SolveConfig(), **options)
        return _series_solve(eqns, config)
    if fs is None or vars is None:
        raise TypeError("AsymptoticPdeSolve(eqns, fs, vars, D) needs the unknowns and the variables.")
    single = not isinstance(fs, (list, tuple, sp.Tuple))
    fs = [fs] if single else list(fs)
    eqns = [eqns] if isinstance(eqns, (sp.Expr, sp.Equality)) else list(eqns)
    vars = list(vars) if isinstance(vars, (list, tuple)) and not _is_range(vars) else [vars]
    model = model_from_sympy(eqns, fs, vars)
    names = list(model.domains)
    if D is not None:
        orders = [int(D)] * len(names) if isinstance(D, (int, sp.Integer)) else [int(d) for d in D]
        if len(orders) != len(names):
            raise ValueError(f"D must have one order per variable ({len(names)}).")
        options["orders"] = dict(zip(names, orders))
    result = _series_solve(model, SolveConfig(**options))
    if result.diagnostics.status in ("inconsistent", "numeric_failed"):
        raise IllPosed(
            " ".join(result.diagnostics.warnings) or "The series equations have no solution.", "inconsistent"
        )
    back = {model.domains[str(v[0] if _is_range(v) else v)].symbol: (v[0] if _is_range(v) else v) for v in vars}
    return {f: result.solutions[f.name if isinstance(f, sp.Symbol) else f.func.__name__].subs(back) for f in fs}


def _is_range(v) -> bool:
    return isinstance(v, (tuple, list, sp.Tuple)) and len(v) == 3 and not isinstance(v[1], sp.Symbol)


__all__ = [
    "METHODS",
    "AsymptoticPdeSolve",
    "IllPosed",
    "NotApplicable",
    "Solution",
    "SolveFailure",
    "model_from_sympy",
    "solve",
    "solve_perturbation",
]
