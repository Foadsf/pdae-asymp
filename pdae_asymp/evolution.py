"""Initial value problems for ODEs and DAEs of any index by Taylor series.

Pryce's structural analysis says, for every order, which equation coefficients determine
which solution coefficients. Solving them order by order gives the Taylor polynomial of a DAE
directly, without reducing its index. Where a series stops converging it is expanded again
about a later point (analytic continuation), so long intervals are covered by several
polynomials whose lengths follow from their own coefficients. An `if` switches branch at the
root of its condition, where a new polynomial starts; so does a `when` clause (`events.py`).
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import time as clock
from functools import partial

import numpy as np
import scipy.linalg as sla
from scipy.optimize import brentq
import sympy as sp

from .aliases import with_aliases, without_aliases
from .events import Events
from .jets import Jet, NotApplicable
from .lambdas import lambdify
from .problem import IllPosed, Problem, build_problem, differentiate_rows
from .results import PolynomialResult, SolveFailure, TaylorConfig, relative_change, sizes_of
from .tps import NOT_ANALYTIC, Series, compile_series
from .watch import limited, note, tick


class _DerivativeArray:
    """The equations and their derivatives, as functions of all derivatives up to the leading ones."""

    def __init__(self, problem: Problem, exprs: list[sp.Expr], include_top: bool) -> None:
        jets = problem.space
        self.slots: dict[tuple[str, int], int] = {}
        for name in problem.unknowns:
            top = problem.levels(name)
            for level in range(top + 1 if include_top else max(top, 1)):
                self.slots[name, level] = len(self.slots)
        ordered = {}
        for expr in exprs:
            for sym, jet in jets.jets_in(expr):
                key = (jet.field, problem.time_order(jet))
                if key not in self.slots:
                    raise NotApplicable(f"Derivative {key} is outside the analysed structure.")
                ordered[sym] = self.slots[key]
        args = [problem.time_symbol or sp.Symbol("_t"), *ordered]
        self.index = np.array(list(ordered.values()), dtype=int)
        self.n = len(self.slots)
        self._f = lambdify(args, exprs, modules=["numpy", "scipy"], cse=True)
        self._j = lambdify(args, [[sp.diff(e, s) for s in ordered] for e in exprs], modules=["numpy", "scipy"], cse=True)

    def residual(self, t: float, v: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return np.array(self._f(t, *v[self.index]), dtype=float).ravel()

    def jacobian(self, t: float, v: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            part = np.array(self._j(t, *v[self.index]), dtype=float)
        out = np.zeros((part.shape[0], self.n))
        for k, col in enumerate(self.index):
            out[:, col] += part[:, k]
        return out


def _gauss_newton(array: _DerivativeArray, t: float, v: np.ndarray, max_iter: int = 80):
    """Minimum-change solution of a possibly rectangular consistent system.

    Also returns whether it satisfies every equation, and how much the last step still changed every value.
    """
    v = v.copy()
    f, before, step = array.residual(t, v), np.inf, np.full(len(v), np.inf)
    for _ in range(max_iter):
        jac = array.jacobian(t, v)
        if not (np.all(np.isfinite(f)) and np.all(np.isfinite(jac))):
            return v, False, step
        step = -np.linalg.lstsq(jac, f, rcond=1e-12)[0]
        if np.max(np.abs(step), initial=0.0) <= 1e-14 * max(1.0, np.max(np.abs(v), initial=0.0)):
            v = v + step  # small beside the largest value, but perhaps not yet beside a small one
            now = np.max(np.abs(step) / np.maximum(np.abs(v), 1e-300), initial=0.0)
            if now <= 1e-14 or not now < 0.5 * before:
                break
            f, before = array.residual(t, v), now
            continue
        damping, base = 1.0, np.linalg.norm(f)
        while damping > 1e-6:
            trial = v + damping * step
            g = array.residual(t, trial)
            if np.all(np.isfinite(g)) and np.linalg.norm(g) <= (1 - 1e-4 * damping) * base + 1e-15:
                break
            damping *= 0.5
        v, f = trial, g
    return v, _holds(array, t, v), np.abs(step)


def _holds(array: _DerivativeArray, t: float, v: np.ndarray) -> bool:
    """Whether every equation is satisfied, compared with its own terms.

    The largest unknown may be a pressure of 1e9, or a high derivative, and says nothing about an equation in which it does
    not occur; only its rounding error may reach that one.
    """
    f, jac = array.residual(t, v), array.jacobian(t, v)
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(jac))):
        return False
    terms = np.abs(jac) @ np.abs(v) + np.abs(f - jac @ v)
    noise = 1e-14 * np.max(np.abs(v), initial=1.0) * np.max(np.abs(jac), axis=1, initial=0.0)
    return bool(np.all(np.abs(f) <= 1e-9 * terms + noise + 1e-15))


def _start_value(problem: Problem, name: str, order: int = 0) -> float:
    """The start value of an unknown, or of its derivative if the start value is a function of time."""
    start = sp.sympify(problem.model.fields[name].start)
    if problem.time:
        start = start.diff(problem.time_symbol, order)
        start = start.subs(problem.time_symbol, problem.t0)
    if start.free_symbols:
        raise NotApplicable(f"The start value of {name} must be a number.")
    return float(start)


def consistent_start(
    problem: Problem, cfg: TaylorConfig, near: Mapping[tuple[str, int], float] | None = None
) -> tuple[_DerivativeArray, np.ndarray, list[str]]:
    """All derivatives up to the leading ones at the start, satisfying hidden constraints too.

    `near` holds values that are known already. They choose between several solutions.
    """
    jets, time, t0 = problem.space, problem.time_symbol, problem.t0
    equations = [
        e
        for row, c in zip(problem.interior, problem.structure.eq)
        for e in (differentiate_rows(jets, row.expr, time, c) if time else [row.expr])
    ]

    def running(expr: sp.Expr) -> sp.Expr:
        subs = {s: jets.symbol(Jet(j.field, j.orders, jets.field_axes(j.field))) for s, j in jets.jets_in(expr)}
        return expr.subs(subs, simultaneous=True).subs(time, sp.nsimplify(t0, rational=True))

    hard = [running(r.expr) for r in problem.initial]
    soft = [running(r.expr) for r in problem.start_rows]
    best = None
    for given in ([*hard, *soft], hard) if soft else (hard,):
        array = _DerivativeArray(problem, [*equations, *given], include_top=True)
        for default in (cfg.guess, 1.0, -1.0, 0.1):
            guess = np.full(array.n, float(default))
            for name in problem.unknowns:
                if problem.model.fields[name].start is not None:
                    guess[array.slots[name, 0]] = _start_value(problem, name)
                    if problem.time and sp.sympify(problem.model.fields[name].start).has(problem.time_symbol):
                        for (other, m), slot in array.slots.items():
                            if other == name:
                                guess[slot] = _start_value(problem, name, m)
            for slot, value in (near or {}).items():
                if slot in array.slots:
                    guess[array.slots[slot]] = value
            v, solved, array.unsure = _gauss_newton(array, t0, guess)
            if solved:
                best = (array, _as_given(problem, array, v, [*hard, *soft] if given is not hard else hard))
                break
        if best:
            break
    if best is None:
        where = f" at {problem.time} = {t0:g}" if problem.time else ""
        raise IllPosed(f"No consistent state exists{where} for the given conditions.", "inconsistent")
    array, v = best
    warnings: list[str] = []
    rank = np.linalg.matrix_rank(array.jacobian(t0, v)) if array.n else 0
    if rank < array.n:
        if not time:
            raise IllPosed("The algebraic equations do not determine all unknowns.", "underdetermined")
        text = (
            f"{problem.structure.degrees_of_freedom} independent initial condition(s) are needed; "
            f"{array.n - rank} are missing."
        )
        if not problem.start_rows and all(problem.model.fields[n].start is None for n in problem.unknowns):
            raise IllPosed(text, "underdetermined")
        warnings.append(text + " The consistent state closest to the start values was used.")
    return array, v, warnings


def _as_given(problem: Problem, array: _DerivativeArray, v: np.ndarray, given: list[sp.Expr]) -> np.ndarray:
    """Put back values that the model states outright.

    They were solved for together with high derivatives, which may be huge, and rounding in those leaks into them.
    """
    v = v.copy()
    for e in given:
        jets = problem.space.jets_in(e)
        if len(jets) != 1:
            continue
        (symbol, jet), = jets
        slope = sp.diff(e, symbol)
        value = -e.subs(symbol, 0) / slope if slope.is_number and slope != 0 else None
        slot = array.slots.get((jet.field, problem.time_order(jet)))
        if value is None or slot is None or not value.is_real:
            continue
        if abs(float(value) - v[slot]) <= 1e-9 * max(1.0, float(np.max(np.abs(v)))):
            v[slot] = float(value)
    return v


def _as_branches(expr: sp.Expr) -> sp.Expr:
    """abs, sign, min and max written as `if`."""
    if not expr.has(*NOT_ANALYTIC):
        return expr
    out = expr.replace(sp.Abs, lambda x: sp.Piecewise((x, x >= 0), (-x, True)))
    out = out.replace(sp.sign, lambda x: sp.Piecewise((1, x >= 0), (-1, True)))
    out = out.replace(sp.Max, lambda *a: _extreme(a, sp.Ge)).replace(sp.Min, lambda *a: _extreme(a, sp.Le))
    return out


def _extreme(args, relation) -> sp.Expr:
    out = args[0]
    for a in args[1:]:
        out = sp.Piecewise((out, relation(out, a)), (a, True))
    return out


class _Expander:
    """Taylor coefficients of all unknowns about a point, from consistent low-order ones."""

    def __init__(self, problem: Problem) -> None:
        self.p = problem
        self.names = problem.unknowns
        self.c, self.d = problem.structure.eq, problem.structure.var
        jets = problem.space
        self.exprs = exprs = [_as_branches(r.expr) for r in problem.interior]
        found = {s: j for e in exprs for s, j in jets.jets_in(e)}
        self.events = Events(problem) if problem.model.events else None
        if self.events:
            found |= self.events.jets
        if any(p != a for j in found.values() for p, a in zip(j.point, jets.field_axes(j.field))):
            raise NotApplicable("Values at fixed times cannot appear inside the equations.")
        self.jets = [(self.names.index(j.field), problem.time_order(j)) for j in found.values()]
        self.args, self.found = [problem.time_symbol, *found], found
        self.relations = sorted({r for e in exprs for r in e.atoms(sp.core.relational.Relational)}, key=str)
        self.gaps = compile_series(self.args, [r.lhs - r.rhs for r in self.relations]) if self.relations else None
        if self.events:
            self.events.compile(self.args)
        self._modes: dict[tuple[bool, ...], tuple] = {}
        self.mode: tuple[bool, ...] = ()
        if not self.relations:
            self.switch(())

    def switch(self, mode: tuple[bool, ...]) -> None:
        """Use the branches for which the conditions have these truth values."""
        if mode not in self._modes:
            chosen = dict(zip(self.relations, (sp.true if m else sp.false for m in mode)))
            exprs = [e.subs(chosen) if chosen else e for e in self.exprs]
            self._modes[mode] = self._compile(exprs)
        self.mode = mode
        self.f, self.lead_at, self.lead = self._modes[mode]

    def truth(self, t: float, low: list[np.ndarray]) -> tuple[bool, ...]:
        """Truth values of the conditions at a point."""
        a = [np.concatenate([v, np.zeros(2)]) for v in low]
        values = [v.base if isinstance(v, Series) else v for v in self.gaps(*self._arguments(t, a, 0))]
        return tuple(bool(r.func(v, 0)) for r, v in zip(self.relations, values))

    def settle(self, t: float, low: list[np.ndarray], order: int) -> list[np.ndarray]:
        """Expand after a jump, with the branches that hold just after it."""
        seen = []
        while True:
            a = self.expand(t, low, order)
            if not self.relations:
                return a
            n = len(a[0]) - 1 - self.d[0]
            mode = []
            for r, g in zip(self.relations, self.gaps(*self._arguments(t, a, n))):
                c = np.atleast_1d(g.c if isinstance(g, Series) else g)
                strong = np.flatnonzero(np.abs(c) > 1e-10 * max(np.max(np.abs(c)), 1e-300))
                mode.append(bool(r.func(float(c[strong[0]]) if len(strong) else 0.0, 0)))  # the sign for small times
            if tuple(mode) == self.mode or tuple(mode) in seen:
                return a
            seen.append(self.mode)
            self.switch(tuple(mode))

    def crossing(self, t: float, a: list[np.ndarray], h: float) -> tuple[float, int] | None:
        """First root of a condition within the step, where its truth value changes."""
        n = len(a[0]) - 1 - self.d[0]
        best = None
        for k, (g, r) in enumerate(zip(self.gaps(*self._arguments(t, a, n)), self.relations)):
            if not isinstance(g, Series):
                continue
            tau = h * np.linspace(0, 1, 65)
            value = np.polynomial.polynomial.polyval(tau, g.c)
            sign = 1.0 if self.mode[k] == isinstance(r, (sp.Gt, sp.Ge)) else -1.0
            wrong = np.flatnonzero(sign * value[1:] < -1e-13 * max(np.max(np.abs(value)), 1e-300)) + 1
            if len(wrong):
                j = wrong[0]
                lo = tau[j - 1] if j > 1 else 1e-6 * tau[1]
                f = lambda x, c=g.c: float(np.polynomial.polynomial.polyval(x, c))  # noqa: E731
                root = brentq(f, lo, tau[j], xtol=1e-15 * max(h, 1e-300)) if f(lo) * f(tau[j]) < 0 else lo
                if best is None or root < best[0]:
                    best = (root, k)
        return best

    def _compile(self, exprs: list[sp.Expr]) -> tuple:
        found = self.found
        lead, at = [], []
        for i, e in enumerate(exprs):
            for s, (j, o) in zip(found, self.jets):
                if o == self.d[j] - self.c[i] and e.has(s):
                    lead.append(sp.diff(e, s))
                    at.append((i, j))
        return compile_series(self.args, exprs), at, compile_series(self.args, lead)

    def _arguments(self, t: float, a: list[np.ndarray], n: int) -> list[Series]:
        time = np.zeros(n + 1)
        time[0] = t
        if n:
            time[1] = 1.0
        out = [Series(time, n)]
        for j, o in self.jets:
            k = np.arange(n + 1)
            c = a[j][o : o + n + 1].copy()
            for q in range(1, o + 1):
                c *= k + q
            out.append(Series(c, n))
        return out

    def _matrix(self, t: float, a: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(self.c), len(self.d)))
        for (i, j), v in zip(self.lead_at, self.lead(*self._arguments(t, a, 0))):
            out[i, j] += v.base if isinstance(v, Series) else v
        return out

    def expand(self, t: float, low: list[np.ndarray], order: int) -> list[np.ndarray]:
        """`low[j]` holds coefficients 0..d_j (the last one is a guess for order 0)."""
        n_eq, top = len(self.c), max(self.c)
        size = order + max(self.d) + top + 2
        a = [np.concatenate([v, np.zeros(size - len(v))]) for v in low]

        def defect(k: int) -> np.ndarray:
            values = self.f(*self._arguments(t, a, top + k))
            return np.array([v.c[c + k] if isinstance(v, Series) else (v if c + k == 0 else 0.0) for v, c in zip(values, self.c)])

        def ratio(k: int) -> tuple[np.ndarray, np.ndarray]:
            rows = np.array([math.factorial(c + k) for c in self.c], dtype=float)
            return rows, np.array([math.factorial(d + k) for d in self.d], dtype=float)

        for _ in range(12):  # order 0 may be nonlinear in the leading derivatives
            matrix = self._matrix(t, a)
            if not np.all(np.isfinite(matrix)):
                raise SolveFailure(f"the equations cannot be evaluated at {self.p.time} = {t:.6g}", t)
            lu = sla.lu_factor(matrix, check_finite=False)
            if np.abs(np.diag(lu[0])).min() <= 1e-13 * np.abs(matrix).max():
                raise SolveFailure(f"the equations do not determine the solution at {self.p.time} = {t:.6g} (singular system)", t)
            rows, cols = ratio(0)
            step = -sla.lu_solve(lu, defect(0) * rows) / cols
            for j in range(n_eq):
                a[j][self.d[j]] += step[j]
            if all(abs(step[j]) <= 1e-13 * max(1.0, abs(a[j][self.d[j]])) for j in range(n_eq)):
                break
        for k in range(1, order + 1):
            rows, cols = ratio(k)
            step = -sla.lu_solve(lu, defect(k) * rows) / cols
            if not np.all(np.isfinite(step)):
                raise SolveFailure("the Taylor coefficients overflow", t)
            for j in range(n_eq):
                a[j][self.d[j] + k] = step[j]
        return [v[: order + d + 1] for v, d in zip(a, self.d)]


def _shift(c: np.ndarray, h: float, count: int) -> np.ndarray:
    """Taylor coefficients 0..count-1 of the same polynomial about a point `h` further."""
    out = np.empty(count)
    for m in range(count):
        weights = np.array([math.comb(k, m) for k in range(m, len(c))], dtype=float)
        out[m] = np.polynomial.polynomial.polyval(h, c[m:] * weights) if len(weights) else 0.0
    return out


def _reach(a: list[np.ndarray], size: np.ndarray, rtol: float, h: float) -> float:
    """Longest step for which the last two terms stay below `rtol` times the solution.

    Some series lack every third or sixth term. If the last two are missing, those before them tell the radius.
    """
    for _ in range(60):
        here = np.maximum(size, [np.max(np.abs(v) * h ** np.arange(len(v))) for v in a])
        floor = 1e-10 * max(here.max(), 1e-300)
        limit = h
        for v, s in zip(a, here):
            top, two, others = len(v) - 1, np.inf, np.inf
            for k in range(max(1, top - 7), top + 1):
                if v[k] != 0 and k >= top - 1:
                    two = min(two, 0.9 * (rtol * max(s, floor) / abs(v[k])) ** (1.0 / k))
                elif v[k] != 0:
                    others = min(others, 0.9 * (max(s, floor) / abs(v[k])) ** (1.0 / k) * rtol ** (1.0 / top))
            limit = min(limit, two if two < 1.5 * others else others)
        if limit >= 0.98 * h:
            return h
        h = limit
    return h


@limited
def _cover(problem: Problem, expander: _Expander, start: list[np.ndarray], hidden, order: int, rtol: float, cfg, deadline):
    """Pieces (centre, length, coefficients) from the start to the end of the interval."""
    t, t1, low = problem.t0, problem.t1, [v.copy() for v in start]
    span = t1 - t
    size = np.array([np.max(np.abs(v[:1])) for v in low])
    pieces = []
    if expander.relations:
        expander.switch(expander.truth(t, low))
    events, jumped = expander.events, False
    if events:
        events = Events(problem)  # every run counts its events from the start
        events.compile(expander.args)
        expander.events = events
        events.begin(expander._arguments(t, expander.expand(t, low, 2), 0))
    while t1 - t > 1e-14 * span:
        note(expansions=len(pieces))
        if len(pieces) >= cfg.max_pieces or clock.monotonic() > deadline:
            raise SolveFailure(
                f"{len(pieces)} expansions reached only {problem.time} = {t:.6g}; stiff problems need very many. "
                "Shorten the interval or scale out the fast component",
                t,
            )
        tick()
        a = expander.settle(t, low, order) if jumped else expander.expand(t, low, order)
        jumped = False
        h = _reach(a, size, rtol, t1 - t)
        size = np.maximum(size, [np.max(np.abs(v) * h ** np.arange(len(v))) for v in a])
        event = expander.crossing(t, a, h) if expander.relations else None
        due = None
        if events:
            n = len(a[0]) - 1 - expander.d[0]
            due = events.next(t, event[0] if event else h, expander._arguments(t, a, n), not pieces)
        if due:
            h, jumped = due[0], True
        elif event:
            h = event[0]
            expander.switch(tuple(m != (k == event[1]) for k, m in enumerate(expander.mode)))
        elif h < 1e-10 * span:
            raise SolveFailure(f"the solution becomes singular near {problem.time} = {t:.8g}", t)
        pieces.append((t, h, a))
        low = [_shift(v, h, d + 1) for v, d in zip(a, problem.structure.var)]
        t = t1 if h >= t1 - t else t + h
        if due:
            new = events.apply(due[1], t, partial(_value, problem, low))
            _jump(problem, hidden, t, low, new)
        elif hidden is not None:
            v = np.array([low[problem.unknowns.index(n)][m] * math.factorial(m) for n, m in hidden.slots])
            for _ in range(2):  # remove the rounding drift off the constraints
                v = v - np.linalg.lstsq(hidden.jacobian(t, v), hidden.residual(t, v), rcond=1e-12)[0]
            if np.all(np.isfinite(v)):
                for (n, m), value in zip(hidden.slots, v):
                    low[problem.unknowns.index(n)][m] = value / math.factorial(m)
    if jumped:  # an event at the very end still counts
        pieces.append((t, 0.0, expander.settle(t, low, order)))
    return pieces


def _value(problem: Problem, low: list[np.ndarray], jet: Jet) -> float:
    m = problem.time_order(jet)
    return float(low[problem.unknowns.index(jet.field)][m] * math.factorial(m))


def _jump(problem: Problem, hidden, t: float, low: list[np.ndarray], new: dict[str, float]) -> None:
    """Set the values of a when clause; derivatives that the equations tie to them follow."""
    for name, value in new.items():
        k = problem.unknowns.index(name)
        if problem.structure.var[k] == 0:
            raise SolveFailure(f"{name} is set in a when clause but follows from the equations at every moment", t)
        low[k][0] = value
    if hidden is None:
        return
    slots = list(hidden.slots)
    v = np.array([low[problem.unknowns.index(n)][m] * math.factorial(m) for n, m in slots])
    level = np.array([problem.structure.var[problem.unknowns.index(n)] if m == 0 else -1 for n, m in slots])
    given = np.array([m == 0 and n in new for n, m in slots])
    # Change as little as possible: a push changes velocities, not positions, which stand higher in the structure.
    for highest in (0, max(level[given], default=0), max(level)):
        loose = (level <= highest) & ~given
        w = v.copy()
        for _ in range(20):
            step = np.linalg.lstsq(hidden.jacobian(t, w)[:, loose], hidden.residual(t, w), rcond=1e-12)[0]
            w[loose] -= step
            if np.max(np.abs(step), initial=0.0) <= 1e-14 * max(1.0, np.max(np.abs(w))):
                break
        if _holds(hidden, t, w):
            for (n, m), value in zip(slots, w):
                low[problem.unknowns.index(n)][m] = value / math.factorial(m)
            return
    raise SolveFailure(f"the values set in a when clause at {problem.time} = {t:.6g} contradict the constraints", t)


def _evaluator(problem: Problem, pieces):
    centres = np.array([p[0] for p in pieces])

    def evaluate(points: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        t = np.atleast_1d(np.asarray(points[problem.time], dtype=float))
        which = np.clip(np.searchsorted(centres, t, side="right") - 1, 0, len(pieces) - 1)
        out = {n: np.empty(len(t)) for n in problem.unknowns}
        for k in np.unique(which):
            here = which == k
            for n, c in zip(problem.unknowns, pieces[k][2]):
                out[n][here] = np.polynomial.polynomial.polyval(t[here] - centres[k], c)
        return out

    return evaluate


def _unsure_start(problem: Problem, array: _DerivativeArray, values: dict[str, np.ndarray]) -> dict[str, float]:
    """How little is known of the values at the start, relative to the size of the unknowns.

    Every run begins with them, so that no difference between two runs shows their error.
    """
    sizes = sizes_of(values)
    return {n: float(array.unsure[array.slots[n, 0]]) / (sizes[n] or 1.0) for n in problem.unknowns}


def solve_algebraic(problem: Problem, cfg: TaylorConfig) -> PolynomialResult:
    array, v, warnings = consistent_start(problem, cfg)
    values = {n: v[array.slots[n, 0]] for n in problem.unknowns}
    unsure = _unsure_start(problem, array, values)
    cond = np.linalg.cond(array.jacobian(0.0, v))
    return PolynomialResult(
        problem.model,
        problem,
        "converged",
        lambda points: {n: np.full(max((np.size(p) for p in points.values()), default=1), x) for n, x in values.items()},
        {n: float(max(min(1.0, 1e-16 * cond), unsure[n])) for n in values},
        {"unknowns": len(values)},
        warnings,
    )


def solve_evolution(problem: Problem, cfg: TaylorConfig) -> PolynomialResult:
    """Solve for the unknowns that are more than another name for something else."""
    model, removed = without_aliases(problem.model)
    found = consistent_start(problem, cfg)
    if not removed:
        return _solve_evolution(problem, cfg, found)
    # The model as it is written decides which solution is meant if there are several.
    array, v, warnings = found
    smaller = build_problem(model)
    again = consistent_start(smaller, cfg, {slot: v[k] for slot, k in array.slots.items()})
    result = with_aliases(_solve_evolution(smaller, cfg, (*again[:2], warnings)), problem.model, removed)
    s = problem.structure
    for r in (result, *result.earlier):
        r.problem = problem
    result.info |= {"structural_index": s.index, "degrees_of_freedom": s.degrees_of_freedom}
    return result


def _solve_evolution(problem: Problem, cfg: TaylorConfig, found) -> PolynomialResult:
    """Taylor polynomials over the whole time interval; order and tolerance are varied to
    obtain the error estimate."""
    array, v, warnings = found
    start = [
        np.array([v[array.slots[n, m]] / math.factorial(m) for m in range(d + 1)])
        for n, d in zip(problem.unknowns, problem.structure.var)
    ]
    jets = problem.space
    constraints = [
        e
        for row, c in zip(problem.interior, problem.structure.eq)
        if c
        for e in differentiate_rows(jets, row.expr, problem.time_symbol, c - 1)
    ]
    hidden = _DerivativeArray(problem, constraints, include_top=False) if constraints else None
    expander = _Expander(problem)
    deadline = clock.monotonic() + cfg.max_seconds
    grid = {problem.time: np.linspace(problem.t0, problem.t1, 401)}
    previous, errors, pieces, jumps, runs = None, {}, [], [], []
    rtol = order = None
    for shrink in (1e-2, 1e-4, 1e-6, 1e-8):
        last = rtol
        rtol = max(cfg.tol * shrink, 1e-16)
        if rtol == last and cfg.degree:  # the same run again would agree with itself and prove nothing
            rtol *= 1e-2
        elif rtol == last:
            order += 4
        else:
            order = cfg.degree or int(np.clip(4 - 0.55 * math.log(rtol), 10, 30))
        # Every other run starts a rounding error away, so that comparing two runs also shows what the equations make of
        # rounding: y' = y turns 1e-16 into 1e-7 within 20 time units, the same way in every run from the same start.
        # With events it could also decide whether a value that just touches zero crosses it.
        slightly = 1.0 if len(runs) % 2 or problem.model.events else 1 + 2 * np.finfo(float).eps
        begin = [v * slightly if d else v for v, d in zip(start, problem.structure.var)]
        try:
            pieces = _cover(problem, expander, begin, hidden, order, rtol, cfg, deadline)
        except SolveFailure:
            if errors:  # two runs have been compared already
                break
            raise
        runs.append((pieces, 1 / rtol))
        if expander.events:
            jumps += expander.events.times
        values = _evaluator(problem, pieces)(grid)
        for when in jumps:  # exactly at a jump both sides are right
            for v in (values, previous or {}):
                for column in v.values():
                    column[np.abs(grid[problem.time] - when) <= 1e-7 * (problem.t1 - problem.t0)] = 0.0
        if previous is not None:
            errors = relative_change(previous, values)
            note(error=max(errors.values()))
            if max(errors.values()) <= cfg.tol:
                break
        previous = values
    unsure = _unsure_start(problem, array, values)
    errors = {n: max(e, 1e-15, unsure[n]) for n, e in errors.items()}  # equal results still carry rounding errors
    worst = max(errors.values())
    if worst > cfg.tol:
        warnings.append(f"Requested tolerance {cfg.tol:g} not reached; the estimated relative error is {worst:.1e}.")
    result = PolynomialResult(
        problem.model,
        problem,
        "converged" if worst <= cfg.tol else "not_converged",
        _evaluator(problem, pieces),
        errors,
        {
            "degree": order,
            "expansions": len(pieces),
            "structural_index": problem.structure.index,
            "degrees_of_freedom": problem.structure.degrees_of_freedom,
        }
        | ({"events": len(expander.events.times)} if expander.events else {}),
        warnings,
    )
    named = lambda pieces: [(t, h, dict(zip(problem.unknowns, a))) for t, h, a in pieces if h > 0]  # noqa: E731
    result.pieces, result.size = named(pieces), runs[-1][1]
    result.earlier = [
        PolynomialResult(problem.model, problem, "", _evaluator(problem, p), {}, pieces=named(p), size=fine)
        for p, fine in runs[-2::-1][:2]
    ]
    if len(pieces) == 1:
        tau = problem.time_symbol - sp.nsimplify(problem.t0, rational=True)
        result.terms = {n: int(np.count_nonzero(c)) for n, c in zip(problem.unknowns, pieces[0][2])}
        result.to_sympy = lambda: {
            n: sp.Add(*[sp.Float(x) * tau**k for k, x in enumerate(c) if x != 0])
            for n, c in zip(problem.unknowns, pieces[0][2])
        }
    return result
