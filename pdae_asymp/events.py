"""`when` clauses in the time integration.

Between two events the solution is a polynomial in time, so the moments at which a condition can change are the
roots of polynomials. There the variables receive their new values and the expansion starts again.
"""

from __future__ import annotations

import math

import numpy as np
import sympy as sp
from scipy.optimize import brentq

from .ast_nodes import EventSpec, Sample
from .jets import NotApplicable
from .problem import Problem
from .results import SolveFailure
from .tps import Series, compile_series

NEAR = 1e-9  # roots closer than this share of a step to its start belong to the event that ended the step before


class Events:
    """Conditions, their present truth values, and the changes they cause."""

    def __init__(self, problem: Problem) -> None:
        self.p = problem
        specs = problem.model.events
        jets = problem.space
        self.conditions: list[tuple[EventSpec, sp.Basic]] = []
        self.samples: list[tuple[EventSpec, float, float]] = []
        for spec in specs:
            for c in spec.conditions:
                if isinstance(c, Sample):
                    self.samples.append((spec, float(c.args[0]), float(c.args[1])))
                elif c.has(Sample):
                    raise NotApplicable("sample(...) must be the whole condition of a when clause.")
                elif c not in (sp.true, sp.false):  # these never change
                    self.conditions.append((spec, jets.lower(c)))
        self.relations = sorted({r for _, c in self.conditions for r in c.atoms(sp.core.relational.Relational)}, key=str)
        self.actions = {id(spec): self._action(spec) for spec in specs}
        exprs = [*self.relations, *(e for action in self.actions.values() for _, e in action)]
        self.jets = {s: j for e in exprs for s, j in jets.jets_in(e)}
        for j in self.jets.values():
            if any(p != a for p, a in zip(j.point, jets.field_axes(j.field))):
                raise NotApplicable("Values at fixed times cannot appear in when clauses.")
            if problem.time_order(j) > problem.levels(j.field):
                raise NotApplicable(f"A when clause uses a higher derivative of {j.field} than the equations determine.")
        self.state: list[bool] | None = None
        self.times: list[float] = []

    def _action(self, spec: EventSpec) -> list[tuple[str, sp.Expr]]:
        """New values in terms of the ones just before the event."""
        out = []
        for name, value in spec.values.items():
            before = {
                s: self.p.space.base(s.name[4:-1])
                for s in value.free_symbols
                if s.name.startswith("pre(") and s.name[4:-1] in self.p.unknowns
            }
            out.append((name, self.p.space.lower(value).subs(before, simultaneous=True)))
        return out

    # ------------------------------------------------------------------------- conditions

    def compile(self, args: list[sp.Symbol]) -> None:
        self.gaps = compile_series(args, [r.lhs - r.rhs for r in self.relations]) if self.relations else None

    def _truth(self, values: np.ndarray) -> list[bool]:
        known = {r: sp.true if bool(r.func(float(v), 0)) else sp.false for r, v in zip(self.relations, values)}
        return [bool(c.subs(known)) for _, c in self.conditions]

    def begin(self, arguments: list[Series]) -> None:
        """At the start a condition that is already true does not count as becoming true."""
        if self.relations:
            self.state = self._truth([v.base if isinstance(v, Series) else v for v in self.gaps(*arguments)])

    def _next_sample(self, t: float, fresh: bool) -> tuple[float, list[EventSpec]]:
        """The next sampling time after t, or at t itself at the very start."""
        best, found = np.inf, []
        for spec, start, interval in self.samples:
            k = max(0.0, (t - start) / interval)
            k = math.ceil(k - 1e-9) if fresh else math.floor(k + 1e-9) + 1 if t >= start - 1e-9 * interval else 0
            when = start + k * interval
            if when < best - 1e-12 * interval:
                best, found = when, [spec]
            elif abs(when - best) <= 1e-12 * interval:
                found.append(spec)
        return best, found

    def next(self, t: float, h: float, arguments: list[Series], fresh: bool) -> tuple[float, list[EventSpec]] | None:
        """The first event within the step h, as time after t, and the clauses that act."""
        due, found = self._next_sample(t, fresh)
        if due - t <= h * (1 + 1e-12):
            h = max(0.0, due - t)
        else:
            found = []
        if not self.relations:
            return (h, found) if found else None
        polys = [np.atleast_1d(v.c if isinstance(v, Series) else v).astype(float) for v in self.gaps(*arguments)]
        roots = sorted(r for c in polys for r in _roots(c, h))
        marks = [0.0, *(r for r in roots if r > NEAR * h), h] if h > 0 else [0.0, 0.0]
        value = lambda tau: [np.polynomial.polynomial.polyval(tau, c) for c in polys]  # noqa: E731
        previous, place = self.state, 0.0
        for a, b in zip(marks, marks[1:]):
            now = self._truth(value(0.5 * (a + b)))
            risen = [spec for (spec, _), old, new in zip(self.conditions, previous, now) if new and not old]
            if risen:
                self.state = now
                exact = self._refine(polys, place, a, 0.5 * (a + b), previous)
                return exact, risen + (found if abs(exact - h) <= 1e-12 * max(h, 1e-300) else [])
            previous, place = now, 0.5 * (a + b)
        self.state = previous
        return (h, found) if found else None

    def _refine(self, polys: list[np.ndarray], lo: float, root: float, hi: float, before: list[bool]) -> float:
        """The root itself: the sign change of a condition between lo and hi."""
        best = root
        if root > 0.0:
            for c in polys:
                f = lambda x, c=c: float(np.polynomial.polynomial.polyval(x, c))  # noqa: E731
                if f(lo) * f(hi) < 0:
                    r = brentq(f, lo, hi, xtol=1e-15 * hi, rtol=1e-15)
                    if abs(r - root) <= 1e-6 * hi:
                        best = r
        return best

    # ---------------------------------------------------------------------------- changes

    def apply(self, specs: list[EventSpec], t: float, value) -> dict[str, float]:
        """New values; `value(jet)` gives the ones just before the event."""
        self.times.append(t)
        self._refuse_accumulation()
        known = {s: sp.Float(value(j), 17) for s, j in self.jets.items()}
        if self.p.time_symbol is not None:
            known[self.p.time_symbol] = sp.Float(t, 17)
        out: dict[str, float] = {}
        acted: set[int] = set()
        for spec in sorted(specs, key=lambda s: self.p.model.events.index(s)):
            if spec.group in acted:
                continue
            acted.add(spec.group)
            for name, expr in self.actions[id(spec)]:
                new = expr.subs(known)
                if not new.is_number or not new.is_real:
                    raise SolveFailure(f"the new value of {name} at {self.p.time} = {t:.6g} is not a number", t)
                out[name] = float(new)
        return out

    def _refuse_accumulation(self) -> None:
        span = self.p.t1 - self.p.t0
        last = np.diff(self.times[-5:])
        if len(self.times) > 100 and self.times[-1] == self.times[-100]:
            raise SolveFailure("the when clauses trigger each other without end", self.times[-1])
        if len(last) == 4 and np.all(last[1:] < last[:-1]) and 0 < last[-1] < 1e-6 * span:
            raise SolveFailure(
                f"events follow each other ever faster and accumulate near {self.p.time} = {self.times[-1]:.8g}; "
                "end the model there or describe the state after it",
                self.times[-1],
            )


def _roots(c: np.ndarray, h: float) -> list[float]:
    """Real roots of a polynomial in (0, h]."""
    c = c * h ** np.arange(len(c)) if h > 0 else c[:1]
    size = np.max(np.abs(c), initial=0.0)
    if not size:
        return []
    c = c[: np.flatnonzero(np.abs(c) > 1e-16 * size)[-1] + 1]
    if len(c) < 2:
        return []
    z = np.roots(c[::-1])
    return [float(x.real) * h for x in z if abs(x.imag) <= 1e-7 and 0 < x.real <= 1 + 1e-12]
