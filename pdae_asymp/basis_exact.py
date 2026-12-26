"""Series of functions that satisfy the equations themselves, so that only the conditions have to be fitted.

* `PlaneWaves`: cos(k d.x) and sin(k d.x) in many directions d, for the Helmholtz equation, also on STEP parts.
* `Exponentials`: v(x) exp(rate t) for linear equations whose coefficients do not depend on the time. Inserting it gives
  an eigenvalue problem for the rates.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import replace
import time as clock

import numpy as np
import sympy as sp

from .ast_nodes import FieldDecl, ModelSpec
from .basis_more import _eigen
from .basis_solver import Balance, SeriesAnsatz, SeriesFit, grown
from .jets import Jet, JetSpace, NotApplicable
from .polynomial import _boundary, _closed_loops, _condition_rows, _Fit, _inside_points, _least_squares, _Setup
from .results import SolveFailure, TaylorConfig, projected, reconsidered, relative_change
from .singular import Laurent

RATE = "_rate"


def _fit_conditions(s: _Setup, a, chosen: list, degree: int, kind: type[_Fit]) -> _Fit:
    """The combination of functions with the least mean square error in the conditions `chosen`."""
    none, zero = Laurent(s, 0), np.zeros(a.n)
    rows, rhs = [], []
    for b in _boundary(s, degree):
        if any(b.eq is e for e in chosen):
            b.modes = None
            main, _, f = _condition_rows(b, a, none, zero, np.zeros(0))
            rows.append(b.project(main))
            rhs.append(b.project(f))
    matrix = np.vstack(rows)
    size = np.linalg.norm(matrix, axis=0)
    size[size == 0] = 1.0
    c, rank = _least_squares(matrix / size, np.concatenate(rhs))
    out = kind(a, none, c / size, np.zeros(0), 0.0, 0.0, a.n, 0, 1, "conditions")
    for b in _boundary(s, degree, 3):
        _, _, f = _condition_rows(b, a, none, out.c, out.q)
        out.boundary = max(out.boundary, float(np.max(np.abs(f), initial=0.0)))
    return out


def _settle(s: _Setup, attempts: Callable, cfg: TaylorConfig) -> tuple:
    """Compare one attempt after another until two agree: (error, fit, errors)."""
    deadline = clock.monotonic() + cfg.max_seconds
    previous = old = best = None
    history, spent, fine, changes = [], 0.0, [], []
    for attempt in attempts():
        began = clock.monotonic()
        if best is not None and began + spent > deadline:
            break
        try:
            now = attempt()
        except SolveFailure:
            if best is not None:
                break
            raise
        spent = 3.0 * (clock.monotonic() - began)
        values = now.at_probes()
        now.before = previous
        previous = now
        fine.append(float(now.ansatz.n))
        if old is not None:
            size = max((np.max(np.abs(v)) for v in values.values()), default=1.0) or 1.0
            least = max(now.boundary / size, getattr(now.ansatz, "rounding", 0.0))
            changes.append(relative_change(old, values))
            errors = {k: max(v, least) for k, v in projected(fine, changes).items()}
            if best is not None:
                best = reconsidered(best, values)
            worst = max(errors.values())
            history.append(worst)
            if best is None or worst < best[0]:
                best = worst, now, errors
            if worst <= cfg.tol or len(history) >= 6 and min(history[-2:]) > 0.5 * min(history[:-2]):
                break
        old = values
    if best is None:
        raise SolveFailure("No solution was found in these series.")
    return best


# ------------------------------------------------------------------------------ plane waves


class PlaneWaves:
    """The functions for one number of directions, with the interface of `_Ansatz`."""

    def __init__(self, setup: _Setup, numbers: dict[str, float], count: int) -> None:
        self.s, self.numbers, self.degree = setup, numbers, 2 * count
        dims = len(setup.names)
        if dims == 2:  # opposite directions give the same functions
            angle = np.pi * (np.arange(count) + 0.5) / count
            self.along = np.column_stack([np.cos(angle), np.sin(angle)])
        else:  # evenly spread over half a sphere
            up = (np.arange(count) + 0.5) / count
            turn = np.pi * (1 + 5**0.5) * np.arange(count)
            flat = np.sqrt(1 - up**2)
            self.along = np.column_stack([flat * np.cos(turn), flat * np.sin(turn), up])
        self.ranges = {f: slice(2 * count * k, 2 * count * (k + 1)) for k, f in enumerate(setup.fields)}
        self.n = 2 * count * len(setup.fields)

    def members(self, name: str) -> np.ndarray:
        return np.arange(self.n)[self.ranges[name]]

    def full_orders(self, jet: Jet) -> tuple[int, ...]:
        args = self.s.model.fields[jet.field].domain_args
        return tuple(jet.orders[args.index(n)] for n in self.s.names)

    def jet_matrix(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        args, out = self.s.model.fields[jet.field].domain_args, np.zeros((len(x), self.n))
        place, factor = np.array(x, dtype=float), np.ones(len(self.along))
        k = self.numbers[jet.field]
        for m, (name, order) in enumerate(zip(self.s.names, self.full_orders(jet))):
            p = jet.point[args.index(name)]
            if p != self.s.symbols[m]:
                place[:, m] = float(p)
            factor = factor * (k * self.along[:, m]) ** order
        phase = k * (place - self.s.centre) @ self.along.T + 0.5 * np.pi * sum(jet.orders)
        out[:, self.ranges[jet.field]] = np.hstack([np.cos(phase) * factor, np.sin(phase) * factor])
        return out


class WaveFit(_Fit):
    def to_sympy(self) -> dict[str, sp.Expr]:
        a, s, out = self.ansatz, self.ansatz.s, {}
        for name in s.fields:
            c, k, terms = self.c[a.ranges[name]], a.numbers[name], []
            for m, d in enumerate(a.along):
                phase = sp.Add(*[sp.Float(k * v) * (x - sp.Float(mid)) for v, x, mid in zip(d, s.symbols, s.centre)])
                terms += [sp.Float(c[m]) * sp.cos(phase), sp.Float(c[m + len(a.along)]) * sp.sin(phase)]
            out[name] = sp.Add(*terms)
        return out


def _wave_numbers(s: _Setup) -> dict[str, float]:
    """The wave number of every unknown, if all equations read u_xx + u_yy + k^2 u = 0."""
    out, dims = {}, len(s.names)
    wrong = "Plane waves solve only pder(u,x,2) + pder(u,y,2) + k^2*u = 0, with a constant k and in all coordinates: "
    for e in s.interior:
        orders = {j.orders: e.partials[x] for x, j in e.jets.items()}
        fields = {j.field for j in e.jets.values()}
        text = wrong + e.spec.raw_text
        second = {tuple(2 * int(m == k) for m in range(dims)) for k in range(dims)}
        if len(fields) != 1 or set(orders) != second | {(0,) * dims} or not e.linear or not e.constant:
            raise NotApplicable(text)
        lead = {orders[o] for o in second}
        square = orders[(0,) * dims] / next(iter(lead))
        if len(lead) != 1 or not square > 0 or sp.simplify(e.row.expr.subs({x: 0 for x in e.jets})) != 0:
            raise NotApplicable(text)
        out[fields.pop()] = float(sp.sqrt(square))
    if set(out) != set(s.fields) or dims not in (2, 3):
        raise NotApplicable(wrong + "the model has other unknowns or another number of coordinates.")
    return out


def plane_waves(s: _Setup, cfg: TaylorConfig) -> tuple:
    numbers = _wave_numbers(s)
    if not all(e.linear for e in s.conditions):
        raise NotApplicable("Plane waves need conditions that are linear in the unknowns.")
    if s.geometry and (len(s.names) == 3 or len(_closed_loops(s.geometry)) > 1):
        raise NotApplicable("Plane waves are available for boxes and for flat parts without holes.")
    reach = max(numbers.values()) * float(np.linalg.norm(s.half))

    def attempts():
        count = int(np.ceil(reach)) + 8 if len(s.names) == 2 else int(np.ceil(0.5 * (reach + 3) ** 2)) + 8
        for _ in range(14):
            now = cfg.degree or count
            degree = now if len(s.names) == 2 else int(np.ceil(reach)) + 8
            yield lambda now=now, degree=degree: _fit_conditions(s, PlaneWaves(s, numbers, now), s.conditions, degree, WaveFit)
            count += max(6, count // 4)

    return _settle(s, attempts, cfg)


# ----------------------------------------------------------------------- exponentials in time


def _without_time(s: _Setup, time: str) -> ModelSpec:
    """The model for v(x) when u = v(x) exp(rate t): every time derivative becomes a factor."""
    model, k = s.model, s.names.index(time)
    out = copy(model)
    out.domains = {n: d for n, d in model.domains.items() if n != time}
    out.fields = {}
    for name, f in model.fields.items():
        args = tuple(a for a in f.domain_args if a != time)
        symbol = sp.Function(name) if args else sp.Symbol(name)
        out.fields[name] = replace(f, domain_args=args, symbol_or_func=symbol, is_algebraic_scalar=not args, start=None)
    out.fields[RATE] = FieldDecl(RATE, (), sp.Symbol(RATE), True, is_eigenvalue=True)
    space = JetSpace(out)
    rate = space.symbol(Jet(RATE, (), ()))
    kept = {"equation": [], "boundary": []}
    for e in (*s.interior, *s.conditions):
        if time in e.row.fixed:
            continue
        rest = e.row.expr.subs({x: 0 for x in e.jets})
        if not e.linear or sp.simplify(rest) != 0 or any(p.has(s.symbols[k]) for p in e.partials.values()):
            raise NotApplicable(
                f"Exponentials in {time} need linear equations and conditions without sources and without {time} itself: "
                + e.spec.raw_text
            )
        known = {}
        for x, j in e.jets.items():
            args = model.fields[j.field].domain_args
            here = [m for m, n in enumerate(args) if n != time]
            order = j.orders[args.index(time)] if time in args else 0
            if order > 2:
                raise NotApplicable(f"Exponentials are available for at most two derivatives with respect to {time}.")
            known[x] = rate**order * space.symbol(Jet(j.field, tuple(j.orders[m] for m in here), tuple(j.point[m] for m in here)))
        expr = space.to_expr(e.row.expr.subs(known, simultaneous=True))
        kept["equation" if e in s.interior else "boundary"].append(replace(e.spec, lhs=expr, rhs=sp.Integer(0)))
    out.equations, out.boundary_equations = kept["equation"], kept["boundary"]
    out.initial_equations, out.start_equations = [], []
    return out


class Exponentials:
    """All functions v(x) exp(rate t) for one choice of functions of the other coordinates."""

    def __init__(self, setup: _Setup, inner: SeriesAnsatz, time: str, rates: np.ndarray, vectors: np.ndarray) -> None:
        self.s, self.inner, self.k = setup, inner, setup.names.index(time)
        keep = rates.imag > -1e-9 * np.maximum(np.abs(rates), 1e-300)  # of two conjugates one is enough
        self.rates = np.where(np.abs(rates.imag) <= 1e-9 * np.abs(rates), rates.real, rates)[keep]
        self.vectors = vectors[:, keep] / np.abs(vectors[:, keep]).max(axis=0)
        self.turning = np.flatnonzero(np.iscomplex(self.rates))
        self.n = len(self.rates) + len(self.turning)
        self.degree = max(inner.degree, 20)
        self.start, self.end = setup.lo[self.k], setup.hi[self.k]
        self.names = [m for m in range(len(setup.names)) if m != self.k]

    def members(self, name: str) -> np.ndarray:
        return np.arange(self.n)

    def full_orders(self, jet: Jet) -> tuple[int, ...]:
        args = self.s.model.fields[jet.field].domain_args
        return tuple(jet.orders[args.index(n)] if n in args else 0 for n in self.s.names)

    def jet_matrix(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        args, time = self.s.model.fields[jet.field].domain_args, self.s.names[self.k]
        here = [m for m, n in enumerate(args) if n != time]
        inner = Jet(jet.field, tuple(jet.orders[m] for m in here), tuple(jet.point[m] for m in here))
        space = self.inner.jet_matrix(inner, x[:, self.names]) @ self.vectors
        p = jet.point[args.index(time)] if time in args else self.start
        t = x[:, self.k] if p == self.s.symbols[self.k] else np.full(len(x), float(p))
        origin = np.where(self.rates.real > 0, self.end, self.start)  # so that nothing becomes larger than one
        value = space * self.rates ** self.full_orders(jet)[self.k] * np.exp(self.rates * (t[:, None] - origin))
        return np.hstack([value.real, value.imag[:, self.turning]])

    def resolve(self, c: np.ndarray) -> None:
        """Set the number of points that integrals over the time need, from the rates that take part."""
        share = np.abs(c[: len(self.rates)])
        share[self.turning] += np.abs(c[len(self.rates) :])
        rates = self.rates[share > 1e-10 * share.max(initial=0.0)] * (self.end - self.start)
        turns = np.abs(rates.imag).max(initial=0.0)
        need = 0.5 * turns + 4 * turns ** (1 / 3) + 4 * np.sqrt(np.abs(rates.real).max(initial=0.0)) + 12
        self.degree = int(np.ceil(max(self.inner.degree, need)))
        self.rounding = 1e-15 * (1 + turns)  # a rate has about 15 digits, and its error grows with the time

    def at_start(self, c: np.ndarray) -> np.ndarray:
        """Coefficients of the functions of the other coordinates at the first moment."""
        origin = np.where(self.rates.real > 0, self.end, self.start)
        share = c[: len(self.rates)].astype(complex)
        share[self.turning] -= 1j * c[len(self.rates) :]
        return np.real(self.vectors @ (share * np.exp(self.rates * (self.start - origin))))


class ExponentialFit(_Fit):
    def to_sympy(self) -> dict[str, sp.Expr]:
        a, s = self.ansatz, self.ansatz.s
        inner, t = a.inner, s.symbols[a.k]
        parts: dict[str, list] = {n: [] for n in s.fields}
        share = self.c[: len(a.rates)].astype(complex)
        share[a.turning] -= 1j * self.c[len(a.rates) :]
        largest = np.abs(share).max(initial=0.0)
        for rate, factor, vector in zip(a.rates, share, a.vectors.T):
            if abs(factor) <= 1e-16 * largest:
                continue
            tau = t - sp.Float(a.end if rate.real > 0 else a.start)
            grow = sp.exp(sp.Float(rate.real) * tau)
            for waves, values in ((sp.cos, (vector * factor).real), (sp.sin, -(vector * factor).imag)):
                if waves is sp.sin and not rate.imag:
                    continue
                shape = SeriesFit(inner, Laurent(s, 0), values, np.zeros(0), 0, 0, 0, 0, 1).to_sympy()
                turn = waves(sp.Float(rate.imag) * tau) if rate.imag else sp.Integer(1)
                for n in s.fields:
                    parts[n].append(shape[n] * grow * turn)
        return {n: sp.Add(*v) for n, v in parts.items()}


def exponentials(s: _Setup, time: str, make: Callable, sizes: dict[str, int], cfg: TaylorConfig) -> tuple:
    """Rates and shapes from an eigenvalue problem, their shares from the start values."""
    inner = _Setup(_without_time(s, time))
    inner.cover, inner.folded = s.cover, s.folded
    first = [e for e in s.conditions if time in e.row.fixed]
    if not first or not all(e.linear for e in first):
        raise NotApplicable(f"Exponentials in {time} need linear start values.")
    inner.probes = {f: _inside_points(inner, 50) for f in inner.fields}
    inside, outside = [Balance(inner, e) for e in inner.interior], [Balance(inner, e) for e in inner.conditions]
    sizes = {n: v for n, v in sizes.items() if n != time}

    def attempts():
        now = sizes
        for _ in range(12):
            tails = {}

            def attempt(now=now, tails=tails):
                families = {key: f for key, f in make({**now, time: 1}).items() if key[1] != time}
                small = SeriesAnsatz(inner, families)
                a = Exponentials(s, small, time, *_eigen(inner, inside, outside, small))
                out = _fit_conditions(s, a, first, max(small.degree // 2, 6), ExponentialFit)
                a.resolve(out.c)
                tails.update(small.tails(a.at_start(out.c)))
                return out

            yield attempt
            growing = [n for n, v in tails.items() if v > max(0.1 * cfg.tol, 0.02 * max(tails.values()))] or list(now)
            new = make.then({n: grown(v, len(now)) if n in growing else v for n, v in now.items()})
            if new == now:
                return
            now = new

    return _settle(s, attempts, cfg)
