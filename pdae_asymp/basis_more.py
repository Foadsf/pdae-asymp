"""Eigenvalues and long times with the series that the user chose for the coordinates (see `basis_solver`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import copy
from itertools import pairwise
import time as clock

import numpy as np
from scipy import sparse
import scipy.linalg as sla

from . import energy
from .basis_solver import MAX_COUPLED, Balance, SeriesAnsatz, SeriesFit, _kron, fit, groups, grown, span, start_values
from .bases import Family, Interval, Point
from .jets import Jet, NotApplicable, max_orders
from .polynomial import _Block, _polynomial_eigen, _Setup, place_probes
from .results import SolveFailure, TaylorConfig, drift_of, relative_change, sizes_of

MOST = 7500  # coefficients of one stretch of time that are computed together

Make = Callable[[dict[str, int]], dict[tuple[str, str], Family]]


# ------------------------------------------------------------------------------ eigenvalues


def _operators(s: _Setup, balances: list[Balance], a: SeriesAnsatz) -> list[list[sparse.csr_matrix]]:
    """Constant, linear and quadratic part in the eigenvalue of every equation."""

    def at(value: float) -> list[sparse.csr_matrix]:
        s.eigenvalue, out = value, []
        for b in balances:
            matrix, rhs = b._rows(a, np.zeros(a.n), set(s.fields), scaled=False)
            if np.max(np.abs(rhs), initial=0.0) > 1e-12:
                raise NotApplicable("Eigenvalue problems must be homogeneous in the unknown fields.")
            out.append(matrix)
        return out

    zero, plus, minus, two = at(0.0), at(1.0), at(-1.0), at(2.0)
    parts = []
    for m0, p, q, t in zip(zero, plus, minus, two):
        m1, m2 = 0.5 * (p - q), 0.5 * (p + q) - m0
        if abs(m0 + 2 * m1 + 4 * m2 - t).max() > 1e-9 * max(abs(t).max(), 1e-300):
            raise NotApplicable("The eigenvalue may enter at most quadratically.")
        size = max(abs(m0).max(), 1e-300) if m0.shape[0] else 1.0
        parts.append([m0 / size, m1 / size, m2 / size])
    return parts


def _eigen(s: _Setup, inside: list[Balance], outside: list[Balance], a: SeriesAnsatz) -> tuple[np.ndarray, np.ndarray]:
    """All eigenvalues for one choice of functions, one independent group of unknowns after another."""
    own = _operators(s, inside, a)
    ends = _operators(s, outside, a)
    moving = any(abs(m).max() > 0 for parts in ends for m in parts[1:] if m.shape[0])
    owner = energy.owners(s.fields, s.interior)
    galerkin = owner is not None and not moving
    whole = [sparse.vstack([parts[k] for parts in own]).tocsr() for k in range(3)]
    limits = [sparse.vstack([parts[k] for parts in ends]).tocsr() if ends else sparse.csr_matrix((0, a.n)) for k in range(3)]
    tests = sparse.csr_matrix((0, a.n))
    if galerkin:
        field_of = {k: f for f, k in owner.items()}
        tests = sparse.vstack([b.mass(a, field_of[k]) for k, b in enumerate(inside)]).tocsr()
    everything = sparse.vstack([*whole, *limits, *([tests] if galerkin else [])]).tocsr()
    values, vectors = [], []
    for _, columns in groups(everything):
        if len(columns) > MAX_COUPLED // 2:
            raise SolveFailure("too many coefficients depend on each other")
        parts = [m[:, columns].toarray() for m in whole]
        given = [m[:, columns].toarray() for m in limits]
        if galerkin:
            space = np.eye(len(columns))
            size = np.abs(given[0]).max(axis=1, initial=0.0)
            given = given[0][size > 0] / size[size > 0, None]
            if len(given):
                _, large, right = sla.svd(given, full_matrices=True)
                rank = int(np.count_nonzero(large > 1e-10 * large[0]))
                space = right[rank:].T
            if not space.shape[1]:
                continue
            left = (tests[:, columns] @ space).T
            m0, m1, m2 = (left @ m @ space for m in parts)
            if np.any(np.abs(m2) > 1e-14 * np.abs(m0).max(initial=1e-300)):
                eye, nil = np.eye(len(m0)), np.zeros_like(m0)
                found, vector = sla.eig(np.block([[nil, eye], [m0, m1]]), np.block([[eye, nil], [nil, -m2]]))
                vector = vector[: len(m0)]
            else:
                found, vector = sla.eig(m0, -m1)
            ok = np.isfinite(found)
            found, vector = found[ok], space @ vector[:, ok]
        else:
            mats = [np.vstack([p, g]) for p, g in zip(parts, given)]
            size = np.abs(np.hstack(mats)).max(axis=1)
            mats = [m[size > 0] / size[size > 0, None] for m in mats]
            found, vector = _polynomial_eigen(mats if np.any(mats[2]) else mats[:2])
        full = np.zeros((a.n, len(found)), dtype=complex)
        full[columns] = vector
        values.append(found)
        vectors.append(full)
    if not values:
        raise SolveFailure("The conditions leave no function of these series.")
    return np.concatenate(values), np.hstack(vectors)


def eigenvalues(s: _Setup, make: Make, sizes: dict[str, int], cfg: TaylorConfig) -> tuple:
    """Eigenvalues that stay the same when functions are added, in the form that `polynomial._modes` expects."""
    if not s.linear or len(s.eigen) != 1:
        raise NotApplicable("Eigenvalue problems need equations that are linear in the unknowns, and one eigenvalue.")
    inside, outside = [Balance(s, e) for e in s.interior], [Balance(s, e) for e in s.conditions]
    deadline, wanted, target = clock.monotonic() + cfg.max_seconds, cfg.n_eigenvalues, cfg.eigen_target
    previous, best, degrees, kept = [], None, [], False
    limit, spent = max(1e-3, 10 * cfg.tol), 0.0
    while not previous or clock.monotonic() + spent < deadline:
        began = clock.monotonic()
        a = SeriesAnsatz(s, make(sizes))
        try:
            values, vectors = _eigen(s, inside, outside, a)
        except SolveFailure:
            if best is not None:
                break
            raise
        order = np.argsort(np.abs(values - target), kind="stable")
        values, vectors = values[order], vectors[:, order]
        degrees.append(sum(sizes.values()))
        if previous and len(previous[-1]):
            head = values[: 6 * wanted]
            drift, error = np.array([drift_of(v, degrees, previous) for v in head]).T
            good = np.flatnonzero(drift <= limit)[:wanted]
            if len(good):
                worst = float(np.max(error[good]))
                asked = bool(make.fixed) and make.finished(sizes)  # a number that the user has fixed is kept
                reach = np.max(np.abs(head[good] - target))
                open_ = head[(drift > limit) & (drift < max(0.1, 5 * limit)) & (np.abs(head - target) < reach)]
                better = best is None or (len(good), -len(open_), -worst) > (len(best[1]), -len(best[5]), -best[4])
                if better or cfg.degree or asked and not kept:
                    best = a, values[good], vectors[:, good], error[good], worst, open_
                    kept = asked
                if len(good) == wanted and worst <= cfg.tol and make.finished(sizes):
                    break
        previous.append(values)
        spent = 4.0 * (clock.monotonic() - began)
        new = make.then({k: grown(v, len(sizes)) for k, v in sizes.items()})
        if new == sizes:
            break
        sizes = new
    if best is None:
        raise SolveFailure("No eigenvalue settled; raise --max-time or change --near.")
    return best


# ------------------------------------------------------------------------------- long times


def _between(s: _Setup, k: int, lo: float, hi: float) -> _Setup:
    """The same problem between two moments."""
    out = copy(s)
    out.lo, out.hi = s.lo.copy(), s.hi.copy()
    out.lo[k], out.hi[k] = lo, hi
    out.centre, out.half = 0.5 * (out.lo + out.hi), 0.5 * (out.hi - out.lo)
    place_probes(out)
    out.blocks = [_Block(set(s.fields), s.interior, s.conditions)]
    out.most = MOST
    out.whole_axis = k  # a wave that moves needs all degrees in space at every degree in time
    return out


def _continue(a: SeriesAnsatz, before: SeriesFit, k: int, orders: dict[str, int]) -> tuple[list, np.ndarray]:
    """Conditions that values (and velocities) go on from the last stretch, and its last values as a first guess."""
    s, old = a.s, before.ansatz
    when, rows, guess = float(s.lo[k]), [], np.zeros(a.n)
    for name in s.fields:
        spaces, new_tables, old_tables = [], [], []
        for m, axis in enumerate(s.names):
            f, g = a.families.get((name, axis)), old.families.get((name, axis))
            if f is None or m == k:
                spaces.append(Point())
                new_tables.append(np.ones((1, 1)))
                old_tables.append(np.ones((1, 1)))
                continue
            top = max(f.size, g.size) if f.kind != "chebyshev" and not f.powers else max(f.reach(), g.reach())
            space = f.circle(top) if f.kind != "chebyshev" and not f.powers else Interval(*span(s, m), top)
            spaces.append(space)
            new_tables.append(space.orthonormal() @ f.table(space, 0))
            old_tables.append(space.orthonormal() @ g.table(space, 0))
        f, g = a.families.get((name, s.names[k])), old.families.get((name, s.names[k]))
        if f is None:
            continue
        tensor = old.tensor(name, before.c)
        for order in range(max(orders.get(name, 0), 1)):
            unit = s.half[k] ** order
            new_tables[k] = f.at(when, order)[None, :] * unit
            old_tables[k] = g.at(when, order)[None, :] * unit
            value = tensor
            for m, t in enumerate(old_tables):
                value = np.moveaxis(np.tensordot(t, value, axes=(1, m)), 0, m)
            if order < orders.get(name, 0):
                part = _kron(new_tables)[:, a.keep[name]].tocoo()
                entries = part.data, (part.row, part.col + a.ranges[name].start)
                rows.append((sparse.csr_matrix(entries, shape=(part.shape[0], a.n)), value.ravel()))
            if order == 0:
                flat = np.eye(f.count, 1).reshape([-1 if m == k else 1 for m in range(len(s.names))])  # constant in time
                last = np.expand_dims(np.tensordot(tensor, g.at(when), axes=(k, 0)), k) * flat
                own = [f if m == k else old.families.get((name, axis)) for m, axis in enumerate(s.names)]
                guess[a.ranges[name]] = a.place(name, last, own)
    return rows, guess


def march(
    s: _Setup, make: Callable, problem, sizes: dict[str, int], cfg: TaylorConfig, deadline: float
) -> tuple[float, tuple, dict[str, float]] | None:
    """Follow the solution with one expansion after another; `make(sizes, s)` returns the families of a stretch.

    A second chain with more functions repeats all stretches from its own values. The difference of the two holds
    what every error does later on, and is the estimate.
    """
    axis = problem.time
    k = s.names.index(axis)
    orders = {n: o for n, o in max_orders(problem.space, [r.expr for r in problem.interior], axis).items() if o}
    first = {id(r.spec) for r in (*problem.initial, *problem.start_rows)}
    always = [Balance(s, e) for e in (*s.interior, *(e for e in s.conditions if id(e.spec) not in first))]
    initial = [Balance(s, e) for e in s.conditions if id(e.spec) in first]
    start, end = float(s.lo[k]), float(s.hi[k])
    others = [n for n in s.names if n != axis]

    def stretch(lo: float, hi: float, now: dict[str, int], before: SeriesFit | None, near=None) -> SeriesFit:
        """One expansion that goes on from the one `before`; `near` is a rougher one of the same stretch."""
        here = _between(s, k, lo, hi)
        a = SeriesAnsatz(here, make(now, here))
        balances = [b.on(here) for b in always]
        if before is None:
            guess = start_values(a, cfg) if near is None else a.carry(near.ansatz, near.c)
            return fit(here, balances + [b.on(here) for b in initial], a, cfg, guess, deadline)
        here.conditions = [e for e in s.conditions if id(e.spec) not in first]
        more, guess = _continue(a, before, k, orders)
        return fit(here, balances, a, cfg, guess if near is None else a.carry(near.ansatz, near.c), deadline, more)

    def chain(share: float) -> tuple[list[float], list[SeriesFit], list[dict[str, int]]]:
        """Stretches so short, and so many functions, that the last coefficients are small everywhere."""
        now = {n: 10 if n == axis else max(8, v) for n, v in sizes.items()}
        marks, fits, used, before, length = [start], [], [], None, (end - start) / 8
        while marks[-1] < end - 1e-9 * (end - start):
            lo, left = marks[-1], end - marks[-1]
            hi = end if left < 1.01 * length else lo + (0.5 * left if left < 2 * length else length)
            try:
                found = stretch(lo, hi, now, before)
                tails = found.ansatz.ends(found.c)
            except SolveFailure:
                if clock.monotonic() > deadline:
                    raise
                tails = {axis: np.inf}
            slow = [n for n in others if tails.get(n, 0.0) > share]
            if tails[axis] > share:  # too long
                length = (hi - lo) * (0.5 if tails[axis] > 1e3 * share else 0.7)
                if length < 1e-5 * (end - start):
                    raise SolveFailure("the stretches of time became too short")
                if not slow or tails[axis] == np.inf:
                    continue
            if slow:
                kept = dict(now)
                for n in slow:  # if the coefficients go on falling as they do, so many are needed
                    more = np.log(share) / np.log(min(tails[n], 0.5))
                    now[n] = int(np.ceil(now[n] * min(max(more, 1.15), 2.0))) + 1
                count = SeriesAnsatz(_between(s, k, lo, hi), make(now, s)).n
                if count > 2000 and now[axis] > 6:  # more and shorter stretches then cost less
                    now[axis], length, count = 6, 0.5 * (hi - lo), count * 7 / (now[axis] + 1)
                if count > 0.77 * MOST:  # the second chain takes about 30 % more
                    if max(tails.values()) > 10 * share:
                        raise SolveFailure("too many functions are needed")
                    now = kept  # nearly enough, and the second chain shows what is missing
                else:
                    continue
            fits.append(found)
            marks.append(hi)
            used.append(dict(now))
            before = found
            length = (hi - lo) * (1.5 if tails[axis] < 1e-3 * share else 1.15 if tails[axis] < 0.1 * share else 1.0)
        return marks, fits, used

    def torn(before: SeriesFit, after: SeriesFit) -> dict[str, float]:
        """How far values and velocities jump from one stretch to the next: its start values are conditions too."""
        out = {}
        for n in s.fields:
            args = s.model.fields[n].domain_args
            x, out[n] = after.ansatz.s.compared(n).copy(), 0.0
            x[:, k] = after.ansatz.s.lo[k]
            for order in range(orders.get(n, 0)):
                jet = Jet(n, tuple(order if m == axis else 0 for m in args), s.space.field_axes(n))
                gap = np.max(np.abs(after.derivative(jet, x) - before.derivative(jet, x)))
                out[n] = max(out[n], float(gap) * after.ansatz.s.half[k] ** order)
        return out

    best = None
    for share in (0.1 * cfg.tol, 1e-3 * cfg.tol):
        began = clock.monotonic()
        try:
            marks, coarse, used = chain(max(share, 1e-13))
            fine, before = [], None
            for lo, hi, near, now in zip(marks, marks[1:], coarse, used):
                finer = {n: v + (2 if v > 6 else 1) if n == axis else int(np.ceil(1.12 * v)) + 1 for n, v in now.items()}
                before = stretch(lo, hi, finer, before, near)
                fine.append(before)
        except SolveFailure:
            break
        pairs = [({n: f.values(n, g.ansatz.s.compared(n)) for n in s.fields}, g.at_probes()) for f, g in zip(coarse, fine)]
        low, high = ({n: np.concatenate([p[i][n] for p in pairs]) for n in s.fields} for i in (0, 1))
        errors = relative_change(low, high)
        own = sizes_of(high)
        gaps = [f.violated(own) for f in fine] + [{n: v / own[n] for n, v in torn(f, g).items()} for f, g in pairwise(fine)]
        errors = {n: max([v, *(g[n] for g in gaps)]) for n, v in errors.items()}
        worst = max(errors.values())
        if best is None or worst < best[0]:
            best = worst, (np.array(marks), fine, coarse), errors
        if worst <= cfg.tol or clock.monotonic() + 1.5 * (clock.monotonic() - began) > deadline:  # stricter chains take longer
            break
    return best


def chain_values(axis: str, marks: np.ndarray, fits: list[SeriesFit]) -> Callable:
    """Evaluate a chain: every point with the expansion of its moment."""

    def evaluate(points: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        width = max(np.size(v) for v in points.values())
        full = {n: np.broadcast_to(np.asarray(v, dtype=float), (width,)) for n, v in points.items()}
        which = np.clip(np.searchsorted(marks, full[axis], side="right") - 1, 0, len(fits) - 1)
        out = {n: np.empty(width) for n in fits[0].ansatz.s.fields}
        for m in np.unique(which):
            here = which == m
            for n, v in fits[m].evaluate({n: v[here] for n, v in full.items()}).items():
                out[n][here] = v
        return out

    return evaluate
