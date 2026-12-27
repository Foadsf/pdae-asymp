"""Unknowns as series other than powers, with one kind of series per coordinate (see `bases`).

Every unknown is one sum of products of functions of the single coordinates. Inserted in an equation, such sums give
another sum of this kind, and comparing its coefficients gives algebraic equations; nothing is evaluated at points
inside the domain. The coefficients make the mean square of what remains, plus that of the boundary and initial
conditions, as small as possible. The number of functions grows in the coordinates in which the coefficients have
not become small yet.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from functools import reduce
import time as clock

import numpy as np
from scipy import sparse
import scipy.linalg as sla
from scipy.sparse.csgraph import connected_components
import sympy as sp

from .bases import Compiled, Expansion, Family, Interval, Point
from .jets import Jet, NotApplicable
from .lambdas import lambdify
from .polynomial import _boundary, _checked, _condition_rows, _Fit, _least_squares, _Setup
from .results import SolveFailure, TaylorConfig, projected, reconsidered, relative_change, sizes_of
from .singular import Laurent
from .watch import Stopped, limited, note, tick, too_long

MAX_COUPLED = 4500  # coefficients that are computed together
MAX_TOTAL = 40_000
FEW = 40  # terms of a factor up to which products are written term by term


class TooMany(SolveFailure):
    """The least squares problem is too large."""


def span(s: _Setup, k: int) -> tuple[float, float]:
    """The range of a coordinate over which its functions are defined."""
    return s.cover.get(s.names[k], (float(s.lo[k]), float(s.hi[k])))


class SeriesAnsatz:
    """The functions of all unknowns for one choice of families, with the interface of `_Ansatz`."""

    def __init__(self, setup: _Setup, families: dict[tuple[str, str], Family]) -> None:
        self.s, self.families = setup, families
        self.ranges, self.keep, self.shapes, start = {}, {}, {}, 0
        for name in setup.fields:
            own = [families.get((name, k)) for k in setup.names]
            shape = tuple(f.count if f else 1 for f in own)
            share = np.zeros(shape)
            straight = [k for k, f in enumerate(own) if f and f.kind == "chebyshev" and k != setup.whole_axis]
            for k in straight if len(straight) > 1 else ():  # as for powers, high degrees of all at once are not needed
                part = own[k].degrees / max(own[k].size, 1)
                share = share + part.reshape([-1 if m == k else 1 for m in range(len(shape))])
            inside = share <= 1 + 1e-12
            if setup.folded:
                inside &= setup.folded.allowed(name, dict(zip(setup.names, own)), shape, setup.names)
            keep = np.flatnonzero(inside.ravel())
            self.shapes[name], self.keep[name] = shape, keep
            self.ranges[name] = slice(start, start + len(keep))
            start += len(keep)
        self.n = start
        self.degree = max((f.reach() for f in families.values()), default=1)  # what integrals of squares need

    def members(self, name: str) -> np.ndarray:
        r = self.ranges[name]
        return np.arange(r.start, r.stop)

    def full_orders(self, jet: Jet) -> tuple[int, ...]:
        args = self.s.model.fields[jet.field].domain_args
        return tuple(jet.orders[args.index(n)] if n in args else 0 for n in self.s.names)

    def tensor(self, name: str, c: np.ndarray) -> np.ndarray:
        out = np.zeros(int(np.prod(self.shapes[name])))
        out[self.keep[name]] = c[self.ranges[name]]
        return out.reshape(self.shapes[name])

    def _tables(self, jet: Jet, x: np.ndarray) -> list[np.ndarray]:
        args, out = self.s.model.fields[jet.field].domain_args, []
        for k, (name, order) in enumerate(zip(self.s.names, self.full_orders(jet))):
            family = self.families.get((jet.field, name))
            if family is None:
                out.append(np.ones((len(x), 1)))
                continue
            p = jet.point[args.index(name)]
            at = x[:, k] if p == self.s.symbols[k] else np.full(len(x), float(p))
            out.append(family.values(at, order))
        return out

    def jet_matrix(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        """Value of the derivative at points `x` as a linear function of the coefficients."""
        full = np.zeros((len(x), self.n))
        if jet.field in self.s.eigen:
            return full
        out = np.ones((len(x), 1))
        for table in self._tables(jet, x):
            out = (out[:, :, None] * table[:, None, :]).reshape(len(x), -1)
        full[:, self.ranges[jet.field]] = out[:, self.keep[jet.field]]
        return full

    def jet_values(self, jet: Jet, x: np.ndarray, c: np.ndarray) -> np.ndarray:
        out = np.broadcast_to(self.tensor(jet.field, c), (len(x), *self.shapes[jet.field]))
        for table in self._tables(jet, x):
            out = np.einsum("pi,pi...->p...", table, out)
        return out

    def carry(self, other: SeriesAnsatz, c: np.ndarray) -> np.ndarray:
        """The coefficients of another ansatz of the same kinds, placed among the present functions."""
        out = np.zeros(self.n)
        for name in self.s.fields:
            own = [other.families.get((name, axis)) for axis in self.s.names]
            out[self.ranges[name]] = self.place(name, other.tensor(name, c), own)
        return out

    def place(self, name: str, old: np.ndarray, families: list[Family | None]) -> np.ndarray:
        """Coefficients of an unknown, given for each combination of functions of other families."""
        new, places = np.zeros(self.shapes[name]), []
        for axis, a in zip(self.s.names, families):
            places.append(np.arange(1) if a is None else _places(a, self.families[name, axis]))
        inside = np.ix_(*[np.flatnonzero(p >= 0) for p in places])
        new[np.ix_(*[p[p >= 0] for p in places])] = old[inside]
        return new.ravel()[self.keep[name]]

    def tails(self, c: np.ndarray, share: float = 0.8) -> dict[str, float]:
        """For every coordinate, how large the last coefficients are compared with the largest: at least the last two."""
        out = {}
        for k, axis in enumerate(self.s.names):
            worst = 0.0
            for name in self.s.fields:
                if family := self.families.get((name, axis)):
                    size = np.abs(np.moveaxis(self.tensor(name, c), k, 0)).reshape(family.count, -1).max(axis=1)
                    if len(family.waves[0]) and family.powers:
                        size = size[: len(family.waves[0])]
                    late = family.degrees[: len(size)] > min(share * family.size, family.size - 2)
                    worst = max(worst, float(size[late].max() / max(np.abs(c[self.ranges[name]]).max(), 1e-300)))
            out[axis] = worst
        return out

    def ends(self, c: np.ndarray) -> dict[str, float]:
        """The same, and also for high degrees in several coordinates at once.

        Of these only those are kept whose shares of the highest degrees add up to one at most. A narrow wave that moves
        needs them: the last coefficients in time are then large for high degrees in space, where the series ends early.
        """
        out = self.tails(c)
        for name in self.s.fields:
            own = [self.families.get((name, k)) for k in self.s.names]
            straight = [k for k, f in enumerate(own) if f and f.kind == "chebyshev" and k != self.s.whole_axis]
            if len(straight) < 2:
                continue
            place = np.unravel_index(self.keep[name], self.shapes[name])
            parts = {k: own[k].degrees[place[k]] / max(own[k].size, 1) for k in straight}
            total, size = sum(parts.values()), np.abs(c[self.ranges[name]])
            for k, part in parts.items():
                late = (total > 0.8) & (part >= total / len(parts))
                out[self.s.names[k]] = max(out[self.s.names[k]], float(size[late].max(initial=0.0) / max(size.max(), 1e-300)))
        return out


def _places(old: Family, new: Family) -> np.ndarray:
    """Index in `new` of every function of `old`, or -1."""

    def keys(f: Family) -> list[tuple]:
        w, phase = f.waves
        return [(round(a / f.basic), b > 0) for a, b in zip(w, phase)] + [("power", k) for k in range(f.polynomials)]

    where = {key: k for k, key in enumerate(keys(new))}
    return np.array([where.get(key, -1) for key in keys(old)])


class SeriesFit(_Fit):
    """A solution in these series, with the interface of a Taylor polynomial."""

    coupled = 0  # size of the largest group of coefficients that had to be computed together
    loose = np.zeros(0)  # what rounding errors in the equations do to the coefficients, for one example

    def rounding(self, values: dict[str, np.ndarray]) -> dict[str, float]:
        """The same for the unknowns, whose values at the probes are given."""
        other = copy(self)
        other.c = self.loose
        gaps = other.at_probes()
        return relative_change({k: v - gaps[k] for k, v in values.items()}, values)

    def values(self, name: str, x: np.ndarray) -> np.ndarray:
        axes = self.ansatz.s.space.field_axes(name)
        return self.derivative(Jet(name, (0,) * len(axes), axes), x)

    def derivative(self, jet: Jet, x: np.ndarray) -> np.ndarray:
        out = np.empty(len(x))
        for start in range(0, len(x), 2000):
            out[start : start + 2000] = self.ansatz.jet_values(jet, x[start : start + 2000], self.c)
        return out

    def to_sympy(self) -> dict[str, sp.Expr]:
        a, s, out = self.ansatz, self.ansatz.s, {}
        for name in s.fields:
            c = a.tensor(name, self.c)
            c = np.where(np.abs(c) > 1e-17 * np.abs(c).max(initial=0.0), c, 0.0)
            own = [a.families.get((name, k)) for k in s.names]
            terms = [f.terms(x) if f else [sp.Integer(1)] for f, x in zip(own, s.symbols)]
            out[name] = sp.Add(*[sp.Float(c[i]) * sp.Mul(*[t[k] for t, k in zip(terms, i)]) for i in map(tuple, np.argwhere(c))])
        return out


# --------------------------------------------------------------- equations for the coefficients


class Balance:
    """One equation or condition, written in sums of products of functions of the coordinates."""

    def __init__(self, s: _Setup, eq) -> None:
        self.s, self.eq = s, eq
        self.jets = list(eq.jets.values())
        self.compiled = Compiled(eq.exprs, list(eq.jets), s.symbols)
        names = {x: n for x, n in zip(s.symbols, s.names)}
        depends = {names[x] for x in eq.row.expr.free_symbols if x in names}
        for j in self.jets:
            args = s.model.fields[j.field].domain_args
            depends |= {n for n, p in zip(args, j.point) if p == s.space.axes[n]}
        self.free = [n in depends for n in s.names]
        symbols = [x for x, j in eq.jets.items() if j.field not in s.eigen]
        self.power = 3
        if self.compiled.exprs[0].is_polynomial(*symbols):
            self.power = sp.Poly(self.compiled.exprs[0], *symbols).total_degree()
        self.linear = self.power <= 1
        self._ready = self._spectra = self._mass = self._layout = None
        factors = set().union(*(e.free_symbols for e in self.compiled.exprs[1:]))
        self.factor = [n in factors for n in self.compiled.names]

    def _fold(self, a: SeriesAnsatz, k: int) -> list[tuple[int, int] | None] | None:
        """How each known function continues beyond the ends of a coordinate, or None if the equation is not symmetric.

        Sines and cosines of half or quarter waves are odd or even about both ends. If every term of the equation is
        so in the same way, the whole equation can be written in such waves.
        """
        sign = {"sine": (-1, -1), "cosine": (1, 1), "sine-cosine": (-1, 1), "cosine-sine": (1, -1)}
        axis, jets = self.s.names[k], list(self.eq.jets)
        own = {}
        for x, j in self.eq.jets.items():
            f, order = a.families.get((j.field, axis)), a.full_orders(j)[k]
            pinned = f is None or j.point[self.s.model.fields[j.field].domain_args.index(axis)] != self.s.symbols[k]
            turn = (-1) ** order
            own[x] = (1, 1) if pinned else tuple(turn * v for v in sign[f.kind])
        if not self.compiled.exprs[0].is_polynomial(*jets):
            return None
        natural = {n: _symmetry(self.s, e, k) for e, n in self.compiled.known.items()}
        found, sources = set(), set()
        for powers, factor in sp.Poly(self.compiled.exprs[0], *jets).terms():
            known = factor.free_symbols
            if not any(powers):
                sources |= known
                if factor.is_number and factor != 0:  # a constant is even about both ends
                    found.add((1, 1))
                continue
            here = np.prod([np.array(own[x]) ** p for x, p in zip(jets, powers)], axis=0)
            if any(natural[n] is None for n in known):
                return None
            for n in known:
                here = here * np.array(natural[n])
            found.add(tuple(int(v) for v in here))
        if len(found) != 1:
            return None
        whole = found.pop()
        out = []
        for n in self.compiled.names:
            if n in sources and natural[n] != whole:
                if self.factor[self.compiled.names.index(n)]:
                    return None
                out.append(whole)
            else:
                out.append(natural[n])
        return out

    def spaces(self, a: SeriesAnsatz) -> tuple[list, list, list]:
        """For every coordinate the functions in which the equation is written, how many of them are compared, and
        how the known functions continue beyond the ends."""
        whole, compared, folds = [], [], []
        for k, axis in enumerate(self.s.names):
            fields = {j.field for j in self.jets}
            own = [f for n in fields if (f := a.families.get((n, axis)))]
            if not self.free[k]:
                whole.append(Point())
                compared.append(0)
                folds.append(None)
                continue
            fold = None
            round_ = bool(own) and all(len(f.waves[0]) and not f.powers for f in own)
            if round_ and any(f.kind == "fourier" for f in own):
                periods = {f.period or f.length for f in own if f.kind == "fourier"}
                round_ = len(periods) == 1 and all(f.kind == "fourier" for f in own)
                round_ = round_ and all(_repeats(self.s, e, k, periods.copy().pop()) for e in self.compiled.known)
            elif round_:
                fold = self._fold(a, k)
                round_ = fold is not None
            if round_:
                widest = max(own, key=lambda f: 2 * np.pi / f.basic)
                space = widest.circle(0)
                top = max(int(np.ceil(f.size * f.basic * space.period / (2 * np.pi) - 1e-9)) for f in own)
                space = space.resized(top)
            else:
                top = max((f.reach() for f in own), default=8)
                space = Interval(*span(self.s, k), top)
            whole.append(space)
            compared.append(top)
            folds.append(fold)
        tops = compared[:]
        # How far the known functions reach decides how many functions a product needs.
        if any(self.factor) or not self.linear:
            trial = [s.resized(2 * t + 40) for s, t in zip(whole, tops)]
            known = self._known(trial, folds)
            for k, space in enumerate(trial):
                reach = 0
                for g, used in zip(known, self.factor):
                    size = np.abs(np.moveaxis(g.c, k, 0)).reshape(space.size, -1).max(axis=1)
                    if used and size.max() > 0:
                        reach = max(reach, int(space.degrees()[size > 1e-15 * size.max()].max()))
                if self.free[k]:
                    full = self.power * tops[k] + reach
                    whole[k] = whole[k].resized(full)
                    free = sum(self.free)
                    more = tops[k] if free == 1 else tops[k] // 2 + 2
                    compared[k] = min(full, tops[k] + (more if not self.linear else min(reach, tops[k] + 10)))
        return whole, compared, folds

    def _known(self, space: list, folds: list) -> list[Expansion]:
        out = []
        for m, f in enumerate(self.compiled._functions):
            signs = [fold[m] if fold else None for fold in folds]
            out.append(Expansion.of(_continued(f, self.s, signs), space))
        return out

    def unseen(self, a: SeriesAnsatz) -> dict[str, float]:
        """What the sources of the equation add to the solution beyond the functions that are compared, per coordinate.

        A source such as sin(50 x) leaves no trace among a few slow waves, so that nothing else would reveal it. Its
        share is divided by what the derivatives of the equation make of a function of that rank.
        """
        sources = [f for f, used in zip(self.compiled._functions, self.factor) if not used]
        if not sources or self.eq.row.fixed:
            return {}
        space, compared, folds = self.spaces(a)
        if self._spectra is None or self._spectra[0] != [type(v) for v in space]:
            top = {1: 600, 2: 120}.get(sum(self.free), 40)
            wide = [v.resized(top) for v in space]
            known = [g for g, used in zip(self._known(wide, folds), self.factor) if not used]
            spectra = []
            for k, v in enumerate(wide):
                parts = [np.abs(np.moveaxis(g.c, k, 0)).reshape(v.size, -1).max(axis=1) for g in known]
                spectra.append((v.degrees(), np.max([p / max(p.max(), 1e-300) for p in parts], axis=0)))
            self._spectra = [type(v) for v in space], spectra
        out = {}
        for k, (axis, (rank, size)) in enumerate(zip(self.s.names, self._spectra[1])):
            if self.free[k]:
                order = max((a.full_orders(j)[k] for j in self.jets if j.field not in self.s.eigen), default=0)
                late = rank > compared[k]
                out[axis] = float(np.max(size[late] / rank[late].astype(float) ** order, initial=0.0))
        return out

    def rank_of_sources(self, axis: str, share: float) -> int:
        """The last function of a coordinate that the sources contain in a noticeable amount."""
        if self._spectra is None:
            return 0
        rank, size = self._spectra[1][self.s.names.index(axis)]
        return int(rank[size / np.maximum(rank, 1.0) ** self.eq.order > share].max(initial=0))

    def rows(
        self, a: SeriesAnsatz, c: np.ndarray, active: set[str], only_rest: bool = False
    ) -> tuple[sparse.csr_matrix | None, np.ndarray]:
        """Newton's equations: the sum of the squares of the rows is the mean square of the residual.

        With `only_rest` the matrix is left out, and the right-hand side is scaled as at the last call.
        """
        if self.linear and not self.s.eigen:  # the same matrix in every step
            if self._ready is None or self._ready[0] is not a or self._ready[1] != active:
                self._ready = a, active, *self._rows(a, np.zeros(a.n), set(self.s.fields)), None
                matrix, own = self._ready[2], np.zeros(a.n, dtype=bool)
                for f in active:
                    own[a.ranges[f]] = True
                self._ready = *self._ready[:4], sparse.csr_matrix(matrix @ sparse.diags(own.astype(float)))
            return self._ready[4], self._ready[3] - self._ready[2] @ c
        return self._rows(a, c, active, only_rest=only_rest)

    def _rows(
        self, a: SeriesAnsatz, c: np.ndarray, active: set[str], scaled: bool = True, only_rest: bool = False
    ) -> tuple[sparse.csr_matrix, np.ndarray]:
        s = self.s
        if self._layout is None or self._layout[0] is not a:
            space, compared, folds = self.spaces(a)
            self._layout = a, space, compared, self._known(space, folds)
        _, space, compared, known = self._layout
        tables, values = [], []
        for j in self.jets:
            if j.field in s.eigen:
                tables.append(None)
                values.append(s.eigenvalue)
                continue
            args, own = s.model.fields[j.field].domain_args, []
            for k, (axis, order) in enumerate(zip(s.names, a.full_orders(j))):
                family = a.families.get((j.field, axis))
                p = j.point[args.index(axis)] if axis in args else None
                if family is not None and p == s.symbols[k]:
                    own.append(family.table(space[k], order))
                    continue
                constant = np.zeros((space[k].size, family.count if family else 1))
                constant[0] = 1.0 if family is None else family.at(float(p), order)
                own.append(constant)
            tables.append(own)
            value = a.tensor(j.field, c)
            for k, t in enumerate(own):
                value = np.moveaxis(np.tensordot(t, value, axes=(1, k)), 0, k)
            values.append(Expansion(value, space))
        residual, *partials = self.compiled(known, values)
        jets = self.jets
        if self._mass is not None:  # the unknown itself in place of the equation
            jets, partials, residual = [self._mass], [1.0], 0.0
            own = []
            for k, axis in enumerate(s.names):
                family = a.families.get((self._mass.field, axis))
                flat = np.eye(space[k].size, 1)
                own.append(flat if family is None else family.table(space[k], 0))
            tables = [own]
        project = [v.orthonormal() for v in space]
        ranks = [v.degrees() for v in space]
        chosen = [np.flatnonzero(r <= top) for r, top in zip(ranks, compared)]
        project = [p[i] for p, i in zip(project, chosen)]
        shape = tuple(len(i) for i in chosen)
        share = np.zeros(shape)
        straight = [k for k, v in enumerate(space) if isinstance(v, Interval) and k != s.whole_axis]
        for k in straight if len(straight) > 1 else ():
            share = share + (ranks[k][chosen[k]] / max(compared[k], 1)).reshape([-1 if m == k else 1 for m in range(len(shape))])
        inside = np.flatnonzero(share.ravel() <= 1 + 1e-12)
        rhs = residual.c if isinstance(residual, Expansion) else Expansion.constant(float(residual), space).c
        for k, p in enumerate(project):
            rhs = np.moveaxis(np.tensordot(p, rhs, axes=(1, k)), 0, k)
        rhs = -rhs.ravel()[inside]
        if only_rest:
            return None, rhs / self._scale
        blocks, scale = [sparse.csr_matrix((len(inside), a.n))], 0.0
        times = [_Multiplier(v, p) for v, p in zip(space, project)]
        for j, own, g in zip(jets, tables, partials):
            if j.field not in active or own is None:
                continue
            size = g.largest() if isinstance(g, Expansion) else abs(float(g))
            scale += size / np.prod(s.half ** np.array(a.full_orders(j)))
            if size == 0:
                continue
            m = _matrix(g, own, times, inside, a.keep[j.field]).tocoo()
            r = a.ranges[j.field]
            blocks.append(sparse.csr_matrix((m.data, (m.row, m.col + r.start)), shape=(len(inside), a.n)))
        self._scale = scale = (scale or 1.0) if scaled else 1.0
        whole = sparse.csr_matrix(sum(blocks[1:], blocks[0]))
        # u(0) = u(L) holds by itself for waves of this length; what rounding leaves of such a row is no condition.
        size = np.asarray(abs(whole).max(axis=1).todense()).ravel()
        real = size > 1e-13 * max((abs(b).max() for b in blocks if b.nnz), default=0.0)
        return sparse.csr_matrix(sparse.diags(real.astype(float)) @ whole) / scale, rhs / scale

    def mass(self, a: SeriesAnsatz, field: str) -> sparse.csr_matrix:
        """The functions of an unknown themselves, written like the rows of this equation."""
        axes = self.s.space.field_axes(field)
        twin = copy(self)
        twin._mass = Jet(field, (0,) * len(axes), axes)
        return twin._rows(a, np.zeros(a.n), {field}, scaled=False)[0]

    def on(self, s: _Setup) -> Balance:
        """The same equation on another domain."""
        out = copy(self)
        out.s, out._ready, out._spectra, out._layout = s, None, None, None
        return out


class Mean:
    """A condition with an integral over the domain: one row, which says that the mean of the integrand vanishes."""

    def __init__(self, s: _Setup, eq) -> None:
        self.s, self.eq, self.pieces = s, eq, (None, [])

    def unseen(self, a: SeriesAnsatz) -> dict[str, float]:
        return {}

    def rank_of_sources(self, axis: str, share: float) -> int:
        return 0

    def rows(
        self, a: SeriesAnsatz, c: np.ndarray, active: set[str], only_rest: bool = False
    ) -> tuple[sparse.csr_matrix | None, np.ndarray]:
        if self.pieces[0] is not a:
            self.pieces = a, [b for b in _boundary(self.s, a.degree) if b.eq is self.eq]
        parts, none = [], Laurent(self.s, 0)
        for b in self.pieces[1]:
            main, _, rest = _condition_rows(b, a, none, c, np.zeros(0), fields=active)
            parts.append((b.project(main), b.project(rest)))
        rest = np.concatenate([v for _, v in parts])
        return None if only_rest else sparse.csr_matrix(np.vstack([m for m, _ in parts])), rest


def compare(s: _Setup, eq) -> Balance | Mean:
    return Mean(s, eq) if eq.spec.whole else Balance(s, eq)


class _Multiplier:
    """Products of the functions of one coordinate with those of a table, projected on the rows that are compared."""

    def __init__(self, space, project: np.ndarray) -> None:
        self.space, self.project = space, project
        self.to_z, self.back = space.to_z(), project @ space.from_z()

    def one(self, table: np.ndarray, a: int) -> np.ndarray:
        if a == 0:
            return self.project @ table
        shifted, top = self.to_z @ table, self.space.top
        out = np.zeros(shifted.shape, dtype=shifted.dtype)
        for place in np.flatnonzero(self.to_z[:, a]):
            step, factor = place - top, self.to_z[place, a]
            if step >= 0:
                out[step:] += factor * shifted[: len(out) - step]
            else:
                out[:step] += factor * shifted[-step:]
        return np.real(self.back @ out)

    def whole(self, table: np.ndarray, g: np.ndarray) -> np.ndarray:
        """The product with a function of this coordinate alone."""
        top = self.space.top
        z = np.pad(self.to_z @ g, top)  # powers of z from -2 top to 2 top
        factor = sla.toeplitz(z[2 * top :], z[2 * top :: -1])
        return np.real(self.back @ (factor @ (self.to_z @ table)))


def _kron(parts: Sequence[np.ndarray]) -> sparse.csr_matrix:
    out = sparse.csr_matrix(np.ones((1, 1)))
    for p in parts:
        size = np.abs(p).max(initial=0.0)
        out = sparse.kron(out, sparse.csr_matrix(np.where(np.abs(p) > 1e-17 * size, p, 0.0)), format="csr")
    return out


def _matrix(g, tables: list[np.ndarray], times: list[_Multiplier], inside: np.ndarray, keep: np.ndarray) -> sparse.csr_matrix:
    """The part of the equations that belongs to one derivative with the factor g, for the rows `inside` and columns `keep`."""
    if not isinstance(g, Expansion):
        return _kron([t.project @ v for t, v in zip(times, tables)])[inside][:, keep] * float(g)
    size = np.abs(g.c).max()
    terms = np.argwhere(np.abs(g.c) > 1e-15 * size)
    wide = [k for k, n in enumerate(g.c.shape) if n > 1]
    moving = [k for k in wide if len(np.unique(terms[:, k])) > 1 or terms[0, k] > 0]
    if len(moving) == 1:
        k = moving[0]
        line = g.c[tuple(slice(None) if m == k else 0 for m in range(g.c.ndim))]
        out = _kron([t.whole(v, line) if m == k else t.project @ v for m, (t, v) in enumerate(zip(times, tables))])
        return out[inside][:, keep]
    if len(terms) <= (FEW if np.prod([v.shape for v in tables], dtype=float) > 3e7 else 6):
        cache: dict[tuple[int, int], np.ndarray] = {}
        out = 0
        for i in map(tuple, terms):
            for k, a in enumerate(i):
                if (k, a) not in cache:
                    cache[k, a] = times[k].one(tables[k], a)
            out = out + _kron([cache[k, a] for k, a in enumerate(i)]) * g.c[i]
        return sparse.csr_matrix(out)[inside][:, keep]
    used = [np.unique(terms[:, k]) for k in range(g.c.ndim)]
    long = int(np.argmax([len(u) for u in used]))
    others = [k for k in range(g.c.ndim) if k != long]
    pairs = np.unique(terms[:, others], axis=0)
    if len(pairs) < 0.5 * len(used[long]):  # a wave of many terms in space that takes few in time: one product for each of these
        lines = [g.c[tuple(slice(None) if k == long else i[others.index(k)] for k in range(g.c.ndim))] for i in pairs]
        first = np.stack([times[long].whole(tables[long], line) for line in lines])
        cache = {(k, a): times[k].one(tables[k], a) for m, k in enumerate(others) for a in np.unique(pairs[:, m])}
        rest = np.stack([reduce(np.multiply.outer, [cache[k, a] for k, a in zip(others, i)]) for i in pairs])
        out = np.tensordot(first, rest, axes=(0, 0))  # rows and columns of the long coordinate, then of the others
        place = [2 * [long, *others].index(k) for k in range(g.c.ndim)]
        rows = int(np.prod([out.shape[p] for p in place]))
        return sparse.csr_matrix(out.transpose([*place, *(p + 1 for p in place)]).reshape(rows, -1)[np.ix_(inside, keep)])
    out = g.c
    for k in range(g.c.ndim):  # always the first remaining index of g; rows and columns gather at the end
        used = np.unique(terms[:, k])
        stack = np.stack([times[k].one(tables[k], a) for a in used])
        out = np.tensordot(out[used], stack, axes=(0, 0))
    dims = g.c.ndim
    order = [*range(0, 2 * dims, 2), *range(1, 2 * dims, 2)]
    rows = int(np.prod(out.shape[::2]))
    return sparse.csr_matrix(out.transpose(order).reshape(rows, -1)[np.ix_(inside, keep)])


def _continued(f, s: _Setup, signs: list):
    """A known function with its odd or even continuation beyond the ends of the coordinates that need one."""
    if not any(signs):
        return lambda *x: f(*(np.where(np.isfinite(v), v, 0.0) for v in x))

    def of(*x):
        x, factor = list(x), 1.0
        for k, sign in enumerate(signs):
            if sign is None:
                continue
            lo, length = s.lo[k], s.hi[k] - s.lo[k]
            t = np.mod((x[k] - lo) / length, 4.0)
            part = np.minimum(t.astype(int), 3)
            x[k] = lo + length * np.choose(part, [t, 2 - t, t - 2, 4 - t])
            factor = factor * np.choose(part, [1.0, sign[1], sign[0] * sign[1], sign[0]])
        return factor * f(*x)

    return of


def _some(s: _Setup, n: int = 7) -> np.ndarray:
    return s.lo + (s.hi - s.lo) * (0.03 + 0.94 * np.random.default_rng(3).random((n, len(s.names))))


def _numbers(s: _Setup, e: sp.Expr, x: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        out = lambdify(s.symbols, e, modules=["numpy", "scipy"])(*x.T)
    return np.broadcast_to(np.asarray(out, dtype=float), (len(x),))


def _repeats(s: _Setup, e: sp.Expr, k: int, period: float) -> bool:
    """Whether a known function has a period; for the length of the domain, whether both ends agree."""
    if s.symbols[k] not in e.free_symbols:
        return True
    x = _some(s)
    whole = abs(period - (s.hi[k] - s.lo[k])) < 1e-9 * period
    if whole:
        x = np.repeat(x, 3, axis=0)
        e = [sp.diff(e, s.symbols[k], n) if not e.has(sp.Piecewise, sp.Abs, sp.Max, sp.Min, sp.sign) else e for n in range(3)]
        ends = x.copy(), x.copy()
        ends[0][:, k], ends[1][:, k] = s.lo[k], s.hi[k]
        pairs = [(_numbers(s, d, ends[0]), _numbers(s, d, ends[1]), _numbers(s, d, x)) for d in e]
    else:
        moved = x.copy()
        moved[:, k] += period
        a = _numbers(s, e, x)
        pairs = [(a, _numbers(s, e, moved), a)]
    for a, b, inner in pairs:
        size = max(np.abs(np.concatenate([a, b, inner])).max(), 1e-300)
        if not np.all(np.isfinite(a) & np.isfinite(b)) or np.max(np.abs(a - b)) > 1e-9 * size:
            return False
    return True


def _symmetry(s: _Setup, e: sp.Expr, k: int) -> tuple[int, int] | None:
    """Whether a known function is even (1) or odd (-1) about both ends of a coordinate."""
    if s.symbols[k] not in e.free_symbols:
        return 1, 1
    x, out = _some(s), []
    a = _numbers(s, e, x)
    for end in (s.lo[k], s.hi[k]):
        mirrored = x.copy()
        mirrored[:, k] = 2 * end - x[:, k]
        b = _numbers(s, e, mirrored)
        size = np.abs(a).max()
        same = [v for v in (1, -1) if np.all(np.isfinite(b)) and np.max(np.abs(a - v * b)) <= 1e-9 * size]
        if not same:
            return None
        out.append(same[0])
    return out[0], out[1]


# ---------------------------------------------------------------------------------- solving


def groups(scaled: sparse.csr_matrix) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rows and columns of the parts of a matrix that have nothing to do with each other."""
    m = pattern = scaled.copy()
    tall = np.asarray(abs(pattern).max(axis=1).todense()).ravel()
    row = np.repeat(np.arange(m.shape[0]), np.diff(pattern.indptr))
    pattern.data = (np.abs(pattern.data) > 1e-15 * np.maximum(tall[row], 1e-300)).astype(float)
    pattern.eliminate_zeros()
    graph = sparse.bmat([[None, pattern], [pattern.T, None]], format="csr")
    count, label = connected_components(graph, directed=False)
    rows, columns = label[: m.shape[0]], label[m.shape[0] :]
    order_r, order_c = np.argsort(rows, kind="stable"), np.argsort(columns, kind="stable")
    ends_r = np.searchsorted(rows[order_r], np.arange(count + 1))
    ends_c = np.searchsorted(columns[order_c], np.arange(count + 1))
    both = ((order_r[ends_r[k] : ends_r[k + 1]], order_c[ends_c[k] : ends_c[k + 1]]) for k in range(count))
    return [(r, c) for r, c in both if len(c)]


class LeastSquares:
    """The smallest minimiser of |matrix x - rhs|, one independent group of unknowns after another.

    The factors are kept, since a nearby problem can be solved with them as well.
    """

    def __init__(self, matrix: sparse.csr_matrix, most: int = MAX_COUPLED) -> None:
        m = matrix.tocsr()
        peak = np.sqrt(np.asarray(m.multiply(m).sum(axis=0))).ravel()
        self.size = np.where(peak > 0, peak, 1.0)
        self.scaled = sparse.csr_matrix(m @ sparse.diags(1.0 / self.size))
        self.missing, self.parts = 0, []
        for rows, columns in groups(self.scaled):
            if not len(rows):
                self.missing += len(columns)
            elif len(columns) > most:
                raise TooMany("too many coefficients depend on each other")
            else:
                self.parts.append([rows, columns, None])

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """A precise solution, by orthogonal factorisations."""
        out = np.zeros(len(self.size))
        for part in self.parts:
            rows, columns, _ = part
            dense, n = self.scaled[rows][:, columns].toarray(), len(columns)
            if len(rows) >= n:
                upper = sla.qr(np.column_stack([dense, rhs[rows]]), mode="r", check_finite=False)[0][: n + 1]
                diagonal = np.abs(np.diag(upper[:n, :n]))
                if diagonal.min() > 1e-11 * diagonal.max():
                    out[columns] = sla.solve_triangular(upper[:n, :n], upper[:n, -1], check_finite=False)
                    part[2] = upper[:n, :n]
                    continue
                dense, right = upper[:, :-1], upper[:, -1]
            else:
                right = rhs[rows]
            out[columns], rank = _least_squares(dense, right)
            self.missing += n - rank
        return out / self.size

    @property
    def reusable(self) -> bool:
        return all(upper is not None for _, _, upper in self.parts)

    def again(self, rhs: np.ndarray) -> np.ndarray:
        """A solution for another right-hand side from the known factors, good enough for a correction."""
        out, right = np.zeros(len(self.size)), self.scaled.T @ rhs
        for _, columns, upper in self.parts:
            half = sla.solve_triangular(upper, right[columns], trans="T", check_finite=False)
            out[columns] = sla.solve_triangular(upper, half, check_finite=False)
        return out / self.size

    def shaken(self, scale: float) -> np.ndarray:
        """What rounding errors of this size in the equations do to the coefficients, for one random example."""
        out, chance = np.zeros(len(self.size)), np.random.default_rng(0)
        for _, columns, upper in self.parts:
            if upper is not None:
                out[columns] = sla.solve_triangular(upper, scale * chance.standard_normal(len(columns)), check_finite=False)
        return out / self.size


def start_values(a: SeriesAnsatz, cfg: TaylorConfig) -> np.ndarray:
    """The given start values, or the guess, as series."""
    c, s = np.zeros(a.n), a.s
    for name in s.fields:
        start = s.model.fields[name].start
        expr = sp.sympify(cfg.guess if start is None else start)
        if expr == 0:
            continue
        own = [a.families.get((name, k)) for k in s.names]
        space = [Point() if f is None else Interval(*span(s, k), f.reach()) for k, f in enumerate(own)]
        value = Expansion.of(lambdify(s.symbols, expr, modules=["numpy", "scipy"]), space).c
        for k, f in enumerate(own):
            if f is not None:
                table = f.table(space[k], 0)
                value = np.moveaxis(np.tensordot(np.linalg.pinv(table, rcond=1e-10), value, axes=(1, k)), 0, k)
        c[a.ranges[name]] = value.ravel()[a.keep[name]]
    return c


@limited
def fit(s: _Setup, balances: list, a: SeriesAnsatz, cfg: TaylorConfig, c: np.ndarray, deadline: float, more=()) -> SeriesFit:
    """Coefficients for one choice of functions. `more` holds additional linear equations: (matrix, right-hand side)."""
    missing = iterations = coupled = 0
    loose = np.zeros(a.n)
    for block in s.blocks:
        own = [b for b in balances if any(b.eq is e for e in (*block.interior, *block.conditions))]
        linear = all(block.is_linear(b.eq) for b in own)
        columns = np.concatenate([a.members(f) for f in s.fields if f in block.fields])
        misfit, step, shorter, last, solver, slow, largest = None, np.zeros(a.n), 0, np.inf, None, False, 0.0
        for iteration in range(1, 42):
            tick()
            if iteration == 41:
                raise SolveFailure("the Newton iteration for the coefficients did not converge")
            keep = solver is not None and solver.reusable and not slow
            try:
                parts = [b.rows(a, c, block.fields, only_rest=keep) for b in own]
            except NotApplicable:  # outside the range of a function such as log
                if misfit is None or shorter >= 8:
                    raise
                shorter, c = shorter + 1, c - step / 2 ** (shorter + 1)
                continue
            parts += [(m, v - m @ c) for m, v in more]
            rhs = np.concatenate([v for _, v in parts])
            now = float(np.linalg.norm(rhs))
            if misfit is not None and not now < 1.5 * misfit and shorter < 6 and last > 1e-9:
                shorter, c = shorter + 1, c - step / 2 ** (shorter + 1)
                continue
            misfit, shorter, largest = now, 0, max(largest, now)
            if keep:
                solution = solver.again(rhs)
            else:
                solver = None  # frees the memory of the last factors
                solver = LeastSquares(sparse.csr_matrix(sparse.vstack([m for m, _ in parts]))[:, columns], s.most or MAX_COUPLED)
                solution = solver.solve(rhs)
            step = np.zeros(a.n)
            step[columns] = solution
            c = c + step
            if linear:
                break
            if not np.all(np.isfinite(c)) or np.abs(c).max() > 1e12 * max(1.0, abs(cfg.guess)):
                raise SolveFailure("the Newton iteration for the coefficients diverged")
            change = max(np.abs(step[a.ranges[f]]).sum() / max(np.abs(c[a.ranges[f]]).sum(), 1e-300) for f in block.fields)
            if change < max(1e-11, 1e-3 * cfg.tol) or change < 1e-6 and change > 0.3 * last:
                break
            slow, last = change > 0.1 * last or change > 0.03, change
        coupled = max([coupled, *(len(columns) for _, columns, _ in solver.parts)])
        loose[columns] = solver.shaken(np.finfo(float).eps * max(largest, float(np.linalg.norm(solver.size * c[columns]))))
        missing, iterations = missing + solver.missing, max(iterations, iteration)
    out = SeriesFit(a, Laurent(s, 0), c, np.zeros(0), 0.0, 0.0, a.n, missing, iterations, "series")
    out.coupled, out.loose = coupled, loose
    for b in _checked(s, max(a.degree // 2, 6)) if s.conditions else ():
        _, _, f = _condition_rows(b, a, out.extra, c, out.q)
        out.breaks(b, float(np.max(np.abs(b.project(f) if b.eq.spec.whole else f), initial=0.0)))
    return out


def grown(size: int, dims: int) -> int:
    return int(np.ceil(size * (1.7 if dims == 1 else 1.5 if dims == 2 else 1.35))) + 1


def refine(s: _Setup, make, sizes: dict[str, int], cfg: TaylorConfig, deadline: float, impatient: bool = False):
    """Raise the number of functions where the last coefficients are still large, until two results agree.

    `make(sizes)` returns the families (see `basis_choice.Maker`). The result is (error, fit, errors) of the best
    attempt, and whether the solution is unique. With `cfg.degree` there are three attempts, the
    last with that number everywhere.
    `impatient` gives up when expensive attempts bring little, since there is another way.
    """
    balances = [compare(s, e) for e in (*s.interior, *s.conditions)]
    previous = old = best = None
    failure, history, unique, dims, spent = None, [], True, len(s.names), 0.0
    last, halved, earlier, kept = {}, 0, {}, False
    fine, changes = [], []  # how fine every attempt was, by the coordinate that grew most, and how much it changed
    steps: dict[str, tuple[dict, float]] = {}  # the last change with more functions, and the last coefficients before
    own: dict[str, float] = {}  # the last coefficients of every coordinate
    waiting: list[str] = []  # coordinates that did not grow, although most of the error may come from them
    turns = 1 + len(sizes)  # attempts without progress before it ends; the coordinates may grow in turn
    while True:
        a = SeriesAnsatz(s, make(sizes))
        began = clock.monotonic()
        if a.n > MAX_TOTAL or best is not None and too_long(spent, deadline):
            break
        note(degree=a.degree)
        try:
            c = start_values(a, cfg) if previous is None else a.carry(previous.ansatz, previous.c)
            now = fit(s, balances, a, cfg, c, deadline)
        except TooMany as exc:  # the last step was too large; try one half as long
            failure = exc
            half = {k: (v + last.get(k, v)) // 2 for k, v in sizes.items()}
            if cfg.degree or previous is None or half == last or halved > 2:
                break
            sizes, halved = half, halved + 1
            continue
        except SolveFailure as exc:
            failure = exc
            if best is not None or isinstance(exc, Stopped) or len(history) > (0 if cfg.degree else 5):
                break
            history.append(np.inf)
            sizes = make.then({k: grown(v, dims) for k, v in sizes.items()})
            continue
        spent = 3.0 * (clock.monotonic() - began)
        now.before = previous
        if previous is None:
            unique = not now.nullity
        values, tails, before = now.at_probes(), a.tails(now.c), own
        own, tails = tails, a.ends(now.c)
        unseen = [b.unseen(a) for b in balances]
        hidden = max((v for u in unseen for v in u.values()), default=0.0)
        tails = {k: max([v, *(u.get(k, 0.0) for u in unseen)]) for k, v in tails.items()}
        fine.append(fine[-1] * max(1.001, *(v / last[k] for k, v in sizes.items())) if fine else 1.0)
        if old is not None:
            changes.append(relative_change(old, values))
            gaps = now.violated(sizes_of(values))
            # Both results share the error of a coordinate that has as many functions as before. Its last coefficients
            # show it, and the last step in which it had more shows how large an error belongs to such coefficients.
            steps |= {k: (changes[-1], max(before[k], 1e-300)) for k, v in sizes.items() if last.get(k) != v}
            ends, same, shared = a.tails(now.c, 1.0), [k for k, v in sizes.items() if last.get(k) == v], {}
            for k in same:
                change, coefficient = steps.get(k, ({}, 1.0))
                shared[k] = {n: max(ends[k], change.get(n, 0.0) * min(own[k] / coefficient, 1.0)) for n in values}
            loose = now.rounding(values)  # it is the same in all results, so that no change between them shows it
            errors = {
                n: max(v, gaps[n], hidden, loose[n], *(e[n] for e in shared.values()))
                for n, v in projected(fine, changes).items()
            }
            if best is not None:
                best = reconsidered(best, values)
            worst = max(errors.values())
            history.append(worst)
            asked = bool(make.fixed) and make.finished(sizes)  # a number that the user has fixed is kept, whatever it gives
            if best is None or cfg.degree or asked and not kept or worst < best[0]:
                best, kept = (worst, now, errors), asked
            note(error=best[0])
            if make.finished(sizes) and (worst <= cfg.tol or cfg.degree):
                break
            if impatient and now.coupled > 800 and spent > min(0.1 * cfg.max_seconds, 60.0) and worst > 0.3 * max(history[-3:]):
                break
            # A wave that is not resolved yet shows no progress at all, but its last coefficients are large. The step
            # that resolves it changes the solution a lot, so both results that are compared must look settled.
            settled = worst < 1e-3 or len(history) >= 8 and max(*tails.values(), *earlier.values()) < 0.01
            if len(history) >= 5 and settled and min(history[-turns:]) > 0.8 * min(history[:-turns]):
                break
            waiting = [k for k, e in shared.items() if max(e.values()) > max(0.3 * worst, 0.1 * cfg.tol) and k not in make.fixed]
        previous, old, last, earlier = now, values, sizes, tails
        ranks = {k: max((b.rank_of_sources(k, 0.1 * cfg.tol) for b in balances), default=0) for k in sizes}
        free = {k: v for k, v in tails.items() if k in sizes and k not in make.fixed} or tails
        growing = [k for k, v in free.items() if k in sizes and v > max(0.1 * cfg.tol, 0.02 * max(free.values()))]
        growing = [*growing, *(k for k in waiting if k not in growing)] or [max(sizes, key=lambda k: free.get(k, -1.0))]
        new = make.then({k: max(grown(v, dims), min(ranks[k], 4 * v)) if k in growing else v for k, v in sizes.items()})
        if new == sizes:  # the user has fixed all of them
            break
        sizes = new
    if best is None:
        raise SolveFailure(f"No solution was found in these series: {failure or 'too many functions are needed'}")
    return best, unique
