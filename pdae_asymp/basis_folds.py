"""Series that are smooth in space at an axis or a pole, where the coordinates are not.

(r, phi) and (-r, phi + pi) are the same point. A function of the place therefore has only such products of functions of r
and phi that do not change under this map: even powers of r with even waves, odd ones with odd waves. The radius then runs
from -R to R, and the axis is a point like any other. The map of a coordinate system shows which such reflections it has
(see `systems.CoordinateSystem.folds`). The series themselves are those that the user chose; only products that no
smooth function contains are left out.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .lambdas import lambdify
from .systems import CoordinateSystem, Fold


class Folds:
    """The reflections that the chosen series can use, and the sign that every unknown gets from each."""

    def __init__(self, folds: list[Fold], names: tuple[str, ...], signs: list[dict[str, int]]) -> None:
        self.folds, self.names, self.signs = folds, names, signs

    def allowed(self, field: str, families: dict[str, object], shape: tuple[int, ...], axes: list[str]) -> np.ndarray:
        """Which products of functions an unknown may contain."""
        out = np.ones(shape, dtype=bool)
        for fold, sign in zip(self.folds, self.signs):
            total = np.full(shape, sign[field])
            for k, axis in enumerate(axes):
                if axis in self.names and families.get(axis) is not None:
                    i = self.names.index(axis)
                    turn = _turns(families[axis], fold.slope[i], fold.shift[i])
                    total = total * turn.reshape([-1 if m == k else 1 for m in range(len(shape))])
            out &= total > 0
        return out


def _turns(family, slope: int, shift: float) -> np.ndarray | None:
    """1 or -1 for every function that a map of the coordinate leaves as it is or turns around; None if one does neither."""
    if slope == 1 and shift == 0:
        return np.ones(family.count, dtype=int)
    x = family.lo + family.length * np.array([0.123, 0.2718, 0.3391, 0.457, 0.55, 0.68])
    a, b = family.values(x), family.values(slope * x + shift)
    sign = np.where(np.sum(a * b, axis=0) >= 0, 1, -1)
    return sign if np.allclose(a, sign * b, rtol=0, atol=1e-7) else None


def _consistent(s, fold: Fold, system: CoordinateSystem, sign: dict[str, int], equations: list) -> bool:
    """Whether every equation keeps its meaning if the unknowns get these signs and the coordinates are mapped."""
    rng = np.random.default_rng(11)
    q = {n: s.lo[k] + (s.hi[k] - s.lo[k]) * rng.random(6) for k, n in enumerate(s.names)}
    p = dict(q)
    for i, n in enumerate(system.names):
        if n in p:
            p[n] = fold.slope[i] * q[n] + fold.shift[i]
    for f, jets in equations:
        values, mapped = [], []
        for jet in jets:
            v = rng.normal(size=6)
            turn = sign.get(jet.field, 1)
            for axis, order in zip(s.model.fields[jet.field].domain_args, jet.orders):
                if axis in system.names and order % 2:
                    turn *= fold.slope[system.names.index(axis)]
            values.append(v)
            mapped.append(turn * v)
        with np.errstate(all="ignore"):
            a = np.broadcast_to(np.asarray(f(*(q[n] for n in s.names), *values), dtype=float), (6,))
            b = np.broadcast_to(np.asarray(f(*(p[n] for n in s.names), *mapped), dtype=float), (6,))
        size = np.max(np.abs(a))
        if not np.all(np.isfinite(b)) or min(np.max(np.abs(a - b)), np.max(np.abs(a + b))) > 1e-9 * size:
            return False
    return True


def find_folds(s, make, sizes: dict[str, int]) -> None:
    """Give the setup `s` the reflections that suit its equations and series, and the wider range of the coordinates."""
    system: CoordinateSystem | None = s.model.metadata.get("system")
    if system is None or not system.folds or s.geometry:
        return
    known = s.model.metadata.get("directions", {})
    chosen, signs, cover = [], [], {}
    for fold in system.folds:
        ends = {}  # the coordinates that are reflected about one of their ends
        for i, n in enumerate(system.names):
            if fold.slope[i] == -1 and n in s.names:
                k = s.names.index(n)
                about = 0.5 * fold.shift[i]
                if abs(about - s.lo[k]) < 1e-12 * s.half[k]:
                    ends[n] = (2 * float(s.lo[k]) - float(s.hi[k]), float(s.hi[k]))
                elif abs(about - s.hi[k]) < 1e-12 * s.half[k]:
                    ends[n] = (float(s.lo[k]), 2 * float(s.hi[k]) - float(s.lo[k]))
        ends = {n: v for n, v in ends.items() if n not in system.periodic}
        pinned = {n for e in s.conditions for n, v in e.row.fixed.items() if n in ends for w in v
                  if abs(float(w) - 0.5 * fold.shift[system.names.index(n)]) < 1e-9}  # fmt: skip
        if not ends or pinned:
            continue  # what the user prescribes on an axis need not be smooth there
        now = cover | {n: cover.get(n, v) for n, v in ends.items()}
        before, s.cover = s.cover, now
        families = make(sizes)
        s.cover = before
        moves = {n: (fold.slope[i], fold.shift[i]) for i, n in enumerate(system.names)}
        if any(_turns(f, *moves[n]) is None for (_, n), f in families.items() if n in moves):
            continue
        moved = {n for n, v in moves.items() if v != (1, 0.0)}
        equations = []
        for e in (*s.interior, *s.conditions):
            if not moved & set(e.row.fixed):
                jets = list(e.jets)
                f = lambdify([*s.symbols, *jets], e.row.expr, modules=["numpy", "scipy"])
                equations.append((f, list(e.jets.values())))
        hint = {f: int(np.prod([fold.turns[i] for i in known[f]])) for f in s.fields if f in known}
        open_ = [f for f in s.fields if f not in hint]
        if len(open_) > 10:
            continue
        tried = ({**hint, **dict(zip(open_, v))} for v in product((1, -1), repeat=len(open_)))
        found = [v for v in tried if _consistent(s, fold, system, v, equations)]
        if len(found) == 1:
            chosen.append(fold)
            signs.append(found[0])
            cover = now
    if chosen:
        s.cover, s.folded = cover, Folds(chosen, system.names, signs)
