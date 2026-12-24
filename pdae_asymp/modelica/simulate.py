"""Solve a flat model: a Taylor series for every variable, with a new expansion in time where the old one ends."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import math
import time as clock
from typing import Any

import numpy as np

from . import graph as g
from .flatten import Equation, Flat
from .graph import ModelError, Node, NotDetermined, Var
from .initial import Initial, default
from .kernel import Kernel
from .program import CONDITIONS, LT, NE, Group, Program, gradient, groups_of, nominal
from .reduce import System, Uses, reduce_model, discrete


class NoSolution(ModelError):
    """The equations have no solution at some moment, or none was found."""


class AssertionFailed(NoSolution):
    """A condition that the model states with `assert` does not hold."""


class NoStart(NoSolution):
    """The equations for the initial values have no solution with the start values that were chosen."""


@dataclass
class Result:
    """Polynomials for all variables on consecutive intervals of time."""

    system: System
    names: dict[str, Any]
    begin: np.ndarray
    length: np.ndarray
    origin: np.ndarray  # the moments about which the series are expanded
    coefficients: np.ndarray  # step, variable, order
    column: dict[int, int]
    final: dict[int, float]
    end: float
    events: list[float] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    times: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    stopped: str = ""
    method: str = ""

    def _step(self, t: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(self.begin, t, side="right") - 1, 0, len(self.begin) - 1)

    def _of(self, x: Any, t: np.ndarray) -> np.ndarray:
        if not isinstance(x, Node):
            return np.full(t.shape, float(g.rank(x)) if not isinstance(x, str) else np.nan)
        if x.op == "neg":
            return -self._of(x.args[0], t)
        order = 0
        if x.op == "der":
            order, x = x.extra or 1, x.args[0]
        k = self.column.get(x.id)
        if k is None:
            return np.full(t.shape, self.final.get(x.id, np.nan) if not order else 0.0)
        i = self._step(t)
        c = self.coefficients[i, k]
        for _ in range(order):
            c = c[..., 1:] * np.arange(1, c.shape[-1])
        s = t - self.origin[i]
        out = c[..., -1].copy()
        for j in range(c.shape[-1] - 2, -1, -1):
            out = out * s + c[..., j]
        if not order and self.events and self.events[-1] == self.end:  # no series follows the last event
            out = np.where(t >= self.end, self.final[x.id], out)
        return out

    def __call__(self, name: str, t: Any) -> np.ndarray:
        """Values of a variable. At an event the value after it counts."""
        if name not in self.names:
            raise KeyError(f"{name!r} is no variable of the model.")
        x = np.asarray(t, dtype=float)
        if x.size and (x.min() < self.begin[0] - 1e-12 or x.max() > self.end * (1 + 1e-12) + 1e-12):
            raise ValueError(f"The time must lie between {self.begin[0]:g} and {self.end:g}.")
        return self._of(self.names[name], x) if name != "time" else x

    def at_end(self, name: str) -> float:
        return float(self(name, np.array([self.end]))[0])


class Simulation:
    def __init__(self, flat: Flat, order: int = 14, joint: bool = False) -> None:
        begin = clock.perf_counter()
        self.flat = flat
        self.order = order
        self.system = system = reduce_model(flat)
        self.warnings = [*flat.warnings, *system.warnings]
        self.program = p = Program(system, order)
        tops = system.unknowns
        dependent = [Group([v], [Equation(v, x, at)], discrete=True) for v, x, at in system.dependent]
        self.run_plan = p.plan([*dependent, *self._groups()])
        p.constrain(system.remaining, system.states)
        unknown = [*tops, *(v for v, _, _ in system.discrete)]
        equations = [*system.equations, *(Equation(v, x, at) for v, x, at in system.discrete)]
        alone = set(range(len(tops), len(unknown)))
        self.event_groups = groups_of(unknown, equations, list(range(len(unknown))), alone) if unknown else []
        self.event_plan = p.plan([*dependent, *self.event_groups], False)
        self._conditions()
        self.initial = Initial(p)
        self.warnings += self.initial.warnings
        self.initial_plan = p.plan(self.initial.groups, False)
        self.joint = self._joint_plan() if joint else None
        self._samples()
        self.momentary = np.array(p.watch(self.run_plan, self.event_plan, self.check_plan), dtype=int)
        self.kernel = Kernel(p, order)
        states = system.states
        following = {c[k].id: c[k + 1] for c in system.chains for k in range(len(c) - 1)}
        self.kernel.chain(
            [p.slots[v.id] for v in states], [p.slots[following[v.id].id] for v in states], [self._scale(v) for v in states]
        )
        slots = {p.slots[v.id]: 1e-3 * nominal(v) for v in tops if not p.static[p.slots[v.id]]}
        for s in p.compared:
            slots.setdefault(s, 1e-12)
        self.kernel.watch(list(slots), list(slots.values()), 1e-8)
        self.relation = np.full(len(p.quiet) + 1, -1)
        for i, (o, y) in enumerate(zip(p.op, p.y)):
            if LT <= o <= NE and y >= 0:
                self.relation[y] = i
        pre = list(p.pre.values())
        self.pre = np.array([a for a, _ in pre], dtype=np.int32), np.array([b for _, b in pre], dtype=np.int32)
        self.preparation = clock.perf_counter() - begin

    def _groups(self) -> list[Group]:
        """What is computed in each step: the equations, and the discrete variables that change between events, such as an
        Integer that a function returns for the state of a gas."""
        system = self.system
        tops = system.unknowns
        groups = [Group([tops[j] for j in b.unknowns], [system.equations[i] for i in b.equations]) for b in system.blocks]
        flowing = _flowing(system)
        if not flowing:
            return groups
        unknown = [*tops, *(v for v, _, _ in flowing)]
        equations = [*system.equations, *(Equation(v, x, at) for v, x, at in flowing)]
        joined = groups_of(unknown, equations, list(range(len(unknown))), set(range(len(tops), len(unknown))))
        if not any(x.inner for x in joined):
            return joined
        names = ", ".join(sorted(v.name for v, _, _ in flowing)[:3])
        self.warnings.append(f"{names}: computed at events only; the equations and these discrete variables need each other.")
        return groups

    @staticmethod
    def _scale(v: Var) -> float:
        return nominal(v) * 1e-3

    def _conditions(self) -> None:
        """Slots of assertions, reinit(...) and terminate(...), computed at each event."""
        p, s = self.program, self.system
        rows = [[p.slot(r.active), p.slots[r.var.id], p.slot(r.value)] for r in s.reinits]
        # What a when clause does holds for one round of an event only, so it is noted like the new value of a state.
        self.noted: list[int] = []
        moment = Uses(lambda n: n.op in ("edge", "initial", "sample"))

        def slot_of(active: Any) -> int:
            if not moment(active):
                return p.slot(active)
            self.noted.append(p.input(False))
            rows.append([p.slot(active), self.noted[-1], p.slot(1.0)])
            return self.noted[-1]

        self.stops = [(slot_of(a), m) for a, m in s.stops]
        self.check_slots = [
            (slot_of(g.and_(c.guard, g.not_(c.test))), p.slot(False), c)
            if moment(c.guard)
            else (p.slot(c.guard), p.slot(c.test), c)
            for c in s.checks
        ]
        self.reinits = np.array(rows, dtype=np.int32).reshape(-1, 3)
        plan = p.plans[self.event_plan]
        seen = set()
        for step in plan.steps:
            if step[0] == 0:
                seen.update(step[1])
            elif step[0] == 2:
                seen.update(p.blocks[step[1]].ops0)
        roots = [*self.reinits[:, 0].tolist(), *self.reinits[:, 2].tolist(), *(a for a, _ in self.stops)]
        ops = p.schedule(roots, seen)
        if ops:
            plan.steps.append((0, ops, []))
        messages = [m for _, m in self.stops if isinstance(m, Node)] + [
            c.message for c in s.checks if isinstance(c.message, Node)
        ]
        self.messages = {m.id: p.slot(m) for m in messages}
        plan = p.plans[p.plan([], False)]
        self.check_plan = len(p.plans) - 1
        ops = p.schedule([x for a, b, _ in self.check_slots for x in (a, b)] + list(self.messages.values()), seen)
        if ops:
            plan.steps.append((0, ops, []))
        self.check_conditions = np.array(sorted({p.y[i] for i in ops if p.op[i] in CONDITIONS and p.y[i] >= 0}), dtype=int)

    def _samples(self) -> None:
        p = self.program
        self.sampled: list[tuple[int, float, float]] = []
        self.sample_slots = [(slot, p.slot(n.args[0]), p.slot(n.args[1])) for slot, n in p.samples]
        ops = p.schedule([s for _, a, b in self.sample_slots for s in (a, b)], set())
        self.sample_plan = p.plan([], False)
        if ops:
            p.plans[self.sample_plan].steps.append((0, ops, []))

    # ------------------------------------------------------------------------------------------ initial values

    def _set_starts(self) -> None:
        k, p = self.kernel, self.program
        for v in self.initial.unknown:
            value = self.initial.start_of(v)
            if isinstance(value, Node):
                value = v.start if v.start is not None and not isinstance(v.start, Node) else default(v)
            k.c[p.slots[v.id], 0] = p.encode(value)

    def initialise(self, t: float) -> None:
        k, p = self.kernel, self.program
        k.c[:, 1:] = 0.0
        k.c[p.clock, 0] = t
        k.c[p.clock, 1:2] = 1.0
        k.mode[:] = np.nan  # nothing is known of a condition before it is computed
        self._set_starts()
        k.c[p.initial, 0] = 1.0
        k.live(True)
        if self.joint is None:
            try:
                self.solve(self.initial_plan, t)
            except NoSolution as e:
                raise NoStart(*e.args) from None
        else:
            self._solve_jointly(t)
        for e in self.initial.extra:
            self._confirm(e, t)
        k.hint[:] = k.mode
        k.forget()
        # The values of the conditions follow from the plan for events, which also starts the discrete part.
        # Those values before the event that the initial equations contain are known; the others equal the present ones.
        known = [p.slots[v.id] for v in self.initial.previous.values()]
        same = ~np.isin(self.pre[0], known)
        k.c[self.pre[0][same], 0] = k.c[self.pre[1][same], 0]
        self.event(t, True)
        k.c[p.initial, 0] = 0.0
        # A quantity often comes to rest at the very limit that an assertion states; rounding is no violation.
        for r in self.check_conditions[np.array(p.quiet)[self.check_conditions] == 1]:
            if (i := self.relation[r]) >= 0 and p.b[i] >= 0:
                size = max(min(abs(k.c[p.a[i], 0]), abs(k.c[p.b[i], 0])), p.noise[r] * 1e15)  # both are the same at the limit
                k.noise[r] = max(k.noise[r], 1e-9 * size) if math.isfinite(size) else k.noise[r]

    def _joint_plan(self) -> tuple:
        p = self.program
        steps, unknown, equations = self.initial.joint()
        numbers = {v.id: k for k, v in enumerate(unknown)}
        uses = Uses(lambda n: 1 << numbers[n.id] if n.op == "var" and n.id in numbers else 0)
        f, rows, cols, entries = [], [], [], []
        for i, e in enumerate(equations):
            r = g.sub(e.left, e.right)
            f.append(p.slot(r))
            for k, d in gradient(r, uses).items():
                rows.append(i)
                cols.append(k)
                entries.append(p.slot(d))
        first = p.plan(steps, False)
        second = p.plan([], False)
        ops = p.schedule([*f, *entries], set())
        if ops:
            p.plans[second].steps.append((0, ops, []))
        scale = np.array([nominal(v) for v in unknown])
        kept = np.array([p.slots[x.unknown[0].id] for x in steps], dtype=np.int32)
        u = np.array([p.slots[v.id] for v in unknown], dtype=np.int32)
        return first, second, u, scale, np.array(f, dtype=np.int32), np.array(rows), np.array(cols), np.array(entries), kept

    def _solve_jointly(self, t: float) -> None:
        """All initial equations at once by least squares, for conditions that are redundant or leave something open; what
        is open stays as close as possible to the start values."""
        from scipy.sparse import bmat, csr_matrix, identity
        from scipy.sparse.linalg import splu

        k = self.kernel
        first, second, u, scale, f, rows, cols, entries, kept = self.joint  # type: ignore[misc]
        n, m = len(u), len(f)
        x = k.c[u, 0].copy()

        def at(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            k.c[u, 0] = x
            k.values(second)
            return k.c[f, 0].copy(), k.c[entries, 0] * scale[cols]

        with np.errstate(all="ignore"):
            for _ in range(40):
                before = k.c[kept, 0].copy()
                k.values(first)
                r, a = at(x)
                damped, done = False, False
                for _ in range(100):
                    size = np.zeros(m)
                    np.maximum.at(size, rows, np.where(np.isfinite(a), np.abs(a), 0.0))
                    weight = 1.0 / np.maximum(size, 1e-30)
                    good = np.isfinite(r)
                    good[rows[~np.isfinite(a)]] = False
                    norm = float(np.linalg.norm((r * weight)[good]))
                    use = good[rows]
                    j = csr_matrix((np.where(use, a, 0.0) * weight[rows], (rows, cols)), shape=(m, n))
                    whole = bmat([[identity(n), j.T], [j, -1e-13 * identity(m)]], format="csc")
                    try:
                        step = splu(whole).solve(np.append(np.zeros(n), -np.where(good, r * weight, 0.0)))[:n] * scale
                    except RuntimeError:
                        break
                    for _ in range(30):
                        new, slopes = at(x + step)
                        now = float(np.linalg.norm(new * weight))
                        if not good.all() or np.isfinite(now) and (not damped or now < norm):
                            break
                        step = 0.5 * step
                    x, r, a = x + step, new, slopes
                    if np.max(np.abs(step) / (scale + np.abs(x)), initial=0.0) < 1e-11:
                        done = bool(good.all()) and now < 1e-7 * (1.0 + float(np.max(np.abs(x / scale), initial=0.0)))
                        if done or damped:
                            break
                        damped = True
                if not done:
                    break
                k.values(first)
                if np.array_equal(before, k.c[kept, 0], equal_nan=True):
                    return
        raise NoStart(f"The {m} equations for {n} initial values have no solution, not even all together at t = {t:g}.")

    def _confirm(self, e: Equation, t: float) -> None:
        """An initial condition that was not needed must hold all the same."""
        try:
            a, b = self.program.slot(e.left), self.program.slot(e.right)
        except ModelError:
            return
        if max(a, b) < len(self.kernel.c):
            x, y = self.kernel.c[a, 0], self.kernel.c[b, 0]
            if abs(x - y) > 1e-6 * max(1.0, abs(x), abs(y)):
                text = f"{str(e)[:150]} does not hold ({x:g} and {y:g})."
                if g.kind(e.left) == "R":
                    raise NotDetermined(f"The initial conditions contradict each other: {text}")
                self.warnings.append(f"The initial condition {text}")

    def solve(self, plan: int, t: float) -> None:
        """All steps of a plan; blocks that Newton's method cannot solve at once are tried in other ways."""
        first = tries = 0
        while True:
            bad = self.kernel.values(plan, first)
            if not bad:
                return
            step = self.program.plans[plan].steps[bad - 1]
            tries += 1
            if tries > 60 or not self._again(step):
                raise NoSolution(self._complaint(step, t))
            first = bad if step[0] == 2 else bad - 1

    def _again(self, step: tuple) -> bool:
        """Other ways for a block that has failed, also inside of a loop with discrete variables."""
        number = step[1] if step[0] == 2 else self.kernel.failed() if step[0] == 3 else -1
        return number >= 0 and self._harder(number)

    def _complaint(self, step: tuple, t: float) -> str:
        if step[0] == 2:
            b = self.program.blocks[step[1]]
        else:
            failed = self.kernel.failed()
            b = self.program.blocks[failed] if failed >= 0 and self.program.blocks else None
        if b is None:
            return f"The discrete equations have no solution at t = {t:g}."
        why = f" {self.kernel.problem}" if self.kernel.problem else ""
        names = ", ".join(b.names[:5]) + (", ..." if len(b.names) > 5 else "")
        values = self.kernel.c[:, 0]
        for v in (*self.system.all_states, *self.system.unknowns, *(v for v, _, _ in self.system.discrete)):
            if not math.isfinite(values[self.program.slots[v.id]]) and v.name not in b.names:
                return f"{v.name!r} has no value at t = {t:g}, so {len(b.names)} equation(s) cannot be solved (for {names}).{why}"
        return f"{len(b.names)} equation(s) have no solution at t = {t:g} (for {names}).{why}"

    def _harder(self, number: int) -> bool:
        """Levenberg and Marquardt's method from several starting points; the least change if there are many solutions."""
        k, b = self.kernel, self.program.blocks[number]
        u = np.array(b.unknown)
        first = k.c[u, 0].copy()
        scale = np.array(b.nominal)
        start = np.where(np.isfinite(first), first, 0.0)
        rng = np.random.default_rng(1)
        for attempt in range(12):
            x = start.copy()
            if attempt:
                x = x + scale * rng.normal(size=len(x)) * 10.0 ** rng.uniform(-3, 1)
            x = self._defined(number, u, x, scale)
            if x is not None and (self._undamped(number, u, x, scale) or self._marquardt(number, u, x, scale)):
                return True
        for attempt in range(4):
            x = start + (scale * rng.normal(size=len(start)) * 10.0 ** rng.uniform(-3, 0) if attempt else 0.0)
            x = self._defined(number, u, x, scale)
            if x is not None:
                x = self._continued(number, u, x, scale)
            if x is not None and self._marquardt(number, u, x, scale):
                return True
        k.c[u, 0] = first
        return False

    def _undamped(self, number: int, u: np.ndarray, x: np.ndarray, scale: np.ndarray) -> bool:
        """Newton's method with full steps: the residual may grow on the way when conditions switch."""
        k = self.kernel
        with np.errstate(all="ignore"):
            k.c[u, 0] = x
            f, j = k.residual(number)
            for _ in range(40):
                a = j * scale
                weight = 1.0 / np.maximum(np.max(np.abs(a), axis=1), 1e-30)
                try:
                    dx = -np.linalg.lstsq(a * weight[:, None], f * weight, rcond=1e-14)[0] * scale
                except np.linalg.LinAlgError:
                    return False
                for _ in range(20):
                    k.c[u, 0] = x + dx
                    f, j = k.residual(number)
                    if np.all(np.isfinite(f)) and np.all(np.isfinite(j)):
                        break
                    dx = 0.5 * dx
                else:
                    return False
                x = x + dx
                if np.max(np.abs(dx) / (scale + np.abs(x))) < 1e-11:
                    return float(np.linalg.norm(f * weight)) < 1e-9 * (1.0 + float(np.max(np.abs(x / scale))))
        return False

    def _defined(self, number: int, u: np.ndarray, x: np.ndarray, scale: np.ndarray) -> np.ndarray | None:
        """A starting point near x where all equations have a value: those that have one are solved first."""
        k = self.kernel
        with np.errstate(all="ignore"):
            for _ in range(12):
                k.c[u, 0] = x
                f, j = k.residual(number)
                good = np.isfinite(f) & np.all(np.isfinite(j), axis=1)
                if good.all():
                    return x
                a = j[good] * scale
                weight = 1.0 / np.maximum(np.max(np.abs(a), axis=1, initial=0.0), 1e-30)
                try:
                    dx = -np.linalg.lstsq(a * weight[:, None], f[good] * weight, rcond=1e-10)[0] * scale
                except np.linalg.LinAlgError:
                    return None
                if not np.all(np.isfinite(dx)) or np.max(np.abs(dx) / scale, initial=0.0) < 1e-12:
                    return None
                x = x + dx
        return None

    def _continued(self, number: int, u: np.ndarray, x: np.ndarray, scale: np.ndarray, most: int = 400) -> np.ndarray | None:
        """Follow the curve f(x) = (1 - s) f(start) from s = 0 to s = 1, along its arc, so that it may turn back."""
        k, n = self.kernel, len(x)

        def at(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            k.c[u, 0] = z[:n] * scale
            f, j = k.residual(number)
            return f, j * scale

        with np.errstate(all="ignore"):
            z = np.append(x / scale, 0.0)
            begin, j = at(z)
            weight = 1.0 / np.maximum(np.max(np.abs(j), axis=1), 1e-30)
            begin = begin * weight
            direction, step = np.append(np.zeros(n), 1.0), 0.1
            for _ in range(most):
                f, j = at(z)
                a = np.column_stack([j * weight[:, None], begin])
                if not np.all(np.isfinite(a)):
                    return None
                tangent = np.linalg.svd(a)[2][-1]
                tangent = tangent if tangent @ direction > 0 else -tangent
                while True:
                    y = z + step * tangent
                    ok = False
                    for _ in range(6):
                        f, j = at(y)
                        r = np.append(f * weight - (1.0 - y[n]) * begin, 0.0)
                        b = np.vstack([np.column_stack([j * weight[:, None], begin]), tangent])
                        if not np.all(np.isfinite(b)) or not np.all(np.isfinite(r)):
                            break
                        dy = np.linalg.lstsq(b, -r, rcond=1e-14)[0]
                        y = y + dy
                        if np.max(np.abs(dy)) < 1e-6 * (1.0 + np.max(np.abs(y))):
                            ok = True
                            break
                    if ok and np.linalg.norm(y - z) < 3.0 * step:
                        break
                    step *= 0.3
                    if step < 1e-7:
                        return None
                if y[n] >= 1.0:
                    part = (1.0 - z[n]) / (y[n] - z[n])
                    return (z + part * (y - z))[:n] * scale
                direction, z, step = y - z, y, min(step * 2.0, 1e3)
                if z[n] < -10.0:
                    return None
        return None

    def _marquardt(self, number: int, u: np.ndarray, x: np.ndarray, scale: np.ndarray) -> bool:
        k = self.kernel
        k.c[u, 0] = x
        with np.errstate(all="ignore"):
            f, j = k.residual(number)
            if not np.all(np.isfinite(f)) or not np.all(np.isfinite(j)):
                return False
            weight = 1.0 / np.maximum(np.max(np.abs(j) * scale, axis=1), 1e-30)
            damping = 1e-3
            size = float(np.linalg.norm(f * weight))
            for _ in range(200):
                a = j * scale * weight[:, None]
                r = f * weight
                if size < 1e-14:
                    break
                left, sigma, right = np.linalg.svd(a, full_matrices=False)
                top = max(float(sigma[0]), 1e-300) if len(sigma) else 1.0
                moved = False
                for _ in range(30):
                    s = (
                        sigma / (sigma**2 + (damping * top) ** 2)
                        if damping > 1e-13
                        else np.where(sigma > 1e-12 * top, 1 / sigma, 0)
                    )
                    dx = -(right.T @ (s * (left.T @ r))) * scale
                    k.c[u, 0] = x + dx
                    new, slope = k.residual(number)
                    now = float(np.linalg.norm(new * weight))
                    if np.isfinite(now) and np.all(np.isfinite(slope)) and now < size:
                        moved = True
                        break
                    damping = max(damping, 1e-14) * 4
                if not moved:
                    break
                progress = now / size
                x, f, j, size = x + dx, new, slope, now
                weight = 1.0 / np.maximum(np.max(np.abs(j) * scale, axis=1), 1e-30)
                size = float(np.linalg.norm(f * weight))
                damping = damping / (10 if progress < 0.5 else 3)
                if damping < 1e-13:
                    damping = 0.0
            k.c[u, 0] = x
            k.residual(number)
        return size < 1e-9

    # ------------------------------------------------------------------------------------------------- events

    def event(self, t: float, first: bool = False) -> None:
        """New values of everything at the time t, with the discrete equations repeated until nothing changes."""
        k = self.kernel
        k.moment += 1
        k.missing = None
        k.live(True)
        k.hint[self.momentary] = math.nan  # they have no side from which the moment is reached
        # initial() holds in the first round only; the rounds after it belong to an ordinary event.
        flags = np.append(self.flags, self.program.initial).astype(np.int32) if first else self.flags
        for _ in range(60):
            bad, _ = k.event(self.event_plan, *self.pre, self.reinits, flags)
            if bad == 0:
                break
            if bad < 0:
                raise NoSolution(f"The discrete equations change without an end at t = {t:g}.")
            step = self.program.plans[self.event_plan].steps[bad - 1]
            if not self._again(step):
                raise NoSolution(self._complaint(step, t))
        k.hint[:] = np.where(np.isnan(k.mode), k.hint, k.mode)
        k.live(False)
        if self.program.constraints and not k.project():
            raise NoSolution(f"The constraints between the states cannot be met at t = {t:g}.")
        self._present()
        self._checks(t)

    def _present(self) -> None:
        """A function without a value is an error if a variable needs it."""
        k = self.kernel
        if k.missing is not None or k.problem:
            s, p = self.system, self.program
            slots = [p.slots[v.id] for v in (*s.all_states, *s.unknowns, *(v for v, _, _ in s.discrete))]
            if not np.isfinite(k.c[slots, 0]).all():
                raise k.missing or ModelError(k.problem)

    def _checks(self, t: float) -> None:
        k = self.kernel
        if not self.check_slots and not self.stops:
            return
        k.live(True)
        k.values(self.check_plan)
        k.live(False)
        k.hint[self.check_conditions] = k.mode[self.check_conditions]
        for guard, test, c in self.check_slots:
            if k.c[guard, 0] and not k.c[test, 0]:
                text = self._message(c.message)
                if c.level == "error":
                    why = f" {k.problem}" if k.problem and "nan" in text else ""
                    raise AssertionFailed(f"Assertion failed at t = {t:g}: {text}{why}")
                self.warnings.append(f"t = {t:g}: {text}")
        for active, message in self.stops:
            if k.c[active, 0]:
                self.stopped = self._message(message) or "terminate"
        k.c[self.noted, 0] = 0.0

    def _message(self, m: Any) -> str:
        if isinstance(m, Node):
            return str(self.program.decode(self.kernel.c[self.messages[m.id], 0], "S"))
        return str(m)

    # --------------------------------------------------------------------------------------------- the course

    def run(
        self, start: float = 0.0, stop: float = 1.0, tolerance: float = 1e-10, most: int = 200_000, budget: float = math.inf,
        method: str = "", progress: Callable[[float], None] | None = None,
    ) -> Result:  # fmt: skip
        """Series from `start` to `stop`. `budget` limits the time for the computation in seconds."""
        begun = clock.perf_counter()
        k, p, s = self.kernel, self.program, self.system
        self.stopped = ""
        self.flags = np.array([slot for slot, _, _ in self.sample_slots], dtype=np.int32)
        k.c[self.flags, 0] = 0.0
        k.noise[:] = p.noise[: len(k.noise)]  # the program may have grown since, for a residual or a message
        self.initialise(start)
        k.values(self.sample_plan)
        first = [float(k.c[a, 0]) for _, a, _ in self.sample_slots]  # clocks start with the simulation
        self.sampled = [
            (slot, start if a == -math.inf else a, float(k.c[b, 0])) for a, (slot, _, b) in zip(first, self.sample_slots)
        ]
        if any(not step > 0 for _, _, step in self.sampled):
            raise ModelError("The interval of sample(start, interval) must be positive.")
        ready = clock.perf_counter()
        if k.singular():
            self.warnings.append("Some equations leave variables open at the beginning; these keep their start values.")
        choice = Choice(self, method)
        kept = [*s.all_states, *s.unknowns, *(v for v, _, _ in s.discrete)]
        column = {v.id: i for i, v in enumerate(kept)}
        keep = np.array([p.slots[v.id] for v in kept], dtype=np.int32)
        width = (len(kept), k.top + 1)
        room = max(4, min(1000, int(4e7 / max(8 * width[0] * width[1], 1))))
        buffers = np.empty(room), np.empty(room), np.empty((room, *width))
        choice.lengths = np.empty(room)
        kept_slots = keep.astype(int)
        when, following = np.zeros(len(k.hint)), np.zeros(len(k.hint))
        parts: list[tuple] = []
        origins: list[np.ndarray] = []
        events: list[float] = []
        t, steps, still = start, 0, 0
        span = max(abs(stop - start), 1e-300)
        next_sample = [self._next(x, start, True) for x in self.sampled]
        quiet = np.array([*p.quiet[: len(k.noise)], 1]) > 0
        row = np.zeros(len(k.noise), dtype=int)  # how often each condition has ended the last steps, one after the other
        if any(abs(x - start) <= 1e-12 * span for x in next_sample):
            self._sample(next_sample, start, span)
            self.event(start)
            events.append(start)
        while t < stop and not self.stopped:
            target = min([stop, *next_sample])
            before = t
            if choice.implicit:
                done, why = choice.stiff.run(
                    target, max(tolerance, 1e-9), min(room, choice.portion), keep, buffers[0], buffers[1],
                    choice.lengths, buffers[2],
                    when, following,
                )  # fmt: skip
                middle = 0.5 * choice.lengths[:done]
            else:
                views = tuple(b[: choice.portion] for b in buffers)
                done, why = k.run(self.run_plan, p.clock, target, tolerance, span, 1e-15, keep, *views, when, following)
                middle = 0.0
            t = float(k.c[p.clock, 0])
            self._present()
            if done:
                parts.append(tuple(b[:done].copy() for b in buffers))
                origins.append(parts[-1][0] + middle)
                steps += done
                choice.report(done, t - before, stop - t, why)
            if progress:
                progress(t)
            if clock.perf_counter() - begun > budget:
                raise TimeoutError(f"The computation reached t = {t:g} in {budget:g} s ({steps} steps, {len(events)} events).")
            if steps > most:
                raise NoSolution(f"More than {most} steps are needed; the computation stopped at t = {t:g}.")
            if why == 3:
                failed = k.failed()
                step = (2, failed) if failed >= 0 else (9,)
                if step[0] == 2 and self._harder(failed):
                    continue
                raise NoSolution(self._complaint(step, t))
            if why == 5:
                raise NoSolution(f"No memory is left for the past of the delayed variables at t = {t:g}.")
            if why == 4:
                raise NoSolution(
                    f"The steps become too small at t = {t:g}: a variable grows without bound or is not smooth there."
                )
            if why == 1:
                hit = when[:-1] == 1.0
                still = still + 1 if t - before <= 1e-13 * max(span, abs(t)) else 0
                k.loosen(10.0 ** min(max(still - 2, 0), 8))
                if still > 500:
                    raise NoSolution(f"The conditions change without an end at t = {t:g}.")
                k.values(self.run_plan)
                changed = np.flatnonzero(hit)
                row = np.where(hit, row + 1 if done <= 3 else 1, 0)
                for r in np.flatnonzero((row > 20) & (quiet[:-1])):
                    self._blur(r)
                if still > 3:
                    self._quieten(changed)
                k.hint[changed] = k.mode[changed] = following[changed]
                if still > 20 and still % 10 == 0:
                    self._leap(t, still)
                samples = [x for x in next_sample if abs(x - t) <= 1e-12 * max(span, abs(t))]
                if samples:
                    t = min(samples)
                    k.c[p.clock, 0] = t
                if t - before <= 1e-13 * max(span, abs(t)) and self._undefined(kept_slots):
                    parts.append((np.array([t]), np.array([1e-9 * span]), self._nudge(changed, 1e-9 * span, keep)[None]))
                    origins.append(parts[-1][0])
                    t = float(k.c[p.clock, 0])
                if np.all(quiet[changed]) and not samples:
                    if self.check_conditions.size and np.isin(changed, self.check_conditions).any():
                        k.hint[changed] = following[changed]
                        self._checks(t)
                    continue
                self._before()
                if samples:
                    self._sample(next_sample, t, span)
                self.event(t)
                events.append(t)
            elif why == 0 and t < stop or why == 0 and t in next_sample:
                k.values(self.run_plan)
                self._before()
                self._sample(next_sample, t, span)
                self.event(t)
                events.append(t)
        k.values(self.run_plan)
        final = {v.id: float(k.c[p.slots[v.id], 0]) for v in (*kept, *s.parameters)}
        begin_, length, coefficients = (
            (np.concatenate(x) for x in zip(*parts)) if parts else (np.zeros(1), np.zeros(1), np.zeros((1, *width)))
        )
        origin = np.concatenate(origins) if origins else np.zeros(1)
        solid = length > 0
        if solid.any():
            begin_, length, coefficients, origin = begin_[solid], length[solid], coefficients[solid], origin[solid]
        names = {v.name: s.value_of(v) for v in s.flat.variables}
        names.update({n: v for n, v in s.flat.parameters.items() if isinstance(v, (int, float, bool, g.Literal, str))})
        names["time"] = s.time
        ended = clock.perf_counter()
        return Result(
            s, names, begin_, length, origin, coefficients, column, final, t, events, list(dict.fromkeys(self.warnings)),
            {"prepare": self.preparation, "initialise": ready - begun, "solve": ended - ready},
            {"steps": int(solid.sum()), "events": len(events), "states": len(s.states), "unknowns": len(s.unknowns)},
            self.stopped,
            choice.text(),
        )  # fmt: skip

    def _quieten(self, changed: np.ndarray) -> None:
        """Conditions that change again and again at one moment compare quantities that are zero but for rounding."""
        k, p = self.kernel, self.program
        for r in changed:
            i = self.relation[r]
            if i >= 0 and p.b[i] >= 0:
                a, b = k.c[p.a[i], 0], k.c[p.b[i], 0]
                size = p.noise[r] * 1e15  # its nominal value
                if abs(a - b) <= 1e-9 * max(abs(a), abs(b), size):
                    k.noise[r] = min(max(2.0 * k.noise[r], 8.0 * abs(a - b)), 1e-8 * max(abs(a), abs(b), size))

    def _undefined(self, slots: np.ndarray) -> bool:
        """Whether something that has a value now has none on the other side of the conditions, like sin(x)/x at x = 0."""
        k = self.kernel
        now = np.isfinite(k.c[slots, 0])
        k.values(self.run_plan)
        return bool(np.any(now & ~np.isfinite(k.c[slots, 0])))

    def _nudge(self, changed: np.ndarray, by: float, keep: np.ndarray) -> np.ndarray:
        """Go on by a very short time as if the conditions had not changed; the series of this short step."""
        k, p = self.kernel, self.program
        after = k.hint[changed].copy()
        k.hint[changed] = np.where(after == 0.0, 1.0, 0.0)
        k.values(self.run_plan)
        series = np.zeros((len(keep), k.top + 1))
        series[:, 0] = k.c[keep, 0]
        following = {c[i].id: c[i + 1] for c in self.system.chains for i in range(len(c) - 1)}
        states = [v for v in self.system.states if v.id in following]
        slopes = k.c[[p.slots[following[v.id].id] for v in states], 0] if states else np.zeros(0)
        if states:
            slots = [p.slots[v.id] for v in states]
            k.c[slots, 0] += by * slopes
            place = {int(slot): i for i, slot in enumerate(keep)}
            series[[place[s] for s in slots], 1] = slopes
        k.c[p.clock, 0] += by
        k.hint[changed] = after
        return series

    def _blur(self, r: int) -> None:
        """A branch without events is chosen again and again by a quantity that consists of rounding only, such as the flow
        between two tanks with equal levels: wait until it says more."""
        k, i = self.kernel, self.relation[r]
        if i >= 0 and self.program.b[i] >= 0:
            a, b = k.c[self.program.a[i], 0], k.c[self.program.b[i], 0]
            k.noise[r] = max(k.noise[r], min(2.0 * k.noise[r], 1e-10 * max(abs(a), abs(b), self.program.noise[r] * 1e15)))

    def _leap(self, t: float, attempt: int) -> None:
        """Where a solution ends (an amplifier with positive feedback switches), look for another one further away."""
        k, p = self.kernel, self.program
        rng = np.random.default_rng(attempt)
        slots = np.array([p.slots[v.id] for v in self.system.unknowns], dtype=np.int32)
        scale = np.maximum(np.array([nominal(v) for v in self.system.unknowns]), np.abs(k.c[slots, 0]))
        kept = k.c[:, 0].copy(), k.hint.copy()
        k.c[slots, 0] += scale * rng.normal(size=len(slots)) * 10.0 ** rng.uniform(0, 3)
        k.hint[:] = np.nan
        try:
            self._before()
            self.event(t)
        except NoSolution:
            k.c[:, 0], k.hint[:] = kept

    def _before(self) -> None:
        """The values just before an event."""
        if self.pre[0].size:
            self.kernel.c[self.pre[0], 0] = self.kernel.c[self.pre[1], 0]

    @staticmethod
    def _next(sample: tuple[int, float, float], t: float, now: bool = False) -> float:
        _, start, step = sample
        if t < start or now and t <= start:
            return start
        n = math.floor((t - start) / step + 1e-9)
        return start + n * step if now and abs(start + n * step - t) <= 1e-9 * step else start + (n + 1) * step

    def _sample(self, following: list[float], t: float, span: float) -> None:
        for i, x in enumerate(self.sampled):
            if abs(following[i] - t) <= 1e-12 * max(span, abs(t)):
                self.kernel.c[x[0], 0] = 1.0
                following[i] = self._next(x, t)


class Choice:
    """Which of the two methods is used: the explicit series, until it needs far more steps than the implicit one."""

    def __init__(self, sim: Simulation, method: str) -> None:
        if method not in ("", "explicit", "implicit"):
            raise ValueError(f"The method is 'explicit' or 'implicit', not {method!r}.")
        self.sim, self.forced = sim, bool(method)
        self.implicit = method == "implicit" and bool(sim.system.states)
        self.stiff: Any = None
        self.lengths = np.zeros(0)
        self.explicit_length = 0.0  # mean length of its steps
        self.portion = 100
        self.trial = False
        self.wait = 0
        self.used = {False: 0, True: 0}  # steps of each method; the key tells whether it is implicit
        if self.implicit:
            self.begin()

    def text(self) -> str:
        """What was used, for the report."""
        names = {False: f"Taylor series of order {self.sim.order}", True: "implicit Taylor series of degree 7"}
        used = [k for k in names if self.used[k]] or [False]
        return names[used[0]] if len(used) == 1 else ", then ".join(f"{names[k]} ({self.used[k]} steps)" for k in used)

    def begin(self) -> None:
        from .stiff import Stiff

        if self.stiff is None:
            self.stiff = Stiff(self.sim)
        else:
            self.stiff.forget()
        self.stiff.h = self.explicit_length * 10 if self.explicit_length else 1e-6

    def report(self, done: int, moved: float, left: float, why: int) -> None:
        """Compare the methods by the time that they cover in a step."""
        self.used[self.implicit] += done
        if self.forced or not self.sim.system.states:
            return
        mean = moved / max(done, 1)
        if not self.implicit:
            self.explicit_length = mean
            self.wait -= done
            if self.wait <= 0 and done >= 40 and left > 300 * mean:
                self.implicit, self.trial, self.portion = True, True, 25
                self.begin()
        elif self.trial and (done >= 15 or why == 3):
            self.trial = False
            if mean < 15 * self.explicit_length:
                self.implicit, self.wait, self.portion = False, 3000, 1000
            else:
                self.portion = 1000


def _flowing(system: System) -> list[tuple[Var, Any, str]]:
    """Discrete variables whose value depends on continuous ones without an event that tells of the change."""
    changing: set[int] = set()

    def moment(c: Any) -> bool:
        if not isinstance(c, Node):
            return False
        if c.op == "and":
            return any(map(moment, c.args))
        return all(map(moment, c.args)) if c.op == "or" else c.op in ("edge", "sample", "initial", "terminal")

    def look(n: Node) -> bool:
        op, a = n.op, n.args
        if op == "var":
            return n.id in changing or not discrete(n)
        if op == "time":
            return True
        if op in ("pre", "edge", "sample", "initial", "terminal", "floor", "ceil", "integer", "div", "mod", "sign"):
            return False
        if op in ("<", "<=", ">", ">=", "==", "<>") and n.extra:
            return False
        if op == "if" and moment(a[0]):
            return bool(isinstance(a[2], Node) and flows[a[2].id])
        return any(isinstance(x, Node) and flows[x.id] for x in a)

    while True:
        flows: dict[int, bool] = {}
        for n in g.walk(x for _, x, _ in system.discrete):
            flows[n.id] = look(n)
        found = {v.id for v, x, _ in system.discrete if isinstance(x, Node) and flows[x.id]}
        if found == changing:
            return [d for d in system.discrete if d[0].id in changing]
        changing = found


def simulate(flat: Flat, times: Iterable[float] | None = None, **options: Any) -> Result:
    """Solve with the settings of the model's `experiment` annotation unless others are given."""
    settings = flat.experiment
    begin = float(options.pop("start", settings.get("StartTime", 0.0)))
    end = float(options.pop("stop", settings.get("StopTime", begin + 1.0)))
    order = options.pop("order", 14)
    try:
        return Simulation(flat, order).run(begin, end, **options)
    except NoStart as e:
        try:
            return Simulation(flat, order, joint=True).run(begin, end, **options)
        except NoStart:
            raise e from None
