"""Solve a flat model: a Taylor series for every variable, with a new expansion in time where the old one ends."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
import math
import time as clock
from typing import Any

import numpy as np

from . import graph as g
from .flatten import Equation, Flat
from .formulas import Formulas, split
from .graph import ModelError, Node, NotDetermined, Var
from .initial import Initial, default
from .kernel import Kernel
from .program import CONDITIONS, FLOOR, LT, NE, Group, Program, gradient, groups_of, nominal
from .reduce import System, Uses, reduce_model, discrete, summands


class NoSolution(ModelError):
    """The equations have no solution at some moment, or none was found."""


class AssertionFailed(NoSolution):
    """A condition that the model states with `assert` does not hold."""


class NoStart(NoSolution):
    """The equations for the initial values have no solution with the start values that were chosen."""


class Held:
    """The values of variables that change at events only: what changed before which step."""

    def __init__(self, ids: list[int]) -> None:
        self.place = {x: i for i, x in enumerate(ids)}
        self.last = np.full(len(ids), np.nan)
        self.step: list[int] = []
        self.which: list[np.ndarray] = []
        self.value: list[np.ndarray] = []
        self._sorted: tuple[np.ndarray, ...] | None = None

    def take(self, step: int, now: np.ndarray) -> None:
        """The values from this step on."""
        changed = np.flatnonzero((now != self.last) & ~(np.isnan(now) & np.isnan(self.last)))
        if len(changed):
            self.step.append(step)
            self.which.append(changed)
            self.value.append(now[changed])
            self.last = now.copy()

    def renumber(self, to: np.ndarray) -> None:
        """Steps of no length are left out; `to[i]` is the new number of the step i."""
        self.step = [int(to[i]) for i in self.step]

    def __call__(self, x: int, steps: np.ndarray) -> np.ndarray:
        if self._sorted is None:
            which = np.concatenate([np.zeros(0, dtype=int), *self.which])
            step = np.repeat(np.array(self.step, dtype=int), [len(w) for w in self.which])
            order = np.argsort(which, kind="stable")
            self._sorted = which[order], step[order], np.concatenate([np.zeros(0), *self.value])[order]
        which, step, value = self._sorted
        a, b = np.searchsorted(which, [self.place[x], self.place[x] + 1])
        if a == b:
            return np.full(np.shape(steps), np.nan)
        i = np.searchsorted(step[a:b], steps, side="right") - 1
        return np.where(i >= 0, value[a:b][np.maximum(i, 0)], np.nan)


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
    held: Held | None = None
    formulas: Formulas | None = None  # of variables without polynomials
    _known: tuple = ((), {})  # moments, and the values that the formulas needed there

    def _step(self, t: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(self.begin, t, side="right") - 1, 0, len(self.begin) - 1)

    def _of(self, x: Any, t: np.ndarray) -> np.ndarray:
        if not isinstance(x, Node):
            return np.full(t.shape, float(g.rank(x)) if not isinstance(x, str) else np.nan)
        if x.op == "neg":
            return -self._of(x.args[0], t)
        if x.op == "time":
            return t
        order = 0
        if x.op == "der":
            order, x = x.extra or 1, x.args[0]
        if self.formulas is not None and x.id in self.formulas.of:
            if self._known[0] is not t and not np.array_equal(self._known[0], t) or len(self._known[1]) * t.size > 1e7:
                self._known = t.copy(), {}
            out = self.formulas(x.id, lambda n: self._of(n, t), self._known[1])
            return np.array(np.broadcast_to(np.asarray(out, dtype=float), t.shape))
        last = not order and bool(self.events) and self.events[-1] == self.end  # no series follows the last event
        if self.held is not None and x.id in self.held.place:
            out = np.zeros(t.shape) if order else self.held(x.id, self._step(t))
            return np.where(t >= self.end, self.final[x.id], out) if last else out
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
        if last:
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
    def __init__(self, flat: Flat, order: int = 14, joint: bool = False, given: bool = False) -> None:
        begin = clock.perf_counter()
        self.flat = flat
        self.order = order
        self.started = False
        self.system = system = reduce_model(flat)
        self.warnings = [*flat.warnings, *system.warnings]
        self.program = p = Program(system, order)
        tops = system.unknowns
        self.formulas = split(system, _needed(system))
        dependent = [Group([v], [Equation(v, x, at)], discrete=True) for v, x, at in system.dependent]
        self.run_plan = p.plan([*dependent, *self._groups()])
        p.loud = self.loud
        p.constrain(system.remaining, system.states)
        unknown = [*tops, *(v for v, _, _ in system.discrete)]
        equations = [*system.equations, *(Equation(v, x, at) for v, x, at in system.discrete)]
        alone = set(range(len(tops), len(unknown)))
        groups = groups_of(unknown, equations, list(range(len(unknown))), alone) if unknown else []
        self.event_groups = [x for x in groups if x.inner or x.unknown[0].id not in self.formulas]
        self.event_plan = p.plan([*dependent, *self.event_groups], False)
        self._conditions()
        self.initial = Initial(p, given)
        self.warnings += self.initial.warnings
        self.initial_plan = p.plan(self.initial.groups, False)
        self.joint = self._joint_plan() if joint else None
        self._samples()
        self._open_starts()
        momentary = set(p.watch(self.run_plan, self.event_plan, self.check_plan))
        # integer(n) of something that changes in steps: a step to an integer does not come from one side of it
        momentary |= {y for op, a, y in zip(p.op, p.a, p.y) if op == FLOOR and y >= 0 and p.static[a]}
        self.momentary = np.array(sorted(momentary), dtype=int)
        states = system.states
        following = {c[k].id: c[k + 1] for c in system.chains for k in range(len(c) - 1)}
        halves = p.halves(self.run_plan, [p.slots[following[v.id].id] for v in states])
        p.trim(self.run_plan)
        steps = [p.slots[v.id] for v in states], [p.slots[following[v.id].id] for v in states], [self._scale(v) for v in states]
        slots = {p.slots[v.id]: 1e-3 * nominal(v) for v in tops if not p.static[p.slots[v.id]] and v.id not in self.formulas}
        for s in p.compared:
            slots[s] = -slots.get(s, 1e-12)  # the sign says so to the kernel
        needed = {p.slots[i] for i in _needed(system) if i in p.slots}
        polar = {p.slots[i] for i in _polar(system) if i in p.slots}
        shown = [s in polar and s not in needed and s not in p.compared for s in slots]
        base = {p.slots[c[k + 1].id]: p.slots[c[k].id] for c in system.chains for k in range(len(c) - 1)}
        slope_of = [base.get(s, -1) for s in slots]
        parts = {p.slots[v.id]: _terms(e, v, p.slots) for v, e in self._explicit_sums()}
        terms = [parts.get(s, []) for s in slots]
        self._wiring = halves, steps, slots, shown, slope_of, terms, len(p.blocks), len(p.plans), list(self.warnings)
        self.connect()
        self.relation = np.full(len(p.quiet) + 1, -1)
        for i, (o, y) in enumerate(zip(p.op, p.y)):
            if LT <= o <= NE and y >= 0:
                self.relation[y] = i
        pre = list(p.pre.values())
        self.pre = np.array([a for a, _ in pre], dtype=np.int32), np.array([b for _, b in pre], dtype=np.int32)
        self.preparation = clock.perf_counter() - begin

    def connect(self, values: Mapping[str, float] | None = None) -> None:
        """A kernel without a past, with values for the parameters that the model leaves open."""
        p = self.program
        halves, steps, slots, shown, slope_of, terms, blocks, plans, said = self._wiring
        del p.blocks[blocks:], p.plans[plans:]  # a run may add some, for other states
        for name, v in self.flat.open.items():
            p.start[p.slots[v.id]] = 1.0 if v is self.flat.path else float((values or {}).get(name, math.nan))
        self.kernel = Kernel(p, self.order)
        if halves is not None:
            self.kernel.lib.pm_split(self.kernel.handle, self.run_plan, *halves)
        self.kernel.chain(*steps)
        self.kernel.watch(list(slots), list(slots.values()), shown, slope_of, terms, 1e-8)
        self.started = False
        self.warnings = list(said)

    def _groups(self) -> list[Group]:
        """What is computed in each step: the equations, and the discrete variables that change between events, such as an
        Integer that a function returns for the state of a gas."""
        system = self.system
        tops = system.unknowns
        groups = [
            Group([tops[j] for j in b.unknowns], [system.equations[i] for i in b.equations])
            for b in system.blocks
            if tops[b.unknowns[0]].id not in self.formulas
        ]
        flowing = _flowing(system)
        self.flowing: list[Var] = []  # discrete variables that are computed in each step
        self.loud: set[int] = set()  # functions whose results they need for a condition
        if not flowing:
            return groups
        unknown = [*tops, *(v for v, _, _ in flowing)]
        equations = [*system.equations, *(Equation(v, x, at) for v, x, at in flowing)]
        joined = groups_of(unknown, equations, list(range(len(unknown))), set(range(len(tops), len(unknown))))
        joined = [x for x in joined if x.inner or x.unknown[0].id not in self.formulas]
        if not any(x.inner for x in joined):
            self.flowing = [v for v, _, _ in flowing]
            if _heard(system, self.flowing):
                self.loud = {id(n.extra[0]) for n in g.walk(x for _, x, _ in flowing) if n.op == "call"}
            return joined
        names = ", ".join(sorted(v.name for v, _, _ in flowing)[:3])
        self.warnings.append(f"{names}: computed at events only; the equations and these discrete variables need each other.")
        return groups

    def _explicit_sums(self) -> Iterable[tuple[Var, Equation]]:
        """Each unknown with its equation, where one stands alone in a block or is assigned to it."""
        for b in self.system.blocks:
            for k, i in zip(b.unknowns, b.equations):
                yield self.system.unknowns[k], self.system.equations[i]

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

        def value_of(active: Any, x: Any) -> int:
            """The value that a message or a call gets: after the event, pre(...) means the new values already."""
            if not (isinstance(x, Node) and moment(active) and before(x)):
                return p.slot(x)
            rows.append([p.slot(active), p.input(0.0), p.slot(x)])
            return rows[-1][1]

        before = Uses(lambda n: n.op in ("pre", "edge", "change", "initial", "sample"))
        self.stops = [(slot_of(a), a, m) for a, m in s.stops]
        self.actions = [(slot_of(a), [value_of(a, x) for x in args], args, op) for a, *args, op in s.actions]
        self.check_slots = [
            (slot_of(g.and_(c.guard, g.not_(c.test))), p.slot(False), c)
            if moment(c.guard)
            else (p.slot(c.guard), p.slot(c.test), c)
            for c in s.checks
        ]
        messages = [*s.stops, *((c.guard, c.message) for c in s.checks)]
        self.messages = {(a, m.id): value_of(a, m) for a, m in messages if isinstance(m, Node)}
        self.reinits = tuple(np.ascontiguousarray(np.array(rows, dtype=np.int32).reshape(-1, 3).T))
        plan = p.plans[self.event_plan]
        seen = set()
        for step in plan.steps:
            if step[0] == 0:
                seen.update(step[1])
            elif step[0] == 2:
                seen.update(p.blocks[step[1]].ops0)
        roots = [*self.reinits[0].tolist(), *self.reinits[2].tolist(), *(a[0] for a in (*self.stops, *self.actions))]
        ops = p.schedule(roots, seen)
        if ops:
            plan.steps.append((0, ops, []))
        plan = p.plans[p.plan([], False)]
        self.check_plan = len(p.plans) - 1
        wanted = [x for a, b, _ in self.check_slots for x in (a, b)] + list(self.messages.values())
        ops = p.schedule(wanted + [x for a in self.actions for x in a[1]], seen)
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

    def _open_starts(self) -> None:
        """Start values and other parameters that follow from parameters without values."""
        p, known = self.program, {v.id for v in self.flat.open.values()}
        self.start_slots: dict[int, int] = {}
        found = known | {v.id for v in self.system.parameters}
        self.derived = {
            name: p.slot(x)
            for name, x in self.flat.parameters.items()
            if isinstance(x, Node) and x.type in "RIB" and all(n.args or n.id in found for n in g.walk([x]))
        }
        self.derived_plan = p.plan([], False)
        p.plans[self.derived_plan].steps.append((0, p.schedule(list(self.derived.values()), set()), []))
        if not known:
            return
        for v in self.initial.unknown:
            value = self.initial.start_of(v)
            if isinstance(value, Node) and all(n.args or n.id in known for n in g.walk([value])):
                self.start_slots[v.id] = p.slot(value)
        self.start_plan = p.plan([], False)
        p.plans[self.start_plan].steps.append((0, p.schedule(list(self.start_slots.values()), set()), []))

    def _set_starts(self) -> None:
        k, p = self.kernel, self.program
        if self.start_slots:
            k.values(self.start_plan)
        for v in self.initial.unknown:
            value = self.initial.start_of(v)
            if v.id in self.start_slots:
                value = k.c[self.start_slots[v.id], 0]
            elif isinstance(value, Node):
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
                if self.flat.path is None:
                    self.solve(self.initial_plan, t)
                else:
                    self._follow(k.c[p.slots[self.flat.path.id]], t)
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
                # Both are the same at the limit.
                size = max(min(abs(k.c[p.a[i], 0]), abs(k.c[p.b[i], 0])), abs(p.noise[r]) * 1e15)
                k.noise[r] = max(k.noise[r], 1e-9 * size) if math.isfinite(size) else k.noise[r]

    def _follow(self, part: np.ndarray, t: float) -> None:
        """From the solution of the simplified equations to that of the actual ones, in steps that adapt themselves (3.7.4.4)."""
        k = self.kernel
        part[0], step = 0.0, 0.25
        self.solve(self.initial_plan, t)
        while part[0] < 1.0:
            before, kept = float(part[0]), k.c[:, 0].copy()
            part[0] = min(1.0, before + step)
            try:
                self.solve(self.initial_plan, t)
                step *= 2.0
            except NoSolution:
                k.c[:, 0] = kept
                step *= 0.25
                if step < 1e-5:
                    raise

    def _joint_plan(self) -> tuple:
        p = self.program
        steps, unknown, equations, last = self.initial.joint()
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
        third = p.plan(last, False)
        return first, second, third, u, scale, np.array(f, dtype=np.int32), *map(np.array, (rows, cols, entries)), kept

    def _solve_jointly(self, t: float) -> None:
        """All initial equations at once by least squares, for conditions that are redundant or leave something open; what
        is open stays as close as possible to the start values."""
        from scipy.sparse import bmat, csr_matrix, identity
        from scipy.sparse.linalg import splu

        k = self.kernel
        first, second, third, u, scale, f, rows, cols, entries, kept = self.joint  # type: ignore[misc]
        n, m = len(u), len(f)
        x = k.c[u, 0].copy()

        def at(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            k.c[u, 0] = x
            k.values(second)
            return k.c[f, 0].copy(), k.c[entries, 0] * scale[cols]

        with np.errstate(all="ignore"):
            for _ in range(40):
                before = k.c[kept, 0].copy()
                k.values(third)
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
                k.values(third)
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
                    return float(np.linalg.norm(f * weight)) < 1e-9 * (1.0 + min(float(np.max(np.abs(x / scale))), 1e6))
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
        if t != k.moment_at:
            k.moment, k.moment_at = k.moment + 1, t
        k.missing = None
        k.live(True)
        k.hint[self.momentary] = math.nan  # they have no side from which the moment is reached
        # initial() holds in the first round only; the rounds after it belong to an ordinary event.
        flags = np.append(self.flags, self.program.initial).astype(np.int32) if first else self.flags
        endless = 0
        for _ in range(60):
            bad = k.event(self.event_plan, *self.pre, self.reinits, flags)
            if bad == 0:
                break
            if bad < 0:
                # A current that is zero but for rounding may open and close a switch by turns: what lies below that counts
                # as equal.
                endless += 1
                if endless > 3:
                    raise NoSolution(f"The discrete equations change without an end at t = {t:g}.")
                k.loosen(100.0**endless)
                continue
            step = self.program.plans[self.event_plan].steps[bad - 1]
            if not self._again(step):
                raise NoSolution(self._complaint(step, t))
        if endless:
            k.loosen(1.0)
        k.hint[:] = np.where(np.isnan(k.mode), k.hint, k.mode)
        k.live(False)
        if self.program.constraints and not k.project():
            raise NoSolution(f"The constraints between the states cannot be met at t = {t:g}.")
        self._present(t)
        self._checks(t)

    def _settle_equal(self) -> None:
        """At the end of a run nothing comes after: what is equal then, like the time and its last value, counts as equal."""
        k, p = self.kernel, self.program
        for y, i in enumerate(self.relation):
            if i >= 0 and k.c[p.a[i], 0] == k.c[p.b[i], 0]:
                k.hint[y] = math.nan

    def _present(self, t: float) -> None:
        """A function without a value is an error if a variable needs it."""
        k = self.kernel
        if k.missing is not None or k.problem:
            s, p = self.system, self.program
            tops = [v for v in s.unknowns if v.id not in self.formulas]
            slots = [p.slots[v.id] for v in (*s.all_states, *tops, *(v for v, _, _ in s.discrete))]
            if not np.isfinite(k.c[slots, 0]).all():
                raise ModelError(f"{str(k.missing or k.problem).rstrip('.')}, at t = {t:g}.")

    def _checks(self, t: float) -> None:
        k = self.kernel
        if not (self.check_slots or self.stops or self.actions):
            return
        if self.program.ends and k.c[self.program.terminal, 0]:
            self._settle_equal()
        k.live(True)
        k.values(self.check_plan)
        k.live(False)
        k.hint[self.check_conditions] = k.mode[self.check_conditions]
        for guard, slots, args, op in self.actions:
            if k.c[guard, 0]:
                values = zip(slots, args)
                decode = self.program.decode
                op.compute([decode(k.c[i, 0], a.type, getattr(a, "enum", None)) if isinstance(a, Node) else a for i, a in values])
        for guard, test, c in self.check_slots:
            if k.c[guard, 0] and not k.c[test, 0]:
                text = self._message(c.guard, c.message)
                if c.level == "error":
                    why = f" {k.problem}" if k.problem and "nan" in text else ""
                    raise AssertionFailed(f"Assertion failed at t = {t:g}: {text}{why}")
                self.warnings.append(f"t = {t:g}: {text}")
        for active, guard, message in self.stops:
            if k.c[active, 0]:
                self.stopped = self._message(guard, message) or "terminate"
        k.c[self.noted, 0] = 0.0

    def _message(self, guard: Any, m: Any) -> str:
        if isinstance(m, Node):
            return str(self.program.decode(self.kernel.c[self.messages[guard, m.id], 0], "S"))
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
        k.moment, k.moment_at = k.moment + 1, start
        self.initialise(start)
        self.started = True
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
        span = max(abs(stop - start), 1e-300)
        self.unit = min(span, 1.0)
        k.lib.pm_unit(k.handle, self.unit)
        choice = Choice(self, method)
        kept = [*s.all_states, *(v for v in s.unknowns if v.id not in self.formulas), *self.flowing]
        flowing = {v.id for v in self.flowing}
        steady = [v for v, _, _ in s.discrete if v.id not in flowing]
        held, held_slots, rows = Held([v.id for v in steady]), np.array([p.slots[v.id] for v in steady], dtype=int), 0
        column = {v.id: i for i, v in enumerate(kept)}
        keep = np.array([p.slots[v.id] for v in kept], dtype=np.int32)
        loud_slots = np.array([p.slots[v.id] for v in self.flowing], dtype=int)
        width = (len(kept), k.top + 1)
        room = max(4, min(1000, int(4e7 / max(8 * width[0] * width[1], 1))))
        buffers = np.empty(room), np.empty(room), np.empty((room, *width))
        choice.lengths = np.empty(room)
        kept_slots = np.concatenate([keep.astype(int), held_slots])
        moving = np.array([p.slots[v.id] for c in s.chains for v in c], dtype=int)
        state_slots = np.array([p.slots[v.id] for v in s.states], dtype=int)
        when, following = np.zeros(len(k.hint)), np.zeros(len(k.hint))
        parts: list[tuple] = []
        origins: list[np.ndarray] = []
        events: list[float] = []
        t, steps, still = start, 0, 0
        again, again_at = 0, -math.inf  # how often equations had to be solved in another way at the same moment
        bare, bare_at, by = 0, -math.inf, 0.0  # moments without a series, one after the other
        chosen_at = changed_at = exact_at = -math.inf  # when other states or the other method were chosen after a failure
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
                most_ = min(room, choice.portion)
                done, why = k.run(self.run_plan, p.clock, target, tolerance, span, 1e-15, most_, keep, *buffers, when, following)
                middle = 0.0
            if done and self.flowing and np.isnan(first := buffers[2][:done, len(kept) - len(self.flowing) :, 0]).any():
                i = int(np.argmax(np.isnan(first).any(axis=1)))  # where a function has no value for the first time
                k.c[keep, 0] = buffers[2][i, :, 0]
                k.c[p.clock, 0] = buffers[0][i] + (middle[i] if choice.implicit else 0.0)
                k.values(self.run_plan)
            t = float(k.c[p.clock, 0])
            self._present(t)
            if done:
                held.take(rows, k.c[held_slots, 0])
                rows += done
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
            if why == 7 or why in (3, 4) and choice.implicit and t != chosen_at and choice.stiff.select():
                if why == 7:
                    choice.stiff.select()
                chosen_at = t
                continue
            if why in (3, 4) and choice.implicit and not choice.forced:
                choice.leave()
                k.values(self.run_plan)
                continue
            if why == 4 and t - changed_at > 1e-9 * span and choice.enter():
                changed_at = t
                k.values(self.run_plan)
                continue
            if why == 3:
                failed = k.failed()
                step = (2, failed) if failed >= 0 else (9,)
                again = again + 1 if t == again_at else 0
                again_at = t
                if again in (0, 4):  # several conditions may have to change at the same time
                    try:
                        self._before()
                        self.event(t)
                        events.append(t)
                        continue
                    except NoSolution:
                        pass
                if step[0] == 2 and again < 4 and self._harder(failed):
                    continue
                raise NoSolution(self._complaint(step, t))
            if why == 6:
                bare = bare + 1 if t - bare_at <= 1e-6 * span + 2.0 * by else 1
                bare_at = t
                plain = np.isfinite(k.c[state_slots]).all()  # only what follows from the states has no series
                if exact_at != t and not np.isfinite(k.c[moving, 0]).all():
                    exact_at = t
                    if self._exactly(t, moving):
                        events.append(t)
                        continue
                if bare > 12 and not plain or not np.isfinite(k.c[moving, 0]).all():
                    raise NoSolution(f"A variable has no series at t = {t:g}: it begins to change there without a finite slope.")
                by = min(1e-10 * span * 4.0 ** min(bare, 12), stop - t)
                held.take(rows, k.c[held_slots, 0])
                rows += 1
                if plain:
                    k.lib.pm_lenient(k.handle, 1)
                    # After a kink the first short step finds a series. Rounding errors of a zero never will.
                    one = 1 if bare < 4 else min(100, room)
                    until = min(t + by, target) if bare < 4 else target
                    done, why = k.run(
                        self.run_plan, p.clock, until, tolerance, span, 1e-15, one, keep, *buffers, when, following
                    )  # fmt: skip
                    k.lib.pm_lenient(k.handle, 0)
                    series = buffers[2][:done].copy()
                    series[:, :, 1:][np.isnan(series[:, :, 1:]) & np.isfinite(series[:, :, :1])] = 0.0
                    parts.append((buffers[0][:done].copy(), buffers[1][:done].copy(), series))
                    rows += done - 1
                else:
                    parts.append((np.array([t]), np.array([by]), self._nudge(np.zeros(0, dtype=int), by, keep)[None]))
                origins.append(parts[-1][0])
                t = float(k.c[p.clock, 0])
                if why not in (0, 1) or why == 0 and t < target:
                    continue
            if why == 8:  # a function took another course: does that change a discrete variable?
                known, earlier = k.c[loud_slots, 0], k.c[self.pre[1], 0]
                k.values(self.run_plan)
                if not np.array_equal(known, k.c[loud_slots, 0]):
                    self._before()
                    steps_ = np.isin(self.pre[0], p.pre_steps)
                    k.c[self.pre[0][steps_], 0] = earlier[steps_]
                    self.event(t)
                    events.append(t)
                continue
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
                if p.belts:  # what leaves a belt from now on is looked for now, not in the middle of the next step
                    k.values(self.run_plan)
                if still > 20 and still % 10 == 0:
                    self._leap(t, still)
                samples = [x for x in next_sample if abs(x - t) <= 1e-12 * max(span, abs(t))]
                if samples:
                    t = min(samples)
                    k.c[p.clock, 0] = t
                if t - before <= 1e-13 * max(span, abs(t)) and self._undefined(kept_slots):
                    held.take(rows, k.c[held_slots, 0])
                    rows += 1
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
        if p.ends:  # the event at the end of a successful run
            self._before()
            k.c[p.terminal, 0] = 1.0
            self._settle_equal()
            self.event(t)
            k.c[p.terminal, 0] = 0.0
            events.append(t)
            k.values(self.run_plan)
        final = {v.id: float(k.c[p.slots[v.id], 0]) for v in (*kept, *steady, *s.parameters, *s.flat.open.values())}
        begin_, length, coefficients = (
            (np.concatenate(x) for x in zip(*parts)) if parts else (np.zeros(1), np.zeros(1), np.zeros((1, *width)))
        )
        origin = np.concatenate(origins) if origins else np.zeros(1)
        solid = length > 0
        if not parts:
            held.take(0, k.c[held_slots, 0])
        if solid.any():
            held.renumber(np.cumsum(solid) - solid)
            begin_, length, coefficients, origin = begin_[solid], length[solid], coefficients[solid], origin[solid]
        names = {v.name: s.value_of(v) for v in s.flat.variables}
        names.update({n: v for n, v in s.flat.parameters.items() if isinstance(v, (int, float, bool, g.Literal, str))})
        if self.derived:
            k.values(self.derived_plan)
            names.update({n: float(k.c[slot, 0]) for n, slot in self.derived.items()})
        names["time"] = s.time
        result = Result(
            s, names, begin_, length, origin, coefficients, column, final, t, events, list(dict.fromkeys(self.warnings)),
            {"prepare": self.preparation, "initialise": ready - begun, "solve": 0.0},
            {"steps": int(solid.sum()), "events": len(events), "states": len(s.states), "unknowns": len(s.unknowns)},
            self.stopped,
            choice.text(),
            held,
            Formulas(self.formulas),
        )  # fmt: skip
        result.warnings += _outside(result)
        result.times["solve"] = clock.perf_counter() - ready
        return result

    def _exactly(self, t: float, moving: np.ndarray) -> bool:
        """Compare without regard to rounding errors: sqrt(max(0, x)) has no value where x = -1e-18 still counts as
        positive. Whether everything has a value then."""
        k = self.kernel
        k.hint[:] = math.nan
        k.loosen(0.0)
        try:
            self._before()
            self.event(t)
            k.values(self.run_plan)
        except NoSolution:
            return False
        finally:
            k.loosen(1.0)
        return bool(np.isfinite(k.c[moving, 0]).all())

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
        if method == "implicit" and sim.program.belts:
            sim.warnings.append("The explicit series is used: the implicit method does not know spatialDistribution(...).")
            method = "explicit"
        self.sim, self.forced = sim, bool(method) or bool(sim.program.belts)
        self.states = bool(sim.system.states)
        self.implicit = method == "implicit" and self.states
        self.stiff: Any = None
        self.lengths = np.zeros(0)
        self.explicit_length = 0.0  # mean length of its steps
        self.portion = 100
        self.trial, self.tried = False, 0
        self.before = self.moved = 0.0  # work and time at the beginning of the trial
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
        self.stiff.h = self.explicit_length * 10 if self.explicit_length else 1e-6 * self.sim.unit

    def enter(self) -> bool:
        """The explicit series does not get any further; whether there is another way."""
        if self.implicit or self.forced or not self.states:
            return False
        self.implicit, self.trial, self.portion, self.tried = True, False, 500, 0
        self.begin()
        self.before, self.moved = self.stiff.work(), 0.0
        return True

    def leave(self) -> None:
        """The implicit method does not get any further."""
        self.implicit = self.trial = False
        self.wait, self.portion, self.tried = 3000, 1000, 0

    def report(self, done: int, moved: float, left: float, why: int) -> None:
        """Compare the methods by the time that they cover in a step."""
        self.used[self.implicit] += done
        if self.forced or not self.states:
            return
        mean = moved / max(done, 1)
        if not self.implicit:
            self.explicit_length = mean
            self.wait -= done
            if self.wait <= 0 and done >= 40 and left > 300 * mean:
                self.implicit, self.trial, self.portion = True, True, 25
                self.begin()
                self.before, self.moved = self.stiff.work(), 0.0
            return
        self.moved += moved
        self.tried += done
        if self.tried >= (15 if self.trial else 500) or self.trial and why == 3:
            now = self.stiff.work()
            other = self.explicit_length * (now - self.before)  # how far the explicit series would have come
            if self.trial and (self.moved < other or why == 3):
                self.implicit, self.wait, self.portion = False, 3000, 1000
            elif not self.trial and self.moved < 0.5 * other:
                self.implicit, self.wait, self.portion = False, 200, 200
            else:
                self.portion = 500
            self.trial, self.tried, self.moved, self.before = False, 0, 0.0, now


def _needed(system: System) -> set[int]:
    """The variables on which the course of the model depends; the others are only results."""
    of = {system.unknowns[k].id: b for b in system.blocks for k in b.unknowns}
    roots: list[Any] = [c[-1] for c in system.chains if len(c) > 1]
    roots += [x for v, x, _ in (*system.discrete, *system.dependent) for x in (v, x)]
    roots += [x for r in system.reinits for x in (r.active, r.var, r.value)] + [x[0] for x in (*system.stops, *system.actions)]
    roots += [x for c in system.checks for x in (c.guard, c.test)]
    roots += [x for e in system.remaining for x in (e.left, e.right)]
    out: set[int] = set()
    seen: dict[int, Any] = {}
    while roots:
        found = g._unknown(roots, seen)
        seen.update((n.id, n) for n in found)
        out.update(n.id for n in found if n.op == "var")
        blocks = {id(b): b for n in found if (b := of.get(n.id)) is not None}
        roots = [x for b in blocks.values() for i in b.equations for x in (system.equations[i].left, system.equations[i].right)]
    return out


def _terms(e: Equation, v: Var, slots: dict[int, int]) -> list[int]:
    """Where the terms of the sum are that gives `v`, as far as they are variables or have been computed anyway."""
    single, others, _ = summands(g.sub(e.left, e.right))
    if v not in single or len(single) + len(others) < 3 or abs(single[v]) != 1.0:
        return []
    return [slots[n.id] for n in (*single, *others) if n is not v and n.id in slots]


def _polar(system: System) -> set[int]:
    """Angles and lengths of vectors: they jump or have a kink where the vector is zero for a moment."""
    out = set()
    for b in system.blocks:
        if len(b.unknowns) == 1:
            v, e = system.unknowns[b.unknowns[0]], system.equations[b.equations[0]]
            nodes = g.walk([e.left, e.right])
            tops = [x for x in (e.left, e.right) if isinstance(x, Node)]
            if any(n.op == "atan2" for n in nodes) or any(n.op == "sqrt" for n in tops):
                out.add(v.id)
    return out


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


def _heard(system: System, flowing: list[Var]) -> bool:
    """Whether something happens when one of these variables changes."""
    ids = {v.id for v in flowing}
    uses = Uses(lambda n: n.id in ids)
    roots = [x for v, x, _ in system.discrete if v.id not in ids] + [x for _, x, _ in system.dependent]
    roots += [x for r in system.reinits for x in (r.active, r.value)]
    roots += [x for y in (*system.stops, *system.actions) for x in y[:-1]]
    roots += [x for c in system.checks for x in (c.guard, c.test)]
    everything = g.walk([*roots, *(x for e in system.equations for x in (e.left, e.right))])
    events = [n for n in everything if n.extra and n.op in ("<", "<=", ">", ">=", "==", "<>")]
    return any(uses(x) for x in (*roots, *events))


def _outside(result: Result, most: int = 5) -> list[str]:
    """Messages about variables that leave their limits `min` and `max`, judged by one value in each step and that at the end."""
    out, seen = [], set()
    times = np.append(result.origin, result.end)
    powers = (result.end - result.origin[-1:]) ** np.arange(result.coefficients.shape[2])
    steps = np.arange(len(result.origin))
    for v in result.system.flat.variables:
        limits = [x if isinstance(x, (int, float)) and not isinstance(x, bool) else None for x in (v.min, v.max)]
        if v.type not in ("R", "I") or limits == [None, None]:
            continue
        x = result.names[v.name]
        if not isinstance(x, Var):
            continue
        if x.id in result.column:
            course = result.coefficients[:, result.column[x.id]]
            values = np.append(course[:, 0], course[-1:] @ powers)
        elif result.formulas is not None and x.id in result.formulas.of:
            values = result._of(x, times)
        elif result.held is not None and x.id in result.held.place:
            values = result.held(x.id, steps)
        else:
            values = np.full(1, result.final.get(x.id, np.nan))
        for name, limit, sign in zip(("min", "max"), limits, (1, -1)):
            if limit is None or abs(limit) > 1e300 or (x.id, name, limit) in seen:
                continue
            seen.add((x.id, name, limit))
            wrong = sign * (limit - values) > 1e-6 * max(abs(limit), nominal(v))
            if wrong.any():
                k = int(np.argmax(wrong))
                out.append(f"{v.name!r} leaves its limits at t = {times[k]:.6g}: {values[k]:.6g}, {name} = {limit:.6g}.")
    return out if len(out) <= most else [*out[:most], f"{len(out) - most} more variables leave their limits."]


def simulate(flat: Flat, times: Iterable[float] | None = None, **options: Any) -> Result:
    """Solve with the settings of the model's `experiment` annotation unless others are given."""
    settings = flat.experiment
    begin = float(options.pop("start", settings.get("StartTime", 0.0)))
    end = float(options.pop("stop", settings.get("StopTime", begin + 1.0)))
    order = options.pop("order", 14)
    sim = Simulation(flat, order)
    try:
        return sim.run(begin, end, **options)
    except (NoStart, AssertionFailed) as e:
        assumed = set(sim.initial.assumed) & set(sim.initial.chosen)
        if sim.started or not isinstance(e, NoStart) and not assumed:
            raise
        failure = e
    ways = [{"joint": True}] if isinstance(failure, NoStart) else []
    if assumed:  # zero for states of which the model says nothing
        ways += [{"given": True}, {"given": True, "joint": True}]
    for way in ways:
        sim = Simulation(flat, order, **way)
        try:
            return sim.run(begin, end, **options)
        except (NoStart, AssertionFailed):
            if sim.started:
                raise
    raise failure from None
