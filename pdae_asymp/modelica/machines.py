"""State machines (chapter 17 of the specification), translated to clocked equations.

A state is a block instance that takes part in transition(...). For each machine a few clocked variables say which state
is active, following the model StateMachineSemantics of 17.3.4. An equation inside a state then holds at the ticks at
which the state is active, `previous(x)` is the start value when the state of x is reset, and the definitions of a
variable by several states are merged into one. The module `clocks` does the rest.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from . import graph as g
from .graph import ModelError, Node, Var

if TYPE_CHECKING:
    from .flatten import Equation, Flattener


class Transition:
    __slots__ = ("source", "target", "condition", "immediate", "reset", "synchronize", "priority", "at")

    def __init__(self, source: str, target: str, condition: Any, options: dict[str, Any], at: str) -> None:
        self.source, self.target, self.condition, self.at = source, target, condition, at
        self.immediate, self.reset = options.get("immediate", True), options.get("reset", True)
        self.synchronize, self.priority = options.get("synchronize", False), options.get("priority", 1)


class Machine:
    """States that transitions connect."""

    def __init__(self, states: list[str], transitions: list[Transition], parent: str) -> None:
        self.states, self.transitions, self.parent = states, transitions, parent
        self.active: Any = True
        self.restart: Any = False
        self.state: Any = None
        self.final = [i + 1 for i, n in enumerate(states) if not any(t.source == n for t in transitions)]


class Machines:
    def __init__(self, world: Flattener) -> None:
        self.world, self.flat = world, world.flat
        self.active: dict[str, Any] = {}  # state: whether it is active
        self.reset: dict[str, Any] = {}
        self.counts: dict[str, Var] = {}
        self.entries: dict[str, Var] = {}
        self.enters: dict[str, Any] = {}

    def nearest(self, path: str) -> str:
        """The innermost state that contains a component or a variable, or nothing."""
        while path:
            if path in self.active:
                return path
            path = path.rpartition(".")[0]
        return ""

    def helper(self, name: str, kind: str, start: Any) -> Var:
        v = self.world.helper(name, kind, "discrete")
        v.start = start
        return v

    def define(self, v: Var, value: Any) -> Var:
        from .flatten import Equation

        self.flat.equations.append(Equation(v, value, "a state machine"))
        return v

    # -------------------------------------------------------------------------------------------- the machines

    def machines(self) -> list[Machine]:
        world = self.world
        names = dict.fromkeys(n for t in world.transitions for n in (t.source, t.target))
        names |= dict.fromkeys(world.initial_states)
        group = {n: n for n in names}

        def root(n: str) -> str:
            while group[n] != n:
                n = group[n]
            return n

        for t in world.transitions:
            group[root(t.source)] = root(t.target)
        self.active = dict.fromkeys(names)
        out = []
        for r in dict.fromkeys(map(root, names)):
            states = [n for n in names if root(n) == r]
            first = [n for n in states if n in world.initial_states]
            if len(first) != 1:
                raise ModelError(
                    f"The state machine with the state {states[0]!r} needs exactly one initialState(...), not {len(first)}."
                )
            states = [first[0], *(n for n in states if n != first[0])]
            transitions = [t for t in world.transitions if root(t.source) == r]
            for n in states:
                ranks = [t.priority for t in transitions if t.source == n]
                if len(set(ranks)) != len(ranks):
                    raise ModelError(f"All transitions that leave the state {n!r} need different priorities.")
            transitions.sort(key=lambda t: -t.priority)
            parents = {self.nearest(n.rpartition(".")[0]) for n in states}
            if len(parents) > 1:
                raise ModelError(f"The states {states[0]!r} and {states[1]!r} of one machine are on different levels.")
            out.append(Machine(states, transitions, parents.pop()))
        return sorted(out, key=lambda m: m.states[0].count("."))

    def resolve(self) -> None:
        machines = self.machines()
        self.world.synchronous = True
        for m in machines:
            m.active = self.active[m.parent] if m.parent else True
            m.state = self.helper("state", "I", 1)
            for i, n in enumerate(m.states):
                here = g.compare("==", m.state, i + 1, False)
                self.active[n] = self.define(self.helper(f"active({n})", "B", False), g.and_(m.active, here))
        for m in machines:
            m.restart = self.reset[m.parent] if m.parent else self._first(m)
            self._machine(m, [x for x in machines if x.parent])
        self._equations()
        for n, v in self.counts.items():
            before = self._before(v)
            self.define(v, g.choose(self.active[n], g.choose(self.enters[n], 1, g.add(before, 1)), before))
        for n, v in self.entries.items():
            self.define(v, g.choose(g.and_(self.active[n], self.enters[n]), self.flat.time, self._before(v)))

    @staticmethod
    def _first(m: Machine) -> Node:
        return g.node("firstTick", (m.state,), "B")

    @staticmethod
    def _before(v: Any) -> Any:
        return g.node("previous", (v,), v.type, v.extra)

    def _machine(self, m: Machine, inner: list[Machine]) -> None:
        """The equations of 17.3.4."""
        define, helper, before = self.define, self.helper, self._before
        following = helper("next state", "I", 1)
        selected = define(helper("selected", "I", 1), g.choose(m.restart, 1, before(following)))
        number = {n: i + 1 for i, n in enumerate(m.states)}
        now: Any = 0
        later: Any = 0
        for i, t in enumerate(m.transitions):
            c = self._answers(t.condition, t)
            if t.synchronize:
                for x in inner:
                    if x.parent == t.source:
                        state = before(x.state) if t.immediate else x.state
                        done: Any = False
                        for k in x.final:
                            done = g.or_(done, g.compare("==", state, k, False))
                        c = g.and_(c, done)
            source = selected if t.immediate else following
            c = define(helper("transition", "B", False), g.and_(g.compare("==", source, number[t.source], False), c))
            if t.immediate:
                now = g.choose(c, i + 1, now)
            else:
                later = g.choose(c, i + 1, later)
        waiting = define(helper("waiting", "I", 0), later) if isinstance(later, Node) else 0
        delayed = before(waiting) if isinstance(waiting, Node) else 0
        fired: Any = g.choose(g.compare(">", delayed, now, False), delayed, now)
        if isinstance(fired, Node):
            fired = define(helper("fired", "I", 0), fired)
        target: Any = selected
        again: Any = False
        for i, t in enumerate(m.transitions):
            this = g.compare("==", fired, i + 1, False)
            target = g.choose(this, number[t.target], target)
            if t.reset:
                again = g.or_(again, this)
        define(m.state, g.choose(m.restart, 1, target))
        define(following, g.choose(m.active, m.state, before(following)))
        again = define(helper("reset", "B", False), g.or_(m.restart, again))
        for n in m.states:
            left = helper(f"to be reset({n})", "B", False)
            open_ = g.or_(m.restart, before(left))
            here = g.compare("==", m.state, number[n], False)
            define(left, g.choose(m.active, g.and_(g.not_(here), open_), before(left)))
            self.reset[n] = define(helper(f"reset({n})", "B", False), g.and_(self.active[n], g.or_(again, open_)))
            self.enters[n] = g.or_(m.restart, g.compare(">", fired, 0, False))

    # -------------------------------------------------------------------------------------------- questions

    def _count(self, n: str) -> Var:
        v = self.counts.get(n)
        if v is None:
            v = self.counts[n] = self.helper(f"ticks in({n})", "I", 0)
        return v

    def _entry(self, n: str) -> Var:
        v = self.entries.get(n)
        if v is None:
            v = self.entries[n] = self.helper(f"entry({n})", "R", 0.0)
        return v

    def _answers(self, e: Any, t: Transition | None = None) -> Any:
        """The expression with the values of activeState, ticksInState and timeInState."""
        if not isinstance(e, Node):
            return e
        new: dict[int, Any] = {}
        for n in g.walk([e]):
            if n.op == "active":
                if n.extra not in self.active:
                    raise ModelError(f"{n.extra!r} is not a state of a state machine.")
                new[n.id] = self.active[n.extra]
            elif n.op in ("ticksin", "timein"):
                place = t.source if t is not None else self.nearest(n.extra[0])
                if not place:
                    raise ModelError("ticksInState() and timeInState() are possible in a state only.")
                v = self._count(place) if n.op == "ticksin" else self._entry(place)
                if t is not None and t.immediate:  # whether the state is left now is not known yet
                    v = self._before(v)
                    new[n.id] = g.add(v, 1) if n.op == "ticksin" else g.sub(self.flat.time, v)
                else:
                    new[n.id] = v if n.op == "ticksin" else g.sub(self.flat.time, v)
        return g.substitute([e], new)[0] if new else e

    # -------------------------------------------------------------------------------------------- equations

    def _equations(self) -> None:
        from .flatten import Equation

        flat = self.flat
        same = self._same_variables()
        merged: dict[int, tuple[Var, list[tuple[Any, Any]], str]] = {}
        places: dict[int, str] = {}
        for c, begin, end in self.world.ranges:
            if place := self.nearest(c.name):
                places |= {id(e): place for e in flat.equations[begin:end]}
        done: dict[int, Any] = {}
        rest: list[Equation] = []
        for e in flat.equations:
            place = places.get(id(e), "")
            e.left, e.right = (self._previous(self._answers(x), same, done) for x in (e.left, e.right))
            if not place:
                rest.append(e)
                continue
            local = place + "."
            v, value = e.left, e.right
            if not (isinstance(v, Var) and not v.name.startswith(local)) and isinstance(value, Var):
                if not value.name.startswith(local) and not isinstance(v, Var):
                    v, value = value, v
            if isinstance(v, Var) and not v.name.startswith(local):
                merged.setdefault(v.id, (v, [], e.at))[1].append((self.active[place], value))
                continue
            e.active, e.scope = self.active[place], local
            rest.append(e)
        for v, values, at in merged.values():
            value = self._last(v)
            for active, x in values:
                value = g.choose(active, g.to_real(x) if v.type == "R" else x, value)
            rest.append(Equation(v, value, at))
        for sources, others in self.world.merged:
            if not all(self.nearest(v.name) for v in sources):
                names = ", ".join(repr(v.name) for v in sources[:3])
                raise ModelError(f"A connection has several sources of its signal: {names}.")
            lead = others[0] if others else self.helper("connected", sources[0].type, sources[0].start)
            value = self._last(lead)
            for v in sources:
                value = g.choose(self.active[self.nearest(v.name)], v, value)
            rest.append(Equation(lead, value, "connect"))
            rest += [Equation(v, lead, "connect") for v in others[1:]]
        flat.equations = rest
        gone = set(same)
        flat.variables = [v for v in flat.variables if v.id not in gone]
        for c in flat.checks:
            c.guard, c.test = (self._previous(self._answers(x), same, done) for x in (c.guard, c.test))

    def _last(self, v: Var) -> Any:
        """The value that a variable keeps while no state gives it another one."""
        place = self.nearest(v.name)
        return g.choose(self.reset[place], _start(v), self._before(v)) if place else self._before(v)

    def _same_variables(self) -> dict[int, Var]:
        """`inner outer output v` of a state is the variable v outside: its states work for that one."""
        same: dict[int, Var] = {}
        for own, other in self.world.double:
            if self.nearest(own.name.rpartition(".")[0]):
                same[own.id] = other
        for k, v in same.items():
            while v.id in same:
                v = same[v.id]
            same[k] = v
        return same

    def _previous(self, e: Any, same: dict[int, Var], done: dict[int, Any]) -> Any:
        """With the start value instead of the previous one at a reset."""
        if not isinstance(e, Node):
            return e
        for n in g.walk([e]):
            if n.id in done:
                continue
            args = tuple(done[a.id] if isinstance(a, Node) else a for a in n.args)
            if n.id in same:
                done[n.id] = same[n.id]
            elif n.op == "previous" and isinstance(args[0], Var) and (place := self.nearest(args[0].name)):
                x = args[0]
                done[n.id] = g.choose(self.reset[place], _start(x), g.node("previous", (x,), n.type, n.extra))
            else:
                done[n.id] = n if all(x is y for x, y in zip(args, n.args)) else g.rebuild(n, args)
        return done[e.id]


def _start(v: Var) -> Any:
    if v.start is not None:
        return v.start
    return g.Literal(v.enum, 1) if v.type == "E" else {"R": 0.0, "I": 0, "B": False, "S": ""}[v.type]


def options(named: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    """The optional arguments of transition(...), which must be known before the simulation."""
    kinds = {"immediate": "B", "reset": "B", "synchronize": "B", "priority": "I"}
    out = {}
    for k, v in named:
        if k not in kinds:
            raise ModelError(f"transition(...) has no argument {k!r}.")
        if isinstance(v, Node) or g.kind(v) != kinds[k]:
            raise ModelError(f"The argument {k!r} of transition(...) has the wrong type or depends on a variable.")
        out[k] = v
    if out.get("priority", 1) < 1:
        raise ModelError("The priority of a transition must be 1 or more.")
    return out
