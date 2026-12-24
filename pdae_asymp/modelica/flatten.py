"""From the instance tree to a flat model: scalar variables, equations and events (5.6.2, chapters 8, 9 and 11)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import graph as g
from . import syntax as s
from .connect import Connections
from .evaluate import Env, Evaluator, ExternalValue, Frame, Opaque
from .graph import ModelError, Node, Unsupported, Var
from .instance import BREAK, DISABLED, Comp, Elem, Given, Mod, Scope, Source, component
from .library import Library, experiment, split_name
from .rules import check_block, check_connector
from .units import Checker
from .values import Rec, array, choose, elements, mapped, plain


@dataclass
class Equation:
    """`left = right` for single values."""

    left: Any
    right: Any
    at: str = ""
    guard: Any = True
    clock: Any = None  # of a when clause with a clock
    active: Any = True  # whether the state is active that contains the equation
    scope: str = ""  # this state

    def __repr__(self) -> str:
        return f"{g.text(self.left)} = {g.text(self.right)}"


@dataclass
class Check:
    """An assertion: while `guard` holds, `test` must hold as well."""

    guard: Any
    test: Any
    message: Any
    level: str


@dataclass
class Reinit:
    active: Any
    var: Var
    value: Any


@dataclass
class Flat:
    """A model without structure."""

    name: str
    variables: list[Var] = field(default_factory=list)
    equations: list[Equation] = field(default_factory=list)
    initial: list[Equation] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    reinits: list[Reinit] = field(default_factory=list)
    stops: list[tuple[Any, Any]] = field(default_factory=list)  # terminate(...): condition and message
    actions: list[tuple] = field(default_factory=list)  # calls for their effect: condition, arguments, the call
    parameters: dict[str, Any] = field(default_factory=dict)
    experiment: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    description: str = ""
    time: Node | None = None
    comments: dict[str, str] = field(default_factory=dict)
    units: list[str] | None = None  # contradictions between units, if they were looked for
    homotopy: bool = False  # whether homotopy(actual, simplified) occurs, of which the actual expression was taken
    path: Var | None = None  # the parameter that leads from the simplified expressions to the actual ones
    open: dict[str, Var] = field(default_factory=dict)  # parameters whose values are set for each simulation

    def counts(self) -> tuple[int, int]:
        """Numbers of unknowns and of equations."""
        return sum(1 for v in self.variables if v.variability not in ("parameter", "constant")), len(self.equations)


class Flattener(Evaluator):
    """The evaluator with everything that has a meaning only inside a model."""

    def __init__(self, library: Library) -> None:
        super().__init__(library)
        self.clock = g.node("time", (), "R")
        self.flat = Flat("")
        self.initial_section = False
        self.top: Comp | None = None
        self.connections = Connections(self)
        self.stage = ""
        self.helpers = 0
        self._bound: set[int] = set()
        self._truths: dict[int, Var] = {}
        self.synchronous = False
        self.transitions: list[Any] = []
        self.initial_states: list[str] = []
        self.merged: list[tuple[list[Var], list[Var]]] = []  # outputs of several states that are connected
        self.double: list[tuple[Var, Var]] = []  # `inner outer` variables: the one inside and the one outside
        self.ranges: list[tuple[Comp, int, int]] = []  # which equations a component contributes
        self.clock_of_algorithm: Any = None
        self._at_events: set[int] = set()  # variables that when clauses assign
        self._slopes: dict[int, Any] = {}
        self._derived: dict[int, Var] = {}
        self._continuous_pre: list[tuple[Var, str]] = []
        self.frame_start: dict[str, Any] = {}
        self.hooks["Connections"] = self._connections_call

    # ----------------------------------------------------------------------------------------- the whole model

    def flatten(
        self, name: str, changes: Mapping[str, Any] | None = None, units: bool = False, open_: Iterable[str] = (),
        path: bool = False,
    ) -> Flat:  # fmt: skip
        """The flat model of a class, with changed parameters such as `{"r1.R": 5}`; `units` compares the units as well.
        The parameters `open_` keep their names instead of getting values. `path` keeps both expressions of homotopy(...)."""
        g.fresh()
        self.clock = g.node("time", (), "R")
        found = self.absolute(tuple(split_name(name)))
        if found is None or not found.is_class:
            raise ModelError(f"No model {name!r} is known.")
        if found.tree.partial:
            raise ModelError(f"{name!r} is partial and cannot be simulated.")
        if found.tree.kind in ("function", "package", "type", "operator") or found.simple():
            raise ModelError(f"{name!r} is a {found.tree.kind}, not a model.")
        self.flat = flat = Flat(name, time=self.clock, description=found.tree.comment)
        self.changes = dict(changes or {})
        self.open = dict.fromkeys(open_)  # type: ignore[assignment]
        self.path = Var("$path", "R", "parameter") if path else None
        top = self.top = Comp("", found, None)
        top.type = found
        top.scope = found.scope(_as_mods(self.changes, self.root), top)
        top.scope.open()
        for key in self.changes:
            if top.scope.local(split_name(key)[0]) is None:
                raise ModelError(f"{name!r} has no element {key!r}.")
        parts = self._instances(top)
        self.stage = "connect"
        for c in parts:
            self._sections(c, self._gather)
        self.connections.build(parts)
        parts = self._instances(top)
        self.stage = "equations"
        for use in (self._bindings, lambda c: self._sections(c, self._section)):
            for c in parts:
                before = len(flat.equations)
                use(c)
                self.ranges.append((c, before, len(flat.equations)))
        self.connections.equations(flat.equations)
        for c in parts:
            kind = c.scope.kind()
            if kind == "connector" and not (c.parent is not None and c.parent.is_connector) and not c.scope.is_expandable():
                check_connector(c, self.comp_value)
            elif kind == "block":
                check_block(c)
        for check in self.later:
            check()
        self._collect_variables(parts)
        if self.open:
            missing = next((k for k, v in self.open.items() if v is None), None)  # type: ignore[union-attr]
            if missing is not None:
                raise ModelError(f"{name!r} has no parameter {missing!r}.")
            flat.open = self.open  # type: ignore[assignment]
        flat.homotopy = self.homotopies > 0
        if self.path is not None:
            flat.path = flat.open[self.path.name] = self.path
        if self.transitions or self.initial_states:
            self._machines(parts)
        self._check_discrete()
        self._finish()
        if units or self.unit_numbers:
            checker = Checker(self)
            found_conflicts = checker.check(parts)
            if checker.literals:
                raise ModelError(f"{checker.literals[0]} Numbers with units are converted in declarations only.")
            flat.units = found_conflicts if units else None
        flat.experiment = self._experiment(found)
        flat.warnings = list(dict.fromkeys([*self.library.other_versions(), *self.warnings]))
        return flat

    def _experiment(self, found: Elem) -> dict[str, Any]:
        for scope in reversed(list(found.static().open().classes_inherited())):
            settings = experiment(scope.tree)
            if settings:
                return settings
        return {}

    def _instances(self, top: Comp) -> list[Comp]:
        """All components with parts, the model itself first."""
        out: list[Comp] = []
        seen: set[int] = set()

        def visit(c: Any) -> None:
            self.check_time()
            if isinstance(c, np.ndarray):
                for x in c.flat:
                    visit(x)
            elif c is not DISABLED and c.kind == "" and id(c) not in seen:
                seen.add(id(c))
                out.append(c)
                for m in list(c.members()):
                    visit(m)

        visit(top)
        return out

    def _sections(self, c: Comp, use: Any) -> None:
        for scope in c.scope.classes_inherited():
            for word, initial, body in scope.tree.sections:
                use(word, initial, body, Env(scope))

    # ------------------------------------------------------------------------------- first pass: connections

    def _gather(self, word: str, initial: bool, body: list, env: Env) -> None:
        if word == "equation" and not initial:
            self._gather_from(body, env)

    def _gather_from(self, body: list, env: Env) -> None:
        for e in body:
            kind = type(e)
            if kind is s.Connect:
                if not self._cut(e, env.scope):
                    self.connections.add(e, env)
            elif kind is s.For:
                if _mentions(e.body):
                    self._loop(e.loops, e.body, env, self._gather_from)
            elif kind is s.IfBlock:
                if not _mentions([b for _, b in e.branches]):
                    continue
                for test, inner in e.branches:
                    if test is not None and _mentions_root(test):
                        break  # these branches hold equations only
                    c = True if test is None else self.ev(test, env)
                    if isinstance(c, Node):
                        if any(type(x) is s.Connect for _, b in e.branches for x in b):
                            raise ModelError(f"connect(...) cannot depend on a variable{self.place(e, env.scope)}.")
                        break
                    if c:
                        self._gather_from(inner, env)
                        break
            elif kind is s.Do and s.dotted(e.call.name).lstrip(".").startswith("Connections."):
                self.connections.statement(e.call, env)

    def _cut(self, e: s.Connect, scope: Scope) -> bool:
        """Whether a connection was removed by `extends A(break connect(a, b))`."""
        names = {s.show(e.left), s.show(e.right)}
        if scope.without and ({e.left.parts[0][0], e.right.parts[0][0]} & scope.without):
            return True
        return any({s.show(x.left), s.show(x.right)} == names for x in scope.cut)

    def _loop(self, loops: list, body: list, env: Env, use: Any) -> None:
        name, values = self.iterator(loops[0], [*body, *(r for _, r in loops[1:])], env)
        if any(
            isinstance(v, Node) and any(x.variability not in ("parameter", "constant") for x in g.variables(v)) for v in values
        ):
            raise ModelError(f"The range of {name!r} in a for-equation must be known before the simulation")
        for v in values:
            inner = env.inside({name: v})
            if len(loops) > 1:
                self._loop(loops[1:], body, inner, use)
            else:
                use(body, inner)

    def _connections_call(self, e: s.Call, env: Env) -> Any:
        return self.connections.question(e, env)

    # ------------------------------------------------------------------------------- second pass: equations

    def _bindings(self, c: Comp) -> None:
        """Declaration equations such as `Real v = p.v - n.v`."""
        for m in c.members():
            if not isinstance(m, Comp) or not m.kind or m.kind == "X" or id(m) in self._bound:
                continue
            self._bound.add(id(m))  # an inner element is a member of all that refer to it
            if m.variability in ("constant", "parameter"):
                self.comp_value(m)
                continue
            value = self.comp_value(m)
            mod = m.mod
            if mod is not None and mod.source is not None and mod.source is not BREAK:
                try:
                    self.flowing = True
                    given = self.convert(self.given(m), m.kind, m.name, m.enum)
                except Opaque:
                    raise ModelError(f"The value of {m.name!r} cannot be found.") from None
                finally:
                    self.flowing = False
                if np.shape(given) != np.shape(value):
                    raise ModelError(
                        f"{m.name!r} has the size {list(np.shape(value))}, but its value has the size {list(np.shape(given))}."
                    )
                self._equate(value, given, self.flat.equations, m.name)
            elif c is self.top and m.causality == "input":
                for v in elements(value):
                    start = m.attributes.get("start")
                    given = start.get() if start is not None and start.source else None
                    if isinstance(given, np.ndarray):
                        given = given.flat[0].item()
                    known = (
                        given
                        if given is not None
                        else g.fallback(m.kind, *(self.attribute(m, x, m.dims or ()) for x in ("min", "max")), m.enum)
                    )
                    self.flat.equations.append(Equation(v, g.to_real(known) if m.kind == "R" else known, m.name))
                self.warnings.append(f"The input {m.name!r} of the model has no value from outside; its start value is used.")

    def _section(self, word: str, initial: bool, body: list, env: Env) -> None:
        self.initial_section, self.flowing = initial, not initial
        out = self.flat.initial if initial else self.flat.equations
        if word == "algorithm":
            self._algorithm(body, env, out)
        else:
            self._equations(body, env, out)
        self.initial_section = self.flowing = False

    def _equations(self, body: list, env: Env, out: list[Equation]) -> None:
        for e in body:
            try:
                self._equation(e, env, out)
            except ModelError as exc:
                text = str(exc)
                where = self.place(e, env.scope)
                if " at line " in text or not where:
                    raise
                raise type(exc)(f"{text.rstrip('.')}{where}.") from None
            except Opaque:
                raise ModelError(f"The course of an equation depends on variables{self.place(e, env.scope)}.") from None

    def _equation(self, e: s.Tree, env: Env, out: list[Equation]) -> None:
        self.check_time()
        kind = type(e)
        at = self.place(e, env.scope)
        if kind is s.Equal:
            if isinstance(e.left, s.Tuple):
                values = self.call_all(e.right, env) if isinstance(e.right, s.Call) else None
                if values is None:
                    raise ModelError("Several variables can only be equal to the results of a function")
                values = values if isinstance(values, tuple) else (values,)
                if len(e.left.items) > len(values):
                    raise ModelError(f"The function gives {len(values)} value(s) for {len(e.left.items)} variables")
                for x, v in zip(e.left.items, values):
                    if x is not None:
                        self._equate(self.ev(x, env), v, out, at)
                return
            left, right = self.ev(e.left, env), self.ev(e.right, env)
            self._equate(left, right, out, at)
        elif kind is s.Connect:
            if self.in_when:
                raise ModelError("connect(...) is not possible in a when clause")
        elif kind is s.For:
            self._loop(e.loops, e.body, env, lambda b, inner: self._equations(b, inner, out))
        elif kind is s.IfBlock:
            self._if_equation(e, env, out)
        elif kind is s.When:
            if self.in_when:
                raise ModelError("A when clause cannot stand inside another one")
            if self.initial_section:
                raise ModelError("A when clause is not possible among initial equations")
            self._when_equation(e, env, out)
        elif kind is s.Do:
            self._procedure(e.call, env)
        else:
            raise ModelError("This is not an equation")

    def _equate(self, a: Any, b: Any, out: list[Equation], at: str) -> None:
        """One equation for each single value in two values of the same structure."""
        if isinstance(a, (np.ndarray, Rec)) or isinstance(b, (np.ndarray, Rec)):
            if isinstance(a, np.ndarray) != isinstance(b, np.ndarray) or isinstance(a, np.ndarray) and a.shape != b.shape:
                raise ModelError(f"The two sides of an equation have different sizes: {_size(a)} and {_size(b)}")
            if isinstance(a, np.ndarray):
                for x, y in zip(elements(a), elements(b)):
                    self._equate(x, y, out, at)
                return
            if not (isinstance(a, Rec) and isinstance(b, Rec)) or a.fields.keys() != b.fields.keys():
                raise ModelError("The two sides of an equation have different types")
            for k, x in a.fields.items():
                self._equate(x, b.fields[k], out, at)
            return
        if isinstance(a, ExternalValue) or isinstance(b, ExternalValue):
            raise ModelError("An external object cannot stand in an equation")
        ka, kb = g.kind(a), g.kind(b)
        if ka != kb and not {ka, kb} <= {"R", "I"}:
            raise ModelError(f"The two sides of an equation have different types: {g.text(a)} = {g.text(b)}")
        if not isinstance(a, Node) and not isinstance(b, Node):
            if g.rank(a) != g.rank(b) and not (ka in "RI" and abs(a - b) <= 1e-12 * max(abs(a), abs(b))):
                raise ModelError(f"An equation can never hold: {g.text(a)} = {g.text(b)}")
            out.append(Equation(a, b, at)) if not self.initial_section else None
            return
        out.append(Equation(a, b, at))

    def _if_equation(self, e: s.IfBlock, env: Env, out: list[Equation]) -> None:
        branches: list[tuple[Any, list[Equation]]] = []
        before = self.guard
        taken: Any = False
        for test, body in e.branches:
            c = True if test is None else self.ev(test, env)
            self.need_boolean(c, test)
            if c is False:
                continue
            found: list[Equation] = []
            if c is True and not branches:
                self._equations(body, env, out)
                return
            self.guard = g.and_(before, g.and_(c, g.not_(taken)))
            try:
                self._equations(body, env, found)
            finally:
                self.guard = before
            branches.append((c, found))
            taken = g.or_(taken, c)
            if c is True:
                break
        if not branches or not any(found for _, found in branches):
            return
        if branches[-1][0] is not True:
            branches.append((True, []))
        counts = {len(found) for _, found in branches}
        if len(counts) != 1:
            raise ModelError("All branches of an if-equation need the same number of equations")
        order = [x.left.id for x in branches[0][1] if isinstance(x.left, Var)]
        rows = [{x.left.id: x for x in found if isinstance(x.left, Var)} for _, found in branches]
        if len(order) == len(branches[0][1]) and all(len(x) == len(order) and x.keys() == set(order) for x in rows):
            branches = [(c, [x[k] for k in order]) for (c, _), x in zip(branches, rows)]  # the order may differ
        for row in zip(*(found for _, found in branches)):
            lefts = {id(x.left) if isinstance(x.left, Node) else x.left for x in row}
            if len(lefts) == 1:
                right = row[-1].right
                for (c, _), x in reversed(list(zip(branches[:-1], row[:-1]))):
                    right = g.choose(c, x.right, right)
                out.append(Equation(row[0].left, right, row[0].at))
                continue
            if any(g.kind(v) not in "RI" for x in row for v in (x.left, x.right)):
                self._discrete_branches(branches, row, out)
                continue
            rest = g.sub(row[-1].left, row[-1].right)
            for (c, _), x in reversed(list(zip(branches[:-1], row[:-1]))):
                rest = g.choose(c, g.sub(x.left, x.right), rest)
            out.append(Equation(rest, 0.0, row[0].at))

    def _discrete_branches(self, branches, row, out) -> None:
        raise ModelError("The branches of an if-equation for Boolean or Integer variables must define the same variables")

    # ----------------------------------------------------------------------------------------------- events

    def _truth(self, c: Any) -> Node:
        """A Boolean variable that holds a condition, so that its previous value is known."""
        if c.op == "var":
            return c
        v = self._truths.get(c.id)
        if v is None:
            v = self._truths[c.id] = self.helper("condition", "B", "discrete")
            self.flat.equations.append(Equation(v, c, "a when clause"))
        return v

    def helper(self, name: str, kind: str, variability: str) -> Var:
        self.helpers += 1
        v = Var(f"${name}{self.helpers}", kind, variability)
        v.protected = True
        self.flat.variables.append(v)
        return v

    def _edges(self, test: Any, env: Env) -> Any:
        """The moments at which a condition, or one of several, becomes true."""
        value = self.ev(test, env)
        out: Any = False
        conditions = elements(value)
        trees = test.items if isinstance(test, s.Array) and len(test.items) == len(conditions) else [test] * len(conditions)
        for c, tree in zip(conditions, trees):
            self.need_boolean(c, test)
            if not isinstance(c, Node):
                continue  # a constant never becomes true
            if c.op == "initial" and not (isinstance(tree, s.Call) and s.dotted(tree.name) == "initial"):
                continue  # only the operator itself makes the clause active at the beginning (8.6), not a value made of it
            if c.op in ("sample", "initial", "terminal"):
                out = g.or_(out, c)
            else:
                out = g.or_(out, g.node("edge", (self._truth(c),), "B"))
        return out

    def _when_equation(self, e: s.When, env: Env, out: list[Equation]) -> None:
        if (clock := self._clock_of(e, env)) is not None:
            self._clocked_when(e, clock, env, out)
            return
        self.in_when = True
        before = self.guard
        rows: dict[int, list[tuple[Any, Any]]] = {}
        order: list[tuple[Var, str]] = []
        earlier: Any = False
        try:
            for test, body in e.branches:
                active = g.and_(self._edges(test, env), g.not_(earlier))
                earlier = g.or_(earlier, self._edges(test, env))
                if active is False:
                    # The clause never acts, but its variables keep their values.
                    active_now: Any = False
                else:
                    active_now = active
                self.guard = active_now
                found: list[Equation] = []
                self._when_body(body, env.quiet(), active_now, found)
                for x in found:
                    v = x.left if isinstance(x.left, Var) else x.right if isinstance(x.right, Var) else None
                    if v is None:
                        raise ModelError(f"An equation in a when clause must have the form variable = expression: {x!r}")
                    value = x.right if v is x.left else x.left
                    if v.id not in rows:
                        rows[v.id] = []
                        order.append((v, x.at))
                    rows[v.id].append((x.guard, value))
        finally:
            self.in_when, self.guard = False, before
        for v, at in order:
            v.variability = "discrete"
            self._at_events.add(v.id)
            value: Any = g.node("pre", (v,), v.type, v.extra)
            for active, new in reversed(rows[v.id]):
                new = self.convert(new, v.type, v.name, v.enum)
                value = g.choose(active, new, value) if active is not False else value
            out.append(Equation(v, value, at))

    def _clock_of(self, e: s.When, env: Env) -> Any:
        """The clock of `when Clock(...) then`, or None for other conditions."""
        if not isinstance(e.branches[0][0], (s.Ref, s.Call)):
            return None
        value = self.ev(e.branches[0][0], env)
        if not isinstance(value, Node) or value.type != "C":
            return None
        if len(e.branches) > 1:
            raise ModelError(f"A when clause with a clock cannot have an elsewhen{self.place(e, env.scope)}.")
        if self.in_when:
            raise ModelError(f"A when clause cannot stand inside another one{self.place(e, env.scope)}.")
        self.synchronous = True
        return value

    def _clocked_when(self, e: s.When, clock: Node, env: Env, out: list[Equation]) -> None:
        """All equations of the clause belong to the clock."""
        before, self.guard, self.in_when = self.guard, g.node("ticks", (clock,), "B"), True
        found: list[Equation] = []
        try:
            self._equations(e.branches[0][1], env.quiet(), found)
        finally:
            self.guard, self.in_when = before, False
        for x in found:
            x.clock = clock
            for v in g.variables(x.left):
                self._at_events.add(v.id)
        out += found

    def _when_body(self, body: list, env: Env, active: Any, found: list) -> None:
        """Equations inside a when clause, each with the condition under which it acts."""
        for e in body:
            kind = type(e)
            before = self.guard
            self.guard = active
            try:
                if kind is s.IfBlock:
                    left = active
                    for test, inner in e.branches:
                        c = True if test is None else self.ev(test, env)
                        self.need_boolean(c, test)
                        self._when_body(inner, env, g.and_(left, c), found)
                        left = g.and_(left, g.not_(c))
                        if left is False:
                            break
                elif kind is s.For:
                    self._loop(e.loops, e.body, env, lambda b, inner, out=found: self._when_body(b, inner, active, out))
                else:
                    new: list[Equation] = []
                    self._equations([e], env, new)
                    for x in new:
                        x.guard = active
                    found += new
            finally:
                self.guard = before

    def _procedure(self, call: s.Call, env: Env) -> None:
        """assert, terminate, reinit and other calls for their effect."""
        name = s.dotted(call.name).lstrip(".")
        if name == "assert":
            test, message, level = self.assertion(call, env)
            if test is False and self.guard is True:
                raise ModelError(f"Assertion failed: {message}")
            if test is not True and self.guard is not False:
                self.flat.checks.append(Check(self.guard, test, message, level))
        elif name == "terminate":
            self._arguments(call, 1)
            message = self.ev(call.args[0], env)
            if self.guard is not False:
                self.flat.stops.append((self.guard, message))
        elif name == "reinit":
            self._reinit(call, env)
        elif name.startswith("Connections."):
            if self.in_when or env.frame is not None or self.guard is not True and self.guard is not False:
                raise ModelError(f"{name}(...) is possible in equations only that do not depend on a condition")
            return
        elif name in ("transition", "initialState"):
            self._state_of_machine(name, call, env)
        else:
            if self.guard is False:
                return
            before, self.flowing = self.flowing, False  # print(...) and the like
            made, self.procedure = self.procedure, []
            f = self._function_elem(call.name, env)
            self.called = f.path if isinstance(f, Elem) else ""
            try:
                self.call_all(call, env)
                calls = self.procedure
            finally:
                self.flowing, self.procedure, self.called = before, made, ""
            for op in calls:
                guard = self.guard
                if not self.in_when:
                    guard = g.and_(guard, g.node("initial", (), "B"))
                    if not self.initial_section:
                        self.warnings.append(f"The call {name}(...) outside of when clauses is carried out at the start only.")
                self.flat.actions.append((guard, *op.args, op))

    def _state_of_machine(self, name: str, call: s.Call, env: Env) -> None:
        """transition(...) and initialState(...)"""
        from .machines import Transition, options

        if self.in_when or env.frame is not None or self.guard is not True:
            raise ModelError(f"{name}(...) is possible in equations only that do not depend on a condition")
        named = dict(call.named)
        trees = list(call.args) + [named.pop(k) for k in ("from", "to", "condition")[len(call.args) :] if k in named]
        if len(trees) < (1 if name == "initialState" else 3):
            raise ModelError(f"{name}(...) needs more arguments")
        if name == "initialState":
            self.initial_states.append(self._instance(trees[0], env))
            return
        source, target = (self._instance(t, env) for t in trees[:2])
        condition = self.ev(trees[2], env.quiet())
        self.need_boolean(condition, trees[2])
        given = [*zip(("immediate", "reset", "synchronize", "priority"), trees[3:]), *named.items()]
        values = [(k, self.ev(v, env)) for k, v in given]
        self.transitions.append(Transition(source, target, condition, options(values), self.place(call, env.scope)))

    def _instance(self, tree: Any, env: Env) -> str:
        """The name of the block that is a state."""
        c = self.refer(tree, env) if isinstance(tree, s.Ref) else None
        if not isinstance(c, Comp) or c.kind or c.scope.kind() not in ("block", "model", "class"):
            raise ModelError(f"{s.show(tree)!r} is not a block that can be a state")
        return c.name

    def _reinit(self, call: s.Call, env: Env) -> None:
        self._arguments(call, 2)
        if not self.in_when:
            raise ModelError("reinit(...) is possible in a when clause only")
        targets, values = self.variable(call.args[0], env), self.ev(call.args[1], env)
        if np.shape(targets) != np.shape(values):
            raise ModelError("reinit(x, e): the sizes of x and e differ")
        for x, v in zip(elements(targets), elements(values)):
            if not isinstance(x, Var) or x.type != "R":
                raise ModelError(f"reinit(...) needs a Real variable, not {g.text(x)}")
            if self.guard is not False:
                self.flat.reinits.append(Reinit(self.guard, x, g.to_real(v)))

    # ------------------------------------------------------------------------------------------- algorithms

    def _algorithm(self, body: list, env: Env, out: list[Equation]) -> None:
        """An algorithm as one equation for each variable that it assigns."""
        frame = Frame()
        run = Env(env.scope, env.names, True, frame)
        olds: dict[int, Var] = {}

        def old(v: Any) -> Any:
            if isinstance(v, Var) and v.variability not in ("parameter", "constant"):
                n = g.node("old", (v,), v.type, v.extra)
                olds[n.id] = v
                return n
            if isinstance(v, np.ndarray):
                return mapped(old, v) if v.size else v
            if isinstance(v, Rec):
                return Rec(v.type, {k: old(x) for k, x in v.fields.items()})
            return v

        start: dict[str, Any] = {}
        for name in _assigned(body):
            if env.scope.lookup(name) is None:
                raise ModelError(f"{name!r} is assigned but not declared")
            start[name] = self.ev(s.Ref(((name, None),), False), env)
            frame.values[name] = old(start[name])
        self.frame_start, self.clock_of_algorithm = start, None
        flat = self.flat
        old_checks, old_reinits, old_stops, old_actions = map(len, (flat.checks, flat.reinits, flat.stops, flat.actions))
        old_equations = len(flat.equations)
        before = dict(frame.values)
        marks = old_checks, old_reinits, old_stops, old_actions, old_equations
        try:
            self.execute(body, run)
        except Opaque:
            out.extend(self._whole_algorithm(body, env, start, before, marks))
            return
        pairs: list[tuple[Var, Any]] = []

        def compare(before: Any, after: Any) -> None:
            if isinstance(before, np.ndarray):
                if np.shape(before) != np.shape(after):
                    raise ModelError("An algorithm changes the size of an array")
                for x, y in zip(elements(before), elements(after)):
                    compare(x, y)
            elif isinstance(before, Rec):
                for k, x in before.fields.items():
                    compare(x, after.fields[k])
            elif isinstance(before, Var):
                if not (isinstance(after, Node) and after.id in olds and olds[after.id] is before):
                    pairs.append((before, after))
            elif before is not after and before != after:
                raise ModelError(f"A parameter is assigned: {g.text(before)}")

        for name, before in start.items():
            compare(before, frame.values[name])
        assigned = {v.id for v, _ in pairs}
        new: dict[int, Any] = {}
        for node_id, v in olds.items():
            if v.id not in assigned:
                new[node_id] = v
            elif v.variability == "discrete":
                new[node_id] = g.node("pre", (v,), v.type, v.extra)
            else:
                new[node_id] = g.node("start", (v,), v.type, v.extra)
        done: dict[int, Any] = {}
        for e in flat.equations[old_equations:]:  # conditions of when clauses
            e.left, e.right = g.substitute([e.left, e.right], new, done)
        for v, value in pairs:
            value = self.convert(value, v.type, v.name, v.enum)
            (value,) = g.substitute([value], new, done)
            out.append(Equation(v, value, v.name, clock=self.clock_of_algorithm))
        for check in flat.checks[old_checks:]:
            check.guard, check.test, check.message = g.substitute([check.guard, check.test, check.message], new, done)
        for r in flat.reinits[old_reinits:]:
            r.active, r.value = g.substitute([r.active, r.value], new, done)
        flat.stops[old_stops:] = [tuple(g.substitute(list(x), new, done)) for x in flat.stops[old_stops:]]
        flat.actions[old_actions:] = [(*g.substitute(list(x[:-1]), new, done), x[-1]) for x in flat.actions[old_actions:]]

    def _whole_algorithm(
        self, body: list, env: Env, start: dict[str, Any], before: dict[str, Any], marks: tuple[int, ...]
    ) -> list[Equation]:
        """The equations of an algorithm whose course depends on variables."""
        from .whole import Whole

        if self.guard is not True or self.initial_section:
            raise ModelError("The course of an algorithm depends on variables")
        flat = self.flat
        for part, k in zip((flat.checks, flat.reinits, flat.stops, flat.actions, flat.equations), marks):
            del part[k:]
        new = {
            k: mapped(lambda n: self._before(n), v) if isinstance(v, np.ndarray) else self._before(v) for k, v in before.items()
        }
        op = Whole(self, body, env, start, new, f"algorithm{self.place(body[0], env.scope)}")
        return [Equation(v, value, v.name) for v, value in zip(op.targets, op.results())]

    def _before(self, n: Any) -> Any:
        """What an assigned variable is when its algorithm begins."""
        if isinstance(n, Rec):
            return Rec(n.type, {k: self._before(x) for k, x in n.fields.items()})
        if not isinstance(n, Node) or n.op != "old":
            return n
        v = n.args[0]
        return g.node("pre" if v.variability == "discrete" or v.type != "R" else "start", (v,), v.type, v.extra)

    def when(self, st: s.When, env: Env) -> None:
        """A when clause among statements."""
        if self.in_when:
            raise ModelError(f"A when clause cannot stand inside another one{self.place(st, env.scope)}.")
        if self.initial_section:
            raise ModelError(f"A when clause is not possible in an initial algorithm{self.place(st, env.scope)}.")
        if (clock := self._clock_of(st, env)) is not None:
            if self.clock_of_algorithm is not None:
                raise Unsupported(f"An algorithm can have one when clause with a clock only{self.place(st, env.scope)}")
            self.clock_of_algorithm = clock
            before, self.guard, self.in_when = self.guard, g.node("ticks", (clock,), "B"), True
            try:
                self.execute(st.branches[0][1], env.quiet())
            finally:
                self.guard, self.in_when = before, False
            return
        frame = env.frame
        for name in _assigned([b for _, b in st.branches]):
            for v in _vars_in(self.frame_start.get(name), st, name):
                v.variability = "discrete"
                self._at_events.add(v.id)
        self._when_statement(st.branches, st, env, frame)

    def _when_statement(self, branches: list, st: s.When, env: Env, frame: Frame) -> None:
        if not branches:
            return
        (test, body), rest = branches[0], branches[1:]
        active = self._edges(test, env)
        before, guard = dict(frame.values), self.guard
        self.in_when = True
        try:
            if active is not False:
                self.guard = g.and_(guard, active)
                self.execute(body, env.quiet())
            one = frame.values
            frame.values = before
            self.guard = g.and_(guard, g.not_(active))
            self.in_when = False
            self._when_statement(rest, st, env, frame)
            two = frame.values
            frame.values = {n: choose(active, one[n], two[n]) for n in one}
        finally:
            self.in_when, self.guard = False, guard

    def noted(self) -> int:
        return len(self.flat.checks)

    def forget(self, mark: int) -> None:
        del self.flat.checks[mark:]

    def do(self, call: s.Call, env: Env) -> None:
        if env.frame is not None and env.scope.top.comp is not None:
            self._procedure(call, env)
        elif s.dotted(call.name) == "assert":
            test, message, level = self.assertion(call, env)
            if test is False and self.guard is True:
                raise ModelError(f"Assertion failed: {message}")
            if test is not True and self.guard is not False:
                self.flat.checks.append(Check(self.guard, test, message, level))
        else:
            super().do(call, env)

    # ------------------------------------------------------------------------------------------- operators

    def time(self, e: Any, env: Env) -> Any:
        if (kind := env.scope.kind()) in ("function", "record", "connector"):
            raise ModelError(f"'time' cannot be used in the {kind} {env.scope.path!r}.")
        return self.clock

    def variable(self, tree: Any, env: Env) -> Any:
        """The variable itself, also inside an algorithm that has given it a new value."""
        if not isinstance(tree, s.Ref):
            raise ModelError(f"{s.show(tree)!r} is not a variable.")
        if env.frame is not None and tree.parts[0][0] not in env.names:
            inner = Env(env.scope, env.names, env.events)
            inner.ends = env.ends
            if any(subs for _, subs in tree.parts):  # subscripts are computed with the present values
                subs_env = env
                parts = []
                for n, subs in tree.parts:
                    parts.append(
                        (
                            n,
                            None
                            if subs is None
                            else [x if isinstance(x, (s.Colon, s.Range)) else _known(self.ev(x, subs_env)) for x in subs],
                        )
                    )
                tree = s.Ref(tuple(parts), tree.root, tree.at)
            env = inner
        return self.value(self.refer(tree, env), tree, env)

    def _op_der(self, e: s.Call, env: Env) -> Any:
        self._arguments(e, 1)
        v = self.variable(e.args[0], env) if isinstance(e.args[0], s.Ref) else self.ev(e.args[0], env)
        if self.initial_section is False and self.in_when:
            pass
        return mapped(self.derivative, v)

    def derivative(self, v: Any) -> Any:
        """The derivative with respect to time."""
        if isinstance(v, Rec):
            raise ModelError("der(...) needs a Real value, not a record.")
        if not isinstance(v, Node):
            if g.kind(v) != "R":
                raise ModelError("der(...) needs a Real value.")
            return 0.0
        if v.type == "I" and v.op == "var" or v.type not in "RI":
            raise ModelError(f"der(...) needs a Real variable, not {g.text(v)}.")

        def seed(n: Node) -> Any:
            if n.op == "var":
                if n.variability in ("parameter", "constant"):
                    return 0.0
                if n.variability == "discrete":
                    if n.type == "R" and not self.in_when:
                        raise ModelError(f"der(...) needs a continuous variable, but {n.name!r} is discrete.")
                    return 0.0
                return g.node("der", (n,), "R")
            if n.op == "time":
                return 1.0
            if n.op in ("pre", "start", "old", "initial", "sample", "edge", "terminal"):
                return 0.0
            if n.op in ("der", "call", "instream", "delay", "belt", "transport", "table"):
                h = self._derived.get(n.id)
                if h is None:
                    h = self._derived[n.id] = self.helper("expression", "R", "continuous")
                    self.flat.equations.append(Equation(h, n, "der(...)"))
                return g.node("der", (h,), "R")
            return None

        return g.forward([v], seed, self._slopes)[0]

    def _discrete_expression(self, e: s.Call, env: Env, name: str) -> Any:
        self._arguments(e, 1)
        return self.variable(e.args[0], env)

    def _op_pre(self, e: s.Call, env: Env) -> Any:
        v = self._discrete_expression(e, env, "pre")

        def one(x: Any) -> Any:
            if not isinstance(x, Node):
                return x
            if not isinstance(x, Var):
                raise ModelError(f"pre(...) needs a variable, not {g.text(x)}.")
            if x.variability in ("parameter", "constant"):
                return x
            if x.variability == "continuous" and not self.in_when and not self.initial_section:
                self._continuous_pre.append((x, s.show(e)))
            return g.node("pre", (x,), x.type, x.extra)

        return mapped(one, v)

    def _op_edge(self, e: s.Call, env: Env) -> Any:
        def one(x: Any) -> Any:
            if g.kind(x) != "B":
                raise ModelError("edge(...) needs a Boolean variable.")
            return g.node("edge", (self._truth(x),), "B") if isinstance(x, Node) and x.variability == "discrete" else False

        return mapped(one, self._discrete_expression(e, env, "edge"))

    def _op_change(self, e: s.Call, env: Env) -> Any:
        def one(x: Any) -> Any:
            if not isinstance(x, Node) or isinstance(x, Var) and x.variability in ("parameter", "constant"):
                return False
            return g.compare("<>", x, g.node("pre", (x,), x.type, x.extra), False)

        return mapped(one, self._discrete_expression(e, env, "change"))

    def _op_initial(self, e: s.Call, env: Env) -> Any:
        self._arguments(e, 0)
        return g.node("initial", (), "B")

    def _op_terminal(self, e: s.Call, env: Env) -> Any:
        self._arguments(e, 0)
        return g.node("terminal", (), "B")

    def _op_sample(self, e: s.Call, env: Env) -> Any:
        if not 1 <= len(e.args) <= 2 or e.named:
            raise ModelError("sample(...) takes a start and an interval, or an expression and a clock.")
        values = [self.ev(a, env) for a in e.args]
        if len(values) == 1 or isinstance(values[1], Node) and values[1].type == "C":
            self.synchronous = True
            return mapped(lambda x: g.node("csample", (x, *values[1:]), g.kind(x), getattr(x, "extra", None)), values[0])
        start, interval = values
        if isinstance(interval, Node) or isinstance(start, Node):
            self._check_known(start, interval)
        if g.kind(start) not in "RI" or g.kind(interval) not in "RI":
            raise ModelError("sample(start, interval) needs two numbers")
        if not isinstance(interval, Node) and interval <= 0:
            raise ModelError("The interval of sample(start, interval) must be positive")
        return g.node("sample", (g.to_real(start), g.to_real(interval)), "B")

    @staticmethod
    def _check_known(*values: Any) -> None:
        for v in values:
            if isinstance(v, Node) and any(
                x.op == "time" or x.op == "var" and x.variability not in ("parameter", "constant") for x in g.walk([v])
            ):
                raise ModelError("The arguments of sample(start, interval) must be parameters")

    def _op_reinit(self, e: s.Call, env: Env) -> Any:
        raise ModelError("reinit(...) gives no value")

    def _op_assert(self, e: s.Call, env: Env) -> Any:
        raise ModelError("assert(...) gives no value")

    def _op_delay(self, e: s.Call, env: Env) -> Any:
        if not 2 <= len(e.args) <= 3:
            raise ModelError("delay(expr, delayTime, delayMax) takes 2 or 3 arguments")
        v, lag = self.ev(e.args[0], env), self.ev(e.args[1], env)
        most = self.ev(e.args[2], env) if len(e.args) == 3 else lag
        if isinstance(most, Node):
            raise ModelError("The largest delay must be a parameter")
        if most < 0:
            raise ModelError("A delay must not be negative")
        if not isinstance(lag, Node) and lag > most:
            raise ModelError(f"The delay {lag:g} is larger than the largest one, {most:g}")
        return mapped(lambda x: self._delayed(x, lag, most), v)

    def _delayed(self, x: Any, lag: Any, most: float) -> Any:
        if not isinstance(x, Node):
            return x
        h = x if x.op == "var" else self.helper("delayed", x.type, "continuous" if x.type == "R" else "discrete")
        if h is not x:
            self.flat.equations.append(Equation(h, x, "delay(...)"))
        return g.node("delay", (h, g.to_real(lag)), x.type, float(most))

    def _op_spatialDistribution(self, e: s.Call, env: Env) -> Any:
        """What leaves a pipe or a conveyor belt of length 1 at both ends; x is how far it has moved."""
        names = ("in0", "in1", "x", "positiveVelocity", "initialPoints", "initialValues")
        given = dict(zip(names, (self.ev(a, env) for a in e.args[:6])))
        for k, v in e.named:
            if k not in names or k in given:
                raise ModelError(f"spatialDistribution(...) does not take the argument {k!r}, or it is given twice")
            given[k] = self.ev(v, env)
        if len(e.args) > 6 or not given.keys() >= set(names[:4]):
            raise ModelError("spatialDistribution(...) needs in0, in1, x and positiveVelocity")
        ends, there = [g.to_real(given[k]) for k in names[:3]], given["positiveVelocity"]
        if any(isinstance(v, (np.ndarray, Rec)) for v in (*ends, there)):
            raise Unsupported("spatialDistribution(...) is supported for scalars only")
        self.need_boolean(there, None)
        pair = [given.get(k, d) for k, d in zip(names[4:], ([0.0, 1.0], [0.0, 0.0]))]
        places, contents = (np.array(elements(np.asarray(v, dtype=object)), dtype=object) for v in pair)
        if any(isinstance(v, Node) for v in (*places, *contents)):
            raise ModelError("initialPoints and initialValues in spatialDistribution(...) must be parameters")
        places, contents = tuple(map(float, places)), tuple(map(float, contents))
        if len(places) != len(contents) or len(places) < 2 or places[0] != 0 or places[-1] != 1 or list(places) != sorted(places):
            raise ModelError("initialPoints in spatialDistribution(...) must rise from 0 to 1, with as many initialValues")
        held = []
        for v in ends:
            if not (isinstance(v, Node) and v.op == "var"):
                h = self.helper("carried", "R", "continuous")
                self.flat.equations.append(Equation(h, v, "spatialDistribution(...)"))
                v = h
            held.append(v)
        first = g.node("belt", (*(held[i] for i in (2, 0, 1)), g.not_(there)), "R", (0, places, contents))
        second = g.node("belt", (*(held[i] for i in (2, 0, 1)), there), "R", (1, places, contents))
        return g.choose(there, held[0], first), g.choose(there, second, held[1])

    def _op_Clock(self, e: s.Call, env: Env) -> Any:  # noqa: N802 - the name in Modelica
        """The constructors of 16.3; each call makes a clock of its own."""
        from .clocks import fraction

        self.synchronous = True
        values = [self.ev(a, env) for a in e.args]
        named = {k: self.ev(v, env) for k, v in e.named}
        self.helpers += 1
        if not values:
            order = (("intervalCounter", "resolution"), ("interval",), ("condition", "startInterval"), ("c", "solverMethod"))
            fits = next((o for o in order if named and named.keys() <= set(o) and o[0] in named), None)
            if named and fits is None:
                raise ModelError(f"Clock(...) has no constructor with the arguments {', '.join(named)}.")
            values = [named[k] for k in fits if k in named] if fits else []
        elif len(values) == 1 and len(named) == 1 and next(iter(named)) in ("resolution", "startInterval", "solverMethod"):
            values += named.values()
        elif named:
            raise ModelError("Clock(...) does not take these arguments.")

        def made(kind: str, args: tuple = (), extra: Any = None) -> Node:
            return g.node("Clock", args, "C", (kind, extra, self.helpers))

        if not values:
            return made("inferred")
        kinds = "".join(map(g.kind, values))
        first, second = values[0], values[1] if len(values) > 1 else None
        known = not isinstance(first, Node)
        if kinds == "C":
            return first
        if kinds == "CS":
            return made("method", (first, second)) if second else first
        if kinds in ("B", "BR", "BI"):
            return made("event", (first, g.to_real(second or 0.0)))
        if kinds in ("I", "II"):
            if isinstance(second, Node) or second is not None and second < 1:
                raise ModelError("The resolution of Clock(intervalCounter, resolution) must be a positive number.")
            if known and first <= 0:
                raise ModelError("The interval of a clock must be positive.")
            if known:
                return made("periodic", (), fraction(first) / (second or 1))
            return made("varying", (g.div(g.to_real(first), float(second or 1)),))
        if kinds == "R":
            if known and not first > 0:
                raise ModelError("The interval of a clock must be positive.")
            return made("periodic", (), fraction(first)) if known else made("varying", (first,))
        raise ModelError("Clock(...) has no constructor for these arguments.")

    def _converted(self, e: s.Call, env: Env) -> Any:
        """subSample, superSample, shiftSample and backSample; a factor of 0 is to be inferred."""
        name = e.name.parts[-1][0]
        self.synchronous = True
        orders = {"shiftSample": ("u", "shiftCounter", "resolution"), "backSample": ("u", "backCounter", "resolution")}
        order = orders.get(name, ("u", "factor"))
        values = dict(zip(order, (self.ev(a, env) for a in e.args)))
        values |= {k: self.ev(v, env) for k, v in e.named}
        if "u" not in values or len(e.args) > len(order) or values.keys() - set(order):
            raise ModelError(f"{name}(...) takes the arguments {', '.join(order)}.")
        numbers = [values.get(k, 0 if k == "factor" else 1 if k == "resolution" else None) for k in order[1:]]
        for k, v in zip(order[1:], numbers):
            if isinstance(v, bool) or not isinstance(v, int) or v < (1 if k == "resolution" else 0):
                raise ModelError(f"{k!r} of {name}(...) must be a whole number that is known before the simulation.")
        return mapped(lambda x: g.node(name, (x, *numbers), g.kind(x), getattr(x, "extra", None)), values["u"])

    _op_subSample = _op_superSample = _op_shiftSample = _op_backSample = _converted

    def _same_value(self, e: s.Call, env: Env) -> Any:
        """hold, noClock and previous"""
        self._arguments(e, 1)
        self.synchronous = True
        name = e.name.parts[-1][0]
        return mapped(lambda x: g.node(name, (x,), g.kind(x), getattr(x, "extra", None)), self.ev(e.args[0], env))

    _op_hold = _op_noClock = _op_previous = _same_value

    def _about_clock(self, e: s.Call, env: Env) -> Any:
        """interval and firstTick, of a variable or of the equation where they stand"""
        name = e.name.parts[-1][0]
        self.synchronous = True
        if len(e.args) > 1 or e.named:
            raise ModelError(f"{name}(...) takes one argument or none.")
        self.helpers += 1
        args = tuple(x for a in e.args for x in elements(self.ev(a, env))[:1] if isinstance(x, Node))
        return g.node(name, args, "R" if name == "interval" else "B", None if args else self.helpers)

    _op_interval = _op_firstTick = _about_clock

    def _op_activeState(self, e: s.Call, env: Env) -> Any:  # noqa: N802 - the names in Modelica
        self._arguments(e, 1)
        return g.node("active", (), "B", self._instance(e.args[0], env))

    def _op_ticksInState(self, e: s.Call, env: Env) -> Any:  # noqa: N802
        self._arguments(e, 0)
        return g.node("ticksin", (), "I", (env.scope.top.comp.name,))

    def _op_timeInState(self, e: s.Call, env: Env) -> Any:  # noqa: N802
        self._arguments(e, 0)
        return g.node("timein", (), "R", (env.scope.top.comp.name,))

    def _op_transition(self, e: s.Call, env: Env) -> Any:
        raise ModelError(f"{e.name.parts[-1][0]}(...) gives no value")

    _op_initialState = _op_transition

    def _op_cardinality(self, e: s.Call, env: Env) -> Any:
        self._arguments(e, 1)
        self.optional_allowed = True
        c = self.refer(e.args[0], env)
        self.optional_allowed = False
        if isinstance(c, Comp) and not c.is_connector:
            raise ModelError(f"cardinality(...) needs a connector, not {c.name!r}.")
        return self.connections.cardinality(c)

    def _op_inStream(self, e: s.Call, env: Env) -> Any:
        self._arguments(e, 1)
        return mapped(self._in_stream, self.variable(e.args[0], env))

    def _in_stream(self, v: Any) -> Any:
        if not isinstance(v, Var) or v.flow != "stream":
            raise ModelError(f"inStream(...) needs a stream variable, not {g.text(v)}.")
        return g.node("instream", (v,), "R")

    def _op_actualStream(self, e: s.Call, env: Env) -> Any:
        self._arguments(e, 1)

        def one(v: Any) -> Any:
            inside = self._in_stream(v)
            flow = self.connections.flow_of(v)
            return g.choose(g.compare(">", flow, 0.0, False), inside, v)

        return mapped(one, self.variable(e.args[0], env))

    # ------------------------------------------------------------------------------------------ last steps

    def _machines(self, parts: list[Comp]) -> None:
        from .machines import Machines

        for c in parts:
            for key, own in c.extra.items():
                if key.startswith("inner "):
                    a, b = (elements(self.comp_value(x)) for x in (own, component(c.scope.local(key[6:]))))
                    self.double += [(x, y) for x, y in zip(a, b) if isinstance(x, Var) and isinstance(y, Var)]
        Machines(self).resolve()

    def _collect_variables(self, parts: list[Comp]) -> None:
        flat = self.flat
        seen: set[int] = set()
        for c in parts:
            for m in c.members():
                if isinstance(m, Comp) and m.kind and m.kind != "X" and id(m) not in seen:
                    seen.add(id(m))
                    value = m.value if m.state == 2 else self.comp_value(m)
                    names = [m.name] if not isinstance(value, np.ndarray) else None
                    if m.vars is None:
                        flat.parameters[m.name] = value
                        if m.kind in ("R", "I") and ("min" in m.attributes or "max" in m.attributes):
                            self._limits(m, value)
                        continue
                    comment = m.elem.tree.comment or m.elem.first.comment
                    if comment:
                        flat.comments[m.name] = comment
                    self._attributes(m, elements(m.vars))
                    flat.variables += elements(m.vars)
                    del names

    def _limits(self, c: Comp, value: Any) -> None:
        """A message if a parameter lies outside its limits `min` and `max`."""
        for name, wrong in (("min", np.less), ("max", np.greater)):
            limit = self.attribute(c, name, c.dims or ())
            x, y = (np.asarray(v) for v in (value, limit))
            if limit is not None and x.dtype.kind in "if" and y.dtype.kind in "if" and np.any(wrong(x, y)):
                shown = f" = {value:.6g}" if not isinstance(value, np.ndarray) else ""
                end = f": {name} = {limit:.6g}" if not isinstance(limit, np.ndarray) else ""
                self.warnings.append(f"{c.name!r}{shown} is outside its limits{end}.")

    def _check_discrete(self) -> None:
        """A Real variable with the prefix `discrete` must get its value in a when clause (4.5.3)."""
        real = [v for v in self.flat.variables if v.type == "R" and v.variability == "discrete"]
        declared = {v.id for v in real if not v.name.startswith("$")}
        declared -= self._at_events
        if not declared:
            return
        for e in self.flat.equations:
            for v, value in ((e.left, e.right), (e.right, e.left)):
                if isinstance(v, Var) and v.id in declared and _flows(value):
                    raise ModelError(f"{v.name!r} is discrete, so it must be assigned in a when clause, not by {e!r}.")

    def _attributes(self, c: Comp, vs: list[Var]) -> None:
        for name, slot in (("start", "start"), ("fixed", "fixed"), ("min", "min"), ("max", "max"), ("nominal", "nominal"),
                           ("unit", "unit"), ("stateSelect", "select"), ("quantity", None), ("displayUnit", None)):  # fmt: skip
            v = self.attribute(c, name, c.dims or ())
            if v is None or slot is None:
                continue
            values = elements(v) if isinstance(v, np.ndarray) else [v] * len(vs)
            want = {"fixed": "B", "unit": "S", "stateSelect": "E", "nominal": "R"}.get(name, c.kind)
            for var, x in zip(vs, values):
                x = self.convert(x, want, f"{var.name}.{name}")
                setattr(var, slot, x if name != "stateSelect" else x.type.names[x.index - 1])

    def _finish(self) -> None:
        flat = self.flat
        if self.synchronous:
            from .clocks import Clocks

            Clocks(flat, self.helper, self._truth).resolve()
        new = self.connections.streams()
        starts: dict[int, Any] = {}
        roots = [x for e in (*flat.equations, *flat.initial) for x in (e.left, e.right)]
        for n in g.walk(roots):
            if n.op == "start":
                v = n.args[0]
                starts[n.id] = v.start if v.start is not None else g.fallback(v.type, v.min, v.max, v.enum)
        done: dict[int, Any] = {}
        if new or starts:
            both = new | starts
            for e in (*flat.equations, *flat.initial):
                e.left, e.right = g.substitute([e.left, e.right], both, done)
            for c in flat.checks:
                c.guard, c.test, c.message = g.substitute([c.guard, c.test, c.message], both, done)
            for r in flat.reinits:
                r.active, r.value = g.substitute([r.active, r.value], both, done)
        for v, text in self._continuous_pre:
            if v.variability == "continuous":
                raise ModelError(f"{text}: {v.name!r} is not a discrete variable, so pre(...) is possible in a when clause only.")
        self._drop_unused()

    def _drop_unused(self) -> None:
        """Members of expandable connectors exist only if something else than connections between such members uses them."""
        flat = self.flat
        loose = {v.id for v in flat.variables if self.connections.may_vanish(v)}
        links, rest = [], []
        for e in flat.equations:
            ends = [x for x in (e.left, e.right) if isinstance(x, Var) and x.id in loose]
            (links if e.at == "connect" and len(ends) == 2 else rest).append(e)
        others = [x for e in (*rest, *flat.initial) for x in (e.left, e.right)]
        others += [x for c in flat.checks for x in (c.guard, c.test, c.message)]
        others += [x for r in flat.reinits for x in (r.active, r.var, r.value)]
        used = {n.id for n in g.walk(x for x in others if isinstance(x, Node))}
        near: dict[int, list[int]] = {}
        for e in links:
            near.setdefault(e.left.id, []).append(e.right.id)
            near.setdefault(e.right.id, []).append(e.left.id)
        todo = [i for i in near if i in used]
        while todo:
            for i in near[todo.pop()]:
                if i not in used:
                    used.add(i)
                    todo.append(i)
        unused = {id(e) for e in links if e.left.id not in used}
        flat.equations = [e for e in flat.equations if id(e) not in unused]
        flat.variables = [v for v in flat.variables if v.id in used or v.id not in loose]


def _size(v: Any) -> str:
    return str(list(v.shape)) if isinstance(v, np.ndarray) else "a record" if isinstance(v, Rec) else "a single value"


def _known(v: Any) -> Any:
    """A value that has been computed, as a tree."""
    if isinstance(v, bool):
        return s.Bool(v)
    if isinstance(v, int):
        return s.Num(v, None)
    if isinstance(v, np.ndarray):
        return s.Array([_known(plain(x)) for x in v], None)
    raise ModelError("A subscript depends on a variable where that is not possible.")


def _vars_in(v: Any, st: s.When, name: str) -> Iterable[Var]:
    if isinstance(v, Var):
        yield v
    elif isinstance(v, np.ndarray):
        for x in v.flat:
            yield from _vars_in(x, st, name)
    elif isinstance(v, Rec):
        for x in v.fields.values():
            yield from _vars_in(x, st, name)


def _assigned(statements: Any) -> list[str]:
    """First names of everything that statements assign, in order."""
    out: dict[str, None] = {}

    def target(t: Any) -> None:
        if isinstance(t, s.Tuple):
            for x in t.items:
                target(x)
        elif isinstance(t, s.Ref):
            out[t.parts[0][0]] = None

    def visit(x: Any) -> None:
        if isinstance(x, (list, tuple)):
            for y in x:
                visit(y)
        elif isinstance(x, s.Assign):
            target(x.left)
        elif isinstance(x, (s.IfBlock, s.When)):
            visit(x.branches)
        elif isinstance(x, (s.For, s.While)):
            visit(x.body)

    visit(statements)
    return list(out)


def _mentions(body: Any) -> bool:
    """Whether equations contain connect(...) or Connections.xyz(...)."""
    for e in body if isinstance(body, (list, tuple)) else [body]:
        if isinstance(e, s.Connect) or isinstance(e, s.Do) and s.dotted(e.call.name).lstrip(".").startswith("Connections."):
            return True
        if isinstance(e, s.For) and _mentions(e.body):
            return True
        if isinstance(e, s.IfBlock) and any(_mentions(b) for _, b in e.branches):
            return True
        if isinstance(e, list) and _mentions(e):
            return True
    return False


def _mentions_root(e: Any) -> bool:
    """Whether a condition asks for the spanning tree, which is known only after all connections."""
    if isinstance(e, s.Call):
        name = s.dotted(e.name)
        return name.lstrip(".") in ("Connections.isRoot", "Connections.rooted", "rooted", "cardinality") or any(
            map(_mentions_root, e.args)
        )
    if isinstance(e, s.Binary):
        return _mentions_root(e.left) or _mentions_root(e.right)
    return isinstance(e, s.Unary) and _mentions_root(e.arg)


def _as_mods(changes: Mapping[str, Any], root: Any) -> dict[str, Mod]:
    """Changed parameters as modifications of the outermost class; expressions see the libraries only."""
    out: dict[str, Mod] = {}
    for key, value in changes.items():
        *path, last = split_name(key)
        table = out
        for name in path:
            table = table.setdefault(name, Mod(at=f" by {key!r}")).sub
        value = plain(np.asarray(value)) if isinstance(value, (list, tuple)) else value
        table[last] = Mod(Source(value, root) if isinstance(value, s.Tree) else Given(value), at=f" by {key!r}")
    return out


__all__ = ["Check", "Equation", "Flat", "Flattener", "Library", "Reinit", "Unsupported", "component", "array"]


def _flows(value: Any) -> bool:
    """Whether an expression changes between events for certain: it holds the time or a derivative as a number."""
    stack = [value]
    while stack:
        n = stack.pop()
        if isinstance(n, Node) and n.type == "R":
            if n.op in ("time", "der"):
                return True
            if n.op in ("+", "-", "*", "/", "neg", "pown", "pow", "if", "sin", "cos", "exp", "log", "sqrt"):
                stack += n.args
    return False
