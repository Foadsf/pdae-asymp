"""Statements with `:=`: algorithm sections, functions, and the bodies of `when` clauses.

Statements run one after the other while the model is read, on symbolic values. What remains of an algorithm section
is one equation per variable that it assigns, `target = value`, in which everything assigned before has been inserted.
A function call becomes the expression that the function computes. The solver therefore sees equations only.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import sympy as sp

from .ast_nodes import EquationSpec, EventSpec, ManifoldRef, NormalDerivative, Sample
from .classes import ClassDef, Frame, Scope
from .expressions import (
    ArrayExpr,
    CallExpr,
    IdentExpr,
    ParseError,
    TupleExpr,
    readable,
    unquote,
)

MAX_STEPS = 100_000
MAX_DEPTH = 60


@dataclass(frozen=True)
class Place:
    """`at(x = 0):` or `on(Part.face):` in front of a statement."""

    fixed: tuple[tuple[str, Any], ...] = ()
    manifold: ManifoldRef | None = None


@dataclass(frozen=True)
class Assign:
    target: Any
    value: Any
    place: Place
    line: int
    description: str = ""
    reinit: bool = False


@dataclass(frozen=True)
class If:
    branches: list[tuple[Any, list[Any]]]  # the condition of the else branch is None
    line: int


@dataclass(frozen=True)
class For:
    name: str
    bounds: list[Any]
    body: list[Any]


@dataclass(frozen=True)
class While:
    condition: Any
    body: list[Any]
    line: int


@dataclass(frozen=True)
class Jump:
    kind: str


@dataclass(frozen=True)
class When:
    clauses: list[tuple[Any, list[Any]]]
    line: int


@dataclass(frozen=True)
class Assert:
    condition: Any
    message: Any
    line: int


@dataclass(frozen=True)
class Local:
    """A variable declared in a function."""

    name: str
    dims: list[Any]
    value: Any
    role: str  # "input", "output" or ""


@dataclass
class Assignment:
    """The value that a variable, a derivative or a value at the boundary has received so far."""

    target: sp.Expr
    value: sp.Expr
    manifold: ManifoldRef | None
    line: int
    description: str
    reinit: bool
    left: sp.Expr  # what the condition says about the target: without normals, and not yet at its place
    fixed: dict[sp.Symbol, sp.Expr]
    shown: str


class AlgorithmReader:
    """Parses and runs statements; mixed into the model parser, which reads names and expressions."""

    # ------------------------------------------------------------------------- parsing

    def _parse_statements(self, *stop: str) -> list[Any]:
        """Statements up to one of the given keywords or a new section."""
        out = []
        while not (self.cur.kind == "IDENT" and self.cur.value in (*stop, "end")) and not self._at_section_start():
            if self.cur.kind == "EOF":
                raise ParseError("Unexpected end of input in an algorithm.")
            if not self._skip_annotation():
                out.append(self._parse_statement())
        return out

    def _parse_statement(self) -> Any:
        line = self.cur.line
        if self.match("IDENT", "if"):
            branches = [(self.parse_expr(), self._then("elseif", "else"))]
            while self.match("IDENT", "elseif"):
                branches.append((self.parse_expr(), self._then("elseif", "else")))
            if self.match("IDENT", "else"):
                branches.append((None, self._parse_statements()))
            self._close("if")
            return If(branches, line)
        if self.match("IDENT", "for"):
            name, bounds = self.parse_iterator()
            self.expect("IDENT", "loop")
            body = self._parse_statements()
            self._close("for")
            return For(name, bounds, body)
        if self.match("IDENT", "while"):
            condition = self.parse_expr()
            self.expect("IDENT", "loop")
            body = self._parse_statements()
            self._close("while")
            return While(condition, body, line)
        if self.at("IDENT", "when"):
            return self._parse_when()
        if self.cur.value in ("return", "break") and self.peek().value == ";":
            jump = Jump(self.advance().value)
            self.expect("OP", ";")
            return jump
        if self.cur.value in ("assert", "reinit") and self.peek().value == "(":
            kind = self.advance().value
            self.expect("OP", "(")
            args, _ = self.parse_arguments()
            self.expect("OP", ")")
            self.expect("OP", ";")
            if len(args) < 2:
                raise ParseError(f"{kind}(...) at line {line} takes at least 2 arguments.")
            if kind == "assert":
                return Assert(args[0], args[1], line)
            if not self._in_when:
                raise ParseError(f"reinit(...) at line {line} belongs inside a when clause.")
            return Assign(args[0], args[1], Place(), line, reinit=True)
        self._reject_unsupported()
        place = self._parse_place()
        target = self.parse_expr()
        if not (self._in_when and self.match("OP", "=")) and not self.match("ASSIGN"):
            raise ParseError(f"Expected ':=', got {self.cur.value!r} at line {self.cur.line}, col {self.cur.col}")
        value = self.parse_expr()
        return Assign(target, value, place, line, self._end_of_statement())

    def _end_of_statement(self) -> str:
        text = unquote(self.advance().value) if self.cur.kind == "STRING" else ""
        self._skip_annotation() or self.expect("OP", ";")
        return text

    def _then(self, *stop: str) -> list[Any]:
        self.expect("IDENT", "then")
        return self._parse_statements(*stop)

    def _close(self, keyword: str) -> None:
        self.expect("IDENT", "end")
        self.expect("IDENT", keyword)
        self.expect("OP", ";")

    def _parse_when(self) -> When:
        line, clauses = self.expect("IDENT", "when").line, []
        if self._in_when:
            raise ParseError(f"when clauses cannot be nested (line {line}).")
        self._in_when = True
        try:
            clauses.append((self.parse_expr(), self._then("elsewhen")))
            while self.match("IDENT", "elsewhen"):
                clauses.append((self.parse_expr(), self._then("elsewhen")))
        finally:
            self._in_when = False
        self._close("when")
        return When(clauses, line)

    def _parse_function(self, cls: ClassDef) -> tuple[list[Local], list[Any]]:
        """Declarations and statements of a function."""
        if cls.function is not None:
            return cls.function
        saved, self.pos = self.pos, cls.body
        variables: list[Local] = []
        self.match("STRING")
        while not self._at_section_start() and self.pos < cls.end:
            if self._skip_annotation() or self.match("IDENT", "protected") or self.match("IDENT", "public"):
                continue
            if self.at("IDENT", "external"):
                raise ParseError(f"External functions such as {cls.path!r} are not supported (line {self.cur.line}).")
            role = ""
            while self.cur.value in ("input", "output", "parameter", "constant", "final"):
                word = self.advance().value
                role = word if word in ("input", "output") else role
            self.parse_dotted_name()
            common = self._parse_open_dims()
            while True:
                name = self.expect("IDENT").value
                dims = common + self._parse_open_dims()
                if self.match("OP", "("):
                    self.parse_arguments()
                    self.expect("OP", ")")
                value = self.parse_expr() if self.match("OP", "=") or self.match("ASSIGN") else None
                self.match("STRING")
                variables.append(Local(name, dims, value, role))
                if not self.match("OP", ","):
                    break
            self._skip_annotation() or self.expect("OP", ";")
        if not self.match("IDENT", "algorithm"):
            raise ParseError(f"Function {cls.path!r} has no algorithm.")
        body = self._parse_statements()
        self.pos = saved
        if not any(v.role == "output" for v in variables):
            raise ParseError(f"Function {cls.path!r} has no output.")
        cls.function = variables, body
        return cls.function

    def _parse_open_dims(self) -> list[Any]:
        """`[3, :]` as expressions, None for a colon."""
        dims: list[Any] = []
        if self.match("OP", "["):
            while True:
                dims.append(None if self.match("OP", ":") else self.parse_expr())
                if not self.match("OP", ","):
                    break
            self.expect("OP", "]")
        return dims

    # ------------------------------------------------------------------------- running

    def _run(self, body: list[Any]) -> str | None:
        """Run statements; returns "break" or "return" if one of them was reached."""
        for s in body:
            self._steps += 1
            if self._steps > MAX_STEPS:
                raise ParseError("An algorithm does not come to an end.")
            jump = None
            if isinstance(s, Assign):
                self._assign(s)
            elif isinstance(s, If):
                jump = self._run_if(s)
            elif isinstance(s, For):
                jump = self._run_for(s)
            elif isinstance(s, While):
                jump = self._run_while(s)
            elif isinstance(s, Jump):
                return s.kind
            elif isinstance(s, When):
                self._register_events(s)
            elif isinstance(s, Assert):
                self._check_assertion(s)
            if jump:
                return jump
        return None

    def _run_if(self, s: If) -> str | None:
        """Decided conditions choose a branch. Others give values with an if-expression."""
        before = dict(self._memory)
        open_branches: list[tuple[sp.Basic, dict[Any, Any]]] = []
        for node, body in s.branches:
            condition = sp.true if node is None else self._condition(node, s.line)
            if condition == False:  # noqa: E712 - SymPy booleans
                continue
            if condition == True and not open_branches:  # noqa: E712
                return self._run(body)
            self._reset(before)
            if self._run(body):
                raise ParseError(f"return or break at line {s.line} depends on a condition that is not known in advance.")
            open_branches.append((condition, dict(self._memory)))
            if condition == True:  # noqa: E712
                break
        self._reset(before)
        if not open_branches:
            return None
        if open_branches[-1][0] != True:  # noqa: E712
            open_branches.append((sp.true, before))
        for key in {k: None for _, memory in open_branches for k in memory}:
            entries = [(m.get(key), c) for c, m in open_branches]
            if all(e is not None and e is entries[0][0] for e, _ in entries):
                continue
            if self._in_event:  # a variable that is not set keeps its value
                name = _name_of(next(e for e, _ in entries if e is not None).target)
                entries = [(sp.Symbol(f"pre({name})", real=True) if e is None else e, c) for e, c in entries]
            elif any(e is None for e, _ in entries):
                if self.scope.frame is not None:  # a later use reports that it has no value
                    self._memory.pop(key, None)
                    continue
                name = next(e for e, _ in entries if e is not None).target
                raise ParseError(f"{readable(name)} does not get a value in every branch of the if statement at line {s.line}.")
            plain = [e.value if isinstance(e, Assignment) else e for e, _ in entries]
            value = sp.Piecewise(*((as_number(v), c) for v, (_, c) in zip(plain, entries)))
            last = next((e for e, _ in entries if isinstance(e, Assignment)), None)
            self._memory[key] = replace(last, value=value) if last is not None else value
        return None

    def _run_for(self, s: For) -> str | None:
        shadowed = self._loop_vars.get(s.name)
        try:
            for value in self._loop_values(s.bounds):
                self._loop_vars[s.name] = value
                jump = self._run(s.body)
                if jump == "break":
                    break
                if jump:
                    return jump
        finally:
            self._loop_vars.pop(s.name, None)
            if shadowed is not None:
                self._loop_vars[s.name] = shadowed
        return None

    def _run_while(self, s: While) -> str | None:
        while True:
            condition = self._condition(s.condition, s.line)
            if condition == False:  # noqa: E712
                return None
            if condition != True:  # noqa: E712
                raise ParseError(f"The condition of the while loop at line {s.line} depends on the unknowns.")
            self._steps += 1
            if self._steps > MAX_STEPS:
                raise ParseError(f"The while loop at line {s.line} does not come to an end.")
            jump = self._run(s.body)
            if jump == "break":
                return None
            if jump:
                return jump

    def _condition(self, node: Any, line: int) -> sp.Basic:
        value = self._insert_assigned(sp.sympify(self._evaluate(node)), None)
        if is_truth(value):
            return value
        raise ParseError(f"The condition at line {line} is not true or false.")

    def _check_assertion(self, s: Assert) -> None:
        condition = self._condition(s.condition, s.line)
        if condition == False:  # noqa: E712
            text = s.message.value if hasattr(s.message, "value") else "assertion failed"
            raise ParseError(f"{text} (assert at line {s.line})")
        if condition != True:  # noqa: E712
            self.model.metadata.setdefault("warnings", []).append(
                f"assert at line {s.line} depends on the solution and is not checked."
            )

    # ------------------------------------------------------------------ assigned values

    @property
    def _memory(self) -> dict[Any, Any]:
        frame = self.scope.frame
        return self._assigned if frame is None else frame.values

    def _reset(self, memory: dict[Any, Any]) -> None:
        current = self._memory
        current.clear()
        current.update(memory)

    def _assign(self, s: Assign) -> None:
        try:
            if isinstance(s.target, TupleExpr):
                values = self._outputs(s.value, len(s.target.items), s.line)
                pairs = [p for t, v in zip(s.target.items, values) for p in self._pairs(t, v, s.line)]
            else:
                pairs = self._pairs(s.target, self._expand(s.value), s.line)
            staged = [(target, sp.sympify(self.lower(node))) for target, node in pairs]
            if self.scope.frame is not None:
                for target, value in staged:
                    self._store_local(target, value, s.line)
                return
            fixed = {self._domain(n): self.lower(v) for n, v in s.place.fixed}
            where, ref, ends = self._ends(s.place.manifold)
            for target, value in staged:
                for end in ends:
                    self._store(target, value, fixed | end, ref, where, s)
        except ParseError as exc:
            text = str(exc)
            raise ParseError(text if " line " in text else f"{text} (statement at line {s.line})") from None

    def _pairs(self, target: Any, value: Any, line: int) -> list[tuple[Any, Any]]:
        target = self._expand(target)
        if not isinstance(target, ArrayExpr):
            if isinstance(value, ArrayExpr):
                raise ParseError(f"An array is assigned to a single variable at line {line}.")
            return [(target, value)]
        if not isinstance(value, ArrayExpr) or len(value.items) != len(target.items):
            raise ParseError(f"Array sizes differ in the assignment at line {line}.")
        return [p for t, v in zip(target.items, value.items) for p in self._pairs(t, v, line)]

    def _store_local(self, target: Any, value: sp.Expr, line: int) -> None:
        frame, name = self.scope.frame, self._path(target)
        if name.partition("[")[0] not in frame.names:
            raise ParseError(f"{name!r} is not a variable of the function (line {line}).")
        frame.values[name] = value

    def _store(
        self, node: Any, value: sp.Expr, fixed: dict[sp.Symbol, sp.Expr], ref: ManifoldRef | None, where: str, s: Assign
    ) -> None:  # fmt: skip
        self._raw_booleans = True
        try:
            left = sp.sympify(self.lower(node))
        finally:
            self._raw_booleans = False
        target = place_at(left, fixed)
        if _name_of(target) not in self.model.fields:
            raise ParseError(
                f"The left side of ':=' at line {s.line} must be an unknown, its derivative, or its value at a boundary. "
                "Write other conditions with '='."
            )
        if ref is None and left.has(NormalDerivative):
            left = self._without_normals(left, fixed, s.line)
        if ref is None and value.has(NormalDerivative):
            value = self._without_normals(value, fixed, s.line)
        if fixed:  # `at(x = 0): v := u;` after `at(x = 0): u := 1;`
            known = {a.target.expr: a.value for a in self._assigned.values() if isinstance(a.target, sp.Subs)
                     and a.manifold == ref and dict(zip(a.target.variables, a.target.point)) == fixed}  # fmt: skip
            value = value.xreplace(known)
        value = self._insert_assigned(as_number(place_at(value, fixed)), ref)
        self._memory.pop((ref, target), None)  # the last assignment counts, also for the order
        shown = f"{where}{readable(self.lower(node) if where else target)}"
        self._memory[ref, target] = Assignment(target, value, ref, s.line, s.description, s.reinit, left, fixed, shown)

    def _insert_assigned(self, value: sp.Basic, ref: ManifoldRef | None) -> sp.Basic:
        if self.scope.frame is not None or not self._assigned:
            return value
        known = {a.target: a.value for (r, _), a in self._assigned.items() if r is None or r == ref}
        return value.xreplace(known)

    def _check_order(self) -> None:
        """A value may not refer to something that is assigned at the same time or later."""
        entries = [a for a in self._assigned.values() if not a.reinit]
        for a in entries:
            late = next((b for b in entries if b.manifold in (None, a.manifold) and a.value.has(b.target)), None)
            if late is not None:
                raise ParseError(f"{readable(late.target)} is used at line {a.line} before it has been assigned a value.")

    def _assigned_equations(self, kind: str) -> list[EquationSpec]:
        """The result of an algorithm as equations."""
        self._check_order()
        out = []
        for a in self._assigned.values():
            for ref in self._not_overwritten(a):
                where = f"on({ref.geometry_name}.{ref.selector}): " if ref else ""
                text = f"{where}{readable(a.target)}" if ref else a.shown
                lhs, rhs = self._comparable(a.left, a.value)
                lhs, rhs = place_at(lhs, a.fixed), sp.Integer(0) if rhs == 0 else rhs
                out.append(EquationSpec(lhs, rhs, kind, ref, f"{text} := {readable(a.value)}", a.description, a.line))
        return out

    def _not_overwritten(self, a: Assignment) -> list[ManifoldRef | None]:
        """`on(Part): u := 0; on(Part.top): u := 1;` leaves the first value on all faces but the top."""
        if a.manifold is None:
            return [None]
        name = a.manifold.geometry_name
        entries = list(self._assigned.values())
        geometry = self.model.geometries[name].geometry
        mine = {p.entity_id for p in geometry.resolve_selector(a.manifold.selector)}
        for b in entries[entries.index(a) + 1 :]:
            if b.manifold and b.manifold.geometry_name == name and b.target == a.target:
                over = {p.entity_id for p in geometry.resolve_selector(b.manifold.selector)}
                if over & mine:
                    mine -= over
                    a = replace(a, manifold=None)
        if a.manifold is not None:
            return [a.manifold]
        return [ManifoldRef(name, f"#{i}") for i in sorted(mine)]

    # ------------------------------------------------------------------------- functions

    @contextmanager
    def _within(self, scope: Scope):
        saved, self.scope = self.scope, scope
        try:
            yield
        finally:
            self.scope = saved

    def _call_function(self, cls: ClassDef, node: CallExpr) -> list[Any]:
        """The outputs of a function as expressions in the arguments."""
        variables, body = self._parse_function(cls)
        inputs = [v for v in variables if v.role == "input"]
        if len(node.args) > len(inputs):
            raise ParseError(f"{cls.path}(...) takes {len(inputs)} argument(s), got {len(node.args)}.")
        given = {v.name: self._evaluate(a) for v, a in zip(inputs, node.args)}
        for name, a in node.kwargs.items():
            if name in given or name not in {v.name for v in inputs}:
                raise ParseError(f"Unexpected argument {name!r} of {cls.path}(...).")
            given[name] = self._evaluate(a)
        self._depth += 1
        if self._depth > MAX_DEPTH:
            raise ParseError(f"{cls.path}(...) calls itself without end, or its end depends on the unknowns.")
        frame = Frame({v.name for v in variables})
        loops, self._loop_vars = self._loop_vars, {}
        try:
            with self._within(Scope("", cls, frame)):
                for v in variables:
                    value = given.get(v.name)
                    if value is None and v.value is not None:
                        value = self._evaluate(v.value)
                    if value is None and v.role == "input":
                        raise ParseError(f"{cls.path}(...) needs a value for {v.name!r}.")
                    self._declare_local(frame, v, value, cls)
                if self._run(body) == "break":
                    raise ParseError(f"break outside a loop in {cls.path}.")
                return [self._local_value(frame, v, cls) for v in variables if v.role == "output"]
        finally:
            self._loop_vars = loops
            self._depth -= 1

    def _declare_local(self, frame: Frame, v: Local, value: Any, cls: ClassDef) -> None:
        shape = _shape(value) if value is not None else ()
        if v.dims:
            if value is not None and len(shape) != len(v.dims):
                raise ParseError(f"{v.name!r} of {cls.path} must be an array with {len(v.dims)} dimension(s).")
            dims = []
            for k, d in enumerate(v.dims):
                size = shape[k] if value is not None else None
                wanted = size if d is None else self._lower_int(d, "Array size")
                if wanted is None or (size is not None and size != wanted):
                    raise ParseError(f"Array {v.name!r} of {cls.path} has the wrong size.")
                dims.append(wanted)
            frame.arrays[v.name] = tuple(dims)
        elif shape:
            raise ParseError(f"{v.name!r} of {cls.path} must be a single value, not an array.")
        if value is not None:
            for name, item in _elements(v.name, value):
                frame.values[name] = item

    def _local_value(self, frame: Frame, v: Local, cls: ClassDef) -> Any:
        def get(index: tuple[int, ...], dims: tuple[int, ...]) -> Any:
            if dims:
                return ArrayExpr([get((*index, k), dims[1:]) for k in range(1, dims[0] + 1)])
            name = v.name + (f"[{','.join(map(str, index))}]" if index else "")
            if name not in frame.values:
                raise ParseError(f"Output {name!r} of {cls.path} does not get a value in every case.")
            return frame.values[name]

        return get((), frame.arrays.get(v.name, ()))

    def _outputs(self, node: Any, count: int, line: int) -> list[Any]:
        """Several results of one call, for `(a, b) := f(x)`."""
        cls = self._function_of(node)
        if cls is None:
            raise ParseError(f"(a, b, ...) at line {line} needs a call of a function with several outputs.")
        values = self._call_function(cls, node)
        if count > len(values):
            raise ParseError(f"{cls.path}(...) has {len(values)} output(s), {count} requested at line {line}.")
        return values[:count]

    def _function_of(self, node: Any) -> ClassDef | None:
        if not (isinstance(node, CallExpr) and isinstance(node.callee, IdentExpr)) or self.scope.cls is None:
            return None
        cls = self.scope.cls.lookup(node.callee.name)
        return cls if cls is not None and cls.kind == "function" else None

    # ---------------------------------------------------------------------------- events

    def _register_events(self, s: When) -> None:
        if self.scope.frame is not None:
            raise ParseError(f"A function cannot contain a when clause (line {s.line}).")
        self._groups += 1
        for node, body in s.clauses:
            nodes = node.items if isinstance(node, ArrayExpr) else [node]
            conditions = []
            for n in nodes:
                value = sp.sympify(self._evaluate(n))
                if not is_truth(value) and not isinstance(value, Sample):
                    raise ParseError(f"The condition of the when clause at line {s.line} is not true or false.")
                conditions.append(value)
            saved, self._assigned, self._in_event = self._assigned, {}, True
            try:
                self._run(body)
                self._check_order()
                values = {}
                for a in self._assigned.values():
                    name = _name_of(a.target)
                    if name not in self.model.fields or isinstance(a.target, (sp.Subs, sp.Derivative)):
                        raise ParseError(f"A when clause can only set variables, not {readable(a.target)} (line {a.line}).")
                    values[name] = a.value
                    if not a.reinit:
                        self._held[name] = a.line
            finally:
                self._assigned, self._in_event = saved, False
            self.model.events.append(EventSpec(tuple(conditions), values, self._groups, s.line))


def _name_of(target: sp.Expr) -> str:
    """The unknown in `u(x, 0)`, `der(u)`, `pder(u, n)` or `u`."""
    while isinstance(target, (sp.Subs, sp.Derivative, NormalDerivative)):
        target = target.args[0]
    return str(target.func) if target.args else str(target)


def is_truth(value: sp.Basic) -> bool:
    """Whether a value is true, false or a condition; SymPy counts plain symbols as conditions too."""
    return isinstance(value, sp.logic.boolalg.Boolean) and not isinstance(value, sp.Symbol)


def as_number(value: Any) -> sp.Expr:
    """Truth values as 1 and 0."""
    value = sp.sympify(value)
    if is_truth(value):
        return sp.Piecewise((1, value), (0, True))
    return value


def place_at(expr: sp.Expr, fixed: dict[sp.Symbol, sp.Expr]) -> sp.Expr:
    """`expr` at fixed coordinates, written the same way however the model expresses it."""
    if isinstance(expr, sp.Subs):  # places of places: the inner one is already fixed
        fixed = {k: v for k, v in fixed.items() if k not in expr.variables} | dict(zip(expr.variables, expr.point))
        expr = expr.expr
    fixed = {k: sp.sympify(v) for k, v in sorted(fixed.items(), key=lambda p: str(p[0])) if k != v}
    return sp.Subs(expr, tuple(fixed), tuple(fixed.values())) if fixed else expr


def _shape(value: Any) -> tuple[int, ...]:
    return (len(value.items), *_shape(value.items[0])) if isinstance(value, ArrayExpr) else ()


def _elements(name: str, value: Any, index: tuple[int, ...] = ()):
    if isinstance(value, ArrayExpr):
        for k, item in enumerate(value.items, 1):
            yield from _elements(name, item, (*index, k))
    else:
        yield name + (f"[{','.join(map(str, index))}]" if index else ""), value
