"""Evaluates expressions and functions of Modelica to numbers, or to `graph` expressions where variables are involved.

Functions are run with whatever arguments they get. A condition that depends on a variable makes both branches run, so the
result is one expression in the arguments and no function call remains in the equations. Only a loop whose end depends on
a variable cannot be unrolled; such a call stays as an operation that is computed as a whole.
"""

from __future__ import annotations

from collections.abc import Callable
import math
import re
import time as clock
from typing import Any

import numpy as np

from . import graph as g
from . import syntax as s
from .compiled import AFTER, Again, translated
from .graph import ModelError, Node, Unsupported, Var
from .instance import BREAK, DISABLED, Comp, Elem, Mod, Scope, Source, World, component
from .library import Library
from .rules import check_constant, check_inside, check_optional, check_short, check_step, check_through_outer
from .settle import settle
from .trace import SOLVER, Family
from .units import absolute_value, converted, literal, read_unit
from .values import _SCALAR, Func, Operators, Rec, array, assign_at, boxed, choose, elements, index, mapped, plain, tight


LARGE = 500  # expressions in a function; more are not written out if it has branches
_SINGLE = {float, int, Node, Var}


class Opaque(Exception):
    """The course of a function depends on a variable."""


class Effect(Opaque):
    """A function writes a file or the like, which must wait for its moment."""


class TooLarge(Opaque):
    """A function with branches has too many expressions."""


class TimeLimit(ModelError):
    """The translation takes longer than allowed."""


class Env:
    """Where an expression stands: the scope of its names, and loop or function variables."""

    __slots__ = ("scope", "names", "events", "ends", "frame")

    def __init__(
        self, scope: Scope, names: dict[str, Any] | None = None, events: bool = True, frame: Frame | None = None
    ) -> None:
        self.scope, self.names, self.events, self.frame = scope, names or {}, events, frame
        self.ends: list[int] = []

    def inside(self, names: dict[str, Any]) -> Env:
        out = Env(self.scope, {**self.names, **names}, self.events, self.frame)
        out.ends = self.ends
        return out

    def quiet(self) -> Env:
        out = Env(self.scope, self.names, False, self.frame)
        out.ends = self.ends
        return out


class Frame:
    """The variables of a running function or algorithm."""

    __slots__ = ("values", "kinds", "done", "broke", "steps", "protected", "types", "waiting", "body", "results")

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}
        self.kinds: dict[str, Any] = {}
        self.done: Any = False  # condition under which `return` has been reached
        self.broke: Any = False
        self.steps = 0
        self.types: dict[str, Any] = {}
        self.waiting: dict[str, Input] = {}  # local variables whose declarations have not been needed yet
        self.body: Any = None  # all statements, and the names of the results, if a loop may ask for them
        self.results: Any = ()


class Evaluator(World):
    """The world together with the meaning of expressions."""

    def __init__(self, library: Library) -> None:
        super().__init__(library)
        self.ops = Operators(self._overloaded)
        self.evaluate = lambda tree, scope: self.ev(tree, Env(scope))
        self.field = self._field
        self.calls = 0
        self.unit_numbers = False  # whether an expression has a number such as `5'cm'`
        self.deadline = math.inf
        self.foreign = False  # whether external functions in C may be translated and run
        self.functions: dict[int, FunctionType] = {}
        self.families: dict[tuple, Family] = {}
        self.large: set[int] = set()  # functions that are not written out, by the id of their type
        self.whole: dict[tuple, tuple] = {}  # calls that are kept as a whole, with their results
        self.procedure: list[OpaqueCall] | None = None  # calls for their effect that wait for a moment in time
        self.hooks: dict[str, Callable] = {}  # operators that only a model has, see `flatten.py`
        self.path: Var | None = None  # goes from 0 to 1 while homotopy(actual, simplified) goes from one to the other
        self.homotopies = 0
        self.overrides: dict[str, Any] = {}
        self.open: dict[str, Var] | tuple[str, ...] = ()  # parameters that keep their names, for values that come later
        self.partial_allowed: set[int] = set()
        self.checked_operators: set[int] = set()
        self.optional_allowed = False  # whether components with a condition may be named
        self.parted = 0  # the number of expressions when the present function began
        self.apart = 0  # how many undecided conditions of the present function hold here
        self.constants: dict[tuple[int, int], tuple] = {}  # what a name in a function means that is not its own
        self.called = ""  # the function that is called for its effect
        self.oracle: Any = None  # decides what depends on variables, see `trace.py`
        self.translations: dict[int, Any] = {}  # functions in Python, by the id of their type, see `compiled.py`
        self.translating = True
        self.unsettled: dict[int, int] = {}  # how often a loop had to be written out, see `settle.py`
        self.guard: Any = True  # the condition under which the present statement or equation counts
        self._dispatch = {
            s.Num: self._num, s.Str: lambda e, env: e.value, s.Bool: lambda e, env: e.value, s.Ref: self._ref,
            s.Unary: self._unary,
            s.Binary: self._binary, s.If: self._if, s.Call: self._call, s.Array: self._array, s.Matrix: self._matrix,
            s.Range: self._range, s.Tuple: self._tuple, s.End: self._end, s.Index: self._index, s.Member: self._member,
            s.Partial: self._partial,
        }  # fmt: skip

    # ---------------------------------------------------------------------------------------------- basics

    def ev(self, e: Any, env: Env) -> Any:
        try:
            return self._dispatch[type(e)](e, env)
        except KeyError:
            if type(e) in self._dispatch:
                raise
            raise ModelError(f"{s.show(e)!r} cannot stand here{self.place(e, env.scope)}.") from None
        except ModelError as exc:
            if getattr(exc, "placed", False) or type(e) not in (s.Call, s.Binary, s.Ref, s.Index, s.Array):
                raise
            raise self._placed(exc, e, env) from None

    def _placed(self, exc: ModelError, e: Any, env: Env) -> ModelError:
        """The same error with the line of the expression in which it arose."""
        text = str(exc)
        where = self.place(e, env.scope)
        new = type(exc)(text if " at line " in text or not where else f"{text.rstrip('.')}{where}.")
        new.placed = True
        return new

    def allow_partial(self, maker: Any) -> bool:
        return id(maker.cls.tree) in self.partial_allowed

    def dims(self, spec: tuple, maker: Any) -> tuple[int, ...]:
        """Array sizes of components with parts."""
        out: list[int] = []
        total = sum(len(subs) for subs, _ in spec)
        for subs, scope in spec:
            for x in subs:
                if isinstance(x, s.Colon):
                    mod = maker.mod
                    value = mod.get() if mod is not None and mod.source is not None else None
                    if not isinstance(value, np.ndarray) or value.ndim < total:
                        raise ModelError(f"The size of {maker.name!r} is not known.")
                    out.append(value.shape[len(out)])
                else:
                    out.append(self.size(self.ev(x, Env(scope)), maker.name))
        return tuple(out)

    def size(self, v: Any, name: str) -> int:
        """One array size from the value of its expression; types count their values."""
        if isinstance(v, g.EnumType):
            return len(v.names)
        if v is bool:
            return 2
        if isinstance(v, Node):
            raise ModelError(f"The size of {name!r} must not depend on variables.")
        if isinstance(v, bool) or not isinstance(v, int):
            raise ModelError(f"The size of {name!r} must be an Integer, not {v!r}.")
        if v < 0:
            raise ModelError(f"The size of {name!r} is negative: {v}.")
        return v

    # ------------------------------------------------------------------------------------------- references

    def _num(self, e: s.Num, env: Env) -> Any:
        if e.unit is not None:
            self.unit_numbers = True  # the equations with such numbers are checked at the end
            if env.frame is not None and not read_unit(e).coherent:
                raise ModelError(f"In a function, {s.show(e)} must be written in a unit of the SI without a factor.")
        return e.value

    def given(self, c: Comp, m: Mod | None = None) -> Any:
        """The value from a declaration or for an attribute; a number with a unit is converted to that of the variable."""
        m = c.mod if m is None else m
        source = m.source
        if c.kind == "R" and type(source) is Source and type(source.tree) in (s.Num, s.Unary):
            found = literal(source.tree)
            unit = self.attribute(c, "unit", c.dims or ()) if found else None
            if isinstance(unit, np.ndarray):
                unit = unit.flat[0] if len(set(unit.flat)) == 1 else None
            if found and unit:
                return converted(*found, unit, absolute_value(c), c.name)
        return m.get()

    def _ref(self, e: s.Ref, env: Env) -> Any:
        return self.value(self.refer(e, env), e, env)

    def refer(self, e: s.Ref, env: Env) -> Any:
        """What a component reference means: a component, a value, a class or an enumeration."""
        name, subs = e.parts[0]
        if not e.root:
            if name in env.names:
                cur = env.names[name]
                return self._descend(cur, subs, e.parts[1:], e, env)
            if env.frame is not None:
                if name in env.frame.values:
                    return self._descend(self._local(name, env, e), subs, e.parts[1:], e, env)
                if (known := self.constants.get((id(e), id(env.scope)))) is not None:
                    return self._descend(*known[2:], e, env)
        found = self.root.lookup(name) if e.root else env.scope.lookup(name)
        if found is None:
            if name == "time" and len(e.parts) == 1:
                return self.time(e, env)
            raise ModelError(f"{s.dotted(e)!r} is not known in {env.scope.path!r}.")
        rest = e.parts[1:]
        while found.is_class:
            if not rest:
                return found
            simple = found.simple()
            if simple and simple[3] is not None:
                literal = simple[3].literal(rest[0][0])
                if literal is None or len(rest) > 1:
                    raise ModelError(f"{found.path!r} has no value {rest[0][0]!r}.")
                return literal
            if simple is None and found.tree.partial and found.tree.kind == "package":
                self._look_into_partial(found, e, env)
            name, subs = rest[0]
            rest = rest[1:]
            inner = found.static().local(name)
            if inner is None:
                raise ModelError(f"{name!r} is not known in {found.path!r}.")
            check_inside(found, inner, self.place(e, env.scope))
            if not inner.is_class and (inner.tree.variability or inner.first.variability) != "constant":
                raise ModelError(f"{s.dotted(e)!r} is not a constant, so it cannot be used from outside its class.")
            found = inner
        if self._outside(found, env) and not self._constant(found):
            raise ModelError(f"{name!r} belongs to the class around {env.scope.path!r} and is not a constant.")
        if not self.optional_allowed:
            check_optional(found, self.place(e, env.scope))
        c = component(found)
        if c is DISABLED:
            return c
        if env.frame is not None and self._outside(found, env) and not found.first.outer:
            self.constants[id(e), id(env.scope)] = e, env.scope, c, subs, rest  # both are kept, so their numbers stay theirs
        if rest and found.first.outer and not found.first.inner:
            check_through_outer(found, rest[0][0], self.place(e, env.scope))
        return self._descend(c, subs, rest, e, env)

    def _look_into_partial(self, found: Elem, e: s.Ref, env: Env) -> None:
        pass  # tolerated: libraries read constants of partial packages in classes that are never used

    @staticmethod
    def _outside(e: Elem, env: Env) -> bool:
        return e.home.top is not env.scope.top

    @staticmethod
    def _constant(e: Elem) -> bool:
        return (e.tree.variability or e.first.variability) == "constant" or bool(e.first.outer)

    def _local(self, name: str, env: Env, e: s.Ref) -> Any:
        frame = env.frame
        if name in frame.waiting:
            self._start_local(frame.waiting.pop(name), env)
        v = frame.values[name]
        if v is None:
            raise ModelError(f"{name!r} is used before it has a value.")
        return v

    def _descend(self, cur: Any, subs: list | None, rest: tuple, e: s.Ref, env: Env) -> Any:
        """Apply subscripts and the names after a dot."""
        cur = self._subscript(cur, subs, e, env)
        for name, subs in rest:
            cur = self._subscript(self._step(cur, name, e), subs, e, env)
        return cur

    def _step(self, cur: Any, name: str, e: s.Ref) -> Any:
        if isinstance(cur, Comp):
            if cur is DISABLED:
                return DISABLED
            if cur.kind:
                raise ModelError(f"{cur.name!r} has no part {name!r}.")
            m = cur.member(name)
            if m is None:
                raise ModelError(f"{cur.name!r} ({cur.scope.path}) has no element {name!r}.")
            if e is not None and name not in cur.extra:
                check_step(cur.scope.elems[name], name, "")
                if not self.optional_allowed:
                    check_optional(cur.scope.elems[name], "")
            return m
        if cur is DISABLED:
            return DISABLED
        if isinstance(cur, np.ndarray):
            if not cur.size:
                return self._empty_field(cur, name)
            parts = [self._step(x, name, e) for x in cur.flat]
            if any(p is DISABLED or isinstance(p, (Comp, np.ndarray)) and _holds_comps(p) for p in parts):
                return _stack(parts, cur.shape)
            return (
                array(parts, cur.shape)
                if not isinstance(parts[0], np.ndarray)
                else array(parts).reshape((*cur.shape, *parts[0].shape))
            )
        if isinstance(cur, Rec):
            return self._field(cur, name)
        raise ModelError(f"{s.dotted(e)!r}: a value of this kind has no parts.")

    @staticmethod
    def _empty_field(cur: np.ndarray, name: str) -> np.ndarray:
        return np.empty(cur.shape, dtype=float)

    def _field(self, v: Any, name: str) -> Any:
        if isinstance(v, Rec):
            if name not in v.fields:
                raise ModelError(f"The record {v.type.name if v.type else ''} has no field {name!r}.")
            return v.fields[name]
        if isinstance(v, np.ndarray):
            parts = [self._field(x, name) for x in v.flat]
            if not parts:
                return np.empty(v.shape, dtype=float)
            return (
                array(parts, v.shape)
                if not isinstance(parts[0], np.ndarray)
                else array(parts).reshape((*v.shape, *parts[0].shape))
            )
        if isinstance(v, Comp):
            return self.value(self._step(v, name, None))
        raise ModelError(f"A record is needed that has the field {name!r}.")

    def _subscript(self, cur: Any, subs: list | None, e: Any, env: Env) -> Any:
        if subs is None or cur is DISABLED:
            return cur
        if isinstance(cur, Comp):
            if not cur.kind:
                raise ModelError(f"{cur.name!r} is not an array.")
            if cur.constraints:
                self._check_axes(cur, subs, env)
            cur = self.value(cur)
        if isinstance(cur, Elem):
            raise ModelError(f"{cur.path!r} is a class and has no subscripts.")
        return index(cur, self.subscripts(subs, cur, env))

    def subscripts(self, subs: list, v: Any, env: Env) -> list[Any]:
        out = []
        for axis, x in enumerate(subs):
            if isinstance(x, s.Colon):
                out.append(None)
                continue
            if x.__class__ is s.Num and x.value.__class__ is int and x.unit is None:
                out.append(x.value)
                continue
            env.ends.append(v.shape[axis] if isinstance(v, np.ndarray) and axis < v.ndim else 0)
            try:
                i = self.decided(self.ev(x, env))
            finally:
                env.ends.pop()
            if isinstance(i, float) or isinstance(i, Node) and i.type == "R" or isinstance(i, (str, Rec)):
                raise ModelError(f"A subscript must be an Integer, not {g.text(i) if not isinstance(i, Rec) else 'a record'}.")
            if isinstance(i, np.ndarray) and i.dtype.kind == "f" and i.size:
                raise ModelError("A subscript must be an Integer, not Real.")
            out.append(i)
        return out

    def _end(self, e: s.End, env: Env) -> int:
        if not env.ends:
            raise ModelError("'end' has a meaning only inside a subscript.")
        return env.ends[-1]

    def value(self, cur: Any, e: Any = None, env: Env | None = None) -> Any:
        """The value of what a reference means."""
        if isinstance(cur, Comp):
            return self.comp_value(cur)
        if isinstance(cur, np.ndarray) and _holds_comps(cur):
            parts = [self.comp_value(c) for c in cur.flat]
            if any(p is None for p in parts):
                raise ModelError("A disabled component is used.")
            return (
                array(parts, cur.shape)
                if not isinstance(parts[0], np.ndarray)
                else array(parts).reshape((*cur.shape, *parts[0].shape))
            )
        if cur is DISABLED:
            raise ModelError(f"{s.show(e)!r} is a component that is switched off by its condition.")
        if isinstance(cur, Elem):
            simple = cur.simple()
            if simple and simple[3] is not None:
                return simple[3]
            if simple and simple[0] == "B":
                return bool
            if cur.tree.kind == "function" or cur.static().kind() == "function":
                return Func(cur)
            raise ModelError(f"{cur.path!r} is a class and has no value.")
        return cur

    # --------------------------------------------------------------------------------- values of components

    def comp_value(self, c: Comp) -> Any:
        if c.state == 2:
            return c.value
        if c.state == 1:
            raise ModelError(f"{c.name!r} depends on itself.")
        c.state = 1
        try:
            c.value = self._comp_value(c)
        except BaseException:
            c.state = 0
            raise
        c.state = 2
        return c.value

    def _comp_value(self, c: Comp) -> Any:
        if not c.kind:
            if c.causality or c.scope.kind() in ("record", "connector", "class", "type", "model", "block"):
                return Rec(c.type, {m.elem.name if isinstance(m, Comp) else _array_name(m): self.value(m) for m in c.members()})
            raise ModelError(f"{c.name!r} cannot be used as a value.")
        if c.kind == "X":
            return self._external_object(c)
        known = c.variability in ("constant", "parameter")
        mod = c.mod
        if mod is not None and c.elem.tree.variability == "constant":
            check_constant(c, mod)
        if c.name in self.open and known:
            return self._open(c, mod)
        if c.name in self.overrides and known:
            given = self.overrides.pop(c.name)
            if mod is not None and mod.final:
                raise ModelError(f"{c.name!r} is final and cannot be set.")
            value = self.convert(given, c.kind, c.name, c.enum)
            c.dims = np.shape(value) if c.dims is None else c.dims
            return self._sized(value, self.leaf_dims(c), c.name)
        source = mod.source if mod is not None and mod.source is not BREAK else None
        if known and not self._to_be_found(c):
            if source is not None:
                before, self.flowing = self.flowing, False
                try:
                    value = self.convert(self.given(c), c.kind, c.name, c.enum)
                finally:
                    self.flowing = before
                dims = self.leaf_dims(c, value)
                value = self._sized(value, dims, c.name)
                if c.variability == "constant" and any(
                    isinstance(v, Node)
                    for v in (elements(value) if isinstance(value, np.ndarray) and value.dtype == object else [value])
                ):
                    raise ModelError(f"The constant {c.name!r} depends on a variable.")
                self._check_parameter(c, value)
                return value
            dims = self.leaf_dims(c)
            if 0 in dims:
                return np.empty(dims, dtype={"R": float, "I": np.int64, "B": bool}.get(c.kind, object))
            start = self.attribute(c, "start", dims)
            if start is None:
                if c.variability == "constant" or not self.lenient(c):
                    raise ModelError(f"The {c.variability} {c.name!r} has no value.")
                low, high = (self.attribute(c, x, dims) if x in c.attributes else None for x in ("min", "max"))
                start = g.fallback(c.kind, low, high, c.enum)
            else:
                self.warnings.append(f"The {c.variability} {c.name!r} has no value; its start value is used.")
            return self._sized(self.convert(start, c.kind, c.name, c.enum), dims, c.name, spread=True)
        return self._variables(c)

    def _open(self, c: Comp, mod: Mod | None) -> Var:
        """A parameter whose value is set for each simulation."""
        if mod is not None and mod.final:
            raise ModelError(f"{c.name!r} is final and cannot be set.")
        if c.kind != "R" or c.variability != "parameter" or self.leaf_dims(c):
            raise ModelError(f"{c.name!r} is not a single Real parameter.")
        v = self.open[c.name] = self._variables(c)  # type: ignore[index,call-overload]
        return v

    def lenient(self, c: Comp) -> bool:
        return False

    def _to_be_found(self, c: Comp) -> bool:
        """`parameter Real p(fixed = false)` is determined by the initial equations."""
        if "fixed" not in c.attributes or c.variability == "constant":
            return False
        fixed = c.attributes["fixed"].get() if c.attributes["fixed"].source not in (None, BREAK) else True
        return not all(elements(fixed)) if isinstance(fixed, np.ndarray) else fixed is False

    def _check_parameter(self, c: Comp, value: Any) -> None:
        for v in elements(value) if isinstance(value, np.ndarray) and value.dtype == object else [value]:
            if isinstance(v, Node):
                for x in g.variables(v):
                    if x.variability not in ("parameter", "constant"):
                        raise ModelError(f"The parameter {c.name!r} depends on the variable {x.name!r}.")
                if any(n.op in ("time", "der", "pre") for n in g.walk([v])):
                    raise ModelError(f"The parameter {c.name!r} depends on something that changes with time.")

    def leaf_dims(self, c: Comp, value: Any = None) -> tuple[int, ...]:
        if c.dims is None:
            out: list[int] = []
            for subs, scope in c.constraints:
                for x in subs:
                    if isinstance(x, s.Colon):
                        if value is None:
                            mod = c.mod
                            if mod is None or mod.source in (None, BREAK):
                                start = c.attributes.get("start")
                                if start is None or start.source is None or not isinstance(start.get(), np.ndarray):
                                    raise ModelError(f"The size of {c.name!r} is not known.")
                                value = start.get()
                            else:
                                value = mod.get()
                        if not isinstance(value, np.ndarray) or value.ndim <= len(out):
                            raise ModelError(f"{c.name!r} is an array, but its value is not one of that size.")
                        out.append(value.shape[len(out)])
                    else:
                        out.append(self.size(self.ev(x, Env(scope)), c.name))
            c.dims = tuple(out)
        return c.dims

    def _sized(self, value: Any, dims: tuple[int, ...], name: str, spread: bool = False) -> Any:
        shape = np.shape(value) if isinstance(value, np.ndarray) else ()
        if shape == dims:
            return value
        if not shape and (spread or not isinstance(value, np.ndarray)) and dims and spread:
            return tight(_filled(dims, value))
        if 0 in dims and 0 in shape and len(dims) == len(shape):
            return np.empty(dims, dtype=value.dtype)
        raise ModelError(f"{name!r} has the size {list(dims)}, but its value has the size {list(shape)}.")

    def attribute(self, c: Comp, name: str, dims: tuple[int, ...]) -> Any:
        """An attribute such as `start`: one value, or an array of the size of the variable."""
        m = c.attributes.get(name)
        if m is None or m.source is None or m.source is BREAK:
            return None
        v = m.get() if name == "unit" else self.given(c, m)
        if isinstance(v, np.ndarray) and v.shape != dims:
            raise ModelError(f"The attribute {name!r} of {c.name!r} has the size {list(v.shape)} instead of {list(dims)}{m.at}.")
        return v

    def _variables(self, c: Comp) -> Any:
        dims = self.leaf_dims(c)
        variability = c.variability or "continuous"
        if c.kind != "R" and variability == "continuous":
            variability = "discrete"

        def make(name: str) -> Var:
            v = Var(name, c.kind, variability)
            v.enum, v.flow, v.causality, v.protected = c.enum, c.flow, c.causality, c.protected
            v.extra = c.enum
            return v

        if not dims:
            c.vars = make(c.name)
            return c.vars
        out = np.empty(dims, dtype=object)
        for idx in np.ndindex(*dims):
            out[idx] = make(f"{c.name}[{','.join(str(i + 1) for i in idx)}]")
        c.vars = out
        return out

    def convert(self, v: Any, kind: str, name: str, enum: Any = None) -> Any:
        """A value for a variable of the given type; Integer becomes Real."""
        if isinstance(v, np.ndarray):
            if v.dtype.kind == "f" and kind == "R" or v.dtype.kind == "i" and kind == "I" or v.dtype.kind == "b" and kind == "B":
                return v
            if v.dtype.kind == "i" and kind == "R":
                return v.astype(float)
            if not v.size:
                return np.empty(v.shape, dtype={"R": float, "I": np.int64, "B": bool}.get(kind, object))
            return mapped(lambda x: self.convert(x, kind, name, enum), v)
        if isinstance(v, (Rec, Func, Elem)) or v is None or isinstance(v, (type, g.EnumType)):
            raise ModelError(f"The value of {name!r} has the wrong type.")
        k = g.kind(v) if not isinstance(v, ExternalValue) else "X"
        if k == kind:
            if k == "E" and enum is not None:
                other = v.type if isinstance(v, g.Literal) else v.extra
                if isinstance(other, g.EnumType) and enum.names and other.names != enum.names:
                    raise ModelError(f"{name!r} is of the type {enum.name}, but its value is of the type {other.name}.")
            return v
        if kind == "R" and k == "I":
            return g.to_real(v)
        raise ModelError(f"{name!r} is {_TYPES.get(kind, kind)}, but its value {_short(v)} is {_TYPES.get(k, k)}.")

    def _external_object(self, c: Comp) -> Any:
        mod = c.mod
        if mod is None or mod.source is None:
            raise ModelError(f"The external object {c.name!r} needs a constructor call.")
        return mod.get()

    # ------------------------------------------------------------------------------------------- operators

    def _unary(self, e: s.Unary, env: Env) -> Any:
        v = self.ev(e.arg, env)
        if e.op == "not":
            return self.ops.negation(v)
        if e.op in ("+", ".+"):
            if isinstance(v, (str, bool)) or isinstance(v, Node) and v.type not in "RI":
                raise ModelError("'+' needs a number.")
            return v
        return self.ops.negative(v)

    def _binary(self, e: s.Binary, env: Env) -> Any:
        if e.left.__class__ is not s.Binary:
            return self._operation(e, self.ev(e.left, env), env)
        first, steps = s.operations(e)
        value = self.ev(first, env)
        for step in steps[:-1]:
            try:
                value = self._operation(step, value, env)
            except ModelError as exc:
                raise (exc if getattr(exc, "placed", False) else self._placed(exc, step, env)) from None
        return self._operation(e, value, env)

    def _operation(self, e: s.Binary, a: Any, env: Env) -> Any:
        """The value of an operation whose left side has the value `a`."""
        op = e.op
        if op in ("and", "or") and isinstance(a, bool) and a == (op == "or"):
            return a  # the other side may be meaningless then, as in `n > 0 and x[n] > 1`
        b = self.ev(e.right, env)
        if a.__class__ is float and b.__class__ is float and op in "+-*":
            return a + b if op == "+" else a - b if op == "-" else a * b
        try:
            if a.__class__ in _SINGLE and b.__class__ in _SINGLE and (f := _SCALAR.get(op)) is not None:
                return f(a, b)
            return self.ops.binary(op, a, b, env.events)
        except ModelError as exc:
            if "Division by zero" in str(exc):
                raise ModelError(f"Division by zero in {s.show(e)}.") from None
            raise

    def _overloaded(self, op: str, args: list[Any]) -> Any:
        """The function of an operator record that fits the arguments (14.5)."""
        types = [
            x.type
            for a in args
            for x in [a if isinstance(a, Rec) else a.flat[0] if isinstance(a, np.ndarray) and a.size else None]
            if isinstance(x, Rec)
        ]
        arrays = any(isinstance(a, np.ndarray) for a in args)
        name = f"'{op}'"
        options = self._operator_functions(types, name)
        for f in options:
            if self._fits(f, args):
                return self.call(f, args, {})
        for f in options:  # convert one argument with a constructor
            inputs = self.function(f).inputs
            if len(inputs) < len(args) or arrays:
                continue
            for k, a in enumerate(args):
                if isinstance(a, Rec):
                    continue
                target = inputs[k].up.find_class(inputs[k].tree.type)
                try:
                    made = self.construct(target, [a], {})
                except ModelError:
                    continue
                new = [*args]
                new[k] = made
                if self._fits(f, new):
                    return self.call(f, new, {})
        if arrays:
            return None
        if not types or not any(self._is_operator_record(t) for t in types):
            raise ModelError(f"{op!r} is not defined for records.")
        raise ModelError(f"{op!r} is not defined for {' and '.join(_type_name(a) for a in args)}.")

    def _is_operator_record(self, t: Elem) -> bool:
        while t.tree.form == "short":
            t = t.up.find_class(t.tree.base)
        return t.tree.operator

    def _operator_functions(self, types: list[Elem], name: str) -> list[Elem]:
        out: dict[int, Elem] = {}
        for t in types:
            while t.tree.form == "short":
                t = t.up.find_class(t.tree.base)
            found = t.static().local(name)
            if found is None or not found.is_class:
                continue
            if found.tree.kind == "function":
                out[id(found.tree)] = found
            elif name == "'constructor'" and id(found.tree) not in self.checked_operators:
                self.checked_operators.add(id(found.tree))
                self._check_constructors(found)
                return self._operator_functions(types, name)
            else:
                for f in found.static().open().order:
                    if f.is_class and f.tree.kind == "function":
                        out[id(f.tree)] = f
        return list(out.values())

    def _check_constructors(self, operator: Elem) -> None:
        """Two constructors that take the same arguments leave open which one is meant (14.3)."""
        seen: dict[tuple, Elem] = {}
        for f in operator.static().open().order:
            if not f.is_class or f.tree.kind != "function":
                continue
            inputs = [i for i in self.function(f).inputs if not i.has_default]
            key = tuple((i.kind or id(i.cls.tree), i.rank) for i in inputs)
            if key in seen:
                raise ModelError(f"The constructors {seen[key].path!r} and {f.path!r} take the same arguments.")
            seen[key] = f

    def _fits(self, f: Elem, args: list[Any]) -> bool:
        inputs = self.function(f).inputs
        if len(inputs) < len(args) or any(not i.has_default for i in inputs[len(args) :]):
            return False
        for i, a in zip(inputs, args):
            if _rank(a) != i.rank:
                return False
            if isinstance(a, np.ndarray):
                if not a.size:
                    continue
                a = a.flat[0]
                a = plain(a)
            kind = i.kind
            if isinstance(a, Rec):
                if kind or not self._same_record(i.up.find_class(i.tree.type), a.type):
                    return False
            elif not kind or kind != g.kind(a) and (kind, g.kind(a)) != ("R", "I"):
                return False
        return True

    def _same_record(self, a: Elem, b: Elem | None) -> bool:
        if b is None:
            return True
        while a.tree.form == "short":
            a = a.up.find_class(a.tree.base)
        while b.tree.form == "short":
            b = b.up.find_class(b.tree.base)
        return a.tree is b.tree

    def _if(self, e: s.If, env: Env) -> Any:
        pairs = []
        for test, v in e.branches:
            c = self.decided(self.ev(test, env))
            self.need_boolean(c, test)
            if c is False:
                continue
            pairs.append((c, self._branch(v, env, c is not True)))
            if c is True:
                break
        else:
            pairs.append((True, self._branch(e.other, env, bool(pairs))))
        out = pairs[-1][1]
        for c, v in reversed(pairs[:-1]):
            out = choose(c, v, out)
        return out

    def decided(self, v: Any) -> Any:
        """The value of a condition, an index or a size on the present course of a function."""
        if self.oracle is None:
            return v
        if isinstance(v, np.ndarray) and v.dtype == object:
            return array([self.decided(x) for x in v.flat], v.shape)
        return self.oracle.decide(v) if isinstance(v, Node) else v

    def _branch(self, e: Any, env: Env, uncertain: bool) -> Any:
        """A branch of an if-expression. What cannot be computed is wrong only if the branch is really taken."""
        inside = uncertain and env.frame is not None
        self.apart += inside
        try:
            return self.ev(e, env)
        except ModelError as exc:
            if uncertain and ("Division by zero" in str(exc) or "has no value" in str(exc) or "is not a real number" in str(exc)):
                return math.nan
            raise
        finally:
            self.apart -= inside

    @staticmethod
    def need_boolean(c: Any, tree: Any) -> None:
        if not isinstance(c, bool) and not (isinstance(c, Node) and c.type == "B"):
            raise ModelError(f"The condition {s.show(tree)!r} is not a Boolean.")

    # ---------------------------------------------------------------------------------------------- arrays

    def _array(self, e: s.Array, env: Env) -> Any:
        if e.loops:
            return self._comprehension(e.items[0], e.loops, env)
        return array([self.ev(x, env) for x in e.items])

    def _comprehension(self, item: Any, loops: list, env: Env) -> Any:
        """`{f(i, j) for i in a, j in b}`: the last iterator gives the first dimension."""
        name, values = self.iterator(loops[-1], [item, *(r for _, r in loops[:-1])], env)
        rows = []
        for v in values:
            inner = env.inside({name: v})
            rows.append(self.ev(item, inner) if len(loops) == 1 else self._comprehension(item, loops[:-1], inner))
        if not rows:
            return np.empty((0,) * len(loops), dtype=float)
        return array(rows)

    def iterator(self, loop: tuple[str, Any], body: list[Any], env: Env) -> tuple[str, list[Any]]:
        """Name and values of `i in r`; without a range it follows from the subscripts that use it."""
        name, tree = loop
        if tree is None:
            size = self._implied(name, body, env)
            if isinstance(size, g.EnumType):
                return name, [size.literal(n) for n in size.names]
            if size is bool:
                return name, [False, True]
            if size is None:
                raise ModelError(f"The range of the iterator {name!r} cannot be found from its use.")
            return name, list(range(1, size + 1))
        v = self.ev(tree, env)
        if isinstance(v, g.EnumType):
            return name, [v.literal(n) for n in v.names]
        if v is bool:
            return name, [False, True]
        if not isinstance(v, np.ndarray):
            raise ModelError(f"The range of the iterator {name!r} is not a vector.")
        if v.ndim != 1:
            raise ModelError(f"The range of the iterator {name!r} must be a vector.")
        return name, [plain(x) for x in v] if v.dtype == object else v.tolist()

    def axis_type(self, c: Comp, axis: int) -> Any:
        """The enumeration, or `bool`, by which a dimension is declared; None for a number."""
        spec = [(t, sc) for subs, sc in c.constraints or () for t in subs]
        if axis >= len(spec) or not isinstance(spec[axis][0], s.Ref):
            return None
        try:
            entity = self.refer(spec[axis][0], Env(spec[axis][1]))
        except ModelError:
            return None
        simple = entity.simple() if isinstance(entity, Elem) and entity.is_class else None
        return None if not simple else simple[3] if simple[3] is not None else bool if simple[0] == "B" else None

    def _check_axes(self, c: Comp, subs: list, env: Env) -> None:
        """A dimension of an enumeration or of Boolean takes subscripts of that type only (10.5.1)."""
        for axis, x in enumerate(subs):
            wanted = None if isinstance(x, (s.Colon, s.End)) else self.axis_type(c, axis)
            if wanted is None:
                continue
            i = self.ev(x, env)
            if isinstance(i, np.ndarray):
                i = i.flat[0] if i.size else None
            if i is not None and g.kind(i) != ("B" if wanted is bool else "E"):
                raise ModelError(f"A subscript of {c.name!r} must be of the type {'Boolean' if wanted is bool else wanted.name}.")

    def _implied(self, name: str, body: list[Any], env: Env) -> Any:
        found: Any = None
        for ref, axis in _uses(name, body):
            try:
                cur = self.refer(s.Ref(ref, False), env)
                if env.frame is not None and env.scope.top.comp is not None:  # the variable itself, not its present value
                    cur = self.refer(s.Ref(ref, False), Env(env.scope, env.names))
            except ModelError:
                continue
            if isinstance(cur, Comp) and cur.kind:
                size: Any = self.leaf_dims(cur)[axis] if len(self.leaf_dims(cur)) > axis else None
                size = self.axis_type(cur, axis) or size
            else:
                size = cur.shape[axis] if isinstance(cur, np.ndarray) and cur.ndim > axis else None
            if size is None:
                continue
            if found is not None and size != found:
                raise ModelError(f"The uses of the iterator {name!r} give different ranges.")
            found = size
        return found

    def _matrix(self, e: s.Matrix, env: Env) -> Any:
        rows = []
        for r in e.rows:
            values = [self.ev(x, env) for x in r]
            rows.append(values)
        rank = max(2, *(np.ndim(v) if isinstance(v, np.ndarray) else 0 for r in rows for v in r))
        return concatenate(1, [concatenate(2, [promote(v, rank) for v in r]) for r in rows])

    def _range(self, e: s.Range, env: Env) -> Any:
        a, b = self.ev(e.start, env), self.ev(e.stop, env)
        step = self.ev(e.step, env) if e.step is not None else None
        if self.oracle is not None:
            a, b, step = (self.decided(v) for v in (a, b, step))
        for v in (a, b, step):
            if isinstance(v, Node) and self.oracle is None:
                raise Opaque if env.frame is not None else ModelError("The limits of a range must not depend on variables.")
            if isinstance(v, (np.ndarray, Rec, str)):
                raise ModelError("The limits of a range must be single numbers.")
        if isinstance(a, g.Literal):
            return (
                array([g.Literal(a.type, k) for k in range(a.index, b.index + 1)])
                if b.index >= a.index
                else np.empty(0, dtype=object)
            )
        if isinstance(a, bool):
            return np.array([v for v in (False, True) if a <= v <= b], dtype=bool)
        if step is None and isinstance(a, int) and isinstance(b, int):
            return np.arange(a, b + 1, dtype=np.int64)
        step = 1 if step is None else step
        if step == 0:
            raise ModelError("The step of a range is zero.")
        if all(isinstance(v, int) for v in (a, b, step)):
            return np.arange(a, b + (1 if step > 0 else -1), step, dtype=np.int64)
        n = math.floor((b - a) / step + 1e-10) + 1
        return float(a) + float(step) * np.arange(max(n, 0))

    def _tuple(self, e: s.Tuple, env: Env) -> Any:
        raise ModelError("A list in parentheses can only receive the results of a function.")

    def _index(self, e: s.Index, env: Env) -> Any:
        v = self.ev(e.base, env)
        return index(v, self.subscripts(e.subs, v, env))

    def _member(self, e: s.Member, env: Env) -> Any:
        return self._field(self.ev(e.base, env), e.name)

    def _partial(self, e: s.Partial, env: Env) -> Func:
        f = self._function_elem(e.name, env)
        base = Func(f) if isinstance(f, Elem) else f
        return Func(base.elem, base.given | {k: self.ev(v, env) for k, v in e.named})

    # ----------------------------------------------------------------------------------------------- calls

    def _call(self, e: s.Call, env: Env) -> Any:
        values = self.call_all(e, env)
        if isinstance(values, tuple):
            if not values:
                raise ModelError(f"{s.dotted(e.name)}(...) gives no value.")
            return values[0]
        return values

    def call_all(self, e: s.Call, env: Env) -> Any:
        """All results of a call: a tuple if there are several or none."""
        parts = e.name.parts
        name = parts[0][0]
        if len(parts) == 1:
            special = getattr(self, f"_op_{name}", None) or self.hooks.get(name)
            if special is not None and (e.name.root or self._is_builtin(name, env)):
                return special(e, env)
            if name in BUILTIN and (e.name.root or self._is_builtin(name, env)):
                return self._builtin(name, e, env)
        elif s.dotted(e.name) == "OpenModelica.Scripting.uriToFilename":
            return self.library.resource(self.ev(e.args[0], env))
        elif name in ("Connections", "Subtask") and name in self.hooks:
            return self.hooks[name](e, env)
        if e.loops:
            raise ModelError(f"{s.dotted(e.name)}(... for ...) is not a reduction.")
        f = self._function_elem(e.name, env)
        if self.flowing and not self.in_when and not self.depth and isinstance(f, Elem) and f.tree.purity == "impure":
            raise ModelError(
                f"The function {f.path!r} is impure, so it can be called at events or in the initialization only, "
                f"or as pure({s.dotted(e.name)}(...)){self.place(e.name, env.scope)}."
            )
        args = [self.ev(a, env) for a in e.args]
        named = {k: self.ev(v, env) for k, v in e.named}
        if isinstance(f, Func):
            both = f.given.keys() & named.keys()
            if both:
                raise ModelError(f"The argument {sorted(both)[0]!r} is given twice.")
            t = self.function(f.elem)  # the arguments go to the inputs that are left
            free = [i.name for i in t.inputs if i.name not in f.given]
            if len(args) > len(free):
                raise ModelError(f"{f.elem.path!r} takes {len(free)} more argument(s), got {len(args)}.")
            twice = named.keys() & set(free[: len(args)])
            if twice:
                raise ModelError(f"The argument {sorted(twice)[0]!r} is given twice.")
            named = f.given | named | dict(zip(free, args))
            f, args = f.elem, []
        return self.call_vectorized(f, args, named)

    def _is_builtin(self, name: str, env: Env) -> bool:
        if name in _RESERVED:
            return True
        found = env.scope.lookup(name)
        return found is None

    def _function_elem(self, ref: s.Ref, env: Env) -> Elem | Func:
        """The function (or record to construct) that is called."""
        first = ref.parts[0][0]
        if not ref.root:
            v = env.names.get(first) if first in env.names else env.frame.values.get(first) if env.frame else None
            if isinstance(v, Func) and len(ref.parts) == 1:
                return v
        found = self.root.lookup(first) if ref.root else env.scope.lookup(first)
        if found is None:
            raise ModelError(f"The function {s.dotted(ref)!r} is not known in {env.scope.path!r}.")
        rest = ref.parts[1:]
        if not found.is_class:
            check_optional(found, self.place(ref, env.scope))
            if any(subs is not None for _, subs in ref.parts):
                raise ModelError(f"A function cannot be reached through an element of an array: {s.dotted(ref)!r}.")
            c: Any = component(found)
            while rest and isinstance(c, Comp) and c.scope is not None:
                name, subs = rest[0]
                inner = c.scope.local(name)
                if inner is None:
                    raise ModelError(f"{name!r} is not known in {c.name!r}.")
                rest = rest[1:]
                check_step(inner, name, self.place(ref, env.scope))
                if inner.is_class:
                    found = inner
                    break
                c = self._subscript(component(inner), subs, ref, env)
            else:
                raise ModelError(f"{s.dotted(ref)!r} is not a function.")
        for name, _ in rest:
            inner = found.static().local(name)
            if inner is None or not inner.is_class:
                raise ModelError(f"The function {s.dotted(ref)!r} is not known: {found.path!r} has no {name!r}.")
            found = inner
        if found.first.outer:
            found = self._inner_class(found, env)
        check_short(found)
        return found

    def _inner_class(self, e: Elem, env: Env) -> Elem:
        c = env.scope.top.comp
        while c is not None:
            c = c.parent
            if c is None:
                break
            found = c.scope.local(e.name) if c.scope is not None else None
            if found is not None and found.is_class and found.first.inner:
                return found
        raise ModelError(f"No inner element for 'outer {e.name}'.")

    def function(self, f: Elem) -> FunctionType:
        found = self.functions.get(id(f))
        if found is None:
            if f.tree.form == "der":
                found = FunctionType(self, f.up.find_class(f.tree.base))
                found.partials = tuple(f.tree.literals)
                for name in found.partials:
                    if name not in found.by_name or found.by_name[name].kind != "R" or found.by_name[name].rank:
                        raise ModelError(f"{f.path!r}: {found.elem.path!r} has no scalar Real input {name!r}.")
            else:
                found = FunctionType(self, f)
            self.functions[id(f)] = found
        return found

    def _partial_derivative(self, t: FunctionType, given: dict[str, Any]) -> Any:
        """`function fx = der(f, x)`: the expressions of the results are differentiated (12.7.2)."""
        from .program import gradient
        from .reduce import Uses, replace

        given = dict(given)
        known = dict(given)
        inputs = {name: Var(name) for name in t.partials}
        if missing := [n for n in inputs if n not in given]:
            raise ModelError(f"{t.elem.path!r}: the partial derivative needs the argument {missing[0]!r}.")
        given |= inputs
        plain_type = self.function(t.elem)
        out = self.run(plain_type, given)
        rows = []
        for value in out if isinstance(out, tuple) else (out,):
            flat = elements(value)
            for v in inputs.values():
                uses = Uses(lambda n, v=v: 1 if n is v else 0)
                flat = [gradient(x, uses).get(0, 0.0) for x in flat]
            done: dict[int, Any] = {}
            flat = replace(flat, lambda n: g.to_real(known[n.name]) if n in inputs.values() else None, done)
            rows.append(array(flat, value.shape) if isinstance(value, np.ndarray) else flat[0])
        return tuple(rows) if isinstance(out, tuple) else rows[0]

    def call_vectorized(self, f: Elem, args: list[Any], named: dict[str, Any]) -> Any:
        """Apply a function to arrays element by element where it expects single values (12.4.6)."""
        if f.tree.kind != "function" and (simple := f.simple()) and simple[0] == "X":
            maker = f.static().local("constructor")
            if maker is None:
                raise ModelError(f"The external object {f.path!r} has no constructor.")
            return self.call(maker, args, named)
        t = self.function(f)
        if t.record:
            return self._construct_vectorized(f, t, args, named)
        given = t.match(args, named)
        shape: tuple | None = None
        for i, v in given.items():
            extra = _rank(v) - t.by_name[i].rank
            if extra > 0:
                if shape is not None and v.shape[:extra] != shape:
                    raise ModelError(f"The arrays given to {f.path!r} have different sizes.")
                shape = v.shape[:extra]
            elif extra < 0 and t.by_name[i].rank:
                raise ModelError(f"The argument {i!r} of {f.path!r} must be an array with {t.by_name[i].rank} dimension(s).")
        if shape is None:
            return self.run(t, given)
        if len(t.outputs) != 1:
            raise ModelError(f"{f.path!r} has {len(t.outputs)} results, so it cannot be applied to every element of an array.")
        rows = []
        for idx in np.ndindex(*shape):
            one = {i: plain(v[idx]) if _rank(v) > t.by_name[i].rank else v for i, v in given.items()}
            rows.append(self.run(t, one))
        if not rows:
            return np.empty(shape, dtype=float)
        columns = list(zip(*(r if isinstance(r, tuple) else (r,) for r in rows)))
        out = tuple(
            array(col, shape) if not isinstance(col[0], np.ndarray) else array(col).reshape((*shape, *col[0].shape))
            for col in columns
        )
        return out if len(out) != 1 else out[0]

    def _construct_vectorized(self, f: Elem, t: FunctionType, args: list[Any], named: dict[str, Any]) -> Any:
        fields = t.inputs
        shape = None
        for k, v in [*zip(fields, args), *((t.by_name.get(n), v) for n, v in named.items())]:
            if k is not None and _rank(v) > k.rank and not k.unknown_rank:
                shape = v.shape[: _rank(v) - k.rank]
        if shape is None:
            return self.construct(f, args, named)
        rows = []
        for idx in np.ndindex(*shape):
            a = [plain(v[idx]) if _rank(v) > k.rank else v for k, v in zip(fields, args)]
            n = {i: plain(v[idx]) if _rank(v) > t.by_name[i].rank else v for i, v in named.items()}
            rows.append(self.construct(f, a, n))
        return array(rows, shape)

    def call(self, f: Elem, args: list[Any], named: dict[str, Any]) -> Any:
        out = self.run(self.function(f), self.function(f).match(args, named))
        return out[0] if isinstance(out, tuple) else out

    def construct(self, f: Elem, args: list[Any], named: dict[str, Any]) -> Rec:
        """`R(a, b = 1)`: the constructor that every record has, or one of an operator record."""
        base = f
        while base.tree.form == "short":
            base = base.up.find_class(base.tree.base)
        if base.tree.operator:
            own = self._operator_functions([base], "'constructor'")
            for c in own:
                if len(self.function(c).outputs) != 1:
                    raise ModelError(f"The constructor {c.path!r} must have exactly one output.")
            for c in own:
                if len(args) <= len(self.function(c).inputs) and self._accepts(c, args, named):
                    out = self.call(c, args, named)
                    return Rec(f, out.fields) if isinstance(out, Rec) else out
            if own:
                raise ModelError(f"No constructor of {f.path!r} fits these arguments.")
        t = self.function(f)
        if (
            len(args) == 1
            and isinstance(args[0], (Rec, Comp))
            and (not t.inputs or t.inputs[0].kind or not named and len(t.inputs) != 1)
        ):
            return self._converted_record(f, t, args[0], named)
        return self.fill_record(f, t.match(args, named, record=True))

    def _accepts(self, f: Elem, args: list[Any], named: dict[str, Any]) -> bool:
        t = self.function(f)
        try:
            given = t.match(args, named)
        except ModelError:
            return False
        for name, v in given.items():
            i = t.by_name[name]
            if isinstance(v, Rec) == bool(i.kind):
                return False
        return True

    def _converted_record(self, f: Elem, t: FunctionType, v: Any, named: dict[str, Any]) -> Rec:
        """`R(other, x = 1)`: take equally named fields from another record (12.6.1)."""
        fields = {k: self._field(v, k) for k in t.by_name if k not in named and (k in v.fields if isinstance(v, Rec) else True)}
        return self.fill_record(f, fields | named)

    def fill_record(self, f: Elem, given: dict[str, Any]) -> Rec:
        """A record value; missing fields get the values of their declarations."""
        scope = f.static().open()
        frame = Frame()
        env = Env(scope, frame=frame)
        todo = [e for e in scope.order if not e.is_class]
        for e in todo:
            frame.values[e.name] = None
        for e in todo:
            if e.name in given:
                frame.values[e.name] = self.local_value(e, env, given[e.name])
        for _ in range(len(todo) + 1):
            left = []
            for e in todo:
                if e.name not in given:
                    try:
                        frame.values[e.name] = self.local_value(e, env, None)
                        given[e.name] = None
                    except ModelError as exc:
                        left.append((e, exc))
            if not left:
                break
            if len(left) == len(todo):
                raise left[0][1]
            todo = [e for e, _ in left]
        if left:
            raise left[0][1]
        return Rec(f, {e.name: frame.values[e.name] for e in scope.order if not e.is_class})

    def local_value(self, e: Elem, env: Env, given: Any) -> Any:
        """The value of a field or function variable: given, or from its declaration."""
        i = Input(self, e)
        if given is None:
            mod = i.mod
            if mod is not None and mod.source not in (None, BREAK):
                given = self._mod_value(mod, env)
            elif i.kind == "" and not i.rank:
                sub = i.cls
                fields = {
                    k: self._mod_value(m, env) for k, m in (mod.sub if mod else {}).items() if m.source not in (None, BREAK)
                }
                return self.fill_record(sub, fields)
            else:
                start = mod.sub.get("start") if mod is not None else None
                if start is not None and i.kind and start.source is not None:
                    given = self._mod_value(start, env)
                else:
                    raise ModelError(f"{e.name!r} of {env.scope.path!r} has no value.")
        return self.typed(i, given, env)

    def _mod_value(self, mod: Mod, env: Env) -> Any:
        """The value of a modification; names of the running function or record come first."""
        source = mod.source
        tree, scope = getattr(source, "tree", None), getattr(source, "scope", None)
        if tree is not None and scope.top is env.scope.top:
            return self.ev(tree, Env(scope, env.names, env.events, env.frame))
        return mod.get()

    def typed(self, i: Input, v: Any, env: Env) -> Any:
        """Check type and size of a value that is given to a variable of a function."""
        if i.kind:
            v = self.convert(v, i.kind, i.name, i.enum)
        elif isinstance(v, Rec):
            v = self.cast_record(i.cls, v, i.name)
        elif isinstance(v, np.ndarray) and v.size and isinstance(v.flat[0], Rec):
            pass
        elif isinstance(v, Func) or isinstance(v, ExternalValue):
            return v
        elif not isinstance(v, np.ndarray):
            raise ModelError(f"{i.name!r} needs a record of the type {i.cls.path!r}.")
        if i.spec:
            dims = self.local_dims(i, env, v)
            if np.shape(v) != dims:
                raise ModelError(f"{i.name!r} has the wrong size: {list(np.shape(v))} instead of {list(dims)}.")
        elif isinstance(v, np.ndarray):
            raise ModelError(f"{i.name!r} is not an array, but its value has the size {list(v.shape)}.")
        return v

    def cast_record(self, cls: Elem, v: Rec, name: str) -> Rec:
        if v.type is cls or v.type is not None and v.type.tree is cls.tree:
            return v
        wanted = self.function(cls).by_name
        missing = [k for k in wanted if k not in v.fields]
        if missing:
            raise ModelError(f"{name!r} needs a record of the type {cls.path!r}; the one given has no field {missing[0]!r}.")
        return Rec(cls, {k: v.fields[k] for k in wanted})

    def local_dims(self, i: Input, env: Env, v: Any = None) -> tuple[int, ...]:
        out: list[int] = []
        for subs, scope in i.spec:
            inner = Env(scope, env.names, env.events, env.frame) if scope.top is env.scope.top else Env(scope)
            for x in subs:
                if isinstance(x, s.Colon):
                    if v is None or np.ndim(v) <= len(out):
                        if v is None:
                            return ()
                        raise ModelError(f"{i.name!r} must be an array with more dimensions.")
                    out.append(np.shape(v)[len(out)])
                else:
                    n = self.decided(self.ev(x, inner))
                    if isinstance(n, Node):
                        raise Opaque
                    out.append(self.size(n, i.name))
        return tuple(out)

    # ------------------------------------------------------------------------------------- running functions

    def run(self, t: FunctionType, given: dict[str, Any]) -> Any:
        """The results of a function for given inputs."""
        self.calls += 1
        if not self.calls % 256:
            self.check_time()
        if self.depth > 100:
            if any(_symbolic(v) for v in given.values()):
                raise Opaque
            raise ModelError(f"The function {t.elem.path!r} calls itself without end.")
        if self.procedure is not None and not self.depth and self.in_when and (not t.outputs or t.elem.path == self.called):
            self.procedure.append(OpaqueCall(self, t, given))
            return ()
        self.depth += 1
        before = self.parted, self.apart
        self.parted, self.apart = g.made(), 0
        mark = self.noted()
        try:
            if id(t) in self.large and self.oracle is None and any(_symbolic(v) for v in given.values()):
                raise Opaque
            return self._run(t, given)
        except Opaque as exc:
            if type(exc) is TooLarge:
                self.large.add(id(t))
            if type(exc) is Effect:
                self.forget(mark)
                if self.depth > 1:
                    raise
                return self.opaque(t, given)
            if before[1] and self.depth > 1:
                # Needed on one of the ways of the calling function only, and perhaps without a value on the others.
                raise Opaque from None
            if any(_symbolic(v) for v in given.values()):
                self.forget(mark)
                return self.opaque(t, given)
            raise ModelError(f"The function {t.elem.path!r} depends on a variable that it does not get as an argument.") from None
        finally:
            self.depth -= 1
            self.parted, self.apart = before

    def noted(self) -> int:
        """How many assertions the functions have left for the model so far."""
        return 0

    def forget(self, mark: int) -> None:
        """Drop the assertions after `mark`: they are checked when the function is run."""

    def check_time(self) -> None:
        if clock.monotonic() > self.deadline:
            raise TimeLimit("The time limit was reached while the model was translated.")

    def _run(self, t: FunctionType, given: dict[str, Any]) -> Any:
        if t.partials:
            return self._partial_derivative(t, given)
        if self.oracle is not None and t.elem.path == SOLVER and any(_symbolic(v) for v in given.values()):
            return self.oracle.solve(self, t, given)
        if t.elem.tree.partial and not t.external:
            raise ModelError(f"The function {t.elem.path!r} is partial and cannot be called.")
        if self.oracle is None and self.translating and t.algorithms:
            if t.runs < AFTER:
                t.runs += not any(_symbolic(v) for v in given.values())
            elif (fast := translated(self, t)) is not None:
                try:
                    return fast(given)
                except Again:
                    pass
        frame = Frame()
        env = Env(t.scope, events=False, frame=frame)
        for i in t.inputs:
            frame.values[i.name] = None
        for i in t.inputs:
            if i.name in given:
                v = given[i.name]
                if i.spec and any(not isinstance(x, s.Colon) for subs, _ in i.spec for x in subs):
                    frame.values[i.name] = v  # its size may depend on inputs that follow
                else:
                    frame.values[i.name] = self.typed(i, v, env)
        for i in t.inputs:
            if i.name not in given:
                frame.values[i.name] = self.local_value(i.elem, env, None)
            elif i.spec:
                frame.values[i.name] = self.typed(i, given[i.name], env)
        frame.types = t.by_all
        for i in t.locals:
            frame.values[i.name] = None
            frame.waiting[i.name] = i
        for i in t.locals:
            if i.name in frame.waiting:
                self._start_local(frame.waiting.pop(i.name), env)
        if t.external:
            return self._external(t, env)
        if self.oracle is not None:
            frame.body, frame.results = [x for _, x in t.algorithms], {i.name for i in t.outputs}
        for scope, statements in t.algorithms:
            self.execute(statements, Env(scope, events=False, frame=frame))
        out = tuple(self._result(i, frame, t) for i in t.outputs)
        return out if len(out) != 1 else out[0]

    def _start_local(self, i: Input, env: Env) -> None:
        """Outputs and protected variables start without a value, or with the one in their declaration."""
        values = env.frame.values
        values[i.name] = None
        if i.mod is not None and i.mod.source not in (None, BREAK):
            values[i.name] = self.local_value(i.elem, env, None)
        elif not i.kind and not i.rank:
            values[i.name] = self._empty_record(i.cls, env, i.mod)
        elif i.spec:
            if any(isinstance(x, s.Colon) for subs, _ in i.spec for x in subs):
                if i.kind and all(isinstance(x, s.Colon) for subs, _ in i.spec for x in subs):  # empty at first (12.4.5)
                    values[i.name] = np.empty((0,) * i.rank, dtype={"R": float, "I": np.int64, "B": bool}.get(i.kind, object))
                return  # gets its size with its value
            dims = self.local_dims(i, env)
            out = np.empty(dims, dtype=object)
            if not i.kind:
                for idx in np.ndindex(*dims):
                    out[idx] = self._empty_record(i.cls, env, i.mod)
            values[i.name] = out if out.size else np.empty(dims, dtype={"R": float, "I": np.int64, "B": bool}.get(i.kind, object))

    def _empty_record(self, cls: Elem, env: Env, mod: Mod | None) -> Rec:
        t = self.function(cls)
        fields: dict[str, Any] = {}
        inner = Env(t.scope, frame=Frame())
        inner.frame.values = fields
        for i in t.by_all.values():
            e = i.elem
            m = mod.sub.get(e.name) if mod is not None else None
            if m is not None and m.source not in (None, BREAK):
                fields[e.name] = self.typed(i, self._mod_value(m, env), inner)
                continue
            try:
                self._start_local(i, inner)
            except ModelError:
                fields[e.name] = None
        return Rec(cls, fields)

    def _result(self, i: Input, frame: Frame, t: FunctionType) -> Any:
        v = frame.values[i.name]
        if v is None or isinstance(v, np.ndarray) and v.dtype == object and any(x is None for x in v.flat):
            raise ModelError(f"The function {t.elem.path!r} does not give {i.name!r} a value.")
        if isinstance(v, Rec) and any(x is None for x in v.fields.values()):
            v = self._completed(v, t)
        return tight(v) if isinstance(v, np.ndarray) else v

    def _completed(self, v: Rec, t: FunctionType) -> Rec:
        """Fields that a function leaves open get the default of their type, with a warning."""
        fields = {}
        known = self.function(v.type).by_name
        for k, x in v.fields.items():
            if x is None and known[k].kind and not known[k].spec:
                self.warnings.append(f"The function {t.elem.path!r} does not give the field {k!r} a value; the default is used.")
                x = default_value(known[k].kind, known[k].enum)
            fields[k] = x
        return Rec(v.type, fields)

    # ----------------------------------------------------------------------------------------- statements

    def execute(self, statements: list[s.Tree], env: Env) -> str:
        """Run statements in order. The result is "" or how the block was left: break or return."""
        frame = env.frame
        for st in statements:
            kind = type(st)
            if kind is s.Assign:
                self.assign(st, env)
            elif kind is s.IfBlock:
                left = self._execute_if(st, env)
                if left:
                    return left
            elif kind is s.For:
                left = self._execute_for(st, st.loops, env)
                if left:
                    return left
            elif kind is s.While:
                left = self._execute_while(st, env)
                if left:
                    return left
            elif kind is s.Jump:
                return st.word
            elif kind is s.Do:
                self.do(st.call, env)
            elif kind is s.When:
                self.when(st, env)
            else:
                raise ModelError(f"This statement is not possible here{self.place(st, env.scope)}.")
            if frame.done is True or frame.broke is True:
                return "return" if frame.done is True else "break"
        return ""

    def when(self, st: s.When, env: Env) -> None:
        raise ModelError(f"A when clause is not possible in a function{self.place(st, env.scope)}.")

    def do(self, call: s.Call, env: Env) -> None:
        """A call for its effect."""
        name = s.dotted(call.name)
        if name == "assert":
            test, message, _ = self.assertion(call, env)
            if test is False:
                raise ModelError(f"Assertion failed: {message}")
            return  # what depends on variables inside a function cannot be reported from here
        if name == "terminate":
            raise ModelError("terminate(...) is not possible in a function.")
        f = self._function_elem(call.name, env)
        if isinstance(f, Elem) and self.function(f).external:
            values = [self.ev(a, env) for a in (*call.args, *(v for _, v in call.named))]
            if any(_symbolic(v) for v in values):
                if self.oracle is not None:
                    raise Unsupported(f"{f.path!r} is called for its effect with a value that changes all the time.")
                raise Opaque  # the effect must take place when the values are known
        self.call_all(call, env)

    def assertion(self, call: s.Call, env: Env) -> tuple[Any, Any, str]:
        args = list(call.args)
        named = dict(call.named)
        test = self.decided(self.ev(args[0] if args else named.get("condition"), env.quiet()))
        self.need_boolean(test, args[0] if args else None)
        if test is True:
            return True, "", "error"
        try:
            message = self.ev(args[1] if len(args) > 1 else named.get("message"), env)
        except (ModelError, Opaque):
            message = s.show(args[1]) if len(args) > 1 else ""
        if self.oracle is not None:
            message = self.oracle.value(message)
        level = self.ev(args[2] if len(args) > 2 else named["level"], env) if len(args) > 2 or "level" in named else None
        word = level.type.names[level.index - 1] if isinstance(level, g.Literal) else "error"
        if test is False and word == "warning":
            self.warnings.append(str(message))
            test = True
        return test, message, word

    def _execute_if(self, st: s.IfBlock, env: Env) -> str:
        frame = env.frame
        for k, (test, body) in enumerate(st.branches):
            c = True if test is None else self.decided(self.ev(test, env))
            self.need_boolean(c, test)
            if c is False:
                continue
            if c is True:
                return self.execute(body, env)
            # Both ways are run, and what they assign is joined. A large function is kept as a whole instead, since it
            # needs one of its ways at a time only, like the regions of the properties of water.
            if self.depth and g.made() - self.parted > LARGE:
                raise TooLarge
            before = dict(frame.values)
            done, broke = frame.done, frame.broke
            guard = self.guard
            self.guard = g.and_(guard, c)
            self.apart += 1
            try:
                left = self.execute(body, env)
            finally:
                self.guard = guard
                self.apart -= 1
            one, one_done, one_broke = frame.values, frame.done, frame.broke
            if left == "return":
                one_done = True
            elif left == "break":
                one_broke = True
            frame.values, frame.done, frame.broke = before, done, broke
            self.guard = g.and_(guard, g.not_(c))
            self.apart += 1
            try:
                left = self._execute_if(s.IfBlock(st.branches[k + 1 :], st.at), env)
            finally:
                self.guard = guard
                self.apart -= 1
            two_done = True if left == "return" else frame.done
            two_broke = True if left == "break" else frame.broke
            two = frame.values
            frame.values = {n: self._joined(c, one[n], two[n], n) for n in one}
            frame.done = g.choose(c, one_done, two_done)
            frame.broke = g.choose(c, one_broke, two_broke)
            return ""
        return ""

    def _joined(self, c: Any, a: Any, b: Any, name: str) -> Any:
        if a is b:
            return a
        if a is None or b is None:  # open in one of the two cases, for example because the function has returned there
            return b if a is None else a
        if isinstance(a, Rec) and isinstance(b, Rec) and a.fields.keys() == b.fields.keys():
            return Rec(a.type, {k: self._joined(c, x, b.fields[k], name) for k, x in a.fields.items()})
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape != b.shape:
            raise Opaque
        if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and object in (a.dtype, b.dtype):
            out = np.empty(a.shape, dtype=object)
            for i in np.ndindex(*a.shape):
                out[i] = self._joined(c, a[i], b[i], name)
            return out
        return choose(c, a, b)

    def _execute_for(self, st: s.For, loops: list, env: Env) -> str:
        frame = env.frame
        name, values = self.iterator(loops[0], [*st.body, *(r for _, r in loops[1:])], env)
        for v in values:
            self._count(frame)
            inner = env.inside({name: v})
            left = self._execute_for(st, loops[1:], inner) if len(loops) > 1 else self.execute(st.body, inner)
            if left == "return":
                return left
            if left == "break":
                break
        frame.broke = False
        return ""

    def _execute_while(self, st: s.While, env: Env) -> str:
        frame = env.frame
        if self.oracle is not None and settle(self, st, env):
            return ""
        while True:
            c = self.decided(self.ev(st.test, env))
            self.need_boolean(c, st.test)
            if isinstance(c, Node):
                raise Opaque
            if not c:
                break
            self._count(frame)
            left = self.execute(st.body, env)
            if left == "return":
                return left
            if left == "break":
                break
            if isinstance(frame.broke, Node) or isinstance(frame.done, Node):
                raise Opaque
        frame.broke = False
        return ""

    def _count(self, frame: Frame) -> None:
        frame.steps += 1
        if not frame.steps % 256:
            self.check_time()
        if frame.steps > 5_000_000:
            raise ModelError("A loop does not come to an end.")

    def assign(self, st: s.Assign, env: Env) -> None:
        left = st.left
        if isinstance(left, s.Tuple):
            values = self.call_all(st.right, env)
            values = values if isinstance(values, tuple) else (values,)
            if len(left.items) > len(values):
                raise ModelError(
                    f"The function gives {len(values)} value(s), but {len(left.items)} are assigned{self.place(st, env.scope)}."
                )
            for target, v in zip(left.items, values):
                if target is not None:
                    self.store(target, v, env)
            return
        self.store(left, self.ev(st.right, env), env)

    def store(self, target: Any, v: Any, env: Env) -> None:
        """Give a local variable, or a part of it, a new value."""
        if not isinstance(target, s.Ref):
            raise ModelError(f"{s.show(target)!r} cannot be assigned.")
        frame = env.frame
        name = target.parts[0][0]
        if name in env.names:
            raise ModelError(f"The iterator {name!r} cannot be assigned{self.place(target, env.scope)}.")
        if name not in frame.values:
            raise ModelError(f"{s.show(target)!r} cannot be assigned here{self.place(target, env.scope)}.")
        i = frame.types.get(name)
        if i is not None and i.is_input:
            raise ModelError(f"The input {name!r} cannot be assigned{self.place(target, env.scope)}.")
        try:
            new = self._stored(frame.values[name], target.parts, v, i, env, name)
        except ModelError as exc:
            text = str(exc)
            raise ModelError(text if " at line " in text else f"{text.rstrip('.')}{self.place(target, env.scope)}.") from None
        skip = g.or_(frame.done, frame.broke) if frame.done is not False or frame.broke is not False else False
        if skip is not False:
            old = frame.values[name]
            new = new if old is None else self._joined(skip, old, new, name)
        frame.values[name] = new

    def _stored(self, old: Any, parts: tuple, v: Any, i: Input | None, env: Env, name: str) -> Any:
        subs, rest = parts[0][1], parts[1:]
        if subs is None and not rest:
            if i is None:
                return v
            if i.kind:
                v = self.convert(v, i.kind, name, i.enum)
            elif isinstance(v, Rec):
                v = self.cast_record(i.cls, v, name)
            if isinstance(old, np.ndarray) and i.spec and not i.flexible and np.shape(v) != old.shape:
                raise ModelError(f"{name!r} has the size {list(old.shape)}, but its new value has the size {list(np.shape(v))}.")
            if not i.spec and isinstance(v, np.ndarray):
                raise ModelError(f"{name!r} is not an array, but its new value has the size {list(v.shape)}.")
            if i.spec and not isinstance(v, np.ndarray):
                raise ModelError(f"{name!r} is an array, but its new value is a single one.")
            return v
        if subs is not None:
            if not isinstance(old, np.ndarray):
                raise ModelError(f"{name!r} is not an array, or its size is not known yet.")
            where = self.subscripts(subs, old, env)
            if rest:
                inner = index(old, where)
                new = (
                    self._stored(inner, ((parts[0][0], None), *rest), v, None, env, name)
                    if not isinstance(inner, np.ndarray)
                    else None
                )
                if new is None:
                    raise ModelError(f"Parts of several elements of {name!r} cannot be assigned at once.")
                return assign_at(old, where, new)
            if i is not None and i.kind:
                v = self.convert(v, i.kind, name, i.enum)
            return self._assign_fast(old, where, v)
        field = rest[0][0]
        if not isinstance(old, Rec) or field not in old.fields:
            raise ModelError(f"{name!r} has no field {field!r}.")
        declared = self.function(old.type).by_name.get(field) if old.type is not None else None
        return Rec(old.type, old.fields | {field: self._stored(old.fields[field], rest, v, declared, env, field)})

    @staticmethod
    def _assign_fast(old: np.ndarray, where: list[Any], v: Any) -> np.ndarray:
        return assign_at(old, where, v)

    # ----------------------------------------------------------------------------- calls that stay as a whole

    def opaque(self, t: FunctionType, given: dict[str, Any]) -> Any:
        """Keep a call as an operation whose value is computed by running the function."""
        # In a when clause the value counts only while the clause is active: the call is not run otherwise.
        guard = self.guard if getattr(self, "in_when", False) and isinstance(self.guard, Node) else None
        key = (id(t), guard and guard.id, *((k, _identity(v)) for k, v in given.items()))
        if t.elem.tree.purity == "impure" or key not in self.whole:
            op = OpaqueCall(self, t, given, guard)
            if self.procedure is not None and self.depth <= 1 and (not t.outputs or t.elem.path == self.called):
                self.procedure.append(op)
                return ()
            self.whole[key] = op, op.results()
        return self.whole[key][1]

    def _external(self, t: FunctionType, env: Env) -> Any:
        from .external import call_external

        return call_external(self, t, env)

    # -------------------------------------------------------------------------- operators with their own rules

    def time(self, e: Any, env: Env) -> Any:
        raise ModelError("'time' has no meaning here.")

    def _op_size(self, e: s.Call, env: Env) -> Any:
        if not 1 <= len(e.args) <= 2 or e.named:
            raise ModelError("size(A, i) takes an array and a dimension.")
        shape = self.shape(e.args[0], env)
        if len(e.args) == 1:
            return np.array(shape, dtype=np.int64)
        i = self.ev(e.args[1], env)
        if isinstance(i, Node):
            raise ModelError("The dimension in size(A, i) must be known.")
        if isinstance(i, bool) or not isinstance(i, int) or not 1 <= i <= len(shape):
            raise ModelError(f"size(..., {i!r}): the array has {len(shape)} dimension(s).")
        return shape[i - 1]

    def shape(self, tree: Any, env: Env) -> tuple[int, ...]:
        """Array sizes of an expression; a variable is not evaluated for that."""
        if isinstance(tree, s.Ref):
            name = tree.parts[0][0]
            frame = env.frame
            if frame is not None and name in frame.waiting:
                self._start_local(frame.waiting.pop(name), env)
            if frame is not None and name in frame.values and frame.values[name] is None and len(tree.parts) == 1:
                i = frame.types.get(name)
                raise (
                    ModelError(f"The size of {name!r} is not known yet.")
                    if i is None or i.spec
                    else ModelError(f"{name!r} is not an array.")
                )
            cur = self.refer(tree, env)
            if isinstance(cur, Comp):
                return self.leaf_dims(cur) if cur.kind else ()
            if cur is DISABLED:
                raise ModelError(f"{s.show(tree)!r} is a component that is switched off by its condition.")
            return cur.shape if isinstance(cur, np.ndarray) else ()
        v = self.ev(tree, env)
        return v.shape if isinstance(v, np.ndarray) else ()

    def _op_ndims(self, e: s.Call, env: Env) -> int:
        return len(self.shape(e.args[0], env))

    def _op_noEvent(self, e: s.Call, env: Env) -> Any:
        self._arguments(e, 1)
        return self.ev(e.args[0], env.quiet())

    def _op_smooth(self, e: s.Call, env: Env) -> Any:
        self._arguments(e, 2)
        p = self.ev(e.args[0], env)
        if isinstance(p, bool) or not isinstance(p, int) or p < 0:
            raise ModelError("smooth(p, expr) needs an Integer p that is not negative.")
        return self.ev(e.args[1], env.quiet())

    def _op_homotopy(self, e: s.Call, env: Env) -> Any:
        named = dict(e.named)
        actual = e.args[0] if e.args else named.get("actual")
        if actual is None or (len(e.args) < 2 and "simplified" not in named):
            raise ModelError("homotopy(actual, simplified) takes 2 arguments.")
        value = self.ev(actual, env)
        if self.path is None:
            self.homotopies += 1
            return value
        other = self.ev(e.args[1] if len(e.args) > 1 else named["simplified"], env)
        return mapped(lambda a, b: g.add(b, g.mul(self.path, g.sub(a, b))) if a is not b else a, value, other)

    def _op_pure(self, e: s.Call, env: Env) -> Any:
        self._arguments(e, 1)
        before, self.flowing = self.flowing, False
        try:
            return self.ev(e.args[0], env)
        finally:
            self.flowing = before

    @staticmethod
    def _arguments(e: s.Call, n: int) -> None:
        if len(e.args) != n or e.named or e.loops:
            raise ModelError(f"{s.dotted(e.name)}(...) takes {n} argument(s), got {len(e.args) + len(e.named)}.")

    def _op_semiLinear(self, e: s.Call, env: Env) -> Any:
        self._arguments(e, 3)
        x, up, down = (self.ev(a, env) for a in e.args)
        test = g.compare(">=", x, 0.0, env.events)
        return mapped(lambda p, q: g.choose(test, g.mul(p, x), g.mul(q, x)), up, down)

    def _op_getInstanceName(self, e: s.Call, env: Env) -> str:
        c = env.scope.top.comp
        top = c
        while top is not None and top.parent is not None:
            top = top.parent
        return f"{top.scope.tree.name}{'.' + c.name if c.name else ''}" if top is not None else env.scope.path

    def _op_sum(self, e: s.Call, env: Env) -> Any:
        return self._reduce(e, env, "sum")

    def _op_product(self, e: s.Call, env: Env) -> Any:
        return self._reduce(e, env, "product")

    def _op_min(self, e: s.Call, env: Env) -> Any:
        return self._reduce(e, env, "min")

    def _op_max(self, e: s.Call, env: Env) -> Any:
        return self._reduce(e, env, "max")

    def _op_array(self, e: s.Call, env: Env) -> Any:
        if e.loops:
            return self._comprehension(e.args[0], e.loops, env)
        return array([self.ev(a, env) for a in e.args])

    def _reduce(self, e: s.Call, env: Env, name: str) -> Any:
        if e.loops:
            v = self._comprehension(e.args[0], e.loops, env)
            values = elements(v) if name != "sum" or v.ndim == len(e.loops) else list(v.reshape((-1, *v.shape[len(e.loops) :])))
        elif len(e.args) == 2 and name in ("min", "max"):
            a, b = (self.ev(x, env) for x in e.args)
            for v in (a, b):
                if isinstance(v, (np.ndarray, Rec)):
                    raise ModelError(f"{name}(x, y) needs two single values.")
            return (g.minimum if name == "min" else g.maximum)(a, b)
        else:
            self._arguments(e, 1)
            v = self.ev(e.args[0], env)
            if not isinstance(v, np.ndarray):
                raise ModelError(f"{name}(...) needs an array.")
            if v.dtype.kind in "if" and v.size and name in ("sum", "min", "max"):
                return plain(getattr(v, name)())
            values = elements(v)
        if name == "sum":
            return self.ops.total(values) if values else (0 if isinstance(v, np.ndarray) and v.dtype.kind == "i" else 0.0)
        if name == "product":
            out: Any = 1
            for x in values:
                out = self.ops.scalar("*", out, x)
            return out if values else (1 if v.dtype.kind == "i" else 1.0)
        if not values:
            return -1.7976931348623157e308 if name == "max" else 1.7976931348623157e308
        out = values[0]
        for x in values[1:]:
            out = (g.minimum if name == "min" else g.maximum)(out, x)
        return out

    def _op_String(self, e: s.Call, env: Env) -> Any:
        if not e.args:
            raise ModelError("String(...) needs a value.")
        args = [self.ev(a, env) for a in e.args]
        named = {k: self.ev(v, env) for k, v in e.named}
        if isinstance(args[0], Rec):
            for f in self._operator_functions([args[0].type], "'String'"):
                if self._accepts(f, args, named):
                    return self.call(f, args, named)
            raise ModelError("String(...) is not defined for this record.")
        return to_string(args, named)

    def _op_Integer(self, e: s.Call, env: Env) -> Any:
        self._arguments(e, 1)

        def one(v: Any) -> Any:
            if isinstance(v, g.Literal):
                return v.index
            if isinstance(v, Node) and v.type == "E":
                return g.node("ordinal", (v,), "I")
            raise ModelError("Integer(...) needs a value of an enumeration.")

        return mapped(one, self.ev(e.args[0], env))

    def _builtin(self, name: str, e: s.Call, env: Env) -> Any:
        if e.named:
            raise ModelError(f"{name}(...) does not take named arguments.")
        if e.loops:
            raise ModelError(f"{name}(... for ...) is not a reduction.")
        function, low, high = BUILTIN[name]
        if not low <= len(e.args) <= high:
            wanted = str(low) if low == high else f"{low} to {high}" if high < 99 else f"at least {low}"
            raise ModelError(f"{name}(...) takes {wanted} argument(s), got {len(e.args)}.")
        return function(self, [self.ev(a, env) for a in e.args], env)


_RESERVED = {"der", "initial", "terminal", "noEvent", "smooth", "sample", "pre", "edge", "change", "reinit", "assert",
    "terminate",
             "connect", "size", "inStream", "actualStream", "String", "Integer", "Clock"}  # fmt: skip
_TYPES = {
    "R": "Real",
    "I": "Integer",
    "B": "Boolean",
    "S": "a String",
    "E": "an enumeration",
    "X": "an external object",
    "C": "a Clock",
}


class ExternalValue:
    """The state of an external object, such as a table that has been read."""


class Input:
    """A variable of a function: input, output or protected, or a field of a record."""

    __slots__ = (
        "elem",
        "name",
        "up",
        "tree",
        "cls",
        "kind",
        "enum",
        "spec",
        "rank",
        "mod",
        "has_default",
        "is_input",
        "flexible",
        "unknown_rank",
        "causality",
    )

    def __init__(self, ev: Evaluator, e: Elem) -> None:
        tree = e.tree
        self.elem, self.name, self.tree, self.up = e, e.name, tree, e.up
        self.cls = e.up.find_class(tree.type)
        simple = self.cls.simple()
        self.kind = simple[0] if simple else ""
        self.enum = simple[3] if simple else None
        spec = [(tree.subs, e.up), (tree.type_subs, e.up)]
        if tree is not e.first and not tree.subs and not tree.type_subs:
            spec = [(e.first.subs, e.home), (e.first.type_subs, e.home)]
        self.spec = tuple(x for x in spec if x[0]) + (simple[2] if simple else _record_dims(self.cls))
        self.rank = sum(len(subs) for subs, _ in self.spec)
        self.flexible = any(isinstance(x, s.Colon) for subs, _ in self.spec for x in subs)
        self.unknown_rank = False
        own = _own_mod(e)
        self.mod = own
        self.has_default = own is not None and own.source not in (None, BREAK)
        self.causality = tree.causality or e.first.causality or _prefix_of(self.cls)
        self.is_input = self.causality == "input"


def _prefix_of(cls: Elem) -> str:
    """`input` or `output` in a short class such as `type In = input Real`."""
    while cls.tree.form == "short":
        if cls.tree.base_prefix:
            return cls.tree.base_prefix
        cls = cls.up.find_class(cls.tree.base)
    return ""


def _record_dims(cls: Elem) -> tuple:
    from .instance import _class_dims

    return _class_dims(cls)


def _own_mod(e: Elem) -> Mod | None:
    from .instance import merge, read_mod

    own = read_mod(e.tree.mod, e.up) if e.tree.mod is not None else None
    given = e.mod
    if given is not None and given.new:
        given = Mod(given.source, given.sub, given.each, given.final, None, given.picks, given.at)
    return merge(given, own)


class FunctionType:
    """The variables and statements of a function, or the fields of a record as inputs of its constructor."""

    def __init__(self, ev: Evaluator, f: Elem) -> None:
        self.elem, self.ev = f, ev
        self.runs = 0  # calls with numbers, up to a few
        self.partials: tuple[str, ...] = ()  # the inputs with respect to which it is differentiated
        self.scope = f.static().open()
        kind = self.scope.kind()
        if f.simple():
            raise ModelError(f"{f.path!r} is a type, not a function.")
        self.record = kind == "record" or kind in ("class", "connector", "type") and not self.scope.tree.sections
        if not self.record and kind not in ("function", "operator"):
            if f.tree.kind != "function":
                raise ModelError(f"{f.path!r} is a {kind}, not a function.")
        found = [Input(ev, e) for e in self.scope.order if not e.is_class]
        if self.record:
            self.inputs, self.outputs, self.locals = found, [], []
        else:
            self.inputs = [i for i in found if i.is_input]
            self.outputs = [i for i in found if i.causality == "output"]
            self.locals = [i for i in found if not i.is_input]
            for i in found:
                if not i.elem.protected and not i.causality and not i.tree.variability:
                    raise ModelError(f"{i.name!r} of the function {f.path!r} is public and must be an input or output.")
        self.by_name = {i.name: i for i in self.inputs}
        self.by_all = {i.name: i for i in found}
        self.algorithms: list[tuple[Scope, list[s.Tree]]] = []
        self.external: Any = None
        self.external_scope: Any = None
        for scope in self.scope.classes_inherited():
            for word, initial, body in scope.tree.sections:
                if self.record:
                    continue
                if word == "equation" or initial:
                    raise ModelError(f"The function {f.path!r} cannot have equations.")
                self.algorithms.append((scope, body))
            if scope.tree.external is not None:
                self.external, self.external_scope = scope.tree.external, scope
        if len(self.algorithms) > 1:
            raise ModelError(f"The function {f.path!r} has more than one algorithm.")
        if self.external and self.algorithms:
            raise ModelError(f"The function {f.path!r} has an algorithm and an external implementation.")

    def match(self, args: list[Any], named: dict[str, Any], record: bool = False) -> dict[str, Any]:
        """The arguments by the names of the inputs."""
        inputs = self.inputs
        path = self.elem.path
        if len(args) > len(inputs):
            raise ModelError(f"{path!r} takes {len(inputs)} argument(s), got {len(args)}.")
        given = {i.name: v for i, v in zip(inputs, args)}
        for name, v in named.items():
            if name not in self.by_name:
                raise ModelError(f"{path!r} has no input {name!r}.")
            if name in given:
                raise ModelError(f"The argument {name!r} of {path!r} is given twice.")
            given[name] = v
        for i in inputs:
            if i.name not in given and not i.has_default and not record:
                raise ModelError(f"{path!r} needs the argument {i.name!r}.")
        return given


class OpaqueCall:
    """One call of a function that is run anew whenever its value is needed."""

    def __init__(self, ev: Evaluator, t: FunctionType, given: dict[str, Any], guard: Node | None = None) -> None:
        self.ev, self.type, self.given, self.guard = ev, t, given, guard
        self.name = t.elem.path
        self.args: list[Node] = []
        for v in given.values():
            _collect(v, self.args)
        places = {a.id: (k, a.type) for k, a in enumerate(self.args)}
        self.family: Family = ev.families.setdefault((id(t), *((k, _identity(v, places)) for k, v in given.items())), Family())
        self.wanted = self.family.wanted
        self.closed = t.external is not None or t.elem.tree.purity == "impure"  # only its values are known

    def results(self) -> Any:
        """Expressions for all results; their structure follows from the declarations."""
        env = Env(self.type.scope, events=False, frame=Frame())
        for i in self.type.inputs:
            env.frame.values[i.name] = self.given.get(i.name)
        for i in self.type.inputs:
            if i.name not in self.given:
                env.frame.values[i.name] = self.ev.local_value(i.elem, env, None)
        counter = [0]
        out = tuple(self._result(i, env, counter) for i in self.type.outputs)
        self.count = counter[0]
        return out if len(out) != 1 else out[0]

    def _result(self, i: Input, env: Env, counter: list[int]) -> Any:
        args = tuple(self.args) if self.guard is None else (*self.args, self.guard)
        if self.guard is not None and len(args) > 50:
            args = g.node("all", args[:-1], "R"), self.guard

        def leaf(kind: str) -> Node:
            counter[0] += 1
            return g.node("call", args, kind, (self, counter[0] - 1))

        def one() -> Any:
            if i.kind:
                return leaf(i.kind)
            t = self.ev.function(i.cls)
            inner = Env(t.scope, frame=Frame())
            return Rec(i.cls, {f.name: self._result(f, inner, counter) for f in t.inputs})

        if not i.spec:
            return one()
        if i.flexible:
            raise ModelError(f"The size of the result {i.name!r} of {self.name!r} depends on a variable.")
        dims = self.ev.local_dims(i, env)
        out = np.empty(dims, dtype=object)
        for idx in np.ndindex(*dims):
            out[idx] = one()
        return out

    def slope(self, part: Any, k: int) -> int:
        """The number of a derivative among the results."""
        n = self.count
        way = (part, (k,)) if part < n else (self.wanted[part - n][0], (*self.wanted[part - n][1], k))
        if way not in self.wanted:
            self.wanted.append(way)
        return n + self.wanted.index(way)

    def formula(self, values: list[Any], oracle: Any) -> list[Any]:
        """All results as expressions on the course that the oracle decides."""
        return self.compute(values, oracle)

    def compute(self, values: list[Any], oracle: Any = None) -> list[Any]:
        """All results as a flat list, for given values of the arguments."""
        table = {a.id: v for a, v in zip(self.args, values)}
        given = {k: _replaced(v, table) for k, v in self.given.items()}
        before, self.ev.oracle = self.ev.oracle, oracle
        try:
            out = self.ev._run(self.type, given)
        except Opaque:
            raise ModelError(f"The function {self.name!r} has no formula for these arguments.") from None
        finally:
            self.ev.oracle = before
        flat: list[Any] = []
        for v in out if isinstance(out, tuple) else (out,):
            _flatten(v, flat)
        return flat


def _identity(v: Any, places: dict[int, Any] | None = None) -> Any:
    """Equal for equal arguments; with `places` for the variables also for those that differ in the variables only."""
    if isinstance(v, Node):
        return v.id if places is None else ("place", *places[v.id])
    if isinstance(v, np.ndarray):
        return (v.shape, *(_identity(x, places) for x in v.reshape(-1).tolist()))
    if isinstance(v, Rec):
        return (id(v.type), *((k, _identity(x, places)) for k, x in v.fields.items()))
    if isinstance(v, Func):
        return (id(v.elem), *((k, _identity(x, places)) for k, x in v.given.items()))
    return (type(v).__name__, repr(v)) if isinstance(v, (int, float, str, g.Literal)) else id(v)


def _collect(v: Any, out: list[Node]) -> None:
    if isinstance(v, Node):
        if all(v is not a for a in out):
            out.append(v)
    elif isinstance(v, np.ndarray) and v.dtype == object:
        for x in v.flat:
            _collect(x, out)
    elif isinstance(v, Rec):
        for x in v.fields.values():
            _collect(x, out)
    elif isinstance(v, Func):
        for x in v.given.values():
            _collect(x, out)


def _replaced(v: Any, table: dict[int, Any]) -> Any:
    if isinstance(v, Node):
        return table[v.id]
    if isinstance(v, np.ndarray) and v.dtype == object:
        return array([_replaced(x, table) for x in v.flat], v.shape)
    if isinstance(v, Rec):
        return Rec(v.type, {k: _replaced(x, table) for k, x in v.fields.items()})
    if isinstance(v, Func):
        return Func(v.elem, {k: _replaced(x, table) for k, x in v.given.items()})
    return v


def _flatten(v: Any, out: list[Any]) -> None:
    if isinstance(v, np.ndarray):
        for x in v.reshape(-1).tolist():
            _flatten(x, out)
    elif isinstance(v, Rec):
        for x in v.fields.values():
            _flatten(x, out)
    else:
        out.append(v)


def _symbolic(v: Any) -> bool:
    if isinstance(v, Node):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype == object and any(_symbolic(x) for x in v.flat)
    return isinstance(v, (Rec, Func)) and any(_symbolic(x) for x in (v.fields if isinstance(v, Rec) else v.given).values())


def _holds_comps(v: Any) -> bool:
    return (
        isinstance(v, Comp)
        or isinstance(v, np.ndarray)
        and v.dtype == object
        and v.size > 0
        and (isinstance(v.flat[0], Comp) or v.flat[0] is DISABLED)
    )


def _stack(parts: list[Any], shape: tuple[int, ...]) -> np.ndarray:
    """An array of components (or of arrays of them)."""
    inner = next((p.shape for p in parts if isinstance(p, np.ndarray)), ())
    out = np.empty((len(parts), *inner), dtype=object)
    for k, p in enumerate(parts):
        out[k] = p
    return out.reshape((*shape, *inner))


def _array_name(m: Any) -> str:
    return m.flat[0].elem.name if isinstance(m, np.ndarray) and m.size else ""


def _filled(dims: tuple[int, ...], v: Any) -> np.ndarray:
    out = np.empty(dims, dtype=object)
    for idx in np.ndindex(*dims):
        out[idx] = v
    return out


def _rank(v: Any) -> int:
    return v.ndim if isinstance(v, np.ndarray) else 0


def _short(v: Any) -> str:
    text = g.text(v) if not isinstance(v, (Rec, ExternalValue)) else "a record"
    return text if len(text) < 60 else text[:57] + "..."


def _type_name(v: Any) -> str:
    if isinstance(v, Rec):
        return v.type.path if v.type else "a record"
    return "an array" if isinstance(v, np.ndarray) else _TYPES[g.kind(v)]


def default_value(kind: str, enum: Any = None) -> Any:
    return {"R": 0.0, "I": 0, "B": False, "S": ""}.get(kind) if kind != "E" else g.Literal(enum, 1)


def _uses(name: str, trees: Any) -> list[tuple[tuple, int]]:
    """Where an iterator is itself a subscript: the reference up to there, and the position of the subscript."""
    out: list[tuple[tuple, int]] = []

    def visit(e: Any) -> None:
        if isinstance(e, s.Ref):
            for k, (n, subs) in enumerate(e.parts):
                for axis, x in enumerate(subs or ()):
                    if isinstance(x, s.Ref) and len(x.parts) == 1 and x.parts[0] == (name, None):
                        out.append(((*e.parts[:k], (n, None)), axis))
                    else:
                        visit(x)
        elif isinstance(e, s.Tree):
            for c in type(e).__mro__:
                for slot in getattr(c, "__slots__", ()):
                    if slot not in ("at", "source"):
                        visit(getattr(e, slot, None))
        elif isinstance(e, (list, tuple)):
            for x in e:
                visit(x)

    visit(trees)
    return out


# ------------------------------------------------------------------------------------- functions on arrays


def promote(v: Any, rank: int) -> np.ndarray:
    v = v if isinstance(v, np.ndarray) else array([v]).reshape(())
    if v.ndim > rank:
        raise ModelError(f"An array with {v.ndim} dimensions does not fit where {rank} are needed.")
    return v.reshape((*v.shape, *(1,) * (rank - v.ndim)))


def concatenate(axis: int, parts: list[np.ndarray]) -> np.ndarray:
    parts = [p for p in parts]
    ranks = {p.ndim for p in parts}
    if len(ranks) != 1:
        raise ModelError("Arrays with different numbers of dimensions cannot be joined.")
    if not 1 <= axis <= parts[0].ndim:
        raise ModelError(f"cat({axis}, ...): the arrays have {parts[0].ndim} dimension(s).")
    shapes = {(*p.shape[: axis - 1], *p.shape[axis:]) for p in parts}
    if len(shapes) > 1:
        raise ModelError(f"The sizes of the arrays that are joined do not fit: {', '.join(str(list(p.shape)) for p in parts)}.")
    kinds = {p.dtype.kind for p in parts if p.size} or {"f"}
    if len(kinds) > 1 and "O" in kinds or kinds == {"O"}:
        return tight(np.concatenate([boxed(p) for p in parts], axis=axis - 1))
    if "b" in kinds and len(kinds) > 1:
        raise ModelError("Arrays of different types cannot be joined.")
    out = np.concatenate([p for p in parts if p.size] or parts[:1], axis=axis - 1) if len(shapes) == 1 else None
    return out


def _dims_of(args: list[Any], name: str) -> tuple[int, ...]:
    for v in args:
        if isinstance(v, Node) or isinstance(v, bool) or not isinstance(v, int):
            raise ModelError(f"The sizes in {name}(...) must be known Integers.")
        if v < 0:
            raise ModelError(f"The sizes in {name}(...) must not be negative.")
    return tuple(args)


def _fill(ev, a, env):
    dims = _dims_of(a[1:], "fill")
    if isinstance(a[0], np.ndarray):
        return np.broadcast_to(a[0], (*dims, *a[0].shape)).copy()
    v = a[0]
    if isinstance(v, (float, int)):
        return np.full(dims, v, dtype=bool if isinstance(v, bool) else np.int64 if isinstance(v, int) else float)
    return _filled(dims, v)


def _vector(ev, a, env):
    v = a[0]
    if not isinstance(v, np.ndarray):
        return array([v])
    if sum(1 for n in v.shape if n > 1) > 1:
        raise ModelError(f"vector(...) needs an array with at most one dimension longer than 1, not {list(v.shape)}.")
    return v.reshape(-1)


def _matrix_of(ev, a, env):
    v = promote(a[0], 2) if _rank(a[0]) < 2 else a[0]
    if any(n > 1 for n in v.shape[2:]):
        raise ModelError(f"matrix(...) cannot make a matrix of an array of the size {list(v.shape)}.")
    return v.reshape(v.shape[:2])


def _scalar_of(ev, a, env):
    if not isinstance(a[0], np.ndarray):
        return a[0]
    if a[0].size != 1:
        raise ModelError(f"scalar(...) needs an array with one element, not {list(a[0].shape)}.")
    return a[0].reshape(-1).tolist()[0]


def _need(v: Any, rank: int, name: str) -> np.ndarray:
    if _rank(v) != rank:
        raise ModelError(f"{name}(...) needs {'a vector' if rank == 1 else 'a matrix'}.")
    return v


def _transpose(ev, a, env):
    if _rank(a[0]) < 2:
        raise ModelError("transpose(...) needs a matrix.")
    return np.swapaxes(a[0], 0, 1)


def _outer(ev, a, env):
    x, y = _need(a[0], 1, "outerProduct"), _need(a[1], 1, "outerProduct")
    return ev.ops.product(x.reshape(-1, 1), y.reshape(1, -1))


def _symmetric(ev, a, env):
    v = _need(a[0], 2, "symmetric").copy()
    for i in range(v.shape[0]):
        for j in range(i):
            v[i, j] = v[j, i]
    return v


def _cross(ev, a, env):
    x, y = (_need(v, 1, "cross").tolist() for v in a)
    if len(x) != 3 or len(y) != 3:
        raise ModelError("cross(...) needs two vectors of length 3.")
    mul, sub = ev.ops.elementwise, ev.ops.elementwise
    pairs = ((1, 2), (2, 0), (0, 1))
    return array([sub("-", mul("*", x[i], y[j]), mul("*", x[j], y[i])) for i, j in pairs])


def _skew(ev, a, env):
    x, y, z = _need(a[0], 1, "skew").tolist()
    n = ev.ops.negative
    return array([array([0.0, n(z), y]), array([z, 0.0, n(x)]), array([n(y), x, 0.0])])


def _diagonal(ev, a, env):
    v = _need(a[0], 1, "diagonal")
    if v.dtype != object:
        return np.diag(v)
    out = _filled((len(v), len(v)), 0.0)
    for i, x in enumerate(v):
        out[i, i] = x
    return out


def _linspace(ev, a, env):
    n = a[2]
    if isinstance(n, Node) or not isinstance(n, int) or n < 2:
        raise ModelError("linspace(a, b, n) needs a known Integer n of at least 2.")
    if not isinstance(a[0], Node) and not isinstance(a[1], Node):
        return np.linspace(float(a[0]), float(a[1]), n)
    step = g.div(g.sub(a[1], a[0]), n - 1)
    return array([g.add(a[0], g.mul(float(i), step)) for i in range(n)])


def _cat(ev, a, env):
    if isinstance(a[0], (Node, bool)) or not isinstance(a[0], int):
        raise ModelError("cat(k, ...) needs a known Integer k.")
    return concatenate(a[0], [x if isinstance(x, np.ndarray) else promote(x, 0) for x in a[1:]])


def _div(a: Any, b: Any) -> Any:
    kind = "I" if g.kind(a) == g.kind(b) == "I" else "R"
    if not isinstance(b, Node) and b == 0:
        raise ModelError("Division by zero in div(...).")
    if not isinstance(a, Node) and not isinstance(b, Node):
        if kind == "I":
            return int(abs(a) // abs(b)) * (1 if (a >= 0) == (b > 0) else -1)
        return float(math.trunc(a / b))
    return g.node("div", (a, b), kind)


def _mod(a: Any, b: Any) -> Any:
    if not isinstance(a, Node) and not isinstance(b, Node):
        if b == 0:
            raise ModelError("Division by zero in mod(...).")
        return a - math.floor(a / b) * b if g.kind(a) == g.kind(b) == "I" else a - float(math.floor(a / b)) * b
    if g.kind(a) == g.kind(b) == "I":
        return g.node("mod", (a, b), "I")
    return g.sub(a, g.mul(g.whole("floor", g.div(a, b)), b))


def _rem(a: Any, b: Any) -> Any:
    return g.sub(a, g.mul(_div(a, b), b))


def _elementwise(f: Callable) -> Callable:
    return lambda ev, a, env: mapped(f, *a)


def _single(name: str) -> Callable:
    return lambda ev, a, env: mapped(lambda *v: g.function(name, *v), *a)


BUILTIN: dict[str, tuple[Callable, int, int]] = {
    "fill": (_fill, 1, 99),
    "zeros": (lambda ev, a, env: np.zeros(_dims_of(a, "zeros"), dtype=np.int64), 1, 99),
    "ones": (lambda ev, a, env: np.ones(_dims_of(a, "ones"), dtype=np.int64), 1, 99),
    "identity": (lambda ev, a, env: np.eye(*_dims_of(a, "identity"), dtype=np.int64), 1, 1),
    "diagonal": (_diagonal, 1, 1),
    "linspace": (_linspace, 3, 3),
    "transpose": (_transpose, 1, 1),
    "outerProduct": (_outer, 2, 2),
    "symmetric": (_symmetric, 1, 1),
    "cross": (_cross, 2, 2),
    "skew": (_skew, 1, 1),
    "scalar": (_scalar_of, 1, 1),
    "vector": (_vector, 1, 1),
    "matrix": (_matrix_of, 1, 1),
    "promote": (lambda ev, a, env: promote(a[0], a[1]), 2, 2),
    "cat": (_cat, 2, 99),
    "abs": (_elementwise(g.absolute), 1, 1),
    "sign": (_elementwise(g.signum), 1, 1),
    "div": (_elementwise(_div), 2, 2),
    "mod": (_elementwise(_mod), 2, 2),
    "rem": (_elementwise(_rem), 2, 2),
    "floor": (_elementwise(lambda v: g.whole("floor", v)), 1, 1),
    "ceil": (_elementwise(lambda v: g.whole("ceil", v)), 1, 1),
    "integer": (_elementwise(lambda v: g.whole("integer", v)), 1, 1),
    **{n: (_single(n), 1, 1) for n in g.FUNCTIONS if n not in ("atan2", "erf", "erfc", "gamma", "asinh", "acosh", "atanh")},
    "atan2": (_single("atan2"), 2, 2),
}


def format_number(v: float, digits: int) -> str:
    """Like %.<digits>g in C."""
    text = f"{v:.{max(digits, 1)}g}"
    return re.sub(r"e([+-])(\d)$", r"e\g<1>0\2", text)


def to_string(args: list[Any], named: dict[str, Any]) -> Any:
    v = args[0]
    kind = g.kind(v)
    names = ["significantDigits", "minimumLength", "leftJustified"] if kind == "R" else ["minimumLength", "leftJustified"]
    given = dict(zip(names, args[1:])) | named
    if len(args) == 2 and isinstance(args[1], str):
        given = {"format": args[1]}
    unknown = set(given) - {*names, "format"}
    if unknown:
        raise ModelError(f"String(...) has no argument {sorted(unknown)[0]!r}.")
    if isinstance(v, Node) or any(isinstance(x, Node) for x in given.values()):
        return g.node(
            "string",
            (v,),
            "S",
            tuple(sorted(given.items(), key=lambda p: p[0])) if not any(isinstance(x, Node) for x in given.values()) else (),
        )
    return string_of(v, given)


def string_of(v: Any, given: dict[str, Any]) -> str:
    kind = g.kind(v)
    if "format" in given:
        return (f"%{given['format'].lstrip('%')}") % v
    if kind == "R":
        text = format_number(v, given.get("significantDigits", 6))
    elif kind == "B":
        text = "true" if v else "false"
    elif kind == "E":
        text = v.type.names[v.index - 1]
    else:
        text = str(v)
    width = given.get("minimumLength", 0)
    return text.ljust(width) if given.get("leftJustified", True) else text.rjust(width)
