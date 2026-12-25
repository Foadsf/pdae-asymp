"""Functions of a model as functions in Python, for calls with numbers.

`evaluate.py` runs the statements of a function one by one, with numbers or with symbols. A function that is called very often
with numbers is written as Python source here and translated by Python. This covers what most functions consist of: single
values, records, elements of arrays, loops and branches, and calls of other functions. The meaning stays with `evaluate.py`:
whatever is not covered, and every call that ends with an exception, is run there, which also gives the message.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from . import graph as g, syntax as s
from .graph import ModelError
from .instance import BREAK
from .values import Func, Rec, assign_at, index, tight

if TYPE_CHECKING:
    from .evaluate import Evaluator, FunctionType, Input

AFTER = 3  # calls with numbers before a function is translated
MISSING = object()
_ARITHMETIC = {"+", "-", "*"}
_ORDER = {"<": "<", "<=": "<=", ">": ">", ">=": ">=", "==": "==", "<>": "!="}


class _No(Exception):
    """Something that is not covered."""


class Again(Exception):
    """This call is one for the interpreter."""


# ----------------------------------------------------------------------------------- what the translated functions use


def _place(i: int) -> int:
    if i < 1:
        raise Again
    return i - 1


def _there(v: Any) -> Any:
    if v is None:
        raise Again
    return v


def _power(a: float, b: float) -> float:
    if a < 0.0 and b != int(b):
        raise Again
    return 1.0 if b == 0 else float(a) ** b


def _whole_array(v: np.ndarray) -> np.ndarray:
    v = tight(v)
    if v.dtype == object:
        raise Again
    return v


def _own(v: np.ndarray, kind: str, like: Any = None) -> np.ndarray:
    """A copy whose elements can be replaced."""
    if like is not None and v.shape != like.shape or v.dtype == object:
        raise Again
    return (v.astype(float) if kind == "R" else v).astype(object)


def _sized(v: np.ndarray, *dims: Any) -> np.ndarray:
    if v.ndim != len(dims) or any(n is not None and n != m for n, m in zip(dims, v.shape)):
        raise Again
    return v


HELPERS: dict[str, Any] = {
    "Again": Again, "MISSING": MISSING, "Rec": Rec, "np": np, "place": _place, "there": _there, "power": _power,
    "whole": _whole_array, "own": _own, "sized": _sized, "index": index, "assign_at": assign_at, "sign": g.sign,
    "floor": math.floor, "ceil": math.ceil, "array": np.array, "arange": np.arange, "empty": np.empty,
}  # fmt: skip


def _tuples(v: Any) -> Any:
    return tuple(map(_tuples, v)) if isinstance(v, list) else v


class _Constant:
    """A value that is known when the function is translated."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value


class _Writer:
    """Writes one function."""

    def __init__(self, ev: Evaluator, t: FunctionType) -> None:
        self.ev, self.t = ev, t
        self.space: dict[str, Any] = dict(HELPERS)
        self.lines: list[str] = []
        self.level = 1
        self.known = t.by_all
        self.constants: dict[str, _Constant] = {}
        self.loops: dict[str, tuple[str, str, bool]] = {}  # name in Python, type, whether it is at least 1
        self.counter = 0
        self.names = {n: f"v{k}_{n}" if n.isidentifier() else f"v{k}" for k, n in enumerate(self.known)}
        self.scope = t.scope

    # ------------------------------------------------------------------------------------------------------ helpers

    def put(self, line: str) -> None:
        self.lines.append("    " * self.level + line)

    def fresh(self, what: str) -> str:
        self.counter += 1
        return f"{what}{self.counter}"

    def share(self, what: str, v: Any) -> str:
        name = self.fresh(what)
        self.space[name] = v
        return name

    def env(self, scope: Any = None) -> Any:
        from .evaluate import Env, Frame

        return Env(scope or self.scope, events=False, frame=Frame())

    def type_of(self, i: Input) -> tuple:
        if i.rank:
            if i.kind not in ("R", "I"):
                raise _No
            return i.kind, i.rank
        if i.kind:
            if i.kind not in ("R", "I", "B", "E", "S"):
                raise _No
            return i.kind, 0
        if not self.ev.function(i.cls).record:
            raise _No
        return i.cls, 0

    def constant(self, v: Any) -> tuple[str, tuple]:
        """Source and type of a known value."""
        c = v.__class__
        if c is float:
            return (f"({v!r})" if math.isfinite(v) else self.share("k", v)), ("R", 0)
        if c is bool:
            return repr(v), ("B", 0)
        if c is int:
            return (f"({v!r})"), ("I", 0)
        if c is str:
            return repr(v), ("S", 0)
        if isinstance(v, g.Literal):
            return self.share("k", v), ("E", 0)
        if isinstance(v, np.ndarray) and v.dtype.kind in "fi" and v.ndim:
            return self.share("k", v), ("R" if v.dtype.kind == "f" else "I", v.ndim)
        if isinstance(v, Rec) and v.type is not None:
            return self.share("k", v), (v.type, 0)
        raise _No

    def as_kind(self, code: str, have: tuple, want: tuple) -> str:
        """Convert a value for a variable: Integer becomes Real, everything else must fit."""
        if have[1] != want[1]:
            raise _No
        if have[0] == want[0]:
            return code
        if want[0] == "R" and have[0] == "I":
            return f"float({code})" if not want[1] else f"{code}.astype(float)"
        if isinstance(have[0], str) or isinstance(want[0], str):
            raise _No
        if have[0].tree is want[0].tree:
            return code
        return f"{self.share('cast', self.ev.cast_record)}({self.share('k', want[0])}, {code}, '')"

    # -------------------------------------------------------------------------------------------------- expressions

    def number(self, e: Any) -> tuple[str, str]:
        code, (kind, rank) = self.ex(e)
        if rank or kind not in ("R", "I"):
            raise _No
        return code, kind

    def real(self, e: Any) -> str:
        code, kind = self.number(e)
        return code if kind == "R" else f"float({code})"

    def truth(self, e: Any) -> str:
        code, t = self.ex(e)
        if t != ("B", 0):
            raise _No
        return code

    def ex(self, e: Any) -> tuple[str, tuple]:
        found = getattr(self, f"_{type(e).__name__.lower()}", None)
        if found is None:
            raise _No
        return found(e)

    def _num(self, e: s.Num) -> tuple[str, tuple]:
        if e.unit is not None:
            raise _No
        return self.constant(e.value)

    def _bool(self, e: s.Bool) -> tuple[str, tuple]:
        return self.constant(e.value)

    def _str(self, e: s.Str) -> tuple[str, tuple]:
        return self.constant(e.value)

    def _ref(self, e: s.Ref) -> tuple[str, tuple]:
        name, subs = e.parts[0]
        if not e.root and name in self.loops:
            if subs or len(e.parts) > 1:
                raise _No
            code, kind, _ = self.loops[name]
            return code, (kind, 0)
        if not e.root and name in self.known and name not in self.constants:
            t = self.type_of(self.known[name])
            code = self.names[name]
            if not isinstance(t[0], str):  # a record: `code` is the dictionary of its fields
                if subs:
                    raise _No
                if len(e.parts) == 1:
                    return f"Rec({self.share('k', t[0])}, dict({code}))", t
                return self._fields(code, t[0], e.parts[1:])
            if len(e.parts) > 1:
                raise _No
            if subs:
                return self._element(code, t, subs)
            return (f"whole({code})", t) if t[1] else (code, t)
        # Something from outside the function, or a constant of it: its value is known.
        subs = e.parts[-1][1]
        if any(x for _, x in e.parts[:-1]):
            raise _No
        bare = s.Ref((*e.parts[:-1], (e.parts[-1][0], None)), e.root, e.at)
        if not e.root and name in self.constants:
            v = self.constants[name].value
            for part, _ in e.parts[1:]:
                if not isinstance(v, Rec) or part not in v.fields:
                    raise _No
                v = v.fields[part]
        else:
            v = self.ev.ev(bare, self.env())
        code, t = self.constant(v)
        return self._element(code, t, subs, v) if subs else (code, t)

    def _fields(self, code: str, cls: Any, parts: tuple) -> tuple[str, tuple]:
        for k, (name, subs) in enumerate(parts):
            i = self.ev.function(cls).by_name.get(name)
            if i is None:
                raise _No
            t = self.type_of(i)
            code = f"{code}[{name!r}]"
            last = k == len(parts) - 1
            if t[1]:
                if not last:
                    raise _No
                return self._element(code, t, subs) if subs else (f"whole({code})", t)
            if subs:
                raise _No
            if isinstance(t[0], str):
                if not last:
                    raise _No
                return (code if t[0] in "RI" else f"there({code})"), t
            if last:
                return code, t
            code, cls = f"{code}.fields", t[0]
        raise _No

    def _subscript(self, x: Any) -> str:
        """A subscript, counted from zero."""
        if isinstance(x, s.Num) and x.unit is None and type(x.value) is int and x.value > 0:
            return str(x.value - 1)
        if isinstance(x, s.Ref) and len(x.parts) == 1 and not x.root and x.parts[0][0] in self.loops:
            code, kind, positive = self.loops[x.parts[0][0]]
            if kind == "I" and positive and not x.parts[0][1]:
                return f"{code} - 1"
        code, kind = self.number(x)
        if kind != "I":
            raise _No
        return f"place({code})"

    def _element(self, code: str, t: tuple, subs: list, known: Any = None) -> tuple[str, tuple]:
        if len(subs) != t[1]:
            raise _No
        if not any(isinstance(x, (s.Colon, s.Range)) for x in subs):
            places = [self._subscript(x) for x in subs]
            if known is not None:  # tuples are read faster than arrays
                return self.share("k", _tuples(known.tolist())) + "".join(f"[{p}]" for p in places), (t[0], 0)
            return f"{code}.item({', '.join(places)})", (t[0], 0)
        out, rank = [], 0
        for x in subs:
            if isinstance(x, s.Colon):
                out.append("None")
                rank += 1
            elif isinstance(x, s.Range):
                if x.step is not None:
                    raise _No
                (a, ka), (b, kb) = self.number(x.start), self.number(x.stop)
                if ka != "I" or kb != "I":
                    raise _No
                out.append(f"arange({a}, {b} + 1)")
                rank += 1
            else:
                a, ka = self.number(x)
                if ka != "I":
                    raise _No
                out.append(a)
        source = code if known is not None or code.startswith("whole(") else f"whole({code})"
        return f"index({source}, [{', '.join(out)}])", (t[0], rank)

    def _unary(self, e: s.Unary) -> tuple[str, tuple]:
        if e.op == "not":
            return f"(not {self.truth(e.arg)})", ("B", 0)
        code, kind = self.number(e.arg)
        return (code if e.op in ("+", ".+") else f"(-{code})"), (kind, 0)

    def _binary(self, e: s.Binary) -> tuple[str, tuple]:
        op = e.op.removeprefix(".")
        if op in ("and", "or"):
            return f"({self.truth(e.left)} {op} {self.truth(e.right)})", ("B", 0)
        (a, ta), (b, tb) = self.ex(e.left), self.ex(e.right)
        if ta[1] or tb[1]:
            return self._arrays(e.op, a, ta, b, tb)
        ka, kb = ta[0], tb[0]
        if op in _ORDER:
            if ka == kb == "E":
                a, b = f"{a}.index", f"{b}.index"
            elif not (ka in ("R", "I") and kb in ("R", "I")) and not (ka == kb and ka in ("B", "S")):
                raise _No
            elif op in ("==", "<>") and ka in ("R", "I"):  # a field without a value is not simply different
                a, b = f"{a}*1", f"{b}*1"
            return f"({a} {_ORDER[op]} {b})", ("B", 0)
        if ka not in ("R", "I") or kb not in ("R", "I"):
            raise _No
        if op in _ARITHMETIC:
            return f"({a} {op} {b})", ("I" if ka == kb == "I" else "R", 0)
        if op == "/":
            return f"({a}/{b})", ("R", 0)
        if op == "^":
            base = a if ka == "R" else f"float({a})"
            right = e.right.arg if isinstance(e.right, s.Unary) and e.right.op == "-" else e.right
            if isinstance(right, s.Num) and right.value == int(right.value):
                n = right.value if right is e.right else -right.value
                if n == 0:
                    return f"({base}**0.0)", ("R", 0)
                return (base if n == 1 else f"({base}**{n!r})" if n > 0 else f"({base}**({n!r}))"), ("R", 0)
            return f"power({base}, {b})", ("R", 0)
        raise _No

    def _arrays(self, op: str, a: str, ta: tuple, b: str, tb: tuple) -> tuple[str, tuple]:
        if ta[0] not in ("R", "I") or tb[0] not in ("R", "I"):
            raise _No
        kind = "I" if ta[0] == tb[0] == "I" and op != "/" else "R"
        if op in ("+", "-") and ta[1] == tb[1]:
            rank = ta[1]
        elif op == "*" and ta[1] and tb[1] and ta[1] + tb[1] <= 4:
            rank = ta[1] + tb[1] - 2
        elif op == "*" or op == "/" and not tb[1]:
            rank = max(ta[1], tb[1])
        else:
            raise _No
        name = self.share("f", self.ev.ops.binary)
        code = f"{name}({op!r}, {a}, {b}, False)"
        return (code if rank else f"{'float' if kind == 'R' else 'int'}({code})"), (kind, rank)

    def _if(self, e: s.If) -> tuple[str, tuple]:
        parts = [(self.truth(c), *self.ex(v)) for c, v in e.branches]
        code, t = self.ex(e.other)
        types = [x[2] for x in parts] + [t]
        want = t
        if any(x != t for x in types):
            if all(x in (("R", 0), ("I", 0)) for x in types):
                want = ("R", 0)
            elif any(isinstance(x[0], str) or x[0].tree is not t[0].tree for x in types if not isinstance(t[0], str)):
                raise _No
            elif isinstance(t[0], str):
                raise _No
        code = self._checked(self.as_kind(code, t, want), want)
        for c, v, tv in reversed(parts):
            code = f"({self._checked(self.as_kind(v, tv, want), want)} if {c} else {code})"
        return code, want

    def _array(self, e: s.Array) -> tuple[str, tuple]:
        if e.loops or not e.items:
            raise _No
        items = [self.number(x) for x in e.items]
        kind = "R" if any(k == "R" for _, k in items) else "I"
        kept = ", ".join(self._checked(c, (k, 0)) for c, k in items)
        return f"array([{kept}], dtype={'float' if kind == 'R' else 'np.int64'})", (kind, 1)

    # -------------------------------------------------------------------------------------------------------- calls

    def _call(self, e: s.Call) -> tuple[str, tuple]:
        code, types = self.call(e)
        if types is None:
            return code
        if not types:
            raise _No
        return (code if len(types) == 1 else f"{code}[0]"), types[0]

    def call(self, e: s.Call) -> tuple[Any, list[tuple] | None]:
        """A call with the types of all results; without them if it is a built-in function, whose code and type are given."""
        if e.loops:
            raise _No
        name = e.name.parts[0][0]
        env = self.env()
        if len(e.name.parts) == 1 and (e.name.root or self.ev._is_builtin(name, env)):
            if e.named:
                raise _No
            return self._builtin(name, e.args), None
        if name in self.known or name in self.loops:
            raise _No
        f = self.ev._function_elem(e.name, env)
        if isinstance(f, Func) or f.tree.purity == "impure" or f.tree.kind != "function" and (x := f.simple()) and x[0] == "X":
            raise _No
        t = self.ev.function(f)
        args = {i.name: self.ex(a) for i, a in zip(t.inputs, e.args)}
        if len(e.args) > len(t.inputs) or any(n in args or n not in t.by_name for n, _ in e.named):
            raise _No
        args |= {n: self.ex(a) for n, a in e.named}
        if t.record:
            kept = ", ".join(f"{n!r}: {code}" for n, (code, _) in args.items())
            if any(tv[1] != t.by_name[n].rank for n, (_, tv) in args.items()):
                raise _No
            if len(args) == 1 and not isinstance(next(iter(args.values()))[1][0], str):
                raise _No
            return f"{self.share('f', self.ev.construct)}({self.share('k', f)}, [], {{{kept}}})", [(f, 0)]
        if t.partials or t.elem.tree.partial or any(not i.has_default and i.name not in args for i in t.inputs):
            raise _No
        types = [self.type_of(i) for i in t.outputs]
        given = {
            n: self._checked(self.as_kind(code, tv, want := self.type_of(t.by_name[n])), want)
            for n, (code, tv) in args.items()
        }
        ext = t.external
        if ext is not None and ext.language.lower() == "builtin" and not ext.args and len(given) == len(t.inputs):
            short = ext.function or t.elem.tree.name
            if short in g.FUNCTIONS and types == [("R", 0)] and all(self.type_of(i) == ("R", 0) for i in t.inputs):
                return f"{self.function(short)}({', '.join(given[i.name] for i in t.inputs)})", types
        inner = translated(self.ev, t)
        if inner is not None:
            kept = ", ".join(given.get(i.name, "MISSING") for i in t.inputs)
            return f"{self.share('f', inner.function)}({kept})", types
        kept = ", ".join(f"{n!r}: {code}" for n, code in given.items())
        return f"{self.share('f', _interpreted(self.ev, t))}({{{kept}}})", types

    def function(self, name: str) -> str:
        self.space[f"math_{name}"] = getattr(math, name)
        return f"math_{name}"

    def _builtin(self, name: str, args: list[Any]) -> tuple[str, tuple]:
        if name == "noEvent" and len(args) == 1:
            return self.ex(args[0])
        if name == "smooth" and len(args) == 2:
            return self.ex(args[1])
        if name == "size" and args and isinstance(args[0], s.Ref):
            code, t = self.ex(args[0])
            if not t[1]:
                raise _No
            code = code.removeprefix("whole(").removesuffix(")") if code.startswith("whole(") else code
            if len(args) == 1:
                return f"array({code}.shape)", ("I", 1)
            return f"{code}.shape[{self._subscript(args[1])}]", ("I", 0)
        if name in ("abs", "sign", "floor", "ceil", "integer") and len(args) == 1:
            code, kind = self.number(args[0])
            if name == "abs":
                return f"abs({code})", (kind, 0)
            if name == "sign":
                return f"sign({code})", ("I", 0)
            if name == "integer":
                return f"floor({code})", ("I", 0)
            return f"float({name}({code}))", ("R", 0)
        if name in ("min", "max") and len(args) == 2:
            (a, ka), (b, kb) = self.number(args[0]), self.number(args[1])
            return (f"{name}({a}, {b})", ("I", 0)) if ka == kb == "I" else (f"float({name}({a}, {b}))", ("R", 0))
        if name in ("div", "mod", "rem") and len(args) == 2:
            from .evaluate import _div, _mod, _rem

            (a, ka), (b, kb) = self.number(args[0]), self.number(args[1])
            f = self.share("f", {"div": _div, "mod": _mod, "rem": _rem}[name])
            return f"{f}({a}, {b})", ("I" if ka == kb == "I" else "R", 0)
        if name in ("zeros", "ones") and args:
            sizes = [self.number(a) for a in args]
            if any(k != "I" for _, k in sizes):
                raise _No
            return f"np.{name}(({', '.join(c for c, _ in sizes)},), dtype=np.int64)", ("I", len(args))
        if name == "scalar" and len(args) == 1:
            code, t = self.ex(args[0])
            if not t[1]:
                raise _No
            return f"{code}.item()", (t[0], 0)
        if name in g.FUNCTIONS and len(args) == (2 if name == "atan2" else 1):
            from .evaluate import BUILTIN

            if name in BUILTIN:
                return f"{self.function(name)}({', '.join(self.real(a) for a in args)})", ("R", 0)
        raise _No

    # --------------------------------------------------------------------------------------------------- statements

    def statements(self, body: list[s.Tree]) -> None:
        if not body:
            self.put("pass")
        for st in body:
            kind = type(st)
            if kind is s.Assign:
                self.assign(st)
            elif kind is s.IfBlock:
                for k, (test, inner) in enumerate(st.branches):
                    self.put("else:" if test is None else f"{'elif' if k else 'if'} {self.truth(test)}:")
                    self.block(inner)
            elif kind is s.For:
                self.repeat(st.loops, st.body)
            elif kind is s.While:
                self.put(f"while {self.truth(st.test)}:")
                self.block(st.body, True)
            elif kind is s.Jump:
                self.put("break" if st.word == "break" else f"return {self.result()}")
            elif kind is s.Do and s.dotted(st.call.name) == "assert":
                test = st.call.args[0] if st.call.args else dict(st.call.named).get("condition")
                self.put(f"if not {self.truth(test)}:")
                self.put("    raise Again")
            else:
                raise _No

    def block(self, body: list[s.Tree], loop: bool = False) -> None:
        self.level += 1
        if loop:
            self.put("count += 1")
            self.put("if not count & 255:")
            self.put("    tick(count)")
        self.statements(body)
        self.level -= 1

    def repeat(self, loops: list[tuple[str, Any]], body: list[s.Tree]) -> None:
        (name, tree), rest = loops[0], loops[1:]
        if tree is None:
            raise _No
        code, positive, kind = self.fresh("i"), False, "I"
        if isinstance(tree, s.Range):
            (a, ka), (b, kb) = self.number(tree.start), self.number(tree.stop)
            step, ks = self.number(tree.step) if tree.step is not None else ("1", "I")
            if {ka, kb, ks} != {"I"}:
                raise _No
            if tree.step is None:
                self.put(f"for {code} in range({a}, {b} + 1):")
                positive = isinstance(tree.start, s.Num) and tree.start.value >= 1
            else:
                self.put(f"for {code} in range({a}, {b} + sign({step}), {step}):")
        else:
            values, (kind, rank) = self.ex(tree)
            if rank != 1:
                raise _No
            self.put(f"for {code} in {values}.tolist():")
        before = self.loops
        self.loops = before | {name: (code, kind, positive)}
        if rest:
            self.level += 1
            self.repeat(rest, body)
            self.level -= 1
        else:
            self.block(body, True)
        self.loops = before

    def assign(self, st: s.Assign) -> None:
        if isinstance(st.left, s.Tuple):
            if not isinstance(st.right, s.Call):
                raise _No
            code, types = self.call(st.right)
            if types is None:
                code, types = code[0], [code[1]]
            if len(st.left.items) > len(types):
                raise _No
            name = self.fresh("r")
            self.put(f"{name} = {code}")
            for k, target in enumerate(st.left.items):
                if target is not None:
                    self.store(target, name if len(types) == 1 else f"{name}[{k}]", types[k])
            return
        self.store(st.left, *self.ex(st.right))

    def store(self, target: Any, code: str, have: tuple) -> None:
        if not isinstance(target, s.Ref) or target.root:
            raise _No
        (name, subs), rest = target.parts[0], target.parts[1:]
        i = self.known.get(name)
        if name in self.loops or i is None or i.is_input or name in self.constants:
            raise _No
        want, own = self.type_of(i), self.names[name]
        if not isinstance(want[0], str):
            if subs:
                raise _No
            if not rest:
                self.put(f"{own} = dict({self.as_kind(code, have, want)}.fields)")
                return
            if len(rest) > 1:
                raise _No
            field, subs = rest[0]
            inner = self.ev.function(want[0]).by_name.get(field)
            if inner is None:
                raise _No
            want = self.type_of(inner)
            if subs:
                if len(subs) != want[1] or any(isinstance(x, (s.Colon, s.Range)) for x in subs):
                    raise _No
                places = [self.number(x) for x in subs]
                if any(k != "I" for _, k in places):
                    raise _No
                value = self._checked(self.as_kind(code, have, (want[0], 0)), (want[0], 0))
                self.put(f"{own}[{field!r}] = assign_at({own}[{field!r}], [{', '.join(c for c, _ in places)}], {value})")
                return
            value = self.as_kind(code, have, want)
            if want[1] and not inner.flexible:
                value = f"sized({value}, *{own}[{field!r}].shape)"
            self.put(f"{own}[{field!r}] = {self._checked(value, want)}")
            return
        if rest:
            raise _No
        if subs:
            if len(subs) != want[1] or any(isinstance(x, (s.Colon, s.Range)) for x in subs):
                raise _No
            places = ", ".join(self._subscript(x) for x in subs)
            self.put(f"{own}[{places}] = {self._checked(self.as_kind(code, have, (want[0], 0)), (want[0], 0))}")
            return
        value = self.as_kind(code, have, want)
        if want[1]:
            value = f"own({value}, {want[0]!r}{'' if i.flexible else ', ' + own})"
        self.put(f"{own} = {self._checked(value, want)}")

    @staticmethod
    def _checked(code: str, t: tuple) -> str:
        """A field or an element that has no value yet must not be copied without a word."""
        if t[1] or not (code.endswith("]") or code.endswith(")") and ".item(" in code and not code.startswith("(")):
            return code
        return f"({code}*1.0)" if t[0] == "R" else f"({code}*1)" if t[0] == "I" else code

    # ---------------------------------------------------------------------------------------------------- the whole

    def result(self) -> str:
        out = []
        for i in self.t.outputs:
            kind, rank = self.type_of(i)
            name = self.names[i.name]
            if i.name in self.constants:
                out.append(self.constant(self.constants[i.name].value)[0])
            elif not isinstance(kind, str):
                out.append(f"{self.share('f', _finished(self.ev, self.t, kind))}({name})")
            else:
                out.append(f"whole({name})" if rank else name)
        return out[0] if len(out) == 1 else f"({', '.join(out)})"

    def _bound(self, i: Input) -> tuple[str, tuple] | _Constant:
        """The value in a declaration."""
        source = i.mod.source
        tree, scope = getattr(source, "tree", None), getattr(source, "scope", None)
        if tree is None or scope.top is not self.t.scope.top:
            return _Constant(i.mod.get())
        before, self.scope = self.scope, scope
        try:
            return self.ex(tree)
        finally:
            self.scope = before

    def _dims(self, i: Input) -> list[str]:
        out = []
        for subs, scope in i.spec:
            for x in subs:
                if isinstance(x, s.Colon):
                    out.append("None")
                    continue
                if scope.top is not self.t.scope.top:
                    out.append(self.constant(self.ev.ev(x, self.env(scope)))[0])
                    continue
                before, self.scope = self.scope, scope
                try:
                    code, kind = self.number(x)
                finally:
                    self.scope = before
                if kind != "I":
                    raise _No
                out.append(code)
        return out

    def declare(self, i: Input, assigned: set[str]) -> None:
        """A protected variable or an output, with the value in its declaration if there is one."""
        from .evaluate import _symbolic

        want, name = self.type_of(i), self.names[i.name]
        fixed = i.name not in assigned
        if i.mod is not None and i.mod.source not in (None, BREAK):
            found = self._bound(i)
            if isinstance(found, _Constant):
                v = self.ev.typed(i, found.value, self.env())
                if _symbolic(v):
                    raise _No
                if fixed:
                    self.constants[i.name] = _Constant(v)
                    return
                found = self.constant(v)
            code, have = found
            if fixed and code in self.space and code.startswith("k"):  # it is a constant with another name
                v = self.ev.typed(i, self.space[code], self.env())
                self.constants[i.name] = _Constant(v)
                return
            code = self.as_kind(code, have, want)
            if not isinstance(want[0], str):
                self.put(f"{name} = dict({code}.fields)")
            elif want[1]:
                self.put(f"{name} = own(sized({code}, {', '.join(self._dims(i))}), {want[0]!r})")
            else:
                self.put(f"{name} = {self._checked(code, want)}")
            return
        if not isinstance(want[0], str):
            env = self.env(self.t.scope)
            try:
                v = self.ev._empty_record(i.cls, env, i.mod)
                extra = {}
                if _symbolic(v):  # a field depends on an input
                    raise ModelError("")
            except ModelError:
                v = self.ev._empty_record(i.cls, env, None)
                extra = {k: m for k, m in i.mod.sub.items() if m.source not in (None, BREAK)}
            if _symbolic(v):
                raise _No
            if fixed and not extra:
                self.constants[i.name] = _Constant(v)
                return
            self.put(f"{name} = dict({self.share('k', v.fields)})")
            by = self.ev.function(i.cls).by_name
            for field, m in extra.items():
                tree, scope = getattr(m.source, "tree", None), getattr(m.source, "scope", None)
                if tree is None or scope.top is not self.t.scope.top or field not in by:
                    raise _No
                before, self.scope = self.scope, scope
                try:
                    code, have = self.ex(tree)
                finally:
                    self.scope = before
                want_field = self.type_of(by[field])
                self.put(f"{name}[{field!r}] = {self._checked(self.as_kind(code, have, want_field), want_field)}")
            return
        if want[1]:
            dims = self._dims(i)
            if "None" in dims and any(d != "None" for d in dims):
                raise _No
            shape = ", ".join("0" if d == "None" else d for d in dims)
            self.put(f"{name} = empty(({shape},), dtype=object)")
        # A single value without a declaration has none: Python complains when it is used.

    def write(self) -> Callable:
        t = self.t
        if t.external or t.partials or t.record or t.elem.tree.partial or not t.algorithms or not t.outputs:
            raise _No
        assigned: set[str] = set()

        def targets(x: Any) -> None:
            if isinstance(x, (list, tuple)):
                for y in x:
                    targets(y)
            elif isinstance(x, s.Assign):
                for ref in x.left.items if isinstance(x.left, s.Tuple) else (x.left,):
                    if isinstance(ref, s.Ref):
                        assigned.add(ref.parts[0][0])
            elif isinstance(x, s.Tree):
                targets([getattr(x, n, None) for n in type(x).__slots__])

        targets([body for _, body in t.algorithms])
        self.put("count = 0")
        for given in (True, False):  # declarations may use inputs that follow
            for i in t.inputs:
                want, name = self.type_of(i), self.names[i.name]
                if given:
                    if not isinstance(want[0], str) and not i.has_default:
                        self.put(f"{name} = {name}.fields")
                    continue
                if i.has_default:
                    found = self._bound(i)
                    code, have = (
                        self.constant(self.ev.typed(i, found.value, self.env())) if isinstance(found, _Constant) else found
                    )
                    self.put(f"if {name} is MISSING:")
                    self.put(f"    {name} = {self._checked(self.as_kind(code, have, want), want)}")
                    if not isinstance(want[0], str):
                        self.put(f"{name} = {name}.fields")
                dims = self._dims(i) if want[1] else []
                if any(d != "None" for d in dims):
                    self.put(f"sized({name}, {', '.join(dims)})")
        for i in t.locals:
            self.declare(i, assigned)
        for scope, body in t.algorithms:
            self.scope = scope
            self.statements(body)
        self.put(f"return {self.result()}")
        head = f"def translated({', '.join(self.names[i.name] for i in t.inputs)}):"
        self.space["tick"] = _ticking(self.ev)
        exec(compile("\n".join([head, *self.lines]), f"<{t.elem.path}>", "exec"), self.space)  # noqa: S102
        return self.space["translated"]


def _ticking(ev: Evaluator) -> Callable:
    def tick(count: int) -> None:
        ev.check_time()
        if count > 5_000_000:
            raise Again

    return tick


def _finished(ev: Evaluator, t: FunctionType, cls: Any) -> Callable:
    def finish(fields: dict[str, Any]) -> Rec:
        v = Rec(cls, dict(fields))
        return ev._completed(v, t) if None in fields.values() else v

    return finish


def _interpreted(ev: Evaluator, t: FunctionType) -> Callable:
    """A function that is run by the interpreter, called by a translated one."""
    from .evaluate import _symbolic

    def call(given: dict[str, Any]) -> Any:
        out = ev.run(t, given)
        if any(_symbolic(v) for v in (out if isinstance(out, tuple) else (out,))):
            raise Again
        return out

    return call


class Translated:
    """A function that takes its arguments in order, with the types of its inputs."""

    def __init__(self, ev: Evaluator, t: FunctionType, function: Callable) -> None:
        self.ev, self.type, self.function = ev, t, function
        self.calls = self.failures = 0
        self.inputs = [(i, i.kind if not i.rank else "", i.name) for i in t.inputs]

    def __call__(self, given: dict[str, Any]) -> Any:
        """The results like those of `Evaluator._run`, or `Again`."""
        from .evaluate import TimeLimit, _symbolic

        self.calls += 1
        if self.failures > 10 and 2 * self.failures > self.calls:
            raise Again
        if not self.calls % 256:
            self.ev.check_time()
        values = []
        for i, kind, name in self.inputs:
            v = given.get(name, MISSING)
            c = v.__class__
            if v is MISSING or kind == "R" and c is float or kind == "I" and c is int or kind == "B" and c is bool:
                pass
            elif kind == "R" and c is int:
                v = float(v)
            elif c is Rec:
                if i.kind or i.rank or _symbolic(v):
                    raise Again
                v = self.ev.cast_record(i.cls, v, name)
            elif c is np.ndarray:
                if v.ndim != i.rank or v.dtype.kind not in ("fi" if i.kind == "R" else "i"):
                    raise Again
                if i.kind == "R" and v.dtype.kind == "i":
                    v = v.astype(float)
            elif kind == "S" and c is str or kind == "E" and isinstance(v, g.Literal) and (i.enum is None or v.type is i.enum):
                pass
            else:
                raise Again
            values.append(v)
        try:
            return self.function(*values)
        except TimeLimit:
            raise
        except Exception:  # noqa: BLE001 - the interpreter finds out what is wrong, and says so
            self.failures += 1
            raise Again from None


def translated(ev: Evaluator, t: FunctionType) -> Translated | None:
    """The function in Python, or None if something in it is not covered."""
    from .evaluate import Opaque, TimeLimit

    found = ev.translations.get(id(t), MISSING)
    if found is not MISSING:
        return found
    ev.translations[id(t)] = None  # a function that calls itself is left to the interpreter
    state = ev.unit_numbers, len(ev.warnings)
    try:
        ev.translations[id(t)] = Translated(ev, t, _Writer(ev, t).write())
    except TimeLimit:
        del ev.translations[id(t)]
        raise
    except (_No, ModelError, Opaque, SyntaxError, AttributeError, TypeError, ValueError, KeyError):
        pass
    finally:
        ev.unit_numbers = state[0]
        del ev.warnings[state[1] :]
    return ev.translations[id(t)]


__all__ = ["AFTER", "Again", "translated"]
