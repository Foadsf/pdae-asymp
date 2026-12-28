"""Units (chapter 19): their expressions, numbers with a unit such as `5'cm'`, and the check of equations.

A unit is a product of powers of the seven base units of the SI with a factor, and an offset for temperatures. The check
follows the declarations: a variable without a unit fits everything, and so does a plain number in a sum; in a product a
plain number has no dimension. So the check finds contradictions between declared units and says nothing where they are
missing.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from functools import cache
import math
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from . import syntax as s
from .graph import ModelError, Node

if TYPE_CHECKING:
    from .flatten import Flattener
    from .instance import Comp

BASE = ("kg", "m", "s", "A", "K", "mol", "cd")


class Unit:
    """`factor` times a product of base units; a value x in it is `factor*x + offset` in base units."""

    __slots__ = ("powers", "factor", "offset", "text")

    def __init__(self, powers: tuple[Fraction, ...], factor: float = 1.0, offset: float = 0.0, text: str = "") -> None:
        self.powers, self.factor, self.offset, self.text = powers, factor, offset, text

    def __mul__(self, other: Unit) -> Unit:
        return Unit(tuple(a + b for a, b in zip(self.powers, other.powers)), self.factor * other.factor)

    def __truediv__(self, other: Unit) -> Unit:
        return self * other**-1

    def __pow__(self, n: Fraction | int) -> Unit:
        return Unit(tuple(a * n for a in self.powers), self.factor ** float(n))

    @property
    def plain(self) -> bool:
        """without a dimension"""
        return not any(self.powers)

    @property
    def coherent(self) -> bool:
        return self.offset == 0.0 and _near(self.factor, 1.0)

    def fits(self, other: Unit) -> bool:
        return self.powers == other.powers and _near(self.factor, other.factor) and self.offset == other.offset

    def __str__(self) -> str:
        if self.text:
            return self.text
        up = [(n, p) for n, p in zip(BASE, self.powers) if p > 0]
        down = [(n, -p) for n, p in zip(BASE, self.powers) if p < 0]

        def product(items: list) -> str:
            return ".".join(n + ("" if p == 1 else str(p) if p.denominator == 1 else f"({p})") for n, p in items)

        out = product(up) or "1"
        if down:
            out += f"/{product(down)}" if len(down) == 1 else f"/({product(down)})"
        return out if _near(self.factor, 1.0) else f"{self.factor:.6g} {out}"


def _near(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9)


ONE = Unit((Fraction(0),) * 7)
_BASE = {n: Unit(tuple(Fraction(int(i == k)) for i in range(7))) for k, n in enumerate(BASE)}

_PREFIXES = {
    "Q": 1e30, "R": 1e27, "Y": 1e24, "Z": 1e21, "E": 1e18, "P": 1e15, "T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3, "h": 1e2,
    "da": 1e1, "d": 1e-1, "c": 1e-2, "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15, "a": 1e-18, "z": 1e-21, "y": 1e-24,
    "r": 1e-27, "q": 1e-30,
}  # fmt: skip


def _symbols() -> dict[str, Unit]:
    kg, m, sec, amp, kelvin, mol, cd = (_BASE[n] for n in BASE)

    def times(x: Unit, f: float) -> Unit:
        return Unit(x.powers, x.factor * f)

    newton = kg * m / sec**2
    joule = newton * m
    watt = joule / sec
    volt = watt / amp
    weber = volt * sec
    out = {
        "m": m, "g": times(kg, 1e-3), "s": sec, "A": amp, "K": kelvin, "mol": mol, "cd": cd, "rad": ONE, "sr": ONE,
        "Hz": ONE / sec, "N": newton, "Pa": newton / m**2, "J": joule, "W": watt, "C": amp * sec, "V": volt,
        "F": amp * sec / volt, "Ohm": volt / amp, "S": amp / volt, "Wb": weber, "T": weber / m**2, "H": weber / amp, "lm": cd,
        "lx": cd / m**2, "Bq": ONE / sec, "Gy": joule / kg, "Sv": joule / kg, "kat": mol / sec,
        "min": times(sec, 60.0), "h": times(sec, 3600.0), "d": times(sec, 86400.0), "l": times(m**3, 1e-3),
        "L": times(m**3, 1e-3),
        "eV": times(joule, 1.602176634e-19), "deg": times(ONE, math.pi / 180), "debye": times(amp * sec * m, 1e-21 / 299792458),
        # not required, but used in libraries
        "bar": times(newton / m**2, 1e5), "t": times(kg, 1e3), "var": watt, "rev": times(ONE, 2 * math.pi),
        "rpm": times(ONE / sec, math.pi / 30), "u": times(kg, 1.66053906892e-27), "ha": times(m**2, 1e4),
    }  # fmt: skip
    out["degC"] = Unit(kelvin.powers, 1.0, 273.15)
    out["degF"] = Unit(kelvin.powers, 5 / 9, 459.67 * 5 / 9)
    out["degRk"] = Unit(kelvin.powers, 5 / 9)
    return out


_SYMBOLS = _symbols()
_FACTOR = re.compile(r"([^\W\d]+)([+-]?(?:\d+|\(\d+/\d+\)))?")


@cache
def parse_unit(text: str) -> Unit:
    """The meaning of a unit expression such as `kg.m/s2`; ValueError if it has none."""
    unit, rest = _expression(text)
    if rest:
        raise ValueError(f"The unit {text!r} cannot be read at {rest!r}.")
    return Unit(unit.powers, unit.factor, unit.offset, text)


def _expression(text: str) -> tuple[Unit, str]:
    if text.startswith("1") and not text[1:2].isdigit():
        unit, rest = ONE, text[1:]
    elif text.startswith("("):
        unit, rest = _group(text)
    else:
        unit, rest = _one(text)
        while rest.startswith("."):
            more, rest = _one(rest[1:])
            unit = unit * more
    if rest.startswith("/"):
        rest = rest[1:]
        below, rest = _group(rest) if rest.startswith("(") else _one(rest)
        unit = unit / below
    return unit, rest


def _group(text: str) -> tuple[Unit, str]:
    unit, rest = _expression(text[1:])
    if not rest.startswith(")"):
        raise ValueError(f"The unit {text!r} has no closing parenthesis.")
    return unit, rest[1:]


def _one(text: str) -> tuple[Unit, str]:
    found = _FACTOR.match(text)
    if not found:
        raise ValueError(f"A unit is expected at {text!r}.")
    name, power = found.groups()
    unit = _SYMBOLS.get(name)
    if unit is None:
        for n in (2, 1):
            if name[:n] in _PREFIXES and name[n:] in _SYMBOLS and not _SYMBOLS[name[n:]].offset:
                known = _SYMBOLS[name[n:]]
                unit = Unit(known.powers, known.factor * _PREFIXES[name[:n]])
                break
        else:
            raise ValueError(f"The unit {name!r} is not known.")
    return (unit if power is None else unit ** Fraction(power.strip("()"))), text[found.end() :]


# -------------------------------------------------------------------------------------- numbers with a unit


def literal(tree: Any) -> tuple[s.Num, int] | None:
    """The number with a unit and its sign, if an expression is nothing else."""
    sign = 1
    while isinstance(tree, s.Unary) and tree.op in ("+", "-"):
        sign, tree = -sign if tree.op == "-" else sign, tree.arg
    return (tree, sign) if isinstance(tree, s.Num) and tree.unit is not None else None


def read_unit(tree: s.Num) -> Unit:
    try:
        return parse_unit(tree.unit)
    except ValueError as exc:
        raise ModelError(str(exc)) from None


def converted(tree: s.Num, sign: int, target: str, absolute: bool | None, name: str) -> float:
    """The value of a number in the unit of the variable that it is given to."""
    unit = read_unit(tree)
    try:
        wanted = parse_unit(target)
    except ValueError as exc:
        raise ModelError(f"{name!r}: {exc}") from None
    if unit.powers != wanted.powers:
        raise ModelError(f"{name!r} has the unit {target!r}, but its value is given in {tree.unit!r}.")
    x = sign * float(tree.value)
    if unit.fits(wanted):
        return x
    if unit.offset == wanted.offset:
        return x * (unit.factor / wanted.factor)
    if absolute is None:
        raise ModelError(
            f"{name!r}: {tree.value}'{tree.unit}' may be a temperature or a difference of temperatures; "
            "the annotation absoluteValue of the variable or its type must say which."
        )
    if not absolute:
        return x * (unit.factor / wanted.factor)
    return (x * unit.factor + unit.offset - wanted.offset) / wanted.factor


def absolute_value(c: Comp) -> bool | None:
    """The annotation `absoluteValue` of a variable or of its type."""
    trees = [c.elem.tree, c.elem.first]
    t = c.type
    while t is not None and t.is_class:
        trees.append(t.tree)
        t = t.up.find_class(t.tree.base) if t.tree.form == "short" else None
    for tree in trees:
        found = tree.annotation.get("absoluteValue") if tree.annotation is not None else None
        if isinstance(found, s.Bool):
            return found.value
    return None


# --------------------------------------------------------------------------------------- the check of a model


class _Number:
    """A plain number: it fits everything in a sum and has no dimension in a product."""

    def __repr__(self) -> str:
        return "a number"


NUMBER = _Number()
Found = Any  # a Unit, NUMBER, or None where nothing is known

_SAME = {"abs", "noEvent", "pre", "sum", "inStream", "actualStream", "previous", "hold", "sampled", "floor", "ceil", "fill",
         "vector", "matrix", "scalar", "transpose", "symmetric", "diagonal", "skew", "pure", "max", "min", "delay", "mod", "rem",
         "sample", "subSample", "superSample", "shiftSample", "backSample", "noClock"}  # fmt: skip
_ANGLES = {"sin", "cos", "tan", "sinh", "cosh", "tanh", "asin", "acos", "atan", "exp", "log", "log10"}
_NUMBERS = {"size", "ndims", "sign", "zeros", "ones", "identity", "initial", "terminal", "edge", "change", "integer", "Integer",
            "cardinality", "firstTick", "activeState", "ticksInState", "div"}  # fmt: skip
_WITHOUT = {"fill": 1, "noEvent": 1, "delay": 1, "sample": 1, "subSample": 1, "superSample": 1, "shiftSample": 1, "backSample": 1}


class Checker:
    """Compares the units in the equations, declarations and connections of all components."""

    def __init__(self, flattener: Flattener) -> None:
        self.f = flattener
        self.conflicts: list[str] = []
        self.seen: set[tuple] = set()
        self.literals: list[str] = []  # conflicts in expressions with a number that has a unit
        self.has_literal: dict[int, bool] = {}
        self.whole: Any = None  # the equation that is being checked

    def check(self, parts: list[Comp]) -> list[str]:
        from .evaluate import Env

        for c in parts:
            self.f.check_time()
            for m in c.members():
                if not isinstance(m, np.ndarray) and m.kind == "R":
                    self._declaration(m)
            for scope in c.scope.classes_inherited():
                for _, _, body in scope.tree.sections:
                    self._body(body, Env(scope))
        return self.conflicts

    # ----------------------------------------------------------------------------------- equations

    def _declaration(self, m: Comp) -> None:
        source = m.mod.source if m.mod is not None else None
        tree, scope = getattr(source, "tree", None), getattr(source, "scope", None)
        if tree is None or not hasattr(scope, "lookup"):
            return
        from .evaluate import Env

        self.whole = tree
        env = Env(scope)
        found = self.infer(tree, env)
        if literal(tree) is None:  # it was converted
            self._compare(self.unit_of(m), found, m.name, s.show(tree), tree, env)

    def _body(self, body: list, env: Any) -> None:
        for e in body:
            self.whole = e
            kind = type(e)
            if kind in (s.Equal, s.Assign):
                right = self.infer(e.right, env)
                if e.left is not None and not isinstance(e.left, s.Tuple):
                    self._compare(self.infer(e.left, env), right, s.show(e.left), s.show(e.right), e, env)
            elif kind is s.For:
                inner = env
                for name, r in e.loops:
                    self._range(r, inner)
                    first = self._first(name, r, e.body, inner)
                    if first is None:
                        break
                    inner = inner.inside({name: first})
                else:
                    self._body(e.body, inner)
            elif kind in (s.IfBlock, s.When):
                for test, inner in e.branches:
                    if test is not None:
                        self.whole = test
                        self.infer(test, env)
                    self._body(inner, env)
            elif kind is s.While:
                self.infer(e.test, env)
                self._body(e.body, env)
            elif kind is s.Connect:
                self._connection(e, env)
            elif kind is s.Do:
                self._do(e, env)
            elif kind in (s.Placed, s.Indomain):
                self._body([e.body], env)

    def _range(self, r: Any, env: Any) -> None:
        if r is not None:
            self.infer(r, env)

    def _first(self, name: str, r: Any, body: list, env: Any) -> Any:
        try:
            _, values = self.f.iterator((name, r), body, env)
        except (ModelError, ArithmeticError):
            return None
        return values[0] if len(values) else None

    def _do(self, e: s.Do, env: Any) -> None:
        name = s.dotted(e.call.name)
        args = e.call.args
        if name == "reinit" and len(args) == 2:
            self._compare(self.infer(args[0], env), self.infer(args[1], env), s.show(args[0]), s.show(args[1]), e, env)
        elif name == "assert" and args:
            self.infer(args[0], env)
        elif name not in ("terminate", "assert") and not name.startswith("Connections."):
            self.infer(e.call, env)

    def _connection(self, e: s.Connect, env: Any) -> None:
        from .instance import Comp

        def first(v: Any) -> Any:
            return v.flat[0] if isinstance(v, np.ndarray) and v.size else v

        def visit(a: Any, b: Any) -> None:
            a, b = first(a), first(b)
            if not (isinstance(a, Comp) and isinstance(b, Comp)):
                return
            if a.kind or b.kind:
                if a.kind == b.kind == "R":
                    self._compare(self.unit_of(a), self.unit_of(b), a.name, b.name, e, env)
                return
            if a.scope is None or b.scope is None:
                return
            for m in a.members():
                m = first(m)
                if isinstance(m, Comp) and m.elem is not None and b.scope.local(m.elem.name) is not None:
                    visit(m, b.member(m.elem.name))

        try:
            ends = [self.f.refer(x, env) for x in (e.left, e.right)]
        except ModelError:
            return
        visit(*ends)

    # ----------------------------------------------------------------------------------- expressions

    def unit_of(self, c: Comp) -> Found:
        """The declared unit of a variable."""
        if c.kind != "R":
            return NUMBER if c.kind in ("I", "E") else None
        m = c.attributes.get("unit")
        found = self._attribute(m)
        return NUMBER if found is None and c.variability == "constant" else found

    def _attribute(self, m: Any) -> Found:
        if m is None or m.source is None or not hasattr(m.source, "get"):
            return None
        try:
            text = m.get()
        except ModelError:
            return None
        if isinstance(text, np.ndarray):
            if len(set(text.flat)) != 1:
                return None
            text = text.flat[0]
        if not isinstance(text, str) or not text:
            return None
        try:
            return parse_unit(text)
        except ValueError as exc:
            self._report(str(exc), ("unknown", text))
            return None

    def infer(self, e: Any, env: Any) -> Found:
        f = _BY_KIND.get(type(e))
        return f(self, e, env) if f else None

    def _num(self, e: s.Num, env: Any) -> Found:
        return NUMBER if e.unit is None else read_unit(e)

    def _ref(self, e: s.Ref, env: Any) -> Found:
        from .instance import Comp

        if len(e.parts) == 1 and e.parts[0][0] == "time" and "time" not in env.names and env.scope.lookup("time") is None:
            return _BASE["s"]
        try:
            found = self.f.refer(e, env)
        except (ModelError, ArithmeticError):
            return None
        if isinstance(found, np.ndarray) and found.dtype == object and found.size:
            units = [self.unit_of(c) for c in found.flat if isinstance(c, Comp)]
            return _common(units) if len(units) == found.size else None
        if isinstance(found, Comp):
            return self.unit_of(found) if found.kind else None
        if isinstance(found, Node):  # an element of an array, so its declaration is that of the array
            parts = [(n, None) for n, _ in e.parts]
            return self._ref(s.Ref(parts, e.root, e.at), env) if any(x is not None for _, x in e.parts) else None
        if isinstance(found, (int, float, np.ndarray)) and any(x is not None for _, x in e.parts):
            parts = [(n, None) for n, _ in e.parts]
            return self._ref(s.Ref(parts, e.root, e.at), env)
        return NUMBER if isinstance(found, (int, float)) and e.parts[0][0] in env.names else None

    def _unary(self, e: s.Unary, env: Any) -> Found:
        found = self.infer(e.arg, env)
        return NUMBER if e.op == "not" else found

    def _binary(self, e: s.Binary, env: Any) -> Found:
        first, steps = s.operations(e)
        found = self.infer(first, env)
        for step in steps:
            found = self._combined(step, found, self.infer(step.right, env), env)
        return found

    def _combined(self, e: s.Binary, a: Found, b: Found, env: Any) -> Found:
        op = e.op.lstrip(".")
        if op in ("*", "/"):
            if a is None or b is None:
                return None
            if a is NUMBER and b is NUMBER:
                return NUMBER
            a, b = (ONE if x is NUMBER else x for x in (a, b))
            return a * b if op == "*" else a / b
        if op == "^":
            return self._power(e, a, b, env)
        if op in ("and", "or"):
            return NUMBER
        found = self._compare(a, b, e.left, e.right, e, env)
        return found if op in ("+", "-") else NUMBER

    def _power(self, e: s.Binary, a: Found, b: Found, env: Any) -> Found:
        self._no_dimension(b, e.right, "The exponent", env)
        if not isinstance(a, Unit):
            return a
        try:
            n = self.f.ev(e.right, env)
        except (ModelError, ArithmeticError):
            return None
        if isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n):
            return a ** Fraction(n).limit_denominator(1000)
        return a if a.plain and a.coherent else None

    def _if(self, e: s.If, env: Any) -> Found:
        for c, _ in e.branches:
            self.infer(c, env)
        values = [v for _, v in e.branches] + [e.other]
        found = self.infer(values[0], env)
        for v in values[1:]:
            found = self._compare(found, self.infer(v, env), s.show(values[0]), s.show(v), e, env)
        return found

    def _items(self, e: Any, env: Any) -> Found:
        if isinstance(e, s.Array) and e.loops:
            for name, r in e.loops:
                first = self._first(name, r, e.items, env)
                if first is None:
                    return None
                env = env.inside({name: first})
        items = e.items if isinstance(e, s.Array) else [x for row in e.rows for x in row]
        units = [self.infer(x, env) for x in items]
        if _holds_literal(items):  # otherwise different units are meant, as in the state {position, speed}
            known = [(u, x) for u, x in zip(units, items) if isinstance(u, Unit)]
            for u, x in known[1:]:
                self._compare(known[0][0], u, s.show(known[0][1]), s.show(x), e, env)
        return _common(units)

    def _index(self, e: s.Index, env: Any) -> Found:
        return self.infer(e.base, env)

    def _of_range(self, e: s.Range, env: Any) -> Found:
        ends = [x for x in (e.start, e.step, e.stop) if x is not None]
        found = self.infer(ends[0], env)
        for x in ends[1:]:
            found = self._compare(found, self.infer(x, env), s.show(ends[0]), s.show(x), e, env)
        return found

    def _call(self, e: s.Call, env: Any) -> Found:
        if isinstance(e.name, s.Call):
            return self.infer(e.name, env)
        name = s.dotted(e.name).lstrip(".")
        if name == "pder" and len(e.args) >= 2:
            return self._pder(e, env)
        if name in ("transclude", "nder", "grad", "div", "curl", "laplacian", "integral", "extrapolateField"):
            return None
        if e.loops:
            for loop, r in e.loops:
                first = self._first(loop, r, e.args, env)
                if first is None:
                    return None
                env = env.inside({loop: first})
        if len(e.name.parts) == 1 and self.f._is_builtin(name, env):
            return self._builtin(name, e, [self.infer(a, env) for a in e.args], env)
        from .evaluate import Func
        from .instance import Comp

        try:
            f = self.f._function_elem(e.name, env)
            t = self.f.function(f.elem if isinstance(f, Func) else f)
        except ModelError:
            try:
                ref = self.f.refer(e.name, env)
            except (ModelError, ArithmeticError):
                return None
            return self.unit_of(ref) if isinstance(ref, Comp) and ref.pde_role == "field" else None
        free = [i for i in t.inputs if not (isinstance(f, Func) and i.name in f.given)]
        for i, a in [*zip(free, e.args), *((t.by_name.get(k), v) for k, v in e.named)]:
            found = self.infer(a, env)
            if i is not None and i.kind == "R":
                self._compare(self._declared(i), found, f"{i.name} of {t.elem.name}", s.show(a), e, env)
        out = t.outputs[0] if t.outputs else None
        return self._declared(out) if out is not None and not t.partials else None

    def _pder(self, e: s.Call, env: Any) -> Found:
        res = self.infer(e.args[0], env)
        if res is None:
            return None
        i = 1
        while i < len(e.args):
            coord = self.infer(e.args[i], env)
            order = 1
            if i + 1 < len(e.args) and isinstance(e.args[i + 1], s.Num) and e.args[i + 1].unit is None:
                order = int(e.args[i + 1].value)
                i += 2
            else:
                i += 1
            if not isinstance(coord, Unit):
                return None
            res = (ONE if res is NUMBER else res) / (coord ** order)
        return res

    def _declared(self, i: Any) -> Found:
        """The unit of a variable of a function."""
        if i.kind != "R":
            return NUMBER if i.kind == "I" else None
        own = i.mod.sub.get("unit") if i.mod is not None else None
        simple = i.cls.simple()
        return self._attribute(own if own is not None else simple[1].get("unit"))

    def _builtin(self, name: str, e: s.Call, units: list[Found], env: Any) -> Found:
        if name in _NUMBERS:
            return NUMBER
        if name in _SAME:
            found = units[0] if units else None
            most = _WITHOUT.get(name, len(units))
            for a, u in list(zip(e.args, units))[1:most]:
                found = self._compare(found, u, s.show(e.args[0]), s.show(a), e, env)
            return found
        if name in _ANGLES:
            for a, u in zip(e.args, units):
                self._no_dimension(u, a, f"The argument of {name}", env)
            return NUMBER
        if name == "atan2" and len(units) == 2:
            self._compare(units[0], units[1], s.show(e.args[0]), s.show(e.args[1]), e, env)
            return NUMBER
        if name == "der" and units:
            return ONE / _BASE["s"] if units[0] is NUMBER else units[0] / _BASE["s"] if units[0] is not None else None
        if name == "sqrt" and units:
            return units[0] ** Fraction(1, 2) if isinstance(units[0], Unit) else units[0]
        if name == "smooth" and len(units) == 2:
            return units[1]
        if name == "homotopy" and (units or e.named):
            named = {k: self.infer(v, env) for k, v in e.named}
            pair = [*units, *(named[k] for k in ("actual", "simplified") if k in named)]
            return self._compare(*pair[:2], "actual", "simplified", e, env) if len(pair) > 1 else pair[0] if pair else None
        if name == "semiLinear" and len(units) == 3:
            slope = self._compare(units[1], units[2], s.show(e.args[1]), s.show(e.args[2]), e, env)
            return units[0] * slope if isinstance(units[0], Unit) and isinstance(slope, Unit) else None
        if name in ("cross", "outerProduct") and all(isinstance(u, Unit) for u in units):
            return units[0] * units[1]
        return None

    # -------------------------------------------------------------------------------------- reports

    def _compare(self, a: Found, b: Found, left: Any, right: Any, at: Any, env: Any) -> Found:
        """The unit of both, or a conflict. `left` and `right` are the two sides, as text or as they were read."""
        if isinstance(a, Unit) and isinstance(b, Unit):
            if not a.fits(b):
                left, right = (x if isinstance(x, str) else s.show(x) for x in (left, right))
                where = self.f.place(at, env.scope)
                text = f"The units of {_cut(left)} and {_cut(right)} differ: {a} and {b}{where}."
                self._report(text, (str(a), str(b), where or left))
            return a
        if a is None or b is None:
            return a if b is None or b is NUMBER else b
        return b if a is NUMBER else a

    def _no_dimension(self, u: Found, e: Any, what: str, env: Any) -> None:
        if isinstance(u, Unit) and not (u.plain and u.coherent):
            where = self.f.place(e, env.scope)
            self._report(f"{what} {_cut(s.show(e))} has the unit {u}{where}.", (what, str(u), where or s.show(e)))

    def _report(self, text: str, key: tuple) -> None:
        if key in self.seen:
            return
        self.seen.add(key)
        self.conflicts.append(text)
        if self.whole is not None and _holds_literal(self.whole):
            self.literals.append(text)


def _common(units: list[Found]) -> Found:
    """The unit of all, None if they differ."""
    known = [u for u in units if u is not NUMBER]
    if not known:
        return NUMBER if units else None
    if any(u is None or not u.fits(known[0]) for u in known if known[0] is not None) or known[0] is None:
        return None
    return known[0]


def _cut(text: str, most: int = 60) -> str:
    return text if len(text) <= most else text[: most - 4].rstrip() + " ..."


def _holds_literal(tree: Any) -> bool:
    if isinstance(tree, s.Num):
        return tree.unit is not None
    if isinstance(tree, (list, tuple)):
        return any(map(_holds_literal, tree))
    if isinstance(tree, s.Tree):
        names = [n for c in type(tree).__mro__ for n in getattr(c, "__slots__", ()) if n != "at"]
        return any(_holds_literal(getattr(tree, n, None)) for n in names)
    return False


_BY_KIND: dict[type, Callable] = {
    s.Num: Checker._num, s.Ref: Checker._ref, s.Unary: Checker._unary, s.Binary: Checker._binary, s.If: Checker._if,
    s.Array: Checker._items, s.Matrix: Checker._items, s.Index: Checker._index, s.Range: Checker._of_range, s.Call: Checker._call,
}  # fmt: skip
