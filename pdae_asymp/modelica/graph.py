"""Scalar expressions of a flat model as a graph in which equal parts exist only once.

Constants are Python numbers, truth values, strings and `Literal`s; everything that depends on a variable is a `Node`.
All arithmetic folds constants and drops neutral elements at once, so an equation never contains what it does not use.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from itertools import count
import math
from typing import Any


class ModelError(ValueError):
    """The model breaks a rule of the language, or uses something that is not supported."""


class Unsupported(ModelError):
    """Valid Modelica that this program cannot treat yet."""


class NotDetermined(ModelError):
    """The equations contradict each other, or some variable has none."""


class Literal:
    """A value of an enumeration."""

    __slots__ = ("type", "index")

    def __init__(self, type_: EnumType, index: int) -> None:
        self.type, self.index = type_, index

    def __eq__(self, other) -> bool:
        return isinstance(other, Literal) and other.index == self.index

    def __hash__(self) -> int:
        return hash(("literal", self.index))

    def __repr__(self) -> str:
        return f"{self.type.name}.{self.type.names[self.index - 1]}"


class EnumType:
    __slots__ = ("name", "names")

    def __init__(self, name: str, names: list[str]) -> None:
        self.name, self.names = name, names

    def literal(self, name: str) -> Literal | None:
        return Literal(self, self.names.index(name) + 1) if name in self.names else None


_ids = count(1)
_table: dict[tuple, Node] = {}


def fresh() -> None:
    """Forget the shared expressions of earlier models."""
    _table.clear()


def made() -> int:
    """How many different expressions there are."""
    return len(_table)


@contextmanager
def apart() -> Iterator[None]:
    """Expressions made in here are forgotten afterwards by the table of the shared ones."""
    global _table
    before, _table = _table, {}
    try:
        yield
    finally:
        _table = before


def share(nodes: Iterable[Node]) -> None:
    """Enter nodes that exist already into the table in use, so that the same operation gives the same node again."""
    for n in nodes:
        if not isinstance(n, Var):
            _table.setdefault((n.op, n.type, n.extra, *[a.id if isinstance(a, Node) else (a, a.__class__) for a in n.args]), n)


class Node:
    """An operation on other expressions. `type` is R, I, B, S or E."""

    __slots__ = ("op", "args", "type", "extra", "id")

    def __init__(self, op: str, args: tuple, type_: str, extra: Any = None) -> None:
        self.op, self.args, self.type, self.extra = op, args, type_, extra
        self.id = next(_ids)

    def __add__(self, o):
        return add(self, o)

    def __radd__(self, o):
        return add(o, self)

    def __sub__(self, o):
        return sub(self, o)

    def __rsub__(self, o):
        return sub(o, self)

    def __mul__(self, o):
        return mul(self, o)

    def __rmul__(self, o):
        return mul(o, self)

    def __truediv__(self, o):
        return div(self, o)

    def __rtruediv__(self, o):
        return div(o, self)

    def __neg__(self):
        return neg(self)

    def __repr__(self) -> str:
        return text(self)


class Var(Node):
    """A variable of the flat model; variability is constant, parameter, discrete or continuous."""

    __slots__ = (
        "name", "variability", "start", "fixed", "min", "max", "nominal", "unit", "select", "flow", "comment", "protected",
        "enum", "causality", "at",
    )  # fmt: skip

    def __init__(self, name: str, type_: str = "R", variability: str = "continuous") -> None:
        super().__init__("var", (), type_)
        self.name, self.variability = name, variability
        self.start = self.fixed = self.min = self.max = self.nominal = self.enum = None
        self.unit = self.select = self.flow = self.comment = self.causality = ""
        self.protected = False
        self.at = ""


def fallback(kind: str, low: Any = None, high: Any = None, enum: Any = None) -> Any:
    """The start value if none is given: the one closest to zero within the limits (4.9)."""
    if kind == "E":
        return low if isinstance(low, Literal) else Literal(enum, 1)
    if kind not in ("R", "I"):
        return {"B": False, "S": ""}.get(kind)
    zero = 0.0 if kind == "R" else 0
    if isinstance(low, (int, float)) and low > 0:
        return type(zero)(low)
    return type(zero)(high) if isinstance(high, (int, float)) and high < 0 else zero


def node(op: str, args: tuple, type_: str, extra: Any = None) -> Node:
    """The one node for this operation."""
    key = (op, type_, extra, *[a.id if isinstance(a, Node) else (a, a.__class__) for a in args])
    found = _table.get(key)
    if found is None:
        found = _table[key] = Node(op, args, type_, extra)
    return found


_PLAIN = {float: "R", int: "I", bool: "B", str: "S"}


def kind(v: Any) -> str:
    """R, I, B, S or E"""
    if isinstance(v, Node):
        return v.type
    if (k := _PLAIN.get(v.__class__)) is not None:
        return k
    if isinstance(v, bool):
        return "B"
    if isinstance(v, int):
        return "I"
    if isinstance(v, float):
        return "R"
    if isinstance(v, str):
        return "S"
    if isinstance(v, Literal):
        return "E"
    raise ModelError(f"A single value is needed instead of {v!r}.")


def _number(v: Any, op: str) -> str:
    k = kind(v)
    if k not in ("R", "I"):
        raise ModelError(f"{op!r} needs numbers, not {_KINDS[k]} ({v!r}).")
    return k


_KINDS = {"R": "Real", "I": "Integer", "B": "Boolean", "S": "String", "E": "an enumeration"}


def _numeric(a: Any, b: Any, op: str) -> str:
    ka = a.type if isinstance(a, Node) else _PLAIN.get(a.__class__)
    kb = b.type if isinstance(b, Node) else _PLAIN.get(b.__class__)
    if ka == "R" and (kb == "R" or kb == "I") or kb == "R" and ka == "I":
        return "R"
    ka, kb = _number(a, op), _number(b, op)
    return "I" if ka == "I" == kb else "R"


# --------------------------------------------------------------------------------------------- arithmetic


def add(a: Any, b: Any) -> Any:
    if kind(a) == "S" == kind(b):
        return a + b if isinstance(a, str) and isinstance(b, str) else node("join", (a, b), "S")
    t = _numeric(a, b, "+")
    if not isinstance(a, Node):
        if not isinstance(b, Node):
            return a + b
        if a == 0:
            return b if b.type == t else _real(b)
    elif not isinstance(b, Node):
        if b == 0:
            return a if a.type == t else _real(a)
        a, b = b, a
    elif b.op == "neg":
        return sub(a, b.args[0])
    elif a.op == "neg":
        return sub(b, a.args[0])
    elif a.id > b.id:
        a, b = b, a
    return node("+", (a, b), t)


def sub(a: Any, b: Any) -> Any:
    t = _numeric(a, b, "-")
    if not isinstance(b, Node):
        return a - b if not isinstance(a, Node) else add(a, -b)
    if not isinstance(a, Node):
        if a == 0:
            return neg(b)
    elif a is b:
        return 0 if t == "I" else 0.0
    if b.op == "neg":
        return add(a, b.args[0])
    return node("-", (a, b), t)


def neg(a: Any) -> Any:
    t = _number(a, "-")
    if not isinstance(a, Node):
        return -a
    if a.op == "neg":
        return a.args[0]
    if a.op == "-":
        return sub(a.args[1], a.args[0])
    if a.op == "*" and not isinstance(a.args[0], Node):
        return mul(-a.args[0], a.args[1])
    return node("neg", (a,), t)


def mul(a: Any, b: Any) -> Any:
    t = _numeric(a, b, "*")
    if isinstance(a, Node):
        if not isinstance(b, Node):
            a, b = b, a
    if not isinstance(a, Node):
        if not isinstance(b, Node):
            return a * b
        if a == 0:
            return 0 if t == "I" else 0.0
        if a == 1:
            return b if b.type == t else _real(b)
        if a == -1:
            return neg(b)
        if b.op == "*" and not isinstance(b.args[0], Node):
            return mul(a * b.args[0], b.args[1])
        if b.op == "neg":
            return mul(-a, b.args[0])
        return node("*", (a, b), t)
    if a.op == "neg":
        return neg(mul(a.args[0], b))
    if b.op == "neg":
        return neg(mul(a, b.args[0]))
    if a.op == "*" and not isinstance(a.args[0], Node):
        return mul(a.args[0], mul(a.args[1], b))
    if b.op == "*" and not isinstance(b.args[0], Node):
        return mul(b.args[0], mul(a, b.args[1]))
    if a.id > b.id:
        a, b = b, a
    return node("*", (a, b), t)


def div(a: Any, b: Any) -> Any:
    _numeric(a, b, "/")
    if not isinstance(b, Node):
        if not isinstance(a, Node):
            if b == 0:
                raise ModelError(f"Division by zero in {text(a)}/0.")
            return a / b
        if b == 0:
            return node("/", (a, 0.0), "R")  # wrong only if it is really needed while the model runs
        if b == 1:
            return _real(a)
        if a.op == "*" and not isinstance(a.args[0], Node):
            return mul(a.args[0] / b, a.args[1])
        inverse = 1.0 / b
        return mul(inverse, a) if inverse * b == 1.0 and math.frexp(b)[0] in (0.5, -0.5) else node("/", (a, float(b)), "R")
    if not isinstance(a, Node) and a == 0:
        return 0.0
    if a is b:
        return 1.0
    return node("/", (a, b), "R")


def power(a: Any, b: Any) -> Any:
    _numeric(a, b, "^")
    if not isinstance(b, Node):
        if b == 0:
            return 1.0
        if b == 1:
            return a if isinstance(a, float) else _real(a)
        if not isinstance(a, Node):
            if a == 0 and b < 0:
                raise ModelError(f"Division by zero in {a}^{b}.")
            if a < 0 and b != int(b):
                raise ModelError(f"{a}^{b} is not a real number.")
            try:
                return float(a) ** b
            except OverflowError:
                raise ModelError(f"{a}^{b} is too large.") from None
        if b == int(b) and abs(b) <= 64:
            return node("pown", (a,), "R", int(b))
    return node("^", (a, b), "R")


def _real(a: Any) -> Any:
    """The same value with the type Real."""
    if not isinstance(a, Node):
        return float(a)
    return a if a.type == "R" else node("real", (a,), "R")


def to_real(a: Any) -> Any:
    _number(a, "conversion to Real")
    return _real(a)


# ---------------------------------------------------------------------------------------- truth and choice

_COMPARE: dict[str, Callable] = {
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b, "<>": lambda a, b: a != b,
}  # fmt: skip


def rank(v: Any) -> Any:
    """Values that can be compared with Python's operators."""
    return v.index if isinstance(v, Literal) else v


def compare(op: str, a: Any, b: Any, events: bool = True) -> Any:
    ka, kb = kind(a), kind(b)
    if ka != kb and not {ka, kb} <= {"R", "I"}:
        raise ModelError(f"{_KINDS[ka]} and {_KINDS[kb]} cannot be compared: {text(a)} {op} {text(b)}.")
    if not isinstance(a, Node) and not isinstance(b, Node):
        return bool(_COMPARE[op](rank(a), rank(b)))
    if a is b:
        return op in ("==", "<=", ">=")
    if ka == "B" and op in ("==", "<>"):  # truth values: no crossing to look for
        for x, y in ((a, b), (b, a)):
            if isinstance(y, bool):
                return x if y == (op == "==") else not_(x)
    return node(op, (a, b), "B", events and "R" in (ka, kb))


def not_(a: Any) -> Any:
    _truth(a, "not")
    if not isinstance(a, Node):
        return not a
    return a.args[0] if a.op == "not" else node("not", (a,), "B")


def _truth(a: Any, op: str) -> None:
    if kind(a) != "B":
        raise ModelError(f"{op!r} needs a Boolean, not {text(a)}.")


def and_(a: Any, b: Any) -> Any:
    _truth(a, "and")
    _truth(b, "and")
    if not isinstance(a, Node):
        return b if a else False
    if not isinstance(b, Node):
        return a if b else False
    return a if a is b else node("and", (a, b), "B")


def or_(a: Any, b: Any) -> Any:
    _truth(a, "or")
    _truth(b, "or")
    if not isinstance(a, Node):
        return True if a else b
    if not isinstance(b, Node):
        return True if b else a
    return a if a is b else node("or", (a, b), "B")


def choose(c: Any, a: Any, b: Any) -> Any:
    """`if c then a else b`"""
    if not isinstance(c, Node):
        return a if c else b
    if a is b or not isinstance(a, Node) and not isinstance(b, Node) and type(a) is type(b) and a == b:
        return a
    ka, kb = kind(a), kind(b)
    if ka != kb:
        if not {ka, kb} <= {"R", "I"}:
            raise ModelError(f"The branches of an if-expression have different types: {text(a)} and {text(b)}.")
        a, b, ka = _real(a), _real(b), "R"
    if ka == "B":
        if a is True:
            return or_(c, b)
        if a is False:
            return and_(not_(c), b)
        if b is True:
            return or_(not_(c), a)
        if b is False:
            return and_(c, a)
    if c.op == "not":
        c, a, b = c.args[0], b, a
    if isinstance(b, Node) and b.op == "if" and b.args[0] is c:
        b = b.args[2]
    if isinstance(a, Node) and a.op == "if" and a.args[0] is c:
        a = a.args[1]
    return node("if", (c, a, b), ka)


# ----------------------------------------------------------------------------------------------- functions


def _domain(f: Callable, name: str) -> Callable:
    def call(*args: float) -> float:
        try:
            return f(*args)
        except (ValueError, OverflowError, ZeroDivisionError):
            raise ModelError(f"{name}({', '.join(map(repr, args))}) has no value.") from None

    return call


def sign(x: float) -> int:
    return (x > 0) - (x < 0)


FUNCTIONS: dict[str, Callable] = {
    n: _domain(getattr(math, n), n)
    for n in ("sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "exp", "log", "log10", "sqrt",
              "asinh", "acosh", "atanh", "erf", "erfc", "gamma")
}  # fmt: skip


def function(name: str, *args: Any) -> Any:
    """An elementary function."""
    for a in args:
        _number(a, name)
    if not any(isinstance(a, Node) for a in args):
        return FUNCTIONS[name](*(float(a) for a in args))
    if name == "sqrt" and args[0].op == "pown" and args[0].extra == 2:
        return absolute(args[0].args[0])
    return node(name, args, "R")


def absolute(a: Any, events: bool = False) -> Any:
    _number(a, "abs")
    if not isinstance(a, Node):
        return abs(a)
    return a if a.op == "abs" else node("abs", (a,), a.type)


def signum(a: Any) -> Any:
    _number(a, "sign")
    return sign(a) if not isinstance(a, Node) else node("sign", (a,), "I")


def minimum(a: Any, b: Any) -> Any:
    return _extreme("min", min, a, b)


def maximum(a: Any, b: Any) -> Any:
    return _extreme("max", max, a, b)


def _extreme(op: str, f: Callable, a: Any, b: Any) -> Any:
    ka, kb = kind(a), kind(b)
    if ka == kb and ka in "BE":
        if isinstance(a, Node) or isinstance(b, Node):
            return choose(compare("<=" if op == "min" else ">=", a, b), a, b)
        return f(a, b, key=rank)
    t = _numeric(a, b, op)
    if not isinstance(a, Node) and not isinstance(b, Node):
        return f(a, b) if t == "I" else float(f(a, b))
    for x, y in ((a, b), (b, a)):  # a flow that is zero but for rounding errors must not be on both sides of max(0, abs(m))
        if isinstance(x, Node) and x.op in ("abs", "sqrt", "exp") and not isinstance(y, Node) and y <= 0:
            return _real(x if op == "max" else y) if t == "R" else x if op == "max" else y
    return a if a is b else node(op, (_real(a), _real(b)) if t == "R" else (a, b), t)


# ------------------------------------------------------------------------------------------ using the graph


def walk(roots: Iterable[Any]) -> list[Node]:
    """All nodes below `roots`, arguments before the nodes that use them."""
    return _unknown(list(roots), {})


def _unknown(roots: list[Any], done: dict[int, Any]) -> list[Node]:
    """Nodes below `roots` that are not in `done`, without looking below those that are."""
    order: list[Node] = []
    seen: set[int] = set()
    for root in roots:
        if not isinstance(root, Node) or root.id in seen or root.id in done:
            continue
        stack = [(root, 0)]
        seen.add(root.id)
        while stack:
            n, k = stack.pop()
            args = n.args
            while k < len(args):
                a = args[k]
                k += 1
                if isinstance(a, Node) and a.id not in seen and a.id not in done:
                    seen.add(a.id)
                    stack.append((n, k))
                    stack.append((a, 0))
                    break
            else:
                order.append(n)
    return order


def inputs(call: Node) -> tuple:
    """The arguments of a function call; the results of a call with very many share one node "all" that holds them."""
    a = call.args
    return (*a[0].args, *a[1:]) if a and isinstance(a[0], Node) and a[0].op == "all" else a


def variables(root: Any) -> list[Var]:
    return [n for n in walk([root]) if n.op == "var"]


def rebuild(n: Node, args: tuple) -> Any:
    """The same operation on other arguments, simplified again."""
    try:
        return _rebuilt(n, args)
    except NoDerivative:
        raise
    except ModelError:  # it has no value, which matters only if it is needed
        return node(n.op, args, n.type, n.extra)


def _rebuilt(n: Node, args: tuple) -> Any:
    op = n.op
    if op in _BUILD:
        return _BUILD[op](*args)
    if op in _COMPARE:
        return compare(op, *args, events=bool(n.extra))
    if op == "pown":
        return power(args[0], n.extra)
    if op in FUNCTIONS:
        return function(op, *args)
    if op in ("integer", "floor", "ceil") and not isinstance(args[0], Node):
        return whole(op, args[0])
    return node(op, args, n.type, n.extra)


def whole(op: str, a: Any) -> Any:
    """`integer`, `floor` and `ceil`"""
    _number(a, op)
    if isinstance(a, Node):
        if a.type == "I":
            return a if op == "integer" else _real(a)
        return node(op, (a,), "I" if op == "integer" else "R")
    value = math.ceil(a) if op == "ceil" else math.floor(a)
    return value if op == "integer" else float(value)


_BUILD: dict[str, Callable] = {
    "+": add, "-": sub, "neg": neg, "*": mul, "/": div, "^": power, "not": not_, "and": and_, "or": or_, "if": choose,
    "abs": absolute, "sign": signum, "min": minimum, "max": maximum, "real": _real,
}  # fmt: skip


def substitute(roots: Iterable[Any], new: dict[int, Any], done: dict[int, Any] | None = None) -> list[Any]:
    """Replace nodes, given by their id, below each root. `done` keeps results for further calls."""
    roots = list(roots)
    done = {} if done is None else done
    for n in _unknown(roots, done):
        if n.id in new:
            done[n.id] = new[n.id]
            continue
        args = tuple(done[a.id] if isinstance(a, Node) else a for a in n.args)
        done[n.id] = n if all(x is y for x, y in zip(args, n.args)) else rebuild(n, args)
    return [done[r.id] if isinstance(r, Node) else r for r in roots]


_INFIX = {"+": 4, "-": 4, "*": 5, "/": 5, "^": 7, "and": 2, "or": 1, "<": 3, "<=": 3, ">": 3, ">=": 3, "==": 3, "<>": 3}


def text(v: Any, level: int = 0, depth: int = 0) -> str:
    """An expression as Modelica text, shortened when it is very deep."""
    if isinstance(v, Var):
        return v.name
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, float) and v == int(v if math.isfinite(v) else 0) and abs(v) < 1e15:
        return str(int(v))
    if not isinstance(v, Node):
        return repr(v)
    if depth > 12:
        return "..."
    if v.op in _INFIX:
        own = _INFIX[v.op]
        out = f"{text(v.args[0], own, depth + 1)} {v.op} {text(v.args[1], own + 1, depth + 1)}"
        return f"({out})" if own < level else out
    if v.op == "neg":
        return f"(-{text(v.args[0], 6, depth + 1)})" if level > 4 else f"-{text(v.args[0], 6, depth + 1)}"
    if v.op == "not":
        return f"not {text(v.args[0], 6, depth + 1)}"
    if v.op == "pown":
        return f"{text(v.args[0], 8, depth + 1)}^{v.extra}"
    if v.op == "real":
        return text(v.args[0], level, depth + 1)
    if v.op == "if":
        c, a, b = (text(x, 0, depth + 1) for x in v.args)
        return f"(if {c} then {a} else {b})"
    name = v.op if v.extra is None or not hasattr(v.extra, "name") else v.extra.name
    return f"{name}({', '.join(text(a, 0, depth + 1) for a in v.args)})"


# ---------------------------------------------------------------------------------------------- derivatives


class NoDerivative(ModelError):
    """The derivative of this operation is not known as an expression."""


def partial(n: Node, k: int) -> Any:
    """The derivative of an operation with respect to its argument number `k`."""
    op, a = n.op, n.args
    if op == "+" or op == "real":
        return 1.0
    if op == "-":
        return 1.0 if k == 0 else -1.0
    if op == "neg":
        return -1.0
    if op == "*":
        return a[1 - k] if a[0] is not a[1] else a[0]
    if op == "/":
        if a[1] == 0:
            return math.nan
        return div(1.0, a[1]) if k == 0 else neg(div(n, a[1]))
    if op == "pown":
        return mul(float(n.extra), power(a[0], n.extra - 1))
    if op == "^":
        return mul(a[1], power(a[0], sub(a[1], 1.0))) if k == 0 else mul(n, function("log", a[0]))
    if op == "if":
        return 0.0 if k == 0 else choose(a[0], 1.0, 0.0) if k == 1 else choose(a[0], 0.0, 1.0)
    if op == "abs":
        return choose(compare(">=", a[0], 0.0, False), 1.0, -1.0)
    if op in ("min", "max"):
        first = compare("<=" if op == "min" else ">=", a[0], a[1], False)
        return choose(first, 1.0, 0.0) if k == 0 else choose(first, 0.0, 1.0)
    if op in _SLOPE:
        return _SLOPE[op](a[0], n)
    if op == "atan2":
        r = add(power(a[0], 2), power(a[1], 2))
        return div(a[1], r) if k == 0 else neg(div(a[0], r))
    if op in ("table", "tableslope"):
        return node("tableslope" if op == "table" else "tablecurve", a, "R", n.extra)
    if op == "table2":
        t, p, q = n.extra if isinstance(n.extra, tuple) else (n.extra, 0, 0)
        return node("table2", a, "R", (t, p + (k == 0), q + (k == 1)))
    if op == "belt" and k in (1, 2):  # only their past counts
        return 0.0
    if op == "call" and n.type == "R" and not n.extra[0].closed:
        call, part = n.extra
        return node("call", a, "R", (call, call.slope(part, k))) if a[k].type == "R" else 0.0
    if n.type != "R" or op in ("sign", "floor", "ceil", "div", "mod", "integer", "pre", "previous", "hold"):
        return 0.0
    raise NoDerivative(f"The derivative of {op}(...) is not known.")


_SLOPE: dict[str, Callable] = {
    "sin": lambda x, n: function("cos", x),
    "cos": lambda x, n: neg(function("sin", x)),
    "tan": lambda x, n: add(1.0, power(n, 2)),
    "asin": lambda x, n: div(1.0, function("sqrt", sub(1.0, power(x, 2)))),
    "acos": lambda x, n: div(-1.0, function("sqrt", sub(1.0, power(x, 2)))),
    "atan": lambda x, n: div(1.0, add(1.0, power(x, 2))),
    "sinh": lambda x, n: function("cosh", x),
    "cosh": lambda x, n: function("sinh", x),
    "tanh": lambda x, n: sub(1.0, power(n, 2)),
    "asinh": lambda x, n: div(1.0, function("sqrt", add(power(x, 2), 1.0))),
    "acosh": lambda x, n: div(1.0, function("sqrt", sub(power(x, 2), 1.0))),
    "atanh": lambda x, n: div(1.0, sub(1.0, power(x, 2))),
    "exp": lambda x, n: n,
    "log": lambda x, n: div(1.0, x),
    "log10": lambda x, n: div(1.0 / math.log(10.0), x),
    "sqrt": lambda x, n: div(0.5, n),
    "erf": lambda x, n: mul(2.0 / math.sqrt(math.pi), function("exp", neg(power(x, 2)))),
    "erfc": lambda x, n: mul(-2.0 / math.sqrt(math.pi), function("exp", neg(power(x, 2)))),
}


def forward(roots: Iterable[Any], seed: Callable[[Node], Any], done: dict[int, Any]) -> list[Any]:
    """Derivatives of `roots` in one direction; `seed` gives those of the leaves, or None to go on to the arguments."""
    roots = list(roots)
    for n in _unknown(roots, done):
        slope = seed(n)
        if slope is None:
            slope = 0.0
            for k, a in enumerate(n.args):
                inner = done[a.id] if isinstance(a, Node) else 0.0
                if isinstance(inner, Node) or inner != 0:
                    slope = add(slope, mul(partial(n, k), inner))
        done[n.id] = slope
    return [done[r.id] if isinstance(r, Node) else 0.0 for r in roots]
