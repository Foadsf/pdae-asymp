"""Values with structure: arrays, records and functions, and the operators on them (chapters 10 and 14).

Arrays are NumPy arrays: with a numeric type if all elements are numbers, so that tables cost little, otherwise with
elements that are `graph` expressions or records.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from . import graph as g
from .graph import ModelError, Node


class Rec:
    """The value of a record: its class and its fields in order."""

    __slots__ = ("type", "fields")

    def __init__(self, type_: Any, fields: dict[str, Any]) -> None:
        self.type, self.fields = type_, fields

    def __repr__(self) -> str:
        return f"{self.type.name if self.type else 'record'}({', '.join(f'{k} = {v!r}' for k, v in self.fields.items())})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Rec) and all(np.all(v == other.fields.get(k)) for k, v in self.fields.items())

    __hash__ = None


class Func:
    """A function as a value, possibly with some arguments already given."""

    __slots__ = ("elem", "given")

    def __init__(self, elem: Any, given: dict[str, Any] | None = None) -> None:
        self.elem, self.given = elem, given or {}


def plain(v: Any) -> Any:
    """Python numbers instead of NumPy's."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray) and v.ndim == 0:
        return v.item()
    return v


def array(items: Iterable[Any], shape: tuple[int, ...] | None = None) -> np.ndarray:
    """An array from its elements (or its rows), with a numeric type if possible."""
    items = [plain(v) for v in items]
    if items and isinstance(items[0], np.ndarray):
        inner = items[0].shape
        for v in items:
            if not isinstance(v, np.ndarray) or v.shape != inner:
                raise ModelError(f"The elements of an array have different sizes: {_shape(items[0])} and {_shape(v)}.")
        kinds = {v.dtype.kind for v in items}
        if kinds <= {"i", "f"} or kinds == {"b"}:
            return np.stack(items)
        out = np.empty((len(items), *inner), dtype=object)
        for k, v in enumerate(items):
            out[k] = boxed(v)
        return out if shape is None else out.reshape(shape)
    if any(isinstance(v, np.ndarray) for v in items):
        raise ModelError("The elements of an array have different numbers of dimensions.")
    out = numeric(items)
    if out is None:
        kinds = {("rec" if isinstance(v, (Rec, Func)) else g.kind(v)) if v is not None else "" for v in items}
        if len(kinds - {"R", "I", ""}) > (0 if kinds & {"R", "I"} else 1):
            raise ModelError("The elements of an array have different types.")
        if "R" in kinds and "I" in kinds:
            items = [g.to_real(v) for v in items]
        out = np.empty(len(items), dtype=object)
        out[:] = items
    return out if shape is None else out.reshape(shape)


def numeric(items: list[Any]) -> np.ndarray | None:
    """An array of numbers or truth values, or None if there is something else."""
    kinds = {type(v) for v in items}
    if kinds == {float} or kinds == {float, int}:
        return np.array(items, dtype=float)
    if kinds == {int}:
        return np.array(items, dtype=np.int64)
    if kinds == {bool}:
        return np.array(items, dtype=bool)
    return None


def boxed(v: np.ndarray) -> np.ndarray:
    """The same elements as Python objects."""
    if v.dtype == object:
        return v
    out = np.empty(v.shape, dtype=object)
    flat = out.reshape(-1)
    flat[:] = v.reshape(-1).tolist()
    return out


def tight(v: np.ndarray) -> np.ndarray:
    """With a numeric type if all elements are numbers."""
    if v.dtype != object:
        return v
    found = numeric(list(v.flat)) if v.size and not isinstance(v.flat[0], Node) else None
    return v if found is None else found.reshape(v.shape)


def elements(v: Any) -> list[Any]:
    """All elements as Python values."""
    return v.reshape(-1).tolist() if isinstance(v, np.ndarray) else [v]


def _shape(v: Any) -> str:
    return f"[{', '.join(map(str, np.shape(v)))}]" if isinstance(v, np.ndarray) else "a single value"


def mapped(f: Callable, *args: Any) -> Any:
    """Apply a scalar function to arrays element by element; single values are repeated."""
    shapes = {a.shape for a in args if isinstance(a, np.ndarray)}
    if not shapes:
        return f(*args)
    if len(shapes) > 1:
        raise ModelError(f"Array sizes differ: {' and '.join(sorted(str(list(x)) for x in shapes))}.")
    (shape,) = shapes
    size = int(np.prod(shape))
    columns = [elements(a) if isinstance(a, np.ndarray) else [a] * size for a in args]
    out = [f(*row) for row in zip(*columns)]
    if not out:
        first = next(a for a in args if isinstance(a, np.ndarray))
        return np.empty(shape, dtype=first.dtype)
    return array(out, shape) if not isinstance(out[0], np.ndarray) else array(out).reshape((*shape, *out[0].shape))


# --------------------------------------------------------------------------------------------- operators

_SCALAR: dict[str, Callable] = {"+": g.add, "-": g.sub, "*": g.mul, "/": g.div, "^": g.power, "and": g.and_, "or": g.or_}
_FAST = {"+": np.add, "-": np.subtract, "*": np.multiply}


class Operators:
    """Operators on scalars, arrays and records. `overloaded` finds the function of an operator record."""

    def __init__(self, overloaded: Callable[[str, list[Any]], Any]) -> None:
        self.overloaded = overloaded

    def scalar(self, op: str, a: Any, b: Any, events: bool = True) -> Any:
        if isinstance(a, Rec) or isinstance(b, Rec):
            return self.overloaded(op.lstrip("."), [a, b])
        f = _SCALAR.get(op) or _SCALAR.get(op[1:] if op[0] == "." else op)
        return f(a, b) if f else g.compare(op, a, b, events)

    def elementwise(self, op: str, a: Any, b: Any, events: bool = True) -> Any:
        x, y = isinstance(a, np.ndarray), isinstance(b, np.ndarray)
        if not x and not y:
            return self.scalar(op, a, b, events)
        if op in _FAST and (not x or a.dtype.kind in "if") and (not y or b.dtype.kind in "if"):
            if x and y and a.shape != b.shape:
                raise ModelError(f"Array sizes differ in {op!r}: {list(a.shape)} and {list(b.shape)}.")
            if x and y or isinstance(b if x else a, (int, float)) and not isinstance(b if x else a, bool):
                return _FAST[op](a, b)
        if x and y and a.shape != b.shape:
            raise ModelError(f"Array sizes differ in {op!r}: {list(a.shape)} and {list(b.shape)}.")
        return mapped(lambda p, q: self.scalar(op, p, q, events), a, b)

    def binary(self, op: str, a: Any, b: Any, events: bool = True) -> Any:
        """An operator of the language, with its own rules for arrays (10.6)."""
        x, y = isinstance(a, np.ndarray), isinstance(b, np.ndarray)
        if not x and not y:
            return self.scalar(op, a, b, events)
        if op[0] == ".":
            return self.elementwise(op[1:], a, b, events)
        if (x and a.dtype == object and _records(a)) or (y and b.dtype == object and _records(b)):
            found = self.overloaded(op, [a, b])
            if found is not None:
                return found
        if op in ("+", "-"):
            if not (x and y):
                raise ModelError(f"{op!r} of an array and a single value; use '.{op}'.")
            return self.elementwise(op, a, b)
        if op == "*":
            return self.product(a, b) if x and y else self.elementwise(op, a, b)
        if op == "/":
            if y:
                raise ModelError("Division by an array; use './' for each element.")
            return self.elementwise(op, a, b)
        if op == "^":
            return self.matrix_power(a, b)
        if op in ("and", "or"):
            return self.elementwise(op, a, b)
        raise ModelError(f"Arrays cannot be compared with {op!r}.")

    def product(self, a: np.ndarray, b: np.ndarray) -> Any:
        if a.ndim > 2 or b.ndim > 2:
            raise ModelError(f"'*' is not defined for arrays of sizes {list(a.shape)} and {list(b.shape)}.")
        if a.shape[-1] != b.shape[0]:
            raise ModelError(f"Array sizes do not fit in '*': {list(a.shape)} and {list(b.shape)}.")
        if a.dtype.kind in "if" and b.dtype.kind in "if":
            return plain(a @ b)
        rows = a.reshape(1, -1) if a.ndim == 1 else a
        cols = b.reshape(-1, 1) if b.ndim == 1 else b
        rows, cols = boxed(rows), boxed(cols)
        out = np.empty((rows.shape[0], cols.shape[1]), dtype=object)
        for i in range(out.shape[0]):
            for j in range(out.shape[1]):
                out[i, j] = self.dot(rows[i], cols[:, j])
        if a.ndim == 1 and b.ndim == 1:
            return out[0, 0]
        return tight(out[0] if a.ndim == 1 else out[:, 0] if b.ndim == 1 else out)

    def dot(self, a: Iterable[Any], b: Iterable[Any]) -> Any:
        total: Any = None
        for x, y in zip(a, b):
            term = self.scalar("*", x, y)
            total = term if total is None else self.scalar("+", total, term)
        return 0.0 if total is None else total

    def matrix_power(self, a: Any, n: Any) -> np.ndarray:
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ModelError("'^' needs a square matrix; use '.^' for each element.")
        if isinstance(n, (Node, np.ndarray)) or not isinstance(n, int) or n < 0:
            raise ModelError("The power of a matrix must be an Integer that is not negative.")
        out = np.eye(len(a), dtype=np.int64 if a.dtype.kind == "i" else float)
        for _ in range(n):
            out = self.product(out, a)
        return out

    def negative(self, a: Any) -> Any:
        if isinstance(a, np.ndarray):
            return -a if a.dtype.kind in "if" else mapped(self.negative, a)
        return self.overloaded("-", [a]) if isinstance(a, Rec) else g.neg(a)

    def negation(self, a: Any) -> Any:
        return mapped(lambda v: self.overloaded("not", [v]) if isinstance(v, Rec) else g.not_(v), a)

    def total(self, values: Iterable[Any]) -> Any:
        out: Any = None
        for v in values:
            out = v if out is None else self.binary("+", out, v)
        return 0 if out is None else out


def _records(a: np.ndarray) -> bool:
    return a.size > 0 and isinstance(a.flat[0], Rec)


def choose(c: Any, a: Any, b: Any) -> Any:
    """`if c then a else b` for values of any structure."""
    if not isinstance(c, Node):
        return a if c else b
    if a is b:
        return a
    if isinstance(a, Rec) and isinstance(b, Rec):
        return Rec(a.type, {k: choose(c, v, b.fields[k]) for k, v in a.fields.items()})
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if np.shape(a) != np.shape(b):
            raise ModelError(f"The branches of an if-expression have different sizes: {_shape(a)} and {_shape(b)}.")
        return mapped(lambda x, y: choose(c, x, y), a, b)
    if a is None or b is None:  # not assigned in one branch
        return None
    return g.choose(c, a, b)


# ---------------------------------------------------------------------------------------------- indexing


def index(v: Any, subs: list[Any], where: str = "") -> Any:
    """`v[subs]`; None stands for `:`, and subscripts may be arrays or depend on variables."""
    if not isinstance(v, np.ndarray):
        raise ModelError(f"A single value has no subscripts{where}.")
    if len(subs) > v.ndim:
        raise ModelError(f"Too many subscripts: {len(subs)} for an array with {v.ndim} dimension(s){where}.")
    if any(isinstance(i, Node) for i in subs):
        return _variable_index(v, subs, where)
    if len(subs) == v.ndim and all(i.__class__ is int and 0 < i <= n for i, n in zip(subs, v.shape)):
        return plain(v[subs[0] - 1] if len(subs) == 1 else v[tuple([i - 1 for i in subs])])
    where_to = []
    for axis, i in enumerate(subs):
        size = v.shape[axis]
        if i is None:
            where_to.append(np.arange(size))
        elif isinstance(i, np.ndarray):
            if i.dtype.kind == "b" or i.dtype == object:
                raise ModelError(f"A subscript must be an Integer{where}.")
            if i.size and (i.min() < 1 or i.max() > size):
                raise ModelError(f"Subscript {int(i.min() if i.min() < 1 else i.max())} is outside 1:{size}{where}.")
            where_to.append(i.astype(np.int64) - 1)
        else:
            where_to.append(position(i, size, where))
    if all(isinstance(i, int) for i in where_to):
        return plain(v[tuple(where_to)])
    if len([1 for i in where_to if not isinstance(i, int)]) == 1:
        return v[tuple(where_to)]
    keep = tuple(slice(None) if isinstance(i, int) else i for i in where_to)
    out = v
    for axis in reversed(range(len(keep))):
        i = where_to[axis]
        out = np.take(out, i, axis=axis)
    return out


def position(i: Any, size: int, where: str = "") -> int:
    """A subscript counted from 0; enumerations and truth values count too."""
    if isinstance(i, bool):
        i = int(i) + 1
    elif isinstance(i, g.Literal):
        i = i.index
    if not isinstance(i, int):
        raise ModelError(f"A subscript must be an Integer, not {i!r}{where}.")
    if not 1 <= i <= size:
        raise ModelError(f"Subscript {i} is outside 1:{size}{where}.")
    return i - 1


def _variable_index(v: np.ndarray, subs: list[Any], where: str) -> Any:
    """The element is known only while the model runs: a choice between all of them."""
    axis = next(k for k, i in enumerate(subs) if isinstance(i, Node))
    i, size = subs[axis], v.shape[axis]
    if size == 0:
        raise ModelError(f"An empty array has no elements{where}.")
    options = [index(v, [*subs[:axis], k + 1, *subs[axis + 1 :]], where) for k in range(size)]
    out = options[-1]
    for k in reversed(range(size - 1)):
        if i.type == "B":
            test: Any = g.not_(i) if k == 0 else i
        else:
            literal = k + 1 if i.type == "I" else g.Literal(i.extra if isinstance(i.extra, g.EnumType) else None, k + 1)
            test = g.compare("==", i, literal)
        out = choose(test, options[k], out)
    return out


def assign_at(v: np.ndarray, subs: list[Any], new: Any, where: str = "") -> np.ndarray:
    """A copy of `v` in which the given part is replaced."""
    if len(subs) > v.ndim:
        raise ModelError(f"Too many subscripts{where}.")
    out = boxed(v).copy()
    if any(isinstance(i, Node) for i in subs):
        axis = next(k for k, i in enumerate(subs) if isinstance(i, Node))
        i = subs[axis]
        for k in range(v.shape[axis]):
            here = [*subs[:axis], k + 1, *subs[axis + 1 :]]
            old = index(out, here, where)
            out = assign_at(out, here, choose(g.compare("==", i, k + 1), new, old), where)
        return out
    ranges = []
    for axis, i in enumerate(subs):
        if i is None:
            ranges.append(np.arange(v.shape[axis]))
        elif isinstance(i, np.ndarray):
            ranges.append(np.array([position(plain(k), v.shape[axis], where) for k in i], dtype=np.int64))
        else:
            ranges.append(position(i, v.shape[axis], where))
    if all(isinstance(i, int) for i in ranges) and len(ranges) == v.ndim:
        if isinstance(new, np.ndarray):
            raise ModelError(f"An array is assigned to a single element{where}.")
        out[tuple(ranges)] = new
        return out
    full = [*ranges, *(np.arange(n) for n in v.shape[len(ranges) :])]
    shape = tuple(len(i) for i in full if not isinstance(i, int))
    if np.shape(new) != shape:
        raise ModelError(f"Array sizes differ: {_shape(new)} is assigned to a part of size {list(shape)}{where}.")
    grid = np.ix_(*[np.atleast_1d(i) for i in full])
    out[grid] = boxed(new).reshape([1 if isinstance(i, int) else len(i) for i in full])
    return out
