"""Arrays: every array expression is written out as single values while the model is read."""

from __future__ import annotations

from typing import Any

import sympy as sp

from .classes import ScopedExpr
from .expressions import (
    ArrayExpr,
    BinExpr,
    CallExpr,
    ComprehensionExpr,
    IdentExpr,
    IfExpr,
    IndexExpr,
    MemberExpr,
    ParseError,
    RangeExpr,
    UnaryExpr,
    operations,
)

_ARRAY_FUNCTIONS = {
    "array", "linspace", "fill", "zeros", "ones", "identity", "sum", "product", "min", "max", "diagonal", "transpose", "cross",
}  # fmt: skip


_OPERATORS = {"grad", "div", "curl", "laplacian"}


class UndeclaredName(ParseError):
    """A name that may still be declared further down."""


class ArrayReader:
    """Array expressions of the model parser, which looks up names and lowers single values."""

    def _dims(self, path: str) -> tuple[int, ...] | None:
        """Size of an array of variables, None for anything else."""
        frame = self.scope.frame
        if frame is not None and path in frame.names:
            return frame.arrays.get(path)
        full = self._find(path)
        return self._arrays.get(full) if full and full not in self._components else None

    def _expand(self, node: Any) -> Any:
        """Write out arrays: the result is an `ArrayExpr` of single values, or the node itself if it is one value."""
        if isinstance(node, ScopedExpr):
            with self._within(node.scope):
                inner = self._expand(node.node)
            return elementwise(lambda v: v if isinstance(v, sp.Basic) else ScopedExpr(v, node.scope), inner)
        if isinstance(node, (IdentExpr, MemberExpr)):
            path = self._path(node)
            dims = self._dims(path)
            return node if dims is None else _array_of(path, (), dims)
        if isinstance(node, IndexExpr):
            whole = isinstance(node.base, (IdentExpr, MemberExpr))
            dims = self._dims(self._path(node.base)) if whole else None
            ranges = any(isinstance(i, RangeExpr) for i in node.indices)
            if whole and not ranges and (dims is None or len(dims) == len(node.indices)):
                return node
            return self._select(self._expand(node.base), node.indices)
        if isinstance(node, ArrayExpr):
            return ArrayExpr([self._expand(i) for i in node.items])
        if isinstance(node, ComprehensionExpr):
            return self._comprehension(node)
        if isinstance(node, UnaryExpr):
            return elementwise(lambda v: UnaryExpr(node.op, v), self._expand(node.operand))
        if isinstance(node, BinExpr):
            first, steps = operations(node)
            value = self._expand(first)
            for step in steps:
                right = self._expand(step.right)
                if step.op == "*" and isinstance(value, ArrayExpr) and isinstance(right, ArrayExpr):
                    value = _matrix_product(value, right)
                else:
                    value = elementwise(lambda a, b, op=step.op: BinExpr(op, a, b), value, right)
            return value
        if isinstance(node, IfExpr):
            conditions = [c for c, _ in node.branches]
            values = [self._expand(v) for v in (*(v for _, v in node.branches), node.otherwise)]
            return elementwise(lambda *v: IfExpr(list(zip(conditions, v)), v[-1]), *values)
        if isinstance(node, CallExpr):
            return self._expand_call(node)
        return node

    def _comprehension(self, node: ComprehensionExpr) -> ArrayExpr:
        out, shadowed = [], self._loop_vars.get(node.name)
        for value in self._loop_values(node.bounds):
            self._loop_vars[node.name] = value
            out.append(elementwise(self.lower, self._expand(node.item)))
        self._loop_vars.pop(node.name, None)
        if shadowed is not None:
            self._loop_vars[node.name] = shadowed
        return ArrayExpr(out)

    def _expand_call(self, node: CallExpr) -> Any:
        name = node.callee.name if isinstance(node.callee, IdentExpr) else ""
        cls = self._function_of(node)
        if cls is not None:
            return self._call_function(cls, node)[0]
        if name == "size" or name in ("pre", "sample") or node.kwargs:
            return node
        if name in _OPERATORS and self._find(name) is None:
            return self._operator(name, node.args)
        if name in _ARRAY_FUNCTIONS and self._find(name) is None:
            return self._array_function(name, node.args)
        callee = self._expand(node.callee) if self._find(name) else node.callee
        args = [self._expand(a) for a in node.args]
        return elementwise(lambda f, *a: CallExpr(f, list(a), {}), callee, *args)

    def _array_function(self, name: str, args: list[Any]) -> Any:
        if not args:
            raise ParseError(f"{name}(...) needs an argument.")
        if name == "array":
            return self._expand(args[0] if isinstance(args[0], ComprehensionExpr) else ArrayExpr(args))
        if name == "linspace" and len(args) == 3:
            lo, hi, n = self.lower(args[0]), self.lower(args[1]), self._lower_int(args[2], "Array size")
            return ArrayExpr([lo + (hi - lo) * sp.Rational(k, max(n - 1, 1)) for k in range(n)])
        if name in ("fill", "zeros", "ones"):
            value = self._expand(args[0]) if name == "fill" else sp.Integer(name == "ones")
            for size in reversed(args[1:] if name == "fill" else args):
                value = ArrayExpr([value] * self._lower_int(size, "Array size"))
            return value
        if name == "identity":
            n = self._lower_int(args[0], "Array size")
            return ArrayExpr([ArrayExpr([sp.Integer(i == k) for k in range(n)]) for i in range(n)])
        given = [elementwise(self.lower, self._expand(a)) for a in args]
        if name in ("min", "max") and not isinstance(given[0], ArrayExpr):
            return CallExpr(IdentExpr(name), given, {})
        if not isinstance(given[0], ArrayExpr):
            raise ParseError(f"{name}(...) needs an array.")
        if name in ("sum", "product", "min", "max"):
            combine = {"sum": sp.Add, "product": sp.Mul, "min": sp.Min, "max": sp.Max}[name]
            return combine(*_leaves(given[0]))
        if name == "diagonal":
            v = given[0].items
            return ArrayExpr([ArrayExpr([x if i == k else sp.Integer(0) for k in range(len(v))]) for i, x in enumerate(v)])
        if name == "transpose":
            return ArrayExpr([ArrayExpr(list(column)) for column in zip(*(row.items for row in given[0].items))])
        a, b = (g.items for g in given)  # cross
        if len(a) != 3 or len(b) != 3:
            raise ParseError("cross(...) needs two arrays of size 3.")
        return ArrayExpr([a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3] for k in range(3)])

    def _select(self, node: Any, indices: list[Any]) -> Any:
        """`node[indices]`, where an index may be a range."""
        if not indices:
            return node
        if not isinstance(node, ArrayExpr):
            raise ParseError("Too many indices for an array.")
        first, rest, n = indices[0], indices[1:], len(node.items)
        if isinstance(first, RangeExpr):
            chosen = self._range(first.bounds) if first.bounds else range(1, n + 1)
            if any(not 1 <= k <= n for k in chosen):
                raise ParseError(f"Index range is out of range for an array of size {n}.")
            return ArrayExpr([self._select(node.items[k - 1], rest) for k in chosen])
        k = self._lower_int(first, "Array index")
        if not 1 <= k <= n:
            raise ParseError(f"Index {k} is out of range for an array of size {n}.")
        return self._select(node.items[k - 1], rest)

    def _path(self, node: Any) -> str:
        """`cell[2].T[1]` as text, with the values of the indices."""
        if isinstance(node, IdentExpr):
            return node.name
        if isinstance(node, MemberExpr):
            return f"{self._path(node.base)}.{node.name}"
        if not isinstance(node, IndexExpr):
            raise ParseError("Only variables and their elements can stand here.")
        name = self._path(node.base)
        idx = [self._lower_int(i, "Array index") for i in node.indices]
        frame = self.scope.frame
        dims = frame.arrays.get(name) if frame is not None and name in frame.names else self._arrays.get(self._find(name) or "")
        if dims is None:
            raise UndeclaredName(f"{name!r} is not a declared array.")
        if len(idx) != len(dims) or any(not 1 <= i <= d for i, d in zip(idx, dims)):
            raise ParseError(f"Index {idx} is out of range for {name}{list(dims)}.")
        return f"{name}[{','.join(map(str, idx))}]"

    def _evaluate(self, node: Any) -> Any:
        """The value of an expression, an `ArrayExpr` of values for an array."""
        return elementwise(lambda v: sp.sympify(self.lower(v)), self._expand(node))


def elementwise(combine, *nodes: Any) -> Any:
    sizes = {len(n.items) for n in nodes if isinstance(n, ArrayExpr)}
    if not sizes:
        return combine(*nodes)
    if len(sizes) > 1:
        raise ParseError(f"Arrays of different sizes {sorted(sizes)} cannot be combined.")
    rows = zip(*(n.items if isinstance(n, ArrayExpr) else [n] * max(sizes) for n in nodes))
    return ArrayExpr([elementwise(combine, *row) for row in rows])


def _array_of(path: str, index: tuple[int, ...], dims: tuple[int, ...]) -> Any:
    """The names of all elements of an array."""
    if not dims:
        return IdentExpr(f"{path}[{','.join(map(str, index))}]")
    return ArrayExpr([_array_of(path, (*index, k), dims[1:]) for k in range(1, dims[0] + 1)])


def _leaves(node: Any) -> list[Any]:
    return [x for i in node.items for x in _leaves(i)] if isinstance(node, ArrayExpr) else [node]


def _matrix_product(a: ArrayExpr, b: ArrayExpr) -> Any:
    """`a * b` of Modelica: scalar product, matrix times vector, or matrix times matrix."""

    def dot(x: list[Any], y: list[Any]) -> Any:
        if len(x) != len(y):
            raise ParseError(f"Arrays of different sizes {[len(x), len(y)]} cannot be multiplied.")
        total = BinExpr("*", x[0], y[0])
        for p, q in zip(x[1:], y[1:]):
            total = BinExpr("+", total, BinExpr("*", p, q))
        return total

    rows = [r.items for r in a.items] if isinstance(a.items[0], ArrayExpr) else None
    columns = list(zip(*(r.items for r in b.items))) if isinstance(b.items[0], ArrayExpr) else None
    if rows is None and columns is None:
        return dot(a.items, b.items)
    if columns is None:
        return ArrayExpr([dot(r, b.items) for r in rows])
    if rows is None:
        return ArrayExpr([dot(a.items, list(c)) for c in columns])
    return ArrayExpr([ArrayExpr([dot(r, list(c)) for c in columns]) for r in rows])


def equation_pairs(left: Any, right: Any, line: int) -> list[tuple[Any, Any]]:
    """Both sides of an equation, element by element."""
    if not isinstance(left, ArrayExpr) and not isinstance(right, ArrayExpr):
        return [(left, right)]
    n = {len(e.items) for e in (left, right) if isinstance(e, ArrayExpr)}
    scalar = next((e for e in (left, right) if not isinstance(e, ArrayExpr)), None)
    if len(n) != 1 or scalar is not None:
        raise ParseError(f"Array sizes differ in the equation at line {line}.")
    return [p for a, b in zip(left.items, right.items) for p in equation_pairs(a, b, line)]
