"""Variables that are only results: they are computed from the others by their formulas when somebody asks for them.

An angle, a loss, a sum for the report has no influence on the course of a model. The steps then need not be so short that
its own series holds, and its values are as exact as those of the variables in the formula.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from . import graph as g
from .graph import Node
from .program import _explicit
from .reduce import Uses

if TYPE_CHECKING:
    from .reduce import System


def _special(name: str) -> Callable:
    def f(x: np.ndarray) -> np.ndarray:
        from scipy import special

        return getattr(special, name)(x)

    return f


_ONE = {
    "neg": np.negative, "abs": np.abs, "sign": np.sign, "not": np.logical_not, "real": lambda x: x,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    **{n: getattr(np, n) for n in ("sin", "cos", "tan", "sinh", "cosh", "tanh", "exp", "log", "log10", "sqrt")},
    **{n: _special(n) for n in ("erf", "erfc", "gamma")},
}  # fmt: skip
_TWO = {
    "+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide, "^": np.power, "atan2": np.arctan2, "min": np.minimum,
    "max": np.maximum, "and": np.logical_and, "or": np.logical_or,
}  # fmt: skip
_COMPARE = {
    "<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal, "==": np.equal, "<>": np.not_equal,
}  # fmt: skip


def _known(n: Node) -> bool:
    """Whether `evaluate` can compute this operation. Conditions that make events stay with the solver, which finds the
    moment of the change."""
    if n.op in _COMPARE:
        return not n.extra
    if n.op in ("abs", "sign", "min", "max"):
        return n.type == "R"
    return n.op in _ONE or n.op in _TWO or n.op in ("var", "time", "pown", "if")


def split(system: System, needed: set[int]) -> dict[int, Any]:
    """The formulas of those variables that nothing else needs, by their ids."""
    must = set(needed)
    for x in system.alias.values():  # the derivative of a result comes from its series
        must |= {n.args[0].id for n in g.walk([x]) if n.op == "der"}
    texts = [c.message for c in system.checks] + [m for _, m in system.stops] + [x for a in system.actions for x in a[1:-1]]
    must |= {n.id for n in g.walk(texts) if n.op == "var"}
    of = {system.unknowns[k].id: b for b in system.blocks for k in b.unknowns}

    def reach(roots: list[int]) -> None:
        """All variables that these ones follow from stay as well."""
        while roots:
            b = of.pop(roots.pop(), None)
            if b is None:
                continue
            must.update(system.unknowns[k].id for k in b.unknowns)
            for i in b.equations:
                e = system.equations[i]
                for n in g.walk([e.left, e.right]):
                    if n.op == "var" and n.id in of:
                        must.add(n.id)
                        roots.append(n.id)

    reach(list(must))
    out: dict[int, Any] = {}
    for b in system.blocks:
        v = system.unknowns[b.unknowns[0]]
        if v.id in must:
            continue
        value = None
        if len(b.unknowns) == 1 and v.type == "R":
            e = system.equations[b.equations[0]]
            if all(map(_known, g.walk([e.left, e.right]))):
                value = _explicit(v, e, Uses(lambda n, v=v: 1 if n is v else 0))
        if value is None or not all(map(_known, g.walk([value]))):
            here = [system.unknowns[k].id for k in b.unknowns]
            must.update(here)
            reach(here)
        else:
            out[v.id] = value
    return {i: x for i, x in out.items() if i not in must}


class Formulas:
    """The formulas of one model in an order in which they can be computed."""

    def __init__(self, of: dict[int, Any]) -> None:
        self.of = of
        self.uses: dict[int, list[int]] = {}  # for each one the others that it needs directly

    def __call__(self, x: int, leaf: Callable[[Node], np.ndarray], known: dict[int, np.ndarray]) -> Any:
        """The values of one variable. `known` keeps the values of all variables that are met."""
        if not self.uses:
            for i, e in self.of.items():
                self.uses[i] = [n.id for n in g.walk([e]) if n.op == "var" and n.id in self.of]
        wanted, stack = {x}, [x]
        while stack:
            for i in self.uses[stack.pop()]:
                if i not in wanted and i not in known:
                    wanted.add(i)
                    stack.append(i)

        def value(n: Node) -> np.ndarray:
            if n.id not in known:
                known[n.id] = leaf(n)
            return known[n.id]

        for i in sorted(wanted, key=self._place) if len(wanted) > 1 else wanted:
            if i not in known:
                known[i] = evaluate(self.of[i], value)
        return known[x]

    def _place(self, x: int) -> int:
        if not hasattr(self, "places"):
            self.places = {i: k for k, i in enumerate(self.of)}
        return self.places[x]


def evaluate(root: Any, leaf: Callable[[Node], np.ndarray]) -> Any:
    """The values of an expression; `leaf` gives those of the variables."""
    done: dict[int, Any] = {}

    def value(a: Any) -> Any:
        return done[a.id] if isinstance(a, Node) else g.rank(a)

    with np.errstate(all="ignore"):
        for n in g._unknown([root], done):
            op = n.op
            if op in ("var", "time"):
                done[n.id] = leaf(n)
                continue
            a = [value(x) for x in n.args]
            if op == "if":
                done[n.id] = np.where(np.asarray(a[0]) != 0, a[1], a[2])
            elif op == "pown":
                done[n.id] = np.power(np.asarray(a[0], dtype=float), n.extra)
            elif op in _COMPARE:
                done[n.id] = _COMPARE[op](*a)
            elif op == "abs" or op in _ONE:
                done[n.id] = _ONE[op](np.asarray(a[0], dtype=bool if op == "not" else float))
            else:
                done[n.id] = _TWO[op](np.asarray(a[0], dtype=float), a[1])
    return value(root)
