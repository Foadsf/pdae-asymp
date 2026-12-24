"""Functions whose loops, indices or sizes depend on continuous variables.

Such a function has no fixed formula. For given arguments it takes one definite course, though, and along this course its
results are a formula in the arguments. The function is therefore run once with numbers; what it decides on the way is
recorded. The formula becomes a small program of its own for the kernel, which gives the exact series of the results.
Each step ends where one of the decisions would change, and the next one starts with a new course.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from . import graph as g
from .graph import ModelError, Node, Var

if TYPE_CHECKING:
    from .evaluate import Evaluator, FunctionType

SOLVER = "Modelica.Math.Nonlinear.solveOneNonlinearEquation"


class Oracle:
    """Decides with numbers while a function is run with symbols, and keeps a record."""

    def __init__(self, inputs: dict[int, Any]) -> None:
        self.values = inputs  # by the id of a node
        self.decisions: dict[int, tuple[Node, Any]] = {}
        self.solved: list[tuple[list[Var], list[Any], list[float]]] = []  # unknowns, what must be zero, values

    def value(self, root: Any) -> Any:
        if not isinstance(root, Node):
            return root
        done = self.values
        for n in g._unknown([root], done):
            done[n.id] = _number(n, tuple(done[a.id] if isinstance(a, Node) else a for a in n.args))
        return done[root.id]

    def decide(self, n: Node) -> Any:
        known = self.decisions.get(n.id)
        if known is None:
            v = self.value(n)
            if isinstance(v, float) and v != v:
                raise ModelError(f"{g.text(n)} has no value, but the course of a function depends on it.")
            known = self.decisions[n.id] = (n, v)
        return known[1]

    def solve(self, ev: Evaluator, t: FunctionType, given: dict[str, Any]) -> Any:
        """`solveOneNonlinearEquation`: its result is defined by f(u) = 0, not by the way of the search."""
        from .evaluate import _collect, _replaced

        def number(v: Any) -> Any:
            nodes: list[Node] = []
            _collect(v, nodes)
            return _replaced(v, {n.id: self.value(n) for n in nodes})

        ev.oracle = None
        try:
            u = float(ev._run(t, {k: number(v) for k, v in given.items()}))
        finally:
            ev.oracle = self
        unknown = Var("u")
        self.values[unknown.id] = u
        f = given["f"]
        free = [i.name for i in ev.function(f.elem).inputs if i.name not in f.given]
        rest = ev.call(f.elem, [], f.given | {free[0]: unknown})
        self.solved.append(([unknown], [rest], [u]))
        for a, b in ((given["u_min"], unknown), (unknown, given["u_max"])):
            self.decide(g.compare("<=", a, b, False))
        return unknown


def _moves(a: Any) -> bool:
    return isinstance(a, Node) and a.type == "R"


def _number(n: Node, args: tuple) -> Any:
    """The value of an operation; what has none is not a number."""
    try:
        if n.op == "table":
            return n.extra(args[0])
        if n.op == "tableslope":
            return n.extra.slope(args[0])
        if n.op == "table2" and not isinstance(n.extra, tuple):
            return n.extra(*args)
        if n.op == "all":
            return args
        if n.op == "call":
            args = (*args[0], *args[1:]) if args and isinstance(args[0], tuple) else args
            call, part = n.extra
            if isinstance(part, int):
                return call.compute(list(args))[part]
        if n.op == "gamma":
            return math.gamma(args[0])
        if n.op == "join":
            return str(args[0]) + str(args[1])
        if n.op == "string":
            from .evaluate import string_of

            return string_of(args[0], dict(n.extra or ()))
        v = g._rebuilt(n, args)
    except (ArithmeticError, ValueError):  # ModelError is one of them
        return math.nan
    if isinstance(v, Node):
        if n.op in ("var", "table2", "tablecurve", "call", "/"):
            return math.nan
        raise ModelError(f"The operation {n.op!r} is not possible in a function that depends on a continuous variable.")
    return v


class Family:
    """Calls of one function that differ in the variables only, like those for the segments of a pipe. They share the
    numbers of their derivatives and all formulas."""

    def __init__(self) -> None:
        self.wanted: list[tuple[int, tuple[int, ...]]] = []  # derivatives: number of the result, numbers of the arguments
        self.formulas: list[Formula] = []


class Formula:
    """The results of a function along one course, as a program."""

    def __init__(self, call: Any, args: list[Any], values: list[Any], top: int) -> None:
        from .flatten import Equation
        from .program import Group, Program

        self.top, self.wanted = top, len(call.wanted)
        inputs = {k: Var(f"input {k + 1}") for k, a in enumerate(args) if _moves(a)}
        self.moving = tuple(inputs)
        self.fixed = [(k, v) for k, v in enumerate(values) if k not in inputs]
        with g.apart():
            oracle = Oracle({x.id: float(values[k]) for k, x in inputs.items()})
            results = call.formula([inputs.get(k, v) for k, v in enumerate(values)], oracle)
            slopes = _Slopes(oracle, inputs)
            roots = [*results, *(slopes.of(results[part], ways) for part, ways in call.wanted)]
            self.program = p = Program(
                SimpleNamespace(
                    all_states=list(inputs.values()), unknowns=[u for us, _, _ in oracle.solved for u in us], discrete=[],
                    parameters=[],
                    time=None, flat=SimpleNamespace(open={}),
                ),
                top,
            )  # fmt: skip
            groups = [Group(us, [Equation(e, 0.0, call.name) for e in rests]) for us, rests, _ in oracle.solved]
            seen: set[int] = set()
            seenk: set[int] = set()
            self.plan = p.plan([])
            data = p.plans[self.plan]
            p._groups(data, groups, seen, seenk, True)
            self.decisions = [p.slot(n) for n, _ in oracle.decisions.values()]
            self.results = [p.slot(r) for r in roots]
            p._operations(data, [*self.decisions, *self.results], seen, seenk, True)
            p.watch(self.plan, self.plan, self.plan)
        self.inputs = np.array([p.slots[x.id] for x in inputs.values()], dtype=int)
        self.solved = [(p.slots[u.id], v) for us, _, x in oracle.solved for u, v in zip(us, x)]
        self.expected: np.ndarray | None = None

    def fits(self, call: Any, moving: tuple[int, ...], values: list[Any]) -> bool:
        return self.wanted == len(call.wanted) and self.moving == moving and all(values[k] == v for k, v in self.fixed)


class Course:
    """A formula with a kernel for one call."""

    def __init__(self, formula: Formula) -> None:
        from .kernel import Kernel

        self.formula, self.plan, self.inputs = formula, formula.plan, formula.inputs
        self.decisions, self.results = formula.decisions, formula.results
        self.kernel = k = Kernel(formula.program, formula.top)
        k.noise[:] = 0.0  # what is compared here may be small, such as the last term of a series
        for slot, v in formula.solved:
            k.c[slot, 0] = v

    @property
    def expected(self) -> np.ndarray:
        return self.formula.expected

    def start(self, x: np.ndarray) -> bool:
        """The values; false if the function takes another course there."""
        k = self.kernel
        k.live(True)
        k.hint[:] = np.nan
        k.c[self.inputs, 0] = x
        if k.values(self.plan):
            return False
        found = k.c[self.decisions, 0]
        if self.formula.expected is None:
            self.formula.expected = found
        return np.array_equal(found, self.formula.expected)


class _Slopes:
    """Derivatives of formulas in which some variables are defined by equations."""

    def __init__(self, oracle: Oracle, inputs: dict[int, Var]) -> None:
        self.oracle, self.inputs = oracle, inputs
        self.known: dict[int, dict[int, Any]] = {}
        self.matrices: dict[int, tuple] = {}

    def of(self, e: Any, ways: tuple[int, ...]) -> Any:
        for k in ways:
            if k not in self.inputs:
                return 0.0
            seeds = self._seeds(k)
            (e,) = g.forward([e], lambda n, s=seeds: s.get(n.id, 0.0) if n.op == "var" else None, {})
        return e

    def _seeds(self, k: int) -> dict[int, Any]:
        found = self.known.get(k)
        if found is None:
            found = self.known[k] = {self.inputs[k].id: 1.0}
            for block, (us, rests, _) in enumerate(self.oracle.solved):
                a = g.forward(rests, lambda n: found.get(n.id, 0.0) if n.op == "var" else None, {})
                if block not in self.matrices:
                    self.matrices[block] = self._factors(
                        [g.forward(rests, lambda n, u=u: float(n is u) if n.op == "var" else None, {}) for u in us]
                    )
                found.update(zip((u.id for u in us), self._solve(*self.matrices[block], [g.neg(e) for e in a])))
        return found

    def _factors(self, columns: list[list[Any]]) -> tuple[list[int], list[list[Any]]]:
        """Triangular factors of a small matrix of expressions; the numbers of the present course choose the pivots."""
        n = len(columns)
        m = [[columns[j][i] for j in range(n)] for i in range(n)]
        rows = list(range(n))
        scale = [max((abs(self.oracle.value(e)) for e in row), default=0.0) or 1.0 for row in m]
        for k in range(n):
            best = max(range(k, n), key=lambda i: abs(self.oracle.value(m[i][k])) / scale[i])
            for x in (m, rows, scale):
                x[k], x[best] = x[best], x[k]
            for i in range(k + 1, n):
                m[i][k] = f = g.div(m[i][k], m[k][k])
                for j in range(k + 1, n):
                    m[i][j] = g.sub(m[i][j], g.mul(f, m[k][j]))
        return rows, m

    @staticmethod
    def _solve(rows: list[int], m: list[list[Any]], right: list[Any]) -> list[Any]:
        n = len(rows)
        x = [right[i] for i in rows]
        for i in range(n):
            for j in range(i):
                x[i] = g.sub(x[i], g.mul(m[i][j], x[j]))
        for i in reversed(range(n)):
            for j in range(i + 1, n):
                x[i] = g.sub(x[i], g.mul(m[i][j], x[j]))
            x[i] = g.div(x[i], m[i][i])
        return x


class Traced:
    """One call in a program: its courses, of which the last ones are kept."""

    KEEP = 8

    def __init__(self, call: Any, args: list[Any], slots: list[int], top: int, number: int) -> None:
        self.call, self.args, self.top, self.number = call, args, top, number
        self.slots = np.array([s for s, a in zip(slots, args) if _moves(a)], dtype=int)
        self.moving = tuple(k for k, a in enumerate(args) if _moves(a))
        self.courses: list[Course] = []  # the last one is the present one
        self.problem = ""
        self.failed: tuple[tuple, str] | None = None  # the last arguments without a value, and why

    def course(self, c: np.ndarray, values: list[Any]) -> Course | None:
        """The course for the present arguments, with its values, or None if the function has none there."""
        x = c[self.slots, 0]
        self.problem = "" if np.all(np.isfinite(x)) else "An argument has no value."
        if self.problem:
            return None
        place = (x.tobytes(), len(self.call.wanted), *(values[k] for k, _ in enumerate(values) if k not in self.moving))
        if self.failed is not None and self.failed[0] == place:  # asked for by each of the results
            self.problem = self.failed[1]
            return None
        found = self._course(x, values)
        self.failed = (place, self.problem) if found is None else None
        return found

    def _course(self, x: np.ndarray, values: list[Any]) -> Course | None:
        for k in reversed(range(len(self.courses))):
            w = self.courses[k]
            if w.formula.fits(self.call, self.moving, values) and w.start(x):
                self.courses.append(self.courses.pop(k))
                return w
        try:
            formulas = self.call.family.formulas
            tried = [w.formula for w in self.courses]
            for f in reversed(formulas):
                if f.top == self.top and f not in tried and f.fits(self.call, self.moving, values) and (w := Course(f)).start(x):
                    break
            else:
                f = Formula(self.call, self.args, values, self.top)
                w = Course(f)
                if not w.start(x):
                    self.problem = f"The function {self.call.name!r} has no value there."
                    return None
                formulas.append(f)
                del formulas[: -4 * self.KEEP]
        except ModelError as exc:
            if type(exc) is not ModelError:  # what is not supported at all
                raise
            self.problem = str(exc)
            return None
        self.courses = [*self.courses[1 - self.KEEP :], w]
        return w


__all__ = ["Course", "Family", "Formula", "Oracle", "Traced"]
