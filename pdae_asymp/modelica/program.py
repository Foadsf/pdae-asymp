"""The equations of a model as lists of simple operations for the kernel."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import chain
from typing import Any

import numpy as np

from . import graph as g
from .flatten import Equation, Unsupported
from .graph import ModelError, Node, Var
from .reduce import System, Uses, bits, strong, summands
from .tables import CONSTANT, HOLD, Curve, Table2D

(ADD, SUB, NEG, MUL, SCALE, DIV, SQR, SQRT, POWC, EXP, LOG, SINCOS, SINHCOSH, TAN, TANH, INTEG, IF, COPY, ATAN2, DIVS, ATAN2N) = (
    range(1, 22)
)
(LT, LE, GT, GE, EQ, NE, NOT, AND, OR, FLOOR, CURVE, CALL, POW, HISTORY, BELT) = range(30, 45)
# Each order of the result needs the same order of the arguments only.
SEPARATE = frozenset((ADD, SUB, NEG, SCALE, COPY, DIVS, IF))
CONDITIONS = frozenset((LT, LE, GT, GE, EQ, NE, FLOOR, CURVE, HISTORY, BELT))
_COMPARE = {"<": LT, "<=": LE, ">": GT, ">=": GE, "==": EQ, "<>": NE}
_INTEGRALS = {"atan": 1, "asin": 2, "acos": 3, "asinh": 4, "acosh": 5, "atanh": 6, "erf": 7, "erfc": 8, "log10": 9}


@dataclass
class BlockData:
    """Equations that the kernel solves together."""

    unknown: list[int]
    residual: list[int]
    row: list[int]
    col: list[int]
    entry: list[int]
    ops0: list[int]
    opsj: list[int]
    opsk: list[int]
    linear: bool
    nominal: list[float]
    names: list[str] = field(default_factory=list)
    places: list[str] = field(default_factory=list)
    sweep: int = -1  # a plan that computes those unknowns which others determine explicitly
    opsd: list[int] | None = None  # of `opsk` those whose results are used again; None: all


@dataclass
class ConstraintData:
    state: list[int]
    residual: list[int]
    row: list[int]
    col: list[int]
    entry: list[int]
    ops0: list[int]
    opsj: list[int]
    weight: list[float]


@dataclass
class PlanData:
    """Steps: (0, operations for order 0, operations for the others), (1, target, source), (2, block), (3, loop)"""

    steps: list[tuple] = field(default_factory=list)


@dataclass
class LoopData:
    plan: int
    var: list[int]
    follows: list[int]
    early: int
    logical: list[bool]


@dataclass
class Group:
    """Unknowns with their equations; a group with `inner` is a loop through discrete variables."""

    unknown: list[Var]
    equations: list[Equation]
    inner: list[Group] = field(default_factory=list)
    discrete: bool = False


class Strings:
    """Texts as numbers, since the kernel knows numbers only."""

    def __init__(self) -> None:
        self.number: dict[str, int] = {}
        self.text: list[str] = []

    def __call__(self, text: str) -> int:
        if text not in self.number:
            self.number[text] = len(self.text)
            self.text.append(text)
        return self.number[text]


class Program:
    def __init__(self, system: System, top: int) -> None:
        self.system, self.top = system, top
        self.op: list[int] = []
        self.out: list[int] = []
        self.a: list[int] = []
        self.b: list[int] = []
        self.x: list[int] = []
        self.y: list[int] = []
        self.maker: list[int] = []  # for each slot the operation that computes it, or -1
        self.static: list[bool] = []  # constant between two events
        self.start: list[float] = []  # first values: those of the constants stay
        self.slots: dict[int, int] = {}
        self.constants: dict[float, int] = {}
        self.noise: list[float] = []  # differences below this are rounding errors
        self.quiet: list[int] = []  # for each condition: 1 if its change is no event
        self.curves: list[Curve] = []
        self.curve_number: dict[int, int] = {}
        self.calls: list[tuple] = []
        self.loud: set[int] = set()  # calls (by their id) whose change of course is an event
        self.blocks: list[BlockData] = []
        self.constraints: list[ConstraintData] = []
        self.plans: list[PlanData] = []
        self.loops: list[LoopData] = []
        self.pairs: dict[tuple, int] = {}
        self.pre: dict[int, tuple[int, int]] = {}
        self.pre_steps: list[int] = []  # those of them that belong to conditions and the like
        self.samples: list[tuple[int, Node]] = []
        self.belts: list[tuple] = []  # histories of the position and of both ends, the end, the contents at the beginning
        self.histories: list[int] = []  # variables whose past is needed
        self.strings = Strings()
        self.more: dict[int, list[int]] = {}  # arguments of the calls
        self.initial = self.input(True)
        self.terminal = self.input(True)
        self._turned: set[int] = set()  # denominators that `_mirrored` has made
        self.ends = False  # whether something depends on terminal()
        self.clock = self.input(False)
        for v in chain(system.all_states, system.unknowns):
            self.variable(v, False)
        for v, _, _ in system.discrete:
            self.variable(v, True)
        for v in (*system.parameters, *system.flat.open.values()):
            self.variable(v, True)

    # ------------------------------------------------------------------------------------------------ slots

    def input(self, static: bool, value: float = 0.0) -> int:
        self.maker.append(-1)
        self.static.append(static)
        self.start.append(value)
        return len(self.maker) - 1

    def variable(self, v: Var, static: bool) -> int:
        slot = self.slots[v.id] = self.input(static)
        return slot

    def encode(self, v: Any) -> float:
        if isinstance(v, str):
            return float(self.strings(v))
        return float(g.rank(v))

    def decode(self, v: float, kind: str, enum: Any = None) -> Any:
        if kind == "R":
            return float(v)
        if v != v:
            raise ModelError("A discrete value is not a number.")
        if kind == "B":
            return bool(v)
        if kind == "S":
            return self.strings.text[int(v)]
        return g.Literal(enum, int(v)) if kind == "E" else int(v)

    def constant(self, v: Any) -> int:
        value = self.encode(v)
        key = value if value or str(value)[0] != "-" else -0.0
        slot = self.constants.get(key) if value == value else None
        if slot is None:
            slot = self.constants[key] = self.input(True, value)
        return slot

    def emit(self, op: int, a: int = 0, b: int = 0, x: int = 0, y: int = -1, static: bool = False, extra: int = 0) -> int:
        """An operation with its result in a new slot, followed by `extra` more."""
        i = len(self.op)
        out = len(self.maker)
        for _ in range(1 + extra):
            self.maker.append(i)
            self.static.append(static)
            self.start.append(0.0)
        self.op.append(op)
        self.out.append(out)
        self.a.append(a)
        self.b.append(b)
        self.x.append(x)
        self.y.append(y)
        return out

    def condition(self, quiet: bool, noise: float = 0.0) -> int:
        self.quiet.append(int(quiet))
        self.noise.append(noise)
        return len(self.quiet) - 1

    def slot(self, root: Any) -> int:
        """Where the value of an expression is; its operations are added when it is new."""
        if not isinstance(root, Node):
            return self.constant(root)
        slots = self.slots
        if root.id not in slots:
            for n in g._unknown([root], slots):
                if n.id not in slots:
                    slots[n.id] = self.lower(n)
        return slots[root.id]

    # ------------------------------------------------------------------------------------------- operations

    def lower(self, n: Node) -> int:
        op, args = n.op, n.args
        if op == "var":
            raise ModelError(f"{n.name!r} is used, but nothing determines it.")
        if op == "belt":
            return self.belt(n)
        if op in ("pre", "sample", "delay", "initial", "terminal", "time", "edge"):
            return self.leaf(n)
        if op in ("abs", "min", "max", "sign", "div", "mod", "ceil", "atan2"):
            return self.rewritten(n)
        if op == "pown":
            return self.integer_power(args[0], n.extra)
        if op in ("table", "tableslope", "tablecurve"):
            return self.table(n)
        if op == "table2":
            return self.table2(n)
        s = [self.slot(a) for a in args]
        if op == "all":
            return self.call(n, s)
        fixed = all(self.static[i] for i in s)
        if op == "+":
            return self.emit(ADD, *s, static=fixed)
        if op == "-":
            return self.emit(SUB, *s, static=fixed)
        if op == "neg":
            return self.emit(NEG, *s, static=fixed)
        if op == "*":
            return self.product(*s)
        if op == "/":
            out = self.emit(DIVS if self.static[s[1]] else DIV, *s, static=fixed)
            other = None if self.static[s[1]] else self._mirrored(*args)
            if other is not None:
                u, value = other
                above = self.emit(GT, self.slot(u), self.constant(0.0))
                out = self.emit(IF, above, self.slot(value), out)
            return out
        if op in ("real", "ordinal"):
            return s[0]
        if op == "^":
            if fixed:
                return self.emit(POW, *s, static=True)
            if self.static[s[1]]:
                return self.emit(POWC, *s)
            return self.slot(g.function("exp", g.mul(args[1], g.function("log", args[0]))))
        if op == "if":
            return self.emit(IF, *s, static=fixed)
        if op in _COMPARE:
            # Next to a tie the answer from before holds, unless the two sides only jump: 4 == 4 is true at once.
            noise = -1.0 if _jumps(args[0]) and _jumps(args[1]) else 1e-15 * max(_size(args[0]), _size(args[1]))
            y = -1 if fixed else self.condition(not n.extra, noise)
            return self.emit(_COMPARE[op], *s, y=y, static=True)
        if op == "not":
            return self.emit(NOT, *s, static=True)
        if op in ("and", "or"):
            return self.emit(AND if op == "and" else OR, *s, static=True)
        if op in ("floor", "integer"):
            return self.emit(FLOOR, *s, y=-1 if fixed else self.condition(False), static=True)
        if op in ("sin", "cos"):
            return self.pair(SINCOS, s[0], fixed) + (op == "cos")
        if op in ("sinh", "cosh"):
            return self.pair(SINHCOSH, s[0], fixed) + (op == "cosh")
        if op in ("tan", "tanh"):
            return self.pair(TAN if op == "tan" else TANH, s[0], fixed)
        if op == "sqrt":
            return self.emit(SQRT, *s, static=fixed)
        if op == "exp":
            return self.emit(EXP, *s, static=fixed)
        if op == "log":
            return self.emit(LOG, *s, static=fixed)
        if op in _INTEGRALS:
            if fixed:
                return self.emit(INTEG, s[0], s[0], _INTEGRALS[op], static=True)
            return self.emit(INTEG, s[0], self.slot(self._slope(op, args[0])), _INTEGRALS[op])
        if not fixed and op != "nextevent" and n.type != "S":  # these are needed at events only
            if op != "call":
                raise Unsupported(f"The function {op!r} cannot depend on a continuous variable yet.")
            return self.call(n, s, False)
        return self.call(n, s)

    @staticmethod
    def _slope(op: str, a: Any) -> Any:
        if op == "log10":
            return g.div(1.0 / float(np.log(10.0)), a)
        return g._SLOPE[op](a, None)

    def _mirrored(self, top: Any, below: Any) -> tuple[Any, Any] | None:
        """u and another form of a/(b + c exp(u)), as in smooth steps: the higher orders of exp(u) are too large for numbers
        long before the quotient has any meaning but zero. a exp(-u)/(b exp(-u) + c) has no such trouble."""
        if not isinstance(below, Node) or below.op not in ("+", "-") or below.id in self._turned:
            return None
        terms, others, rest = summands(below)
        found = [n for n in others if n.op == "exp"]
        if len(found) != 1:
            return None
        u = found[0].args[0]
        for n, c in (*terms.items(), *others.items()):
            if n is not found[0]:
                rest = g.add(rest, g.mul(c, n))
        small = g.function("exp", g.neg(u))
        turned = g.add(g.mul(rest, small), others[found[0]])
        if isinstance(turned, Node):
            self._turned.add(turned.id)
        return u, g.div(g.mul(top, small), turned)

    def product(self, a: int, b: int) -> int:
        fa, fb = self.static[a], self.static[b]
        if a == b:
            return self.emit(SQR, a, static=fa)
        if fa and fb:
            return self.emit(MUL, a, b, static=True)
        return self.emit(SCALE, a, b) if fa else self.emit(SCALE, b, a) if fb else self.emit(MUL, a, b)

    def pair(self, op: int, a: int, fixed: bool) -> int:
        if (op, a) not in self.pairs:
            self.pairs[op, a] = self.emit(op, a, static=fixed, extra=1)
        return self.pairs[op, a]

    def integer_power(self, a: Any, n: int) -> int:
        if n < 0:
            return self.slot(g.div(1.0, g.power(a, -n)))
        if n == 1:
            return self.slot(a)
        half = self.slot(g.power(a, n // 2))
        square = self.product(half, half)
        return self.product(square, self.slot(a)) if n % 2 else square

    def rewritten(self, n: Node) -> int:
        """Operations that are a choice between simpler ones."""
        op, a = n.op, n.args
        real = n.type == "R"
        zero: Any = 0.0 if g.kind(a[0]) == "R" else 0
        if op == "abs":
            return self.slot(g.choose(g.compare(">=", a[0], zero, False), a[0], g.neg(a[0])))
        if op in ("min", "max"):
            return self.slot(g.choose(g.compare("<=" if op == "min" else ">=", a[0], a[1], False), a[0], a[1]))
        if op == "sign":
            return self.slot(g.choose(g.compare(">", a[0], zero), 1, g.choose(g.compare("<", a[0], zero), -1, 0)))
        if op == "ceil":
            return self.slot(g.neg(g.whole("floor", g.neg(a[0]))))
        if op == "atan2":
            y, x = a
            sy, sx = self.slot(y), self.slot(x)
            if self.static[sy] and self.static[sx]:
                return self.emit(POW, sy, sx, 1, static=True)
            r = g.add(g.power(y, 2), g.power(x, 2))
            # The angle jumps where y changes its sign (for x < 0), so this ends a step.
            up, down = (self.emit(o, sy, sx, self.slot(g.div(x, r)), self.slot(g.div(y, r))) for o in (ATAN2, ATAN2N))
            return self.emit(IF, self.slot(g.compare(">=", g.to_real(y), 0.0, False)), up, down)
        q = g.div(g.to_real(a[0]), g.to_real(a[1]))
        kind = "floor" if real else "integer"
        if op == "div":
            down, up = g.whole(kind, q), g.neg(g.whole(kind, g.neg(q)))
            return self.slot(g.choose(g.compare(">=", q, 0.0), down, up))
        return self.slot(g.sub(a[0], g.mul(g.whole(kind, q), a[1])))

    def leaf(self, n: Node) -> int:
        op = n.op
        if op == "time":
            return self.clock
        if op == "initial":
            return self.initial
        if op == "terminal":
            self.ends = True
            return self.terminal
        if op == "pre":
            slot = self.input(True)
            self.pre[n.id] = (slot, self.slot(n.args[0]))
            if n.type != "R":
                self.pre_steps.append(slot)
            return slot
        if op == "edge":  # nothing rises while the model is initialised
            b = n.args[0]
            return self.slot(g.and_(g.and_(b, g.not_(g.node("pre", (b,), "B"))), g.not_(g.node("initial", (), "B"))))
        if op == "sample":
            slot = self.input(True)
            self.samples.append((slot, n))
            return slot
        return self.delayed(n)

    def delayed(self, n: Node) -> int:
        """delay(...): the series of an earlier step, as a polynomial of the time that is meant."""
        if n.type != "R":
            raise Unsupported("delay(...) is supported for Real expressions only.")
        x, lag = n.args
        source = self.slot(x)
        if not isinstance(lag, Node) and lag <= 0:
            return source
        u = self.slot(g.sub(self.system.time, lag))
        # What changes at events only arrives in steps, and each of them is an event again.
        quiet = not self.static[source]
        p = self.emit(HISTORY, u, self.clock, self.past(source), self.condition(quiet), static=True, extra=self.top + 1)
        if not quiet:
            return p + 1
        return self.horner(self.emit(SUB, u, p), p + 1)

    def horner(self, w: int, first: int) -> int:
        """A polynomial of w; its coefficients are in the slots from `first` on."""
        value = first + self.top
        for k in range(self.top - 1, -1, -1):
            value = self.product(value, w)
            value = self.emit(ADD, value, first + k)
        return value

    def past(self, source: int) -> int:
        """The number of the history of a slot."""
        if source not in self.histories:
            self.histories.append(source)
        return self.histories.index(source)

    def belt(self, n: Node) -> int:
        """What leaves a belt, see spatialDistribution(...): the series of what came in, at the moment when it came in."""
        x, first, second, there = map(self.slot, n.args)
        far, places, contents = n.extra
        self.belts.append((*map(self.past, (x, first, second)), far, places, contents))
        r = self.emit(BELT, x, there, len(self.belts) - 1, self.condition(True), static=True, extra=2 * self.top + 4)
        self.static[r] = False
        return self.horner(self.emit(SUB, r, r + 1), r + 2)

    def call(self, n: Node, s: list[int], static: bool = True) -> int:
        """Something that only Python can compute: constant between two events, or with a series (see `trace.py`)."""
        self.calls.append(())
        guarded = n.op == "call" and n.extra[0].guard is not None  # its last argument
        out = self.emit(CALL, x=len(self.calls) - 1, y=s[-1] if guarded else -1, static=static)
        shared = isinstance(n.args[0], Node) and n.args[0].op == "all" if n.args else False
        self.calls[-1] = (n, [*self.more[self.maker[s[0]]], *s[1:]] if shared else s, out)
        # the kernel's scheduler follows `a` and `b` only
        self.a[-1] = s[0] if s else 0
        self.b[-1] = s[1] if len(s) > 1 else self.a[-1]
        self.more[len(self.op) - 1] = s
        return out

    # ----------------------------------------------------------------------------------------------- tables

    def curve(self, c: Curve, u: int) -> int:
        key = ("curve", id(c), u)
        if key not in self.pairs:
            if id(c) not in self.curve_number:
                self.curve_number[id(c)] = len(self.curves)
                self.curves.append(c)
            ends = max((abs(float(x)) for x in c.breaks if np.isfinite(x)), default=0.0)
            y = self.condition(False, 1e-15 * ends)
            self.pairs[key] = self.emit(CURVE, u, x=self.curve_number[id(c)], y=y, static=True, extra=4)
        return self.pairs[key]

    def table(self, n: Node) -> int:
        c: Curve = n.extra
        u = self.slot(n.args[0])
        p = self.curve(c, u)
        fixed = self.static[u]
        degree = 3 if np.any(c.coeffs[:, 3]) else 2 if np.any(c.coeffs[:, 2]) else 1 if np.any(c.coeffs[:, 1]) else 0
        if c.extrapolation != HOLD and degree == 0 and c.smooth != CONSTANT:
            degree = 1
        w = self.emit(SUB, u, p, static=fixed)
        coeffs = [p + 1 + k for k in range(4)]
        if n.op != "table":
            coeffs = [self.product(self.constant(float(k)), coeffs[k]) for k in range(1, 4)]
            degree -= 1
        if n.op == "tablecurve":
            coeffs = [coeffs[1], self.product(self.constant(2.0), coeffs[2])]
            degree -= 1
        if degree < 0:
            return self.constant(0.0)
        value = coeffs[degree]
        for k in range(degree - 1, -1, -1):
            value = self.product(value, w)
            value = self.emit(ADD, value, coeffs[k], static=self.static[value])
        return value

    def table2(self, n: Node) -> int:
        t, p, q = n.extra if isinstance(n.extra, tuple) else (n.extra, 0, 0)
        u, v = (self.slot(a) for a in n.args)
        cells = self.pairs.get(("cells", id(t), u, v))
        side = 4 if t.kind not in (CONSTANT, 1) else 2
        if cells is None:
            i, j = (self.curve(_steps(t, k), s) + 1 for k, s in ((0, u), (1, v)))
            cells = len(self.maker)
            for k in range(2 + side * side):
                self.call(_Cell(t, k, side), [i, j])
            self.pairs["cells", id(t), u, v] = cells
        x = self.emit(SUB, u, cells, static=self.static[u])
        y = self.emit(SUB, v, cells + 1, static=self.static[v])

        def falling(k: int, d: int) -> float:
            f = 1.0
            for i in range(d):
                f *= k - i
            return f

        def horner(coeffs: list[int], w: int, d: int) -> int:
            terms = [self.product(self.constant(falling(k, d)), c) for k, c in enumerate(coeffs)][d:]
            if not terms:
                return self.constant(0.0)
            value = terms[-1]
            for c in reversed(terms[:-1]):
                value = self.product(value, w)
                value = self.emit(ADD, value, c, static=self.static[value] and self.static[c])
            return value

        rows = [horner([cells + 2 + a * side + b for b in range(side)], y, q) for a in range(side)]
        return horner(rows, x, p)

    # ---------------------------------------------------------------------------------------------- schedule

    def arguments(self, i: int) -> list[int]:
        op = self.op[i]
        if op == CALL:
            return self.more.get(i, [])
        if op in (NEG, SQR, SQRT, EXP, LOG, SINCOS, SINHCOSH, TAN, TANH, COPY, NOT, FLOOR, CURVE, HISTORY):
            return [self.a[i]]
        if op == IF:
            return [self.a[i], self.b[i], self.x[i]]
        if op in (ATAN2, ATAN2N):
            return [self.a[i], self.b[i], self.x[i], self.y[i]]
        return [self.a[i], self.b[i]]

    def schedule(self, roots: Iterable[int], seen: set[int], higher: bool = False) -> list[int]:
        """Operations needed for some slots and not in `seen`, in a possible order; `higher`: those of order 1 and more.
        What is compared in a condition needs its higher orders as well, since the moment of a change follows from them."""
        out: list[int] = []
        for root in roots:
            i = self.maker[root]
            if i < 0 or i in seen:
                continue
            stack = [(i, iter(self.arguments(i)))]
            seen.add(i)
            while stack:
                i, rest = stack[-1]
                for s in rest:
                    k = self.maker[s]
                    if k >= 0 and k not in seen:
                        seen.add(k)
                        stack.append((k, iter(self.arguments(k))))
                        break
                else:
                    stack.pop()
                    if not (higher and self.static[self.out[i]]):
                        out.append(i)
        return out

    def split(self, ops: list[int], moving: set[int]) -> tuple[list[int], list[int]]:
        """Operations that do not depend on the slots in `moving`, and those that do."""
        fixed, free = [], []
        for i in ops:
            if any(s in moving for s in self.arguments(i)):
                free.append(i)
                moving |= self._outs([i])
            else:
                fixed.append(i)
        return fixed, free

    # ------------------------------------------------------------------------------------------------- plans

    def plan(self, groups: list[Group], orders: bool = True, seen: set[int] | None = None) -> int:
        """Steps that solve the groups one after the other."""
        data = PlanData()
        number = len(self.plans)
        self.plans.append(data)
        self._groups(data, groups, set() if seen is None else seen, set(), orders)
        return number

    def _groups(self, data: PlanData, groups: list[Group], seen0: set[int], seenk: set[int], orders: bool) -> None:
        for group in groups:
            if group.inner:
                self._loop(data, group, seen0)
            elif group.discrete:
                ((v, e),) = zip(group.unknown, group.equations)
                source = self.slot(e.right)
                self._operations(data, [source], seen0, seenk, orders)
                data.steps.append((1, self.slots[v.id], source))
            else:
                self._equations(data, group, seen0, seenk, orders)

    def _operations(self, data: PlanData, roots: list[int], seen0: set[int], seenk: set[int], orders: bool) -> None:
        now = self.schedule(roots, seen0)
        higher = self.schedule(roots, seenk, True) if orders else []
        if now or higher:
            data.steps.append((0, now, higher))

    def _loop(self, data: PlanData, group: Group, seen0: set[int]) -> None:
        """Discrete variables and equations that need each other."""
        first = [x for x in group.inner if not x.discrete]
        last = [x for x in group.inner if x.discrete]
        inner = self.plan([], False)
        sub = self.plans[inner]
        seen = set(seen0)
        # First the discrete variables that depend on others of their kind only, then the equations, then the variables
        # that depend on these: only the last ones have to be found by trial. Each uses the new values of those before.
        number = {x.unknown[0].id: k for k, x in enumerate(last)}
        uses = Uses(lambda n: 1 << number[n.id] if n.op == "var" and n.id in number else 0)
        needs = [bits(uses(x.equations[0].right)) for x in last]
        continuous = {v.id for x in first for v in x.unknown}
        touches = Uses(lambda n: 1 if n.op == "var" and n.id in continuous else 0)
        last = [last[k] for part in strong(needs) for k in part]
        late = [x for x in last if touches(x.equations[0].right)]
        early = [x for x in last if not touches(x.equations[0].right)]
        last = early + late
        number.clear()
        number.update({x.unknown[0].id: k for k, x in enumerate(last)})
        uses = Uses(lambda n: 1 << number[n.id] if n.op == "var" and n.id in number else 0)
        reach = []
        for k, x in enumerate(last):
            if k == len(early):
                self._groups(sub, first, seen, set(), False)
            source = self.slot(x.equations[0].right)
            ops = self.schedule([source], seen)
            if ops:
                sub.steps.append((0, ops, []))
            sub.steps.append((1, self.slots[x.unknown[0].id], source))
            mask = 1 << k
            for j in bits(uses(x.equations[0].right)):
                mask |= reach[j] if j < k else 1 << j
            reach.append(mask)
        if not late:
            self._groups(sub, first, seen, set(), False)
        follows = [reach[j] >> i & 1 for i in range(len(last)) for j in range(len(last))]
        loop = LoopData(
            inner, [self.slots[x.unknown[0].id] for x in last], follows, len(early),
            [x.unknown[0].type == "B" for x in last],
        )  # fmt: skip
        self.loops.append(loop)
        data.steps.append((3, len(self.loops) - 1))

    def _equations(self, data: PlanData, group: Group, seen0: set[int], seenk: set[int], orders: bool) -> None:
        unknown = group.unknown
        numbers = {v.id: k for k, v in enumerate(unknown)}
        uses = Uses(lambda n: 1 << numbers[n.id] if n.op == "var" and n.id in numbers else 0)
        if len(unknown) == 1:
            value = _explicit(unknown[0], group.equations[0], uses)
            if value is not None:
                source = self.slot(value)
                target = self.slots[unknown[0].id]
                self.static[target] = self.static[source]
                self._operations(data, [source], seen0, seenk, orders)
                data.steps.append((1, target, source))
                return
        f = [_difference(e) for e in group.equations]
        rows, cols, entries, straight = [], [], [], True
        for i, r in enumerate(f):
            for k, d in gradient(r, uses).items():
                if isinstance(d, Node) or d != 0:
                    rows.append(i)
                    cols.append(k)
                    entries.append(d)
                    straight = straight and not uses(d)
        targets = [self.slots[v.id] for v in unknown]
        residuals = [self.slot(r) for r in f]
        slopes = [self.slot(d) for d in entries]
        now = self.schedule(residuals, seen0)
        fixed, free = self.split(now, set(targets))
        # The derivatives are needed for order 0 only, so nothing else may rely on them having been computed.
        jacobian, moving = self.split(self.schedule(slopes, set(seen0)), {*targets, *self._outs(free)})
        higher = self.schedule(residuals, seenk, True) if orders else []
        before, after = self.split(higher, set(targets))
        if fixed or jacobian or before:
            data.steps.append((0, fixed + jacobian, before))
        sweep = -1
        if not straight and len(unknown) > 1:
            sweep = self._sweep(group, uses, seen0 - set(free))
        self.blocks.append(
            BlockData(
                targets, residuals, rows, cols, slopes, free, moving, after, straight,
                [nominal(v) for v in unknown], [v.name for v in unknown], [e.at for e in group.equations], sweep,
            )
        )  # fmt: skip
        data.steps.append((2, len(self.blocks) - 1))

    def _sweep(self, group: Group, uses: Uses, seen: set[int]) -> int:
        """An order in which most unknowns of a nonlinear block follow from a few of them (tearing). Newton's method then
        corrects those few, and the others are computed exactly after each correction."""
        ways: dict[int, list[tuple[int, Any, int]]] = {}  # unknown: number of the equation, value, what it needs
        needed: dict[int, int] = {}
        for i, e in enumerate(group.equations):
            for a, b in ((e.left, e.right), (e.right, e.left)):
                if isinstance(a, Node) and a.op == "neg":
                    a, b = a.args[0], g.neg(b)
                if isinstance(a, Var) and uses(a):
                    k = uses(a).bit_length() - 1
                    mask = uses(b)
                    if not mask >> k & 1:
                        ways.setdefault(k, []).append((i, b, mask))
                        for j in bits(mask):
                            needed[j] = needed.get(j, 0) + 1
        n = len(group.unknown)
        known, used = 0, set()
        order: list[tuple[int, Any]] = []
        left = set(range(n))
        while left:
            found = True
            while found:
                found = False
                for k in sorted(left & ways.keys()):
                    for i, value, mask in ways[k]:
                        if i not in used and not mask & ~known:
                            order.append((k, value))
                            used.add(i)
                            known |= 1 << k
                            left.discard(k)
                            found = True
                            break
            if left:
                v = group.unknown
                k = max(left, key=lambda j: (j not in ways, v[j].start is not None, needed.get(j, 0), -j))
                known |= 1 << k
                left.discard(k)
        if not order:
            return -1
        data = PlanData()
        self.plans.append(data)
        number = len(self.plans) - 1
        for k, value in order:
            source = self.slot(value)
            ops = self.schedule([source], seen)
            if ops:
                data.steps.append((0, ops, []))
            data.steps.append((1, self.slots[group.unknown[k].id], source))
        return number

    def watch(self, run: int, event: int, check: int) -> list[int]:
        """Only conditions in these plans can end a step. Returns those that are of interest at events only: what a when
        clause compares, for example, has no effect in between."""

        def conditions(ops: Iterable[int]) -> set[int]:
            return {i for i in ops if self.op[i] in CONDITIONS and self.y[i] >= 0}

        seen0, seenk = self.operations([run])
        self._refuse_closed(seen0)
        used = conditions(self.operations([run, check])[0])
        there = conditions(self.operations([event])[0]) - used
        used |= {i for i in there if not self.quiet[self.y[i]]}
        # What the conditions compare must be known in each step, even if only discrete equations use them, and so must the
        # conditions in there, like the sign in abs(x) > 1.
        now: list[int] = []
        while True:
            roots = sorted({s for i in used for s in self.arguments(i) if not self.static[s]})
            now += self.schedule(roots, seen0)
            seen0 = seen0 | set(now)
            if conditions(now) <= used:
                break
            used |= conditions(now)
        self._refuse_closed(now)
        self.compared = roots
        higher = self.schedule(roots, seenk, True)
        if now or higher:
            self.plans[run].steps.append((0, now, higher))
        watched = {self.y[i] for i in used}
        momentary = sorted({self.y[i] for i in there} - watched)
        self.quiet = [q if k in watched else 2 for k, q in enumerate(self.quiet)]
        return momentary

    def halves(self, run: int, slopes: list[int]) -> tuple[int, int] | None:
        """The plan in two parts: what the slopes of the states need, and the rest, which nothing in the first part uses."""
        steps = self.plans[run].steps
        if any(step[0] == 3 for step in steps):
            return None
        needed = set(slopes)

        def pick(ops: list[int]) -> tuple[list[int], list[int]]:
            first, second = [], []
            for i in reversed(ops):
                if needed.isdisjoint(self._outs([i])):
                    second.append(i)
                else:
                    first.append(i)
                    needed.update(self.arguments(i))
            return first[::-1], second[::-1]

        core, tail = PlanData(), PlanData()
        for step in reversed(steps):
            if step[0] == 0:
                # Operations of both lists use one another's lower orders, so that a second pass may find more.
                while True:
                    size = len(needed)
                    now, higher = pick(step[1]), pick(step[2])
                    if len(needed) == size:
                        break
                for data, k in ((core, 0), (tail, 1)):
                    if now[k] or higher[k]:
                        data.steps.append((0, now[k], higher[k]))
            elif step[0] == 1:
                (core if step[1] in needed else tail).steps.append(step)
                if step[1] in needed:
                    needed.add(step[2])
            else:
                b = self.blocks[step[1]]
                ops = {*b.ops0, *b.opsj, *b.opsk}
                there = not needed.isdisjoint(b.unknown) or not needed.isdisjoint(self._outs(ops))
                (core if there else tail).steps.append(step)
                if there:
                    needed.update(b.residual, b.entry)
                    for i in ops:
                        needed.update(self.arguments(i))
        if not tail.steps:
            return None
        core.steps.reverse()
        tail.steps.reverse()
        self.plans += [core, tail]
        return len(self.plans) - 2, len(self.plans) - 1

    def trim(self, run: int) -> None:
        """Find what need not be computed again for the higher orders once the unknowns of a block are there."""
        used: set[int] = {*self.histories, *self.compared}
        for i, op in enumerate(self.op):
            if op in CONDITIONS or op == CALL:
                used.update(self.arguments(i))
        blocks = []
        for step in self.plans[run].steps:
            if step[0] == 0:
                for i in step[2]:
                    used.update(self.arguments(i))
            elif step[0] == 1:
                used.add(step[2])
            elif step[0] == 2:
                blocks.append(self.blocks[step[1]])
        inside = [{s for i in b.opsk for s in self.arguments(i)} for b in blocks]
        count: dict[int, int] = {}
        for s in chain.from_iterable(inside):
            count[s] = count.get(s, 0) + 1
        for b, own in zip(blocks, inside):
            needed = {s for s in self._outs(b.opsk) if s in used or count.get(s, 0) > (s in own)}
            for i in b.opsk:
                if self.op[i] not in SEPARATE:  # it takes lower orders of what it uses, or of itself
                    needed.update(self.arguments(i))
                    if self.op[i] not in (MUL, SQR):
                        needed.add(self.out[i])
            keep = []
            for i in reversed(b.opsk):
                if not needed.isdisjoint(self._outs([i])):
                    keep.append(i)
                    needed.update(self.arguments(i))
            b.opsd = keep[::-1]

    def _outs(self, ops: Iterable[int]) -> set[int]:
        more = {SINCOS: 2, SINHCOSH: 2, TAN: 2, TANH: 2, CURVE: 5, HISTORY: 3 + self.top, BELT: 5 + 2 * self.top}
        return {s for i in ops for s in range(self.out[i], self.out[i] + more.get(self.op[i], 1))}

    def _refuse_closed(self, ops: Iterable[int]) -> None:
        """At events, the value of any function will do; in between, its series is needed."""
        for i in ops:
            if self.op[i] == CALL and not self.static[self.out[i]] and self.calls[self.x[i]][0].extra[0].closed:
                name = self.calls[self.x[i]][0].extra[0].name
                raise Unsupported(f"The function {name!r} cannot depend on a continuous variable; only its values are known.")

    def operations(self, plans: list[int]) -> tuple[set[int], set[int]]:
        """All operations of some plans: for order 0 and for the others."""
        used: set[int] = set()
        higher: set[int] = set()
        todo = list(plans)
        while todo:
            for step in self.plans[todo.pop()].steps:
                if step[0] == 0:
                    used.update(step[1])
                    higher.update(step[2])
                elif step[0] == 2:
                    b = self.blocks[step[1]]
                    used.update(b.ops0)
                    higher.update(b.opsk)
                    if b.sweep >= 0:
                        todo.append(b.sweep)
                elif step[0] == 3:
                    todo.append(self.loops[step[1]].plan)
        return used, higher

    def constrain(self, constraints: list[Equation], states: list[Var]) -> None:
        """Equations between states; groups that share no state are treated apart."""
        numbers = {v.id: k for k, v in enumerate(states)}
        uses = Uses(lambda n: 1 << numbers[n.id] if n.op == "var" and n.id in numbers else 0)
        masks = [uses(e.left, e.right) for e in constraints]
        groups: list[tuple[int, list[int]]] = []
        for i, m in enumerate(masks):
            if not m:
                continue
            joined, members = m, [i]
            rest = []
            for mask, others in groups:
                if mask & m:
                    joined |= mask
                    members = others + members
                else:
                    rest.append((mask, others))
            groups = [*rest, (joined, sorted(members))]
        for mask, members in groups:
            vs = [states[k] for k in bits(mask)]
            local = {v.id: k for k, v in enumerate(vs)}
            inner = Uses(lambda n, local=local: 1 << local[n.id] if n.op == "var" and n.id in local else 0)
            f = [_difference(constraints[i]) for i in members]
            rows, cols, entries = [], [], []
            for i, r in enumerate(f):
                for k, d in gradient(r, inner).items():
                    if isinstance(d, Node) or d != 0:
                        rows.append(i)
                        cols.append(k)
                        entries.append(self.slot(d))
            residuals = [self.slot(r) for r in f]
            seen: set[int] = set()
            ops0 = self.schedule(residuals, seen)
            opsj = self.schedule(entries, seen)
            self.constraints.append(
                ConstraintData(
                    [self.slots[v.id] for v in vs], residuals, rows, cols, entries, ops0, opsj, [nominal(v) for v in vs]
                )
            )


class _Cell(Node):
    """One coefficient of the cell of a table in two dimensions."""

    __slots__ = ("table", "part", "side")

    def __init__(self, table: Table2D, part: int, side: int) -> None:
        super().__init__("cell", (), "R")
        self.table, self.part, self.side = table, part, side


def _steps(t: Table2D, axis: int) -> Curve:
    """The number of the interval of an axis, as a curve."""
    found = getattr(t, "_step_curves", None)
    if found is None:
        found = []
        for grid in (t.x, t.y):
            n = len(grid)
            if n == 1:
                c = Curve(np.array([grid[0], grid[0] + 1.0]), np.array([0.0, 0.0]), CONSTANT, 1)
            else:
                c = Curve(grid, np.arange(n, dtype=float), CONSTANT, 1)
                c.coeffs = np.column_stack([np.arange(len(c.coeffs), dtype=float), np.zeros((len(c.coeffs), 3))])
                c = _Before(c)
            found.append(c)
        t._step_curves = found
    return found[axis]


def _Before(c: Curve) -> Curve:
    """The same steps with -1 on the left of the first point."""
    c.breaks = np.concatenate([[c.breaks[0] - 1.0], c.breaks])
    c.coeffs = np.vstack([[-1.0, 0.0, 0.0, 0.0], c.coeffs])
    return c


def _jumps(x: Any) -> bool:
    """Whether a quantity is constant but for jumps."""
    todo, seen = [x], set()
    while todo:
        x = todo.pop()
        if not isinstance(x, Node) or g.kind(x) != "R" or x.id in seen or x.op == "pre":
            continue
        seen.add(x.id)
        if len(seen) > 50 or isinstance(x, Var) and x.variability not in ("parameter", "constant", "discrete"):
            return False
        if x.op in ("if", "+", "-", "*", "/", "neg"):
            todo += x.args[1:] if x.op == "if" else x.args
        elif not isinstance(x, Var):
            return False
    return True


def _size(x: Any) -> float:
    """The usual size of what is compared."""
    if not isinstance(x, Node):
        return abs(float(g.rank(x))) if not isinstance(x, str) else 0.0
    if x.op == "neg":
        x = x.args[0]
    return nominal(x) if isinstance(x, Var) else 1.0


def nominal(v: Var) -> float:
    """The usual size of a variable, for deciding when a correction is small."""
    x = v.nominal
    if x is None and v.variability == "parameter":  # found while the model is initialised, from a value that is given
        x = v.start
    return abs(float(x)) if isinstance(x, (int, float)) and x and abs(x) < 1e100 else 1.0


def _difference(e: Equation) -> Any:
    kinds = g.kind(e.left), g.kind(e.right)
    if any(k not in "RI" for k in kinds):
        raise ModelError(f"The equation {e!r} cannot be solved together with others.")
    return g.sub(e.left, e.right)


def _explicit(v: Var, e: Equation, uses: Uses) -> Any:
    """What `v` is equal to if the equation is linear in it, else None."""
    if e.left is v and not uses(e.right):
        return e.right
    if e.right is v and not uses(e.left):
        return e.left
    if g.kind(e.left) not in "RI" or g.kind(e.right) not in "RI":
        return None
    f = g.sub(e.left, e.right)
    try:
        d = gradient(f, uses).get(0, 0.0)
    except g.NoDerivative:
        return None
    if uses(d) or not isinstance(d, Node) and d == 0:
        return None
    (rest,) = g.substitute([f], {v.id: 0.0})
    if not isinstance(d, Node) and abs(d) == 1.0:
        return g.neg(rest) if d > 0 else rest
    if any(n.op == "if" for n in g.walk([d])):  # it may be zero in one of its branches
        return None
    try:
        return g.div(g.neg(rest), d)
    except ModelError:
        return None


def gradient(root: Any, uses: Uses) -> dict[int, Any]:
    """Derivatives with respect to the variables that `uses` knows, by the number of their bit (reverse mode)."""
    if not isinstance(root, Node) or not uses(root):
        return {}
    order = [n for n in g.walk([root]) if uses.memo.get(n.id, 0)] if root.op != "var" else [root]
    slopes: dict[int, Any] = {root.id: 1.0}
    out: dict[int, Any] = {}
    for n in reversed(order):
        d = slopes.pop(n.id, None)
        if d is None:
            continue
        if n.op == "var":
            out[uses.memo[n.id].bit_length() - 1] = d
            continue
        done = None
        for k, a in enumerate(n.args):
            if not isinstance(a, Node) or not uses.memo.get(a.id, 0) or a is done:
                continue
            p = g.partial(n, k)
            if n.op == "*" and n.args[0] is n.args[1]:
                p, done = g.mul(2.0, a), a
            elif n.op in ("+", "/", "^", "atan2") and n.args[0] is n.args[1]:
                p, done = g.add(p, g.partial(n, 1)), a
            part = g.mul(d, p)
            before = slopes.get(a.id)
            slopes[a.id] = part if before is None else g.add(before, part)
    return out


def groups_of(unknown: list[Var], equations: list[Equation], partner: list[int], discrete: set[int]) -> list[Group]:
    """Equations sorted into groups that can be solved in order. `partner[k]` is the equation of unknown k; discrete
    variables stand alone on the left of theirs."""
    numbers = {v.id: k for k, v in enumerate(unknown)}
    uses = Uses(lambda n: 1 << numbers[n.id] if n.op == "var" and n.id in numbers else 0)
    needs = []
    for k, _ in enumerate(unknown):
        e = equations[partner[k]]
        needs.append(bits(uses(e.right) if k in discrete else uses(e.left, e.right) & ~(1 << k)))
    out = []
    for members in strong(needs):
        steps = [k for k in members if k in discrete]
        if not steps:
            out.append(Group([unknown[k] for k in members], [equations[partner[k]] for k in members]))
        elif len(members) == 1 and members[0] not in needs[members[0]]:
            out.append(Group([unknown[members[0]]], [equations[partner[members[0]]]], discrete=True))
        else:
            rest = [k for k in members if k not in discrete]
            place = {k: i for i, k in enumerate(rest)}
            inner = [
                Group([unknown[rest[i]] for i in part], [equations[partner[rest[i]]] for i in part])
                for part in strong([[place[j] for j in needs[k] if j in place] for k in rest])
            ]
            inner += [Group([unknown[k]], [equations[partner[k]]], discrete=True) for k in steps]
            out.append(Group([], [], inner))
    return out


__all__ = ["Group", "Program", "gradient", "groups_of"]
