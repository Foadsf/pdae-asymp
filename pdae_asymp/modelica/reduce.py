"""From a flat model to a system that can be solved step by step.

Equal and constant variables are removed first. The signature method (Pryce 2001) then tells how often each remaining
equation must be differentiated and up to which derivative each variable is an unknown. The lower derivatives are the
states; equations between states alone are kept as constraints. Sorting into blocks finishes the preparation.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import graph as g
from .flatten import Equation, Flat
from .graph import ModelError, Node, NotDetermined, Var

_SELECT = {"never": -2, "avoid": -1, "": 0, "default": 0, "prefer": 1, "always": 2}
_LEAVES = frozenset(("var", "der", "pre", "edge", "sample", "initial", "terminal", "time", "delay", "belt"))


def discrete(v: Var) -> bool:
    return v.type != "R" or v.variability == "discrete"


def der(v: Any) -> Any:
    """The time derivative of a variable, of its negative or of one of its derivatives."""
    if not isinstance(v, Node):
        return 0.0
    if v.op == "neg":
        return g.neg(der(v.args[0]))
    if v.op == "der":
        return g.node("der", v.args, "R", (v.extra or 1) + 1)
    return g.node("der", (v,), "R", 1)


def _again(n: Node, args: tuple) -> Any:
    """`graph.rebuild` for the operators that act on variables."""
    op, a = n.op, args[0] if args else None
    if op == "der":
        for _ in range(n.extra or 1):
            a = der(a)
        return a
    if op == "pre":
        if not isinstance(a, Node):
            return a
        return g.neg(_again(n, (a.args[0],))) if a.op == "neg" else g.node("pre", (a,), a.type)
    if op == "edge":
        return g.node("edge", (a,), "B") if isinstance(a, Node) else False
    if op == "delay":
        if not isinstance(a, Node):
            return a
        return g.neg(_again(n, (a.args[0], args[1]))) if a.op == "neg" else g.node("delay", args, n.type, n.extra)
    if op == "belt":
        return g.node(op, args, n.type, n.extra)
    return g.rebuild(n, args)


def replace(roots: Iterable[Any], new: Callable[[Node], Any], done: dict[int, Any]) -> list[Any]:
    """Every node for which `new` gives something other than None is replaced; `done` keeps the results."""
    roots = list(roots)
    for n in g._unknown(roots, done):
        found = new(n)
        if found is None:
            args = tuple(done[a.id] if isinstance(a, Node) else a for a in n.args)
            same = all(x is y for x, y in zip(args, n.args))
            found = n if same and (n.op != "der" or n.extra) else _again(n, args)
        done[n.id] = found
    return [done[r.id] if isinstance(r, Node) else r for r in roots]


class Uses:
    """Which leaves an expression contains, as the bits of a number."""

    def __init__(self, bit: Callable[[Node], int]) -> None:
        self.bit = bit
        self.memo: dict[int, int] = {}

    def __call__(self, *roots: Any) -> int:
        memo, out = self.memo, 0
        for root in roots:
            if not isinstance(root, Node):
                continue
            stack = [root]
            while stack:
                n = stack[-1]
                if n.id in memo:
                    stack.pop()
                    continue
                if n.op in _LEAVES:
                    memo[n.id] = self.bit(n)
                    if n.op == "edge" or n.op == "delay":  # needs the present truth value, or the delay itself
                        memo[n.id] |= self(n.args[n.op == "delay"])
                    elif n.op == "belt":  # the position and its direction now, the other two in the past only
                        memo[n.id] |= self(n.args[0], n.args[3])
                    stack.pop()
                    continue
                total, ready = 0, True
                for a in n.args:
                    if isinstance(a, Node):
                        known = memo.get(a.id)
                        if known is None:
                            stack.append(a)
                            ready = False
                        else:
                            total |= known
                if ready:
                    memo[n.id] = total
                    stack.pop()
            out |= memo[root.id]
        return out


def bits(mask: int) -> list[int]:
    """Numbers of the bits that are set."""
    if not mask:
        return []
    data = np.frombuffer(mask.to_bytes((mask.bit_length() + 7) // 8, "little"), dtype=np.uint8)
    return np.flatnonzero(np.unpackbits(data, bitorder="little")).tolist()


def summands(e: Any) -> tuple[dict[Node, float], dict[Node, float], float]:
    """`e` as a sum of variables and of other expressions, each with a constant factor, and a constant."""
    terms: dict[Node, float] = {}
    others: dict[Any, float] = {}
    rest = 0.0
    stack = [(e, 1.0)]
    while stack:
        n, c = stack.pop()
        if not isinstance(n, Node):
            rest += c * n
        elif n.op == "var":
            terms[n] = terms.get(n, 0.0) + c
        elif n.op in ("+", "-"):
            stack.append((n.args[0], c))
            stack.append((n.args[1], c if n.op == "+" else -c))
        elif n.op == "neg":
            stack.append((n.args[0], -c))
        elif n.op == "*" and not isinstance(n.args[0], Node):
            stack.append((n.args[1], c * n.args[0]))
        else:
            others[n] = others.get(n, 0.0) + c
    return {n: c for n, c in terms.items() if c}, others, rest


def linear(e: Any, most: int = 2) -> tuple[dict[Node, float], float] | None:
    """`e` as a sum of at most `most` leaves with constant factors and a constant, or None."""
    terms: dict[Node, float] = {}
    rest = 0.0
    stack = [(e, 1.0)]
    while stack:
        n, c = stack.pop()
        if not isinstance(n, Node):
            if g.kind(n) not in "RI":
                return None
            rest += c * n
        elif n.op in ("var", "der"):
            terms[n] = terms.get(n, 0.0) + c
            if len(terms) > most:
                return None
        elif n.op in ("+", "-"):
            stack.append((n.args[0], c))
            stack.append((n.args[1], c if n.op == "+" else -c))
        elif n.op == "neg":
            stack.append((n.args[0], -c))
        elif n.op == "*" and not isinstance(n.args[0], Node):
            stack.append((n.args[1], c * n.args[0]))
        else:
            return None
    return {n: c for n, c in terms.items() if c}, rest


def hidden_sums(equations: list[Equation]) -> list[Equation]:
    """Sums of equations that hold between differentiated variables alone, each in place of one of its equations.

    An example are the currents of three inductors that meet in a part of a circuit without a connection to the ground: the
    equations of its nodes add up to `i1 + i2 + i3 = 0`. No single equation shows it, and the matrix of the others is
    singular although its pattern is not. Only linear equations with constant coefficients of similar size are added up; what
    is left of a sum counts only if it is far above the rounding errors.
    """
    moving = {n.args[0].id for n in g.walk(x for e in equations for x in (e.left, e.right)) if n.op == "der"}
    if len(moving) < 2:
        return equations
    rows: dict[int, dict[Node, float]] = {}
    rest: dict[int, float] = {}
    scale: dict[int, float] = {}  # the largest number met in each row
    where: dict[Node, set[int]] = {}
    for i, e in enumerate(equations):
        found = linear(g.sub(e.left, e.right), 40) if {g.kind(e.left), g.kind(e.right)} <= {"R", "I"} else None
        if found is None or not found[0] or any(n.type != "R" for n in found[0]):
            continue
        largest = max(map(abs, found[0].values()))
        if min(map(abs, found[0].values())) < 1e-3 * largest:
            continue
        rows[i], rest[i], scale[i] = {n: c / largest for n, c in found[0].items()}, found[1] / largest, 1.0
        for n in rows[i]:
            if n.id not in moving:
                where.setdefault(n, set()).add(i)
    changed: set[int] = set()
    queue = [(len(s), n.id, n) for n, s in where.items()]
    heapq.heapify(queue)

    def drop(i: int) -> None:
        for n in rows.pop(i):
            if n in where:
                where[n].discard(i)
                heapq.heappush(queue, (len(where[n]), n.id, n))

    while queue:
        size, _, n = heapq.heappop(queue)
        users = where.get(n)
        if users is None or len(users) != size:
            continue
        del where[n]
        if not users:
            continue
        p = min(users, key=lambda i: (abs(rows[i][n]) < 0.1 * scale[i], len(rows[i]), i))
        pivot = rows[p]
        for i in users - {p}:
            row = rows[i]
            f = row[n] / pivot[n]
            scale[i] = max(scale[i], abs(f) * scale[p])
            changed.add(i)
            for m, c in pivot.items():
                new = row.get(m, 0) - f * c
                if m is not n and abs(new) > 1e-12 * scale[i]:
                    row[m] = new
                    if m in where:
                        where[m].add(i)
                else:
                    row.pop(m, None)
                    if m in where:
                        where[m].discard(i)
                        heapq.heappush(queue, (len(where[m]), m.id, m))
            rest[i] -= f * rest[p]
            if len(row) > 400:  # too large to be of use
                drop(i)
        drop(p)
    out = list(equations)
    for i, row in rows.items():
        if i in changed and row and max(map(abs, row.values())) > 1e-6 * scale[i]:
            total: Any = rest[i] if abs(rest[i]) > 1e-12 * scale[i] else 0.0
            for n, c in sorted(row.items(), key=lambda x: x[0].id):
                total = g.add(total, g.mul(c, n))
            out[i] = Equation(total, 0.0, equations[i].at)
    return out


@dataclass
class Block:
    """Equations that are solved together for as many unknowns."""

    equations: list[int]
    unknowns: list[int]


@dataclass
class System:
    flat: Flat
    alias: dict[int, Any] = field(default_factory=dict)  # by the id of a variable: what it is equal to
    chains: list[list[Var]] = field(default_factory=list)  # x, der(x), ...; the last one is an unknown, the others are states
    equations: list[Equation] = field(default_factory=list)  # one for each chain
    constraints: list[Equation] = field(default_factory=list)  # between states
    discrete: list[tuple[Var, Any, str]] = field(default_factory=list)  # variable, value, place
    blocks: list[Block] = field(default_factory=list)
    initial: list[Equation] = field(default_factory=list)
    checks: list = field(default_factory=list)
    reinits: list = field(default_factory=list)
    stops: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    time: Node | None = None
    warnings: list[str] = field(default_factory=list)
    parameters: list[Var] = field(default_factory=list)  # with `fixed = false`: found while the model is initialised
    offsets: list[int] = field(default_factory=list)
    dependent: list[tuple[Var, Any, str]] = field(default_factory=list)  # states that follow from others, in order
    remaining: list[Equation] = field(default_factory=list)  # constraints between the states that are integrated

    @property
    def all_states(self) -> list[Var]:
        return [v for c in self.chains for v in c[:-1]]

    @property
    def states(self) -> list[Var]:
        """The states that are integrated."""
        out = {v.id for v, _, _ in self.dependent}
        return [v for v in self.all_states if v.id not in out]

    @property
    def unknowns(self) -> list[Var]:
        return [c[-1] for c in self.chains]

    def value_of(self, v: Var) -> Any:
        """The expression that stands for a variable of the flat model."""
        return self.alias.get(v.id, v)


class Reducer:
    def __init__(self, flat: Flat) -> None:
        self.flat = flat
        self.to: dict[int, Any] = {}
        self.warnings: list[str] = []
        self.empty = 0  # equations that turned out to say 0 = 0
        self.rank: dict[int, tuple] = {}

    # ------------------------------------------------------------------------------------------- equal variables

    def _score(self, v: Var) -> tuple:
        found = self.rank.get(v.id)
        if found is None:
            select = _SELECT.get((v.select or "").rpartition(".")[2], 0)
            found = self.rank[v.id] = (
                discrete(v),
                select,
                v.fixed is True,
                v.start is not None,
                not v.protected,
                -len(v.name),
                -v.id,
            )
        return found

    def resolve(self, n: Any) -> Any:
        """The present meaning of a variable, its negative or its derivative."""
        if not isinstance(n, Node):
            return n
        if n.op == "neg":
            return g.neg(self.resolve(n.args[0]))
        if n.op == "der":
            a = self.resolve(n.args[0])
            for _ in range(n.extra or 1):
                a = der(a)
            return a
        path = []
        while isinstance(n, Node) and n.op == "var" and n.id in self.to:
            path.append(n.id)
            n = self.to[n.id]
        if path:
            if isinstance(n, Node) and n.op != "var":
                n = self.resolve(n)
            for i in path:
                self.to[i] = n
        return n

    def _join(self, a: Any, b: Any, at: str) -> bool:
        """Use `a = b`, where both are simple, to remove a variable."""
        a, b = self.resolve(a), self.resolve(b)
        if isinstance(a, Node) and a.op == "neg":
            a, b = a.args[0], g.neg(b)
        if not isinstance(a, Node):
            a, b = b, a
            if isinstance(a, Node) and a.op == "neg":
                a, b = a.args[0], g.neg(b)
        if not isinstance(a, Node):
            return self._constant(a, b, at)
        base = b.args[0] if isinstance(b, Node) and b.op == "neg" else b
        if base is a:
            if base is b:
                self.warnings.append(f"An equation says nothing new{at and ' (' + at + ')'}.")
                return True
            base = b = 0.0
            if a.op != "var":
                return False
        if a.op == "der" and isinstance(base, Var):
            a, b, base = base, (a if b is base else g.neg(a)), a
        if a.op != "var" or a.variability == "parameter":
            return False
        if isinstance(base, Var):
            if base.variability == "parameter" or a.type != base.type:
                return False
            if self._score(base) < self._score(a):
                a, b = base, (a if b is base else g.neg(a))
        elif isinstance(base, Node):  # a derivative
            inner = base.args[0]
            if inner is a or discrete(a):
                return False
        elif discrete(a) and a.type == "R" and a.variability == "discrete":
            pass
        if not isinstance(b, Node):
            if a.type == "R":
                b = float(b)
        self.to[a.id] = b
        return True

    @staticmethod
    def _constant(a: Any, b: Any, at: str) -> bool:
        same = g.rank(a) == g.rank(b)
        if not same and g.kind(a) in "RI" and g.kind(b) in "RI":
            same = abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-3)
        if not same:
            raise NotDetermined(f"The equations contradict each other: {g.text(a)} = {g.text(b)}{at and ' (' + at + ')'}.")
        return True

    def _simple(self, e: Equation) -> bool:
        """Whether the equation could be used up."""
        a, b = e.left, e.right
        ka = g.kind(a)
        easy = ("var", "der", "neg")
        if ka not in "RI" or g.kind(b) not in "RI" or "I" in (ka, g.kind(b)):
            if (not isinstance(a, Node) or a.op == "var") and (not isinstance(b, Node) or b.op == "var"):
                if isinstance(a, Node) and isinstance(b, Node) and a.type != b.type:
                    return False
                return self._join(a, b, e.at)
            return False
        if (
            isinstance(a, Node)
            and a.op not in (*easy, "+", "-", "*")
            or isinstance(b, Node)
            and b.op not in (*easy, "+", "-", "*")
        ):
            return False
        found = linear(g.sub(a, b))
        if found is None:
            return False
        terms, rest = found
        if not terms:
            self.empty += 1
            return self._constant(rest, 0.0, e.at)
        if len(terms) == 1:
            ((n, c),) = terms.items()
            return n.op == "var" and self._join(n, -rest / c + 0.0, e.at)
        (n, c), (m, d) = terms.items()
        if rest or abs(c) != abs(d) or n.type != "R" or m.type != "R":
            return False
        return self._join(n, m if c == -d else g.neg(m), e.at)

    def aliases(self, equations: list[Equation]) -> list[Equation]:
        """Remove equal, opposite and constant variables until none is left."""
        while True:
            before = len(self.to)
            left = [e for e in equations if not self._simple(e)]
            if len(self.to) == before:
                return left
            done: dict[int, Any] = {}
            equations = [Equation(*self.renew([e.left, e.right], done), e.at) for e in left]

    def renew(self, roots: Iterable[Any], done: dict[int, Any]) -> list[Any]:
        return replace(roots, lambda n: self.resolve(n) if n.op == "var" and n.id in self.to else None, done)

    # ------------------------------------------------------------------------------------- the whole preparation

    def reduce(self) -> System:
        flat = self.flat
        out = System(flat, time=flat.time)
        equations = self.aliases([Equation(e.left, e.right, e.at) for e in flat.equations])
        alive = [v for v in flat.variables if v.variability not in ("parameter", "constant") and v.id not in self.to]
        out.parameters = [v for v in flat.variables if v.variability == "parameter" and v.name not in flat.open]
        done: dict[int, Any] = {}
        rest = self._discrete_part(equations, [v for v in alive if discrete(v)], out)
        steady = {v.id for v, _, _ in out.discrete}
        chain_of: dict[int, list[Var]] = {}
        continuous = [v for v in alive if v.id not in steady]

        def without(n: Node) -> Any:  # discrete variables are constant between two events
            return 0.0 if n.op == "der" and n.args[0].id in steady else None

        done = {}
        rest = [Equation(*replace([e.left, e.right], without, done), e.at) for e in rest]
        rest = hidden_sums(rest)
        self._derived(rest, continuous, out, steady)
        self._structure(rest, continuous, out, chain_of)

        # everything else in terms of the remaining variables
        def names(n: Node) -> Any:
            if n.op == "var":
                r = self.resolve(n) if n.id in self.to else n
                return self._chained(r, chain_of, steady)
            if n.op == "der":
                return self._chained(self.resolve(n), chain_of, steady)
            return None

        done = {}
        out.alias = {}
        for v in flat.variables:
            if v.variability not in ("parameter", "constant"):
                (x,) = replace([v], names, done)
                if x is not v:
                    out.alias[v.id] = x
        out.discrete = [(v, *replace([x], names, done), at) for v, x, at in out.discrete]
        out.initial = [Equation(*replace([e.left, e.right], names, done), e.at) for e in flat.initial]
        for c in flat.checks:
            guard, test = replace([c.guard, c.test], names, done)
            message = replace([c.message], names, done)[0] if isinstance(c.message, Node) else c.message
            if test is not True and guard is not False:
                out.checks.append(type(c)(guard, test, message, c.level))
        for r in flat.reinits:
            active, var, value = replace([r.active, r.var, r.value], names, done)
            if isinstance(var, Node) and var.op == "neg":
                var, value = var.args[0], g.neg(value)
            if not isinstance(var, Var):
                raise ModelError(f"reinit({r.var.name}, ...): the variable is constant.")
            if active is not False:
                out.reinits.append(type(r)(active, var, value))
        out.stops = [tuple(replace(list(x), names, done)) for x in flat.stops]
        out.actions = [(*replace(list(x[:-1]), names, done), x[-1]) for x in flat.actions]
        self._names, self._done = names, done
        for v in flat.variables:
            if isinstance(v.start, Node):
                (v.start,) = replace([v.start], names, done)
        out.warnings = self.warnings
        self._dependent(out)
        return out

    def _dependent(self, out: System) -> None:
        """Constraints such as `R = cos(phi)` determine a state from others, so it need not be integrated."""
        states = out.all_states
        number = {v.id: k for k, v in enumerate(states)}
        level = {v.id: len(c) - k for c in out.chains for k, v in enumerate(c)}
        uses = Uses(lambda n: 1 << number[n.id] if n.op == "var" and n.id in number else 0)
        kept = {r.var.id for r in out.reinits}
        needs: dict[int, int] = {}  # dependent state: what it follows from, directly or not

        def explicit(v: Var, e: Equation) -> Any:
            for a, b in ((e.left, e.right), (e.right, e.left)):
                if a is v and not uses(b) >> number[v.id] & 1:
                    return b
            terms, others, value = summands(g.sub(e.left, e.right))
            if v not in terms or abs(terms[v]) < 1e-3 * max(map(abs, terms.values())) or uses(*others) >> number[v.id] & 1:
                return None
            for n, c in terms.items():
                if n is not v:
                    value = g.add(value, g.mul(c, n))
            for n, c in others.items():
                value = g.add(value, g.mul(c, n))
            return g.mul(-1.0 / terms[v], value)

        wish: dict[int, int] = {}  # the wish for a quantity holds for its derivatives as well
        for c in out.chains:
            best = 0
            for v in c:
                own = _SELECT.get((v.select or "").rpartition(".")[2], 0)
                best = own if abs(own) > abs(best) else best
                wish[v.id] = best

        def rank(v: Var) -> tuple:
            return (wish[v.id], level[v.id], v.start is not None, not v.protected)

        chosen: dict[int, tuple[Var, Any, str]] = {}
        rest = []
        plain: list[tuple[dict[Var, float], Any, str]] = []
        others_ = []
        for e in out.constraints:
            found = linear(g.sub(e.left, e.right), 12)
            if (
                found is None
                or any(v.id not in number for v in found[0])
                or all(wish[v.id] == 0 and v.id not in kept for v in found[0])
            ):
                others_.append(e)
            else:
                plain.append((dict(found[0]), found[1], e.at))
        # Linear constraints: the least wanted states are eliminated first, and the choice is the best possible.
        free = list(range(len(plain)))
        pivots: list[tuple[int, Var]] = []
        for v in sorted({v for row, _, _ in plain for v in row}, key=lambda v: (*rank(v), number[v.id])):
            if v.id in kept or wish[v.id] > 1:
                continue
            size, i = max(
                ((abs(plain[i][0].get(v, 0.0)) / max(map(abs, plain[i][0].values())), -i) for i in free if plain[i][0]),
                default=(0.0, 0),
            )
            if size < 1e-3:
                continue
            i = -i
            row, value, at = plain[i]
            free.remove(i)
            pivots.append((i, v))
            for j, (other, constant, where) in enumerate(plain):
                if j == i or v not in other:
                    continue
                f = other.pop(v) / row[v]
                largest = max(map(abs, other.values()), default=0.0)
                for w, x in row.items():
                    if w is not v:
                        y = other.get(w, 0.0) - f * x
                        if abs(y) <= 1e-14 * max(largest, abs(f * x)):
                            other.pop(w, None)
                        else:
                            other[w] = y
                y = constant - f * value
                plain[j] = other, 0.0 if abs(y) <= 1e-14 * abs(constant) else y, where
        for i, v in pivots:
            row, value, at = plain[i]
            total: Any = -value / row[v]
            for w, x in sorted(row.items(), key=lambda p: number[p[0].id]):
                if w is not v:
                    total = g.add(total, g.mul(-x / row[v], w))
            chosen[v.id] = (v, total, at)
            needs[number[v.id]] = uses(total) if isinstance(total, Node) else 0
        for i in free:
            row, value, at = plain[i]
            total = value
            for w, x in row.items():
                total = g.add(total, g.mul(x, w))
            others_.append(Equation(total, 0.0, at))
        new, done = {i: value for i, (_, value, _) in chosen.items()}, {}
        for e in others_:
            e = Equation(*g.substitute([e.left, e.right], new, done), e.at)
            direct = [v for v in (e.left, e.right) if isinstance(v, Var) and v.id in number]
            others = [states[k] for k in bits(uses(e.left, e.right))]
            for v in sorted(others, key=lambda v: (max(wish[v.id], 0), v not in direct, *rank(v))):
                if v.id in chosen or v.id in kept or wish[v.id] > 1:
                    continue
                value = explicit(v, e)
                if value is None:
                    continue
                mask = uses(value)
                for k in bits(mask):
                    mask |= needs.get(k, 0)
                if mask >> number[v.id] & 1:
                    continue
                chosen[v.id] = (v, value, e.at)
                k = number[v.id]
                needs[k] = mask
                for j in needs:
                    if needs[j] >> k & 1:
                        needs[j] |= mask
                break
            else:
                rest.append(e)
        order = sorted(chosen, key=lambda i: needs[number[i]].bit_count())
        # What a state follows from always needs fewer states than the state itself.
        done: dict[int, Any] = {}
        meaning: dict[int, Any] = {}
        for i in order:
            v, value, at = chosen[i]
            out.dependent.append((v, value, at))
            (meaning[i],) = g.substitute([value], meaning, done)
            done = {}
        done = {}
        for e in rest:
            left, right = g.substitute([e.left, e.right], meaning, done)
            if isinstance(left, Node) or isinstance(right, Node):
                if left is not right:
                    out.remaining.append(Equation(left, right, e.at))

    def _chained(self, n: Any, chain_of: dict[int, list[Var]], steady: set[int]) -> Any:
        if not isinstance(n, Node):
            return n
        if n.op == "neg":
            return g.neg(self._chained(n.args[0], chain_of, steady))
        if n.op == "der":
            base = n.args[0]
            if base.id in steady:
                return 0.0
            chain = chain_of.get(base.id)
            if chain is None:
                raise ModelError(f"der({g.text(base)}) is needed, but the equations do not determine it.")
            if len(chain) <= n.extra:  # only for results: the derivative of the polynomial
                return g.node("der", (chain[-1],), "R", n.extra - len(chain) + 1)
            return chain[n.extra]
        return n

    def _derived(self, equations: list[Equation], variables: list[Var], out: System, steady: set[int]) -> None:
        """An unknown of its own for each derivative that stands outside of the continuous equations only."""
        flat = self.flat
        done: dict[int, Any] = {}
        roots = [x for _, x, _ in out.discrete]
        roots += [x for e in flat.initial for x in (e.left, e.right)]
        roots += [x for c in flat.checks for x in (c.guard, c.test)]
        roots += [x for r in flat.reinits for x in (r.active, r.var, r.value)]
        roots += [x for pair in flat.stops for x in pair] + [x for a in flat.actions for x in a[:-1]]
        order: dict[int, int] = {}
        for n in g.walk(x for e in equations for x in (e.left, e.right)):
            if n.op == "der":
                order[n.args[0].id] = max(order.get(n.args[0].id, 0), n.extra)
        extra: dict[int, Node] = {}
        for n in g.walk(self.renew(roots, done)):
            if n.op == "der":
                n = n if n.extra else der(n.args[0])
                base = n.args[0]
                if base.id not in steady and n.extra > max(
                    order.get(base.id, 0), extra[base.id].extra if base.id in extra else 0
                ):
                    extra[base.id] = n
        for n in extra.values():
            v = Var(f"$slope of {n.args[0].name}")
            v.protected = True
            variables.append(v)
            equations.append(Equation(v, n, "a derivative"))

    # --------------------------------------------------------------------------------------- discrete equations

    def _discrete_part(self, equations: list[Equation], unknown: list[Var], out: System) -> list[Equation]:
        """Give each discrete variable the equation that defines it; returns the other equations."""
        index = {v.id: k for k, v in enumerate(unknown)}
        uses = Uses(lambda n: 1 << index[n.id] if n.op == "var" and n.id in index else 0)
        choices: list[list[tuple[int, Any]]] = []
        for e in equations:
            found: list[tuple[int, Any]] = []
            for a, b in ((e.left, e.right), (e.right, e.left)):
                value = b
                if isinstance(a, Node) and a.op in ("neg", "not"):
                    value = g.neg(b) if a.op == "neg" else g.not_(b)
                    a = a.args[0]
                if isinstance(a, Var) and a.id in index and not uses(b) >> index[a.id] & 1:
                    found.append((index[a.id], value))
            choices.append(found)
        owner: dict[int, int] = {}

        def place(i: int, tried: set[int]) -> bool:
            for k, _ in choices[i]:
                if k not in tried:
                    tried.add(k)
                    if k not in owner or place(owner[k], tried):
                        owner[k] = i
                        return True
            return False

        def kept(i: int) -> bool:
            """Whether this is what a when clause says: a new value or the one before."""
            for k, value in choices[i]:
                while isinstance(value, Node) and value.op == "if":
                    value = value.args[2]
                if isinstance(value, Node) and value.op == "pre" and value.args[0] is unknown[k]:
                    return True
            return False

        order = sorted(
            range(len(equations)),
            key=lambda i: (g.kind(equations[i].left) == "R" == g.kind(equations[i].right), not kept(i)),
        )
        for i in order:
            if choices[i]:
                place(i, set())
        used = {i: k for k, i in owner.items()}
        rest = []
        for i, e in enumerate(equations):
            if i in used:
                k = used[i]
                v = unknown[k]
                value = next(x for j, x in choices[i] if j == k)
                out.discrete.append((v, _typed(value, v), e.at or v.name))
            elif g.kind(e.left) not in "RI" or g.kind(e.right) not in "RI":
                raise ModelError(f"No discrete variable is left for the equation {e!r}{e.at and ' (' + e.at + ')'}.")
            else:
                rest.append(e)
        for k, v in enumerate(unknown):
            if k not in owner:
                if v.type != "R":
                    raise NotDetermined(f"No equation determines {v.name!r}.")
                v.variability = "continuous"
        return rest

    # ---------------------------------------------------------------------------------------- structure analysis

    def _structure(self, equations: list[Equation], variables: list[Var], out: System, chain_of: dict[int, list[Var]]) -> None:
        n = len(variables)
        if 0 < n - len(equations) <= self.empty:
            equations = self._left_open(equations, variables)
        if len(equations) != n:
            raise NotDetermined(
                f"The model has {len(equations)} equation(s) for {n} unknown(s) after equal variables are removed."
                + self._lonely(equations, variables)
            )
        if not n:
            return
        index = {v.id: k for k, v in enumerate(variables)}
        leaves: list[tuple[int, int]] = []
        number: dict[int, int] = {}

        def bit(x: Node) -> int:
            if x.op == "var":
                key = index.get(x.id)
                if key is None:
                    return 0
                pair = (key, 0)
            elif x.op == "der":
                pair = (index[x.args[0].id], x.extra)
            else:
                return 0
            if x.id not in number:
                number[x.id] = len(leaves)
                leaves.append(pair)
            return 1 << number[x.id]

        uses = Uses(bit)
        sigma: dict[tuple[int, int], int] = {}
        for i, e in enumerate(equations):
            for b in bits(uses(e.left, e.right)):
                j, order = leaves[b]
                if sigma.get((i, j), -1) < order:
                    sigma[i, j] = order
        rows = np.fromiter((i for i, _ in sigma), dtype=np.int64, count=len(sigma))
        cols = np.fromiter((j for _, j in sigma), dtype=np.int64, count=len(sigma))
        sig = np.fromiter(sigma.values(), dtype=np.int64, count=len(sigma))
        found = assignment(n, sigma)
        if found is None:
            raise NotDetermined("The equations do not determine all variables." + self._lonely(equations, variables))
        partner = np.array(found, dtype=np.int64)  # the variable of each equation
        own = np.array([sigma[i, int(partner[i])] for i in range(n)])
        c = np.zeros(n, dtype=np.int64)
        for _ in range(4 * n + 10):
            d = np.zeros(n, dtype=np.int64)
            np.maximum.at(d, cols, sig + c[rows])
            new = d[partner] - own
            if np.array_equal(new, c):
                break
            c = new
        else:
            raise NotDetermined("The structure of the equations cannot be found: they contain a contradiction.")

        self._higher(index, partner, rows, cols, sig, c, d)
        for j, v in enumerate(variables):
            chain = [v]
            for k in range(1, int(d[j]) + 1):
                w = Var("der(" * k + v.name + ")" * k)
                w.protected = v.protected
                chain.append(w)
            chain_of[v.id] = chain
            out.chains.append(chain)

        def known(x: Node) -> Any:
            return chain_of[x.args[0].id][x.extra] if x.op == "der" else None

        following = {w.id: chain[k + 1] for chain in out.chains for k, w in enumerate(chain[:-1])}

        def seed(x: Node) -> Any:
            if x.op == "var":
                if x.id in following:
                    return following[x.id]
                if x.variability != "continuous":
                    return 0.0
                raise ModelError(f"The derivative of {x.name!r} is needed, but the equations do not determine it.")
            if x.op == "time":
                return 1.0
            if x.op == "delay":
                (inner,) = g.forward([x.args[0]], seed, slopes)
                lag = g.forward([x.args[1]], seed, slopes)[0] if isinstance(x.args[1], Node) else 0.0
                return (
                    g.mul(g.node("delay", (inner, x.args[1]), "R", x.extra), g.sub(1.0, lag))
                    if isinstance(inner, Node)
                    else inner
                )
            if x.op == "belt":
                raise ModelError("The derivative of spatialDistribution(...) is needed, which is not known.")
            return 0.0 if x.op in _LEAVES else None

        done: dict[int, Any] = {}
        slopes: dict[int, Any] = {}
        out.offsets = c.tolist()
        final: list[Any] = [None] * n
        for i, e in enumerate(equations):
            left, right = replace([e.left, e.right], known, done)
            for _ in range(int(c[i])):
                out.constraints.append(Equation(left, right, e.at))
                left, right = g.forward([left, right], seed, slopes)
            final[int(partner[i])] = Equation(left, right, e.at)
        out.equations = final  # number j determines the last member of chain j

        tops = {chain[-1].id: j for j, chain in enumerate(out.chains)}
        uses = Uses(lambda x: 1 << tops[x.id] if x.op == "var" and x.id in tops else 0)
        needs = [bits(uses(e.left, e.right)) for e in final]
        out.blocks = [Block(group, group) for group in strong(needs)]

    def _higher(self, index: dict[int, int], partner: Any, rows: Any, cols: Any, sig: Any, c: Any, d: Any) -> None:
        """A derivative that shall be a state (`v_rel = der(s_rel)`, stateSelect = prefer) needs one more derivative of
        its equation, if the other variables there have it anyway. So does a variable that must be a state (always) and
        belongs to an equation between others."""
        wanted: dict[int, int] = {}
        must: set[int] = set()
        for v in self.flat.variables:
            if (v.select or "").endswith("always"):
                x = self.resolve(v)
                x = x.args[0] if isinstance(x, Node) and x.op == "neg" else x
                order, x = (x.extra, x.args[0]) if isinstance(x, Node) and x.op == "der" else (0, x)
                if isinstance(x, Var) and x.id in index:
                    j = index[x.id]
                    wanted[j] = max(wanted.get(j, 0), order)
                    must.add(j)
            if v.id in self.to and _SELECT.get((v.select or "").rpartition(".")[2], 0) > 0:
                x = self.resolve(v)
                x = x.args[0] if isinstance(x, Node) and x.op == "neg" else x
                if isinstance(x, Node) and x.op == "der" and x.args[0].id in index:
                    j = index[x.args[0].id]
                    wanted[j] = max(wanted.get(j, 0), x.extra)
        if not wanted:
            return
        row_of = np.empty(len(partner), dtype=np.int64)
        row_of[partner] = np.arange(len(partner))
        row_start = np.argsort(rows, kind="stable")
        bounds = np.searchsorted(rows[row_start], np.arange(len(partner) + 1))
        again = [j for j, order in wanted.items() if j in must for _ in range(order - int(d[j]))]
        for j in [*again, *wanted]:
            if not (d[j] <= wanted[j] if j in must else d[j] == wanted[j]):
                continue
            always, up, stack = j in must, {j}, [j]
            i = row_of[j]
            here = row_start[bounds[i] : bounds[i + 1]]
            if always and not any(sig[here] + d[cols[here]] > 0):
                continue  # nothing there has a derivative
            while stack:  # further constraints between positions may have to follow, but no other equations
                j = stack.pop()
                i = row_of[j]
                if c[i] == 0 and not always:
                    break
                here = row_start[bounds[i] : bounds[i + 1]]
                more = {int(k) for k in cols[here[sig[here] + c[i] + 1 > d[cols[here]]]]} - up
                up |= more
                stack.extend(more)
            else:
                chosen = list(up)
                c[row_of[chosen]] += 1
                d[chosen] += 1

    def _left_open(self, equations: list[Equation], variables: list[Var]) -> list[Equation]:
        """Something like the temperature of a flow that is always zero stands in no equation that is left."""
        used = {n.args[0].id if n.op == "der" else n.id for n in g.walk(x for e in equations for x in (e.left, e.right))}
        alone = [v for v in variables if v.id not in used]
        if len(alone) != len(variables) - len(equations):
            return equations
        names = ", ".join(v.name for v in alone[:5]) + (", ..." if len(alone) > 5 else "")
        self.warnings.append(f"No equation determines {names}, and nothing depends on it; the start value is kept.")
        from .initial import default

        return [*equations, *(Equation(v, default(v) if v.start is None else v.start, "the start value") for v in alone)]

    def _lonely(self, equations: list[Equation], variables: list[Var]) -> str:
        """Names of the variables and equations that find no partner."""
        from scipy.sparse.csgraph import maximum_bipartite_matching

        index = {v.id: k for k, v in enumerate(variables)}
        uses = Uses(
            lambda x: 1 << index.get(x.args[0].id if x.op == "der" else x.id, len(index)) if x.op in ("var", "der") else 0
        )
        rows, cols = [], []
        for i, e in enumerate(equations):
            for j in bits(uses(e.left, e.right)):
                if j < len(variables):
                    rows.append(i)
                    cols.append(j)
        from scipy.sparse import csr_matrix

        a = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(equations), len(variables)))
        text = ""
        free = np.flatnonzero(maximum_bipartite_matching(a, perm_type="row") < 0)
        if len(free):
            text += " Without an equation: " + ", ".join(variables[k].name for k in free[:6]) + "."
        free = np.flatnonzero(maximum_bipartite_matching(a, perm_type="column") < 0)
        if len(free):
            text += " Too many: " + "; ".join(repr(equations[k])[:120] for k in free[:3]) + "."
        return text


def _typed(value: Any, v: Var) -> Any:
    return g.to_real(value) if v.type == "R" else value


def assignment(n: int, weight: dict[tuple[int, int], int]) -> list[int] | None:
    """A column for each of n rows, all different, with the largest sum of the weights; None if there is none.

    This is the method of shortest paths with potentials: weight[i, j] <= down[j] - up[i], equal for the pairs chosen.
    SciPy has it as well (`min_weight_full_bipartite_matching`), but loading that takes longer than most models."""
    near: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    down = [-1] * n
    for (i, j), w in weight.items():
        near[i].append((j, w))
        down[j] = max(down[j], w)
    up, row_of, column_of = [0] * n, [-1] * n, [-1] * n
    for i in sorted(range(n), key=lambda i: len(near[i])):  # what fits at once
        for j, w in near[i]:
            if row_of[j] < 0 and w == down[j]:
                row_of[j], column_of[i] = i, j
                break
    for first in range(n):
        if column_of[first] >= 0:
            continue
        total, heap, i = 0, [], first
        joined, parent, entered = {first: 0}, {}, {}
        while True:
            for j, w in near[i]:
                if j not in entered:
                    heapq.heappush(heap, (down[j] - up[i] - w + total, j, i))
            while heap and heap[0][1] in entered:
                heapq.heappop(heap)
            if not heap:
                return None
            total, j, i = heapq.heappop(heap)
            parent[j], entered[j] = i, total
            if row_of[j] < 0:
                break
            i = row_of[j]
            joined[i] = total
        for i, t in joined.items():
            up[i] += total - t
        for k, t in entered.items():
            down[k] += total - t
        while True:  # each row on the way back takes the next column
            i = parent[j]
            row_of[j], column_of[i], j = i, j, column_of[i]
            if i == first:
                break
    return column_of


def strong(needs: list[list[int]]) -> list[list[int]]:
    """Groups of equations that need each other (Tarjan 1972), what is needed first."""
    n = len(needs)
    number, low, on = [0] * n, [0] * n, [False] * n
    path: list[int] = []
    out: list[list[int]] = []
    count = 0
    for root in range(n):
        if number[root]:
            continue
        work = [(root, 0)]
        while work:
            v, k = work.pop()
            if k == 0:
                count += 1
                number[v] = low[v] = count
                path.append(v)
                on[v] = True
            nexts = needs[v]
            while k < len(nexts):
                w = nexts[k]
                k += 1
                if not number[w]:
                    work.append((v, k))
                    work.append((w, 0))
                    break
                if on[w] and number[w] < low[v]:
                    low[v] = number[w]
            else:
                if low[v] == number[v]:
                    group = []
                    while True:
                        w = path.pop()
                        on[w] = False
                        group.append(w)
                        if w == v:
                            break
                    out.append(sorted(group))
                if work:
                    u = work[-1][0]
                    if low[v] < low[u]:
                        low[u] = low[v]
    return out


def reduce_model(flat: Flat) -> System:
    out = Reducer(flat).reduce()
    _selection(out)
    return out


def _selection(system: System) -> None:
    """`stateSelect` = always and never are demands, the values between them only wishes. A model in which more variables
    must be states than it has is solved all the same, with a warning; a demand that nothing could meet is an error."""
    states, candidates = {v.id for v in system.states}, {v.id for v in system.all_states}
    for v in system.flat.variables:
        want = (v.select or "").rpartition(".")[2]
        if want not in ("always", "never"):
            continue
        x = system.value_of(v)
        while isinstance(x, Node) and x.op == "neg":
            x = x.args[0]
        is_state = isinstance(x, Node) and x.id in states
        if want == "always" and not is_state:
            if isinstance(x, Node) and x.id not in candidates:
                raise ModelError(
                    f"{v.name} has stateSelect = StateSelect.always, but it cannot be a state: it follows from other variables."
                )
            system.warnings.append(f"{v.name} is no state although it has stateSelect = StateSelect.always.")
        elif want == "never" and is_state and x is v:
            uses = Uses(lambda n, v=v: n is v)
            if not any(uses(e.left, e.right) for e in (*system.equations, *system.constraints)):  # nothing else can replace it
                raise ModelError(f"{v.name} has stateSelect = StateSelect.never, but it is needed as a state.")
            system.warnings.append(f"{v.name} is used as a state although it has stateSelect = StateSelect.never.")
