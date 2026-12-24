"""Synchronous clocks (chapter 16 of the specification): clocked equations become equations that act at events.

The variables and equations of a clock are found by inference: what stands in one equation belongs to one clock, and
subSample, superSample, shiftSample and backSample relate the clocks of two groups by exact fractions. Each group of
related clocks (a base partition) gets one event that ticks often enough for all of them and a counter; a clock of the
group is active when the counter says so. At a tick of its clock an equation holds as it is written; otherwise its
variable keeps its value. `previous(x)` is then the value before the event, and `sample(u)` the value of a continuous
expression just before it. A controller with a solver method is discretized by that method, as the model demands.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from fractions import Fraction
import math
from typing import TYPE_CHECKING, Any

from . import graph as g
from .graph import ModelError, Node, NotDetermined, Var

if TYPE_CHECKING:
    from .flatten import Equation, Flat

ONE, ZERO = Fraction(1), Fraction(0)
OPERATORS = frozenset(
    ("Clock", "csample", "hold", "noClock", "previous", "interval", "firstTick", "ticks",
     "subSample", "superSample", "shiftSample", "backSample")
)  # fmt: skip
METHODS = ("ExplicitEuler", "ImplicitEuler", "ImplicitTrapezoid")


def fraction(x: float) -> Fraction:
    """The number that was meant: 0.1 is one tenth."""
    return Fraction(repr(float(x)))


def common(values: Iterable[Fraction]) -> Fraction:
    """The largest fraction of which all values are multiples."""
    top, bottom = 0, 1
    for v in values:
        if v:
            down = bottom * v.denominator // math.gcd(bottom, v.denominator)
            top = math.gcd(top * (down // bottom), v.numerator * (down // v.denominator))
            bottom = down
    return Fraction(top, bottom)


class Clocks:
    """Which variable and which equation belongs to which clock."""

    def __init__(self, flat: Flat, helper: Callable[[str, str, str], Var], truth: Callable[[Any], Node]) -> None:
        self.flat, self.helper, self.truth = flat, helper, truth
        # The clock of a group ticks at the times shift + factor*n in the units of its parent.
        self.up: list[int] = []
        self.map: list[tuple[Fraction, Fraction]] = []
        self.at: list[str] = []
        self.of_var: dict[int, int] = {}
        self.vars: dict[int, Var] = {}
        self.place: dict[int, int] = {}  # interval(), firstTick() and ticks() belong to the place where they stand
        self.clocked: dict[int, str] = {}  # group: why it is clocked
        self.continuous: dict[int, str] = {}
        self.definitions: list[tuple[int, Node]] = []
        self.methods: list[tuple[int, str]] = []
        self.loose: list[tuple[int, int, str]] = []  # the factor between two clocks is to be found
        self.seen: set[tuple[int, int]] = set()
        self.done: dict[int, Any] = {}
        self.held: dict[int, Var] = {}
        self.one: dict[int, int] = {}  # each constructor makes one clock

    # -------------------------------------------------------------------------------------------- groups

    def group(self, at: str) -> int:
        self.up.append(len(self.up))
        self.map.append((ONE, ZERO))
        self.at.append(at)
        return len(self.up) - 1

    def find(self, x: int) -> tuple[int, Fraction, Fraction]:
        """The root of a group, and its factor and shift relative to the root."""
        path = []
        while self.up[x] != x:
            path.append(x)
            x = self.up[x]
        f, s = ONE, ZERO
        for y in reversed(path):
            k, d = self.map[y]
            f, s = f * k, s + f * d
            self.up[y], self.map[y] = x, (f, s)
        return x, f, s

    def relate(self, child: int, parent: int, k: Fraction = ONE, d: Fraction = ZERO) -> None:
        """The clock of `child` ticks at d + k*n in the units of `parent`."""
        c, fc, sc = self.find(child)
        p, fp, sp = self.find(parent)
        f, s = fp * k, sp + fp * d
        if c == p:
            if (fc, sc) != (f, s):
                raise ModelError(
                    f"The clocks do not fit together ({self.at[child] or self.at[parent]}): one ticks {_text(fc, sc)}, "
                    f"the other {_text(f, s)}."
                )
            return
        self.up[c] = p
        self.map[c] = (f / fc, s - f / fc * sc)

    def var(self, v: Var) -> int:
        k = self.of_var.get(v.id)
        if k is None:
            k = self.of_var[v.id] = self.group(v.name)
            self.vars[v.id] = v
        return k

    # -------------------------------------------------------------------------------------------- inference

    def scan(self, root: Any, k: int) -> None:
        """All of an expression belongs to the group `k`, but for the arguments of operators that change the clock."""
        stack = [(root, k)]
        while stack:
            n, k = stack.pop()
            if not isinstance(n, Node) or (n.id, k) in self.seen:
                continue
            self.seen.add((n.id, k))
            op = n.op
            if op == "var":
                if n.variability not in ("parameter", "constant"):
                    self.relate(self.var(n), k)
                continue
            if op not in OPERATORS:
                stack += [(a, k) for a in n.args]
                continue
            at = self.at[k]
            if op == "hold":
                self.continuous.setdefault(k, at)
                inner = self.group(at)
                self.clocked[inner] = at
                stack.append((n.args[0], inner))
                continue
            self.clocked.setdefault(k, at)
            if op == "csample":
                inner = self.group(at)
                self.continuous[inner] = at
                stack.append((n.args[0], inner))
                if len(n.args) > 1:
                    stack.append((n.args[1], k))
            elif op == "Clock":
                self.relate(k, self.one.setdefault(n.id, k))
                what = n.extra[0]
                if what == "method":
                    self.methods.append((k, n.args[1]))
                    stack.append((n.args[0], k))
                    continue
                if what != "inferred":
                    self.definitions.append((k, n))
                if what == "event":
                    inner = self.group(at)
                    self.continuous[inner] = at
                    stack.append((n.args[0], inner))
                else:
                    stack += [(a, k) for a in n.args]
            elif op in ("previous", "interval", "firstTick", "ticks"):
                self.place[n.id] = k
                stack += [(a, k) for a in n.args]
            else:
                inner = self.group(at)
                self.clocked[inner] = at
                stack.append((n.args[0], inner))
                if op == "noClock":
                    continue
                if n.args[1] == 0:
                    self.loose.append((k, inner, at))
                elif op == "subSample":
                    self.relate(k, inner, Fraction(n.args[1]))
                elif op == "superSample":
                    self.relate(k, inner, Fraction(1, n.args[1]))
                else:
                    d = Fraction(n.args[1], n.args[2])
                    self.relate(k, inner, ONE, d if op == "shiftSample" else -d)

    # -------------------------------------------------------------------------------------------- the whole

    def resolve(self) -> None:
        flat = self.flat
        groups = []
        for e in flat.equations:
            k = self.group(e.at)
            groups.append(k)
            if e.clock is not None:
                self.clocked[k] = e.at
                self.scan(e.clock, k)
            self.scan(e.left, k)
            self.scan(e.right, k)
            self.scan(e.active, k)
        for c in flat.checks:
            k = self.group("assert")
            self.scan(c.guard, k)
            if isinstance(c.guard, Node) and k in self.clocked:
                self.scan(c.test, k)
        for condition, message in flat.stops:
            k = self.group("terminate")
            self.scan(condition, k)
            self.scan(message, k)
        for condition, *args, _ in flat.actions:
            k = self.group("action")
            for x in (condition, *args):
                self.scan(x, k)
        self._infer()
        why = {self.find(k)[0]: at for k, at in self.clocked.items()}
        for k, at in self.continuous.items():
            if (r := self.find(k)[0]) in why:
                raise ModelError(
                    f"Clocked and continuous variables meet without sample(...) or hold(...) ({at or why[r] or 'an equation'})."
                )
        bases = {r: Base(self, r) for r in why}
        parts: dict[tuple, list[Equation]] = {}
        rest: list[Equation] = []
        for e, k in zip(flat.equations, groups):
            r, f, s = self.find(k)
            if r in bases:
                bases[r].use(f, s)
                parts.setdefault((r, f, s), []).append(e)
            else:
                rest.append(e)
        for k in (*self.of_var.values(), *self.place.values()):
            r, f, s = self.find(k)
            if r in bases:
                bases[r].use(f, s)
        flat.equations = rest
        for b in bases.values():
            b.build()
        inside: dict[tuple, list[Var]] = {}
        for i, k in self.of_var.items():
            r, f, s = self.find(k)
            if r in bases and self.vars[i].type != "C":
                inside.setdefault((r, f, s), []).append(self.vars[i])
                self.vars[i].variability = "discrete"
        self.bases = bases
        for e in rest:
            e.left, e.right = self.fix([e.left, e.right])
        for c in flat.checks:
            c.guard, c.test = self.fix([c.guard, c.test])
        for e in flat.initial:
            e.left, e.right = self.fix([e.left, e.right])
        for x in flat.reinits:
            x.active, x.value = self.fix([x.active, x.value])
        flat.stops = [tuple(self.fix(x)) for x in flat.stops]
        flat.actions = [(*self.fix(x[:-1]), x[-1]) for x in flat.actions]
        for key in dict.fromkeys((*parts, *inside)):
            self._partition(key, parts.get(key, []), inside.get(key, []))
        flat.variables = [v for v in flat.variables if v.type != "C"]

    def _infer(self) -> None:
        """Find the factors that are not given, from the intervals of two periodic clocks."""
        left = self.loose
        while left:
            known: dict[int, tuple[Fraction, Fraction]] = {}
            for k, n in self.definitions:
                if n.extra[0] == "periodic":
                    r, f, s = self.find(k)
                    unit = n.extra[1] / f
                    known[r] = unit, -s * unit
            again = []
            for a, b, at in left:
                ra, rb = self.find(a)[0], self.find(b)[0]
                if ra == rb:
                    continue
                if ra in known and rb in known:
                    (ua, za), (ub, zb) = known[ra], known[rb]
                    self.up[ra], self.map[ra] = rb, (ua / ub, (za - zb) / ub)
                    del known[ra]
                else:
                    again.append((a, b, at))
            if len(again) == len(left):
                raise ModelError(f"The factor between two clocks is neither given nor to be found ({again[0][2]}).")
            left = again

    def tick(self, key: tuple) -> Any:
        return self.bases[key[0]].ticks[key[1:]]

    # -------------------------------------------------------------------------------------------- expressions

    def fix(self, roots: Iterable[Any]) -> list[Any]:
        """The expressions without the operators of this chapter."""
        roots, done = list(roots), self.done
        for n in g.walk(roots):
            if n.id in done:
                continue
            args = tuple(done[a.id] if isinstance(a, Node) else a for a in n.args)
            op = n.op
            if op not in OPERATORS:
                if op == "start" and args[0].id in self.of_var and args[0].variability == "discrete":
                    done[n.id] = g.node("pre", args, n.type, n.extra)  # in a clocked algorithm
                else:
                    done[n.id] = n if all(x is y for x, y in zip(args, n.args)) else g.rebuild(n, args)
            elif op == "previous":
                done[n.id] = self._before(args[0], False)
            elif op == "csample":
                done[n.id] = self._before(args[0], True)
            elif op == "ticks":
                done[n.id] = self.tick(self.find(self.place[n.id]))
            elif op in ("interval", "firstTick"):
                r, f, s = self.find(self.place[n.id])
                done[n.id] = getattr(self.bases[r], op)(f, s)
            elif op == "Clock":
                done[n.id] = None
            else:
                done[n.id] = args[0]
        return [done[r.id] if isinstance(r, Node) else r for r in roots]

    def _before(self, x: Any, sampled: bool) -> Any:
        """The value before the event."""
        if not isinstance(x, Node) or x.op == "time" or x.op == "var" and x.variability in ("parameter", "constant"):
            return x
        if sampled and not any(n.op == "var" and n.variability not in ("parameter", "constant") for n in g.walk([x])):
            return x
        if x.op != "var":
            h = self.held.get(x.id)
            if h is None:
                from .flatten import Equation

                h = self.held[x.id] = self.helper("sampled", x.type, "continuous" if x.type == "R" else "discrete")
                h.enum = h.extra = x.extra if x.type == "E" else None
                self.flat.equations.append(Equation(h, x, "sample(...)"))
            x = h
        return g.node("pre", (x,), x.type, x.extra)

    # -------------------------------------------------------------------------------------------- equations

    def _partition(self, key: tuple, equations: list[Equation], variables: list[Var]) -> None:
        """Equations of one clock: each gives one variable its value at a tick."""
        from .flatten import Equation

        tick = self.tick(key)
        equations = [e for e in equations if g.kind(e.left) != "C" and g.kind(e.right) != "C"]
        equations += self._discretized(key, equations, variables)
        for e in equations:
            e.left, e.right, e.active = self.fix([e.left, e.right, e.active])
        for v in variables:
            v.select = ""  # nothing here is a state of the continuous model
        index = {v.id: k for k, v in enumerate(variables)}

        def used(x: Any) -> set[int]:
            """Variables whose new value the expression needs."""
            out, stack, seen = set(), [x], set()
            while stack:
                n = stack.pop()
                if isinstance(n, Node) and n.id not in seen and n.op != "pre":
                    seen.add(n.id)
                    if n.id in index:
                        out.add(index[n.id])
                    stack += n.args
            return out

        explicit: list[dict[int, Any]] = []
        needs: list[set[int]] = []
        all_needs: list[set[int]] = []
        for e in equations:
            found: dict[int, Any] = {}
            own = [k for k, v in enumerate(variables) if v.name.startswith(e.scope)] if e.scope else range(len(variables))
            own = set(own)
            for a, b in ((e.left, e.right), (e.right, e.left)):
                if isinstance(a, Node) and a.op == "neg":
                    a, b = a.args[0], g.neg(b)
                elif isinstance(a, Node) and a.op == "not":
                    a, b = a.args[0], g.not_(b)
                if isinstance(a, Var) and a.id in index and index[a.id] in own and index[a.id] not in used(b):
                    found[index[a.id]] = b
            explicit.append(found)
            needs.append((used(e.left) | used(e.right)) & own)
            all_needs.append(used(e.left) | used(e.right) | used(e.active))
        owner: dict[int, int] = {}

        def place(i: int, options: Callable[[int], Iterable[int]], tried: set[int]) -> bool:
            for k in options(i):
                if k not in tried:
                    tried.add(k)
                    if k not in owner or place(owner[k], options, tried):
                        owner[k] = i
                        return True
            return False

        plain = [g.kind(e.left) == "R" for e in equations]
        left = [i for i in sorted(range(len(equations)), key=lambda i: plain[i]) if not place(i, lambda i: explicit[i], set())]
        for i in left:
            if not place(i, lambda i: needs[i] if plain[i] else explicit[i], set()):
                raise NotDetermined(f"No clocked variable is left for the equation {equations[i]!r} ({equations[i].at}).")
        for k, v in enumerate(variables):
            if k not in owner:
                raise NotDetermined(f"No equation determines the clocked variable {v.name!r}.")
        looped = self._loops([all_needs[owner[k]] for k in range(len(variables))])
        for k, v in enumerate(variables):
            e = equations[owner[k]]
            before = g.node("pre", (v,), v.type, v.extra)
            value = explicit[owner[k]].get(k)
            if value is None or k in looped and v.type == "R":
                v.variability = "continuous"  # one of several unknowns that are solved together
                rest = g.choose(g.and_(tick, e.active), g.sub(e.left, e.right), g.sub(v, before))
                self.flat.equations.append(Equation(rest, 0.0, e.at))
                continue
            if v.type == "R":
                value = g.to_real(value)
            if e.active is True and isinstance(value, Var) and value.id in index and _start(value) == _start(v):
                self.flat.equations.append(Equation(v, value, e.at))
            else:
                self.flat.equations.append(Equation(v, g.choose(g.and_(tick, e.active), value, before), e.at))

    @staticmethod
    def _loops(needs: list[set[int]]) -> set[int]:
        from .reduce import strong

        return {k for part in strong([sorted(x - {i}) for i, x in enumerate(needs)]) if len(part) > 1 for k in part}

    def _discretized(self, key: tuple, equations: list[Equation], variables: list[Var]) -> list[Equation]:
        """Replace der(x) by the formula of the solver method."""
        from .flatten import Equation

        ders = [n for n in g.walk(x for e in equations for x in (e.left, e.right)) if n.op == "der"]
        if not ders:
            return []
        names = {m for k, m in self.methods if self.find(k) == key} or {m for k, m in self.methods if self.find(k)[0] == key[0]}
        x = ders[0].args[0]
        if len(names) != 1:
            raise ModelError(f"der({g.text(x)}) belongs to a clock, which needs exactly one solver method, not {len(names)}.")
        method = names.pop()
        if method not in METHODS:
            from .flatten import Unsupported

            raise Unsupported(f"The solver method {method!r} of a clock is not supported; possible are {', '.join(METHODS)}.")
        base = self.bases[key[0]]
        first, h = base.firstTick(*key[1:]), base.interval(*key[1:])
        out = []
        if method == "ExplicitEuler" and (reduced := self._reduced(equations, variables)) is not None:
            for x, slope in reduced:
                old = g.node("pre", (x,), "R")
                step = g.add(old, g.mul(h, g.node("pre", (slope,), "R")))
                out.append(Equation(x, g.choose(first, old, step), f"der({x.name})"))
            return out
        for n in ders:
            x = n.args[0]
            d = self.helper(f"der({x.name})", "R", "discrete")
            variables.append(d)
            self.done[n.id] = d
            old, last = (g.node("pre", (v,), "R") for v in (x, d))
            slope = last if method == "ExplicitEuler" else d if method == "ImplicitEuler" else g.mul(0.5, g.add(last, d))
            out.append(Equation(x, g.choose(first, old, g.add(old, g.mul(h, slope))), f"der({x.name})"))
        return out

    def _reduced(self, equations: list[Equation], variables: list[Var]) -> list[tuple[Var, Var]] | None:
        """If the equations restrict the quantities whose derivatives stand there, as in the inverse model of a plant, they are
        differentiated first, as they would be without a clock. Then `equations` and `variables` are the new ones, and the
        result are the states with their derivatives; otherwise it is None."""
        from .flatten import Equation, Flat
        from .reduce import Reducer

        plain = [e for e in equations if g.kind(e.left) == "R" and e.active is True and not e.scope]
        unknown = [v for v in variables if v.type == "R"]
        own, outside = {v.id for v in unknown}, {}

        def foreign(n: Node) -> bool:
            return n.op in OPERATORS or n.op == "var" and n.id not in own and n.variability not in ("parameter", "constant")

        def inner(root: Any) -> Any:
            """The expression with a name for each value that comes from elsewhere."""
            stack, seen = [root], set()
            while stack:
                n = stack.pop()
                if isinstance(n, Node) and n.id not in seen:
                    seen.add(n.id)
                    if not foreign(n):
                        stack += n.args
                    elif n.id not in outside:
                        outside[n.id] = Var(g.text(n), n.type, "parameter"), n
                        outside[n.id][0].enum = getattr(n, "enum", None)
            return g.substitute([root], {i: v for i, (v, _) in outside.items()})[0]

        flat = Flat("", variables=list(unknown), equations=[Equation(inner(e.left), inner(e.right), e.at) for e in plain])
        flat.time = self.flat.time
        for v in unknown:
            v.variability = "continuous"
        try:
            system = Reducer(flat).reduce()
        except ModelError:
            return None
        finally:
            for v in unknown:
                v.variability = "discrete"
        slopes = {n.args[0].id for n in g.walk(x for e in plain for x in (e.left, e.right)) if n.op == "der"}
        if len(system.states) == len(slopes):  # each has an equation of its own
            return None
        if system.remaining:
            raise ModelError("The constraints between the states of a clocked controller cannot be solved for some of them.")
        back = {v.id: n for v, n in outside.values()}
        done: dict[int, Any] = {}

        def outer(left: Any, right: Any, at: str) -> Equation:
            return Equation(*g.substitute([left, right], back, done), at)

        left = {id(e) for e in plain}
        equations[:] = [e for e in equations if id(e) not in left]
        equations += [outer(e.left, e.right, e.at) for e in system.equations]
        equations += [outer(v, value, at) for v, value, at in system.dependent]
        equations += [outer(v, x, v.name) for v in unknown if (x := system.value_of(v)) is not v]
        for v in {v.id: v for c in system.chains for v in c}.values():
            if v.id not in own:
                v.variability = "discrete"
                variables.append(v)
                self.flat.variables.append(v)
        follows = {c[k].id: c[k + 1] for c in system.chains for k in range(len(c) - 1)}
        return [(v, follows[v.id]) for v in system.states]


class Base:
    """The event behind a group of related clocks."""

    def __init__(self, clocks: Clocks, root: int) -> None:
        self.clocks, self.root = clocks, root
        self.keys: dict[tuple[Fraction, Fraction], None] = {}
        self.ticks: dict[tuple[Fraction, Fraction], Any] = {}
        self.counts: dict[tuple[Fraction, Fraction], tuple[int, int]] = {}
        self.stamps: dict[tuple[Fraction, Fraction], Var] = {}
        self.count: Var | None = None

    def _where(self, *nodes: Node) -> str:
        places = [at for n in nodes if (at := self.clocks.at[self.clocks.one[n.id]].strip())]
        return f" ({' and '.join(places)})" if places else ""

    def use(self, f: Fraction, s: Fraction) -> None:
        self.keys[f, s] = None

    def build(self) -> None:
        c = self.clocks
        made = [(*c.find(k)[1:], n) for k, n in c.definitions if c.find(k)[0] == self.root]
        if not made:
            c.flat.warnings.append("A clock without an interval ticks every second.")
            f, s = next(iter(self.keys))
            made = [(f, s, g.node("Clock", (), "C", ("periodic", ONE)))]
        f, s, n = made[0]
        self.kind = n.extra[0]
        if self.kind == "periodic":
            self.unit = n.extra[1] / f
            for f2, s2, n2 in made[1:]:
                if n2.extra[0] != "periodic" or n2.extra[1] / f2 != self.unit or s2 != s:
                    raise ModelError(f"One clock has two different definitions{self._where(n, n2)}.")
            step = common([k for k, _ in self.keys] + [d - s for _, d in self.keys])
            self.tick = g.node("sample", (-math.inf, float(self.unit * step)), "B")
        else:
            if any(n2 is not n or (f2, s2) != (f, s) for f2, s2, n2 in made[1:]):
                raise ModelError(f"One clock has two different definitions{self._where(n)}.")
            step = f
            (self.first,) = c.fix([n.args[-1]])
            if self.kind == "event":
                (condition,) = c.fix([n.args[0]])
                # The clock ticks when the condition has become true for certain: what the tick changes may change it back.
                risen = c.helper("risen", "B", "discrete")
                self._equation(risen, g.node("pre", (c.truth(condition),), "B"))
                self.tick = g.node("edge", (risen,), "B")
            else:
                self.tick = self._varying(n)
        where = c.at[self.root].strip() or "a clock"
        for key in self.keys:
            many, late = key[0] / step, (key[1] - s) / step
            if many.denominator != 1 or late.denominator != 1:
                raise ModelError(f"A clock would have to tick between the events that define it ({where}).")
            if late < 0:
                raise ModelError(f"backSample(...) would let a clock start before the simulation ({where}).")
            self.counts[key] = int(many), int(late)
            if (many, late) == (1, 0):
                self.ticks[key] = self.tick
            else:
                v = c.helper("tick", "B", "discrete")
                gone = g.sub(self.counter(), int(late))
                due = g.and_(g.compare(">=", gone, 0, False), g.compare("==", g.function("mod", gone, int(many)), 0, False))
                self._equation(v, g.and_(self.tick, due))
                self.ticks[key] = g.and_(self.tick, v)

    def _equation(self, v: Var, value: Any) -> None:
        from .flatten import Equation

        self.clocks.flat.equations.append(Equation(v, value, "a clock"))

    def _varying(self, n: Node) -> Any:
        """A clock whose interval is a variable: the next tick is known at each tick."""
        c = self.clocks
        following, tick = c.helper("next tick", "R", "discrete"), c.helper("tick", "B", "discrete")
        following.start = -math.inf
        before = g.node("pre", (following,), "R")
        self._equation(tick, g.and_(g.compare(">=", c.flat.time, before), g.not_(g.node("initial", (), "B"))))
        (length,) = c.fix([n.args[0]])
        self._equation(following, g.choose(tick, g.add(c.flat.time, length), before))
        return g.node("edge", (tick,), "B")

    def counter(self) -> Var:
        """The number of the tick, from 0."""
        if self.count is None:
            self.count = n = self.clocks.helper("ticks", "I", "discrete")
            n.start = -1
            before = g.node("pre", (n,), "I")
            self._equation(n, g.choose(self.tick, g.add(before, 1), before))
        return self.count

    def firstTick(self, f: Fraction, s: Fraction) -> Any:  # noqa: N802 - the name in Modelica
        return g.compare("==", self.counter(), self.counts[f, s][1], False)

    def interval(self, f: Fraction, s: Fraction) -> Any:
        if self.kind == "periodic":
            return float(f * self.unit)
        stamp = self.stamps.get((f, s))
        now = self.clocks.flat.time
        if stamp is None:
            stamp = self.stamps[f, s] = self.clocks.helper("tick time", "R", "discrete")
            self._equation(stamp, g.choose(self.ticks[f, s], now, g.node("pre", (stamp,), "R")))
        return g.choose(self.firstTick(f, s), g.to_real(self.first), g.sub(now, g.node("pre", (stamp,), "R")))


def _start(v: Var) -> Any:
    return v.start if v.start is not None else g.fallback(v.type, v.min, v.max, v.enum)


def _text(f: Fraction, s: Fraction) -> str:
    return f"every {f} units" + (f" from {s}" if s else "")
