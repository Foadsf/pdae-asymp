"""The equations at the beginning: which start values count, and in which order everything is computed (8.6)."""

from __future__ import annotations

from typing import Any

from . import graph as g
from .flatten import Equation
from .graph import Node, NotDetermined, Var
from .program import Group, Program, groups_of
from .reduce import _SELECT, Uses, bits, discrete, replace


def default(v: Var) -> Any:
    """The start value of a variable if none is given."""
    return g.fallback(v.type, v.min, v.max, v.enum)


class Initial:
    """Chooses as many start values as conditions are missing."""

    def __init__(self, program: Program, given: bool = False) -> None:
        self.program = program
        self.given = given  # start values that the model states come before those that it leaves open, also for states
        self.system = s = program.system
        self.warnings: list[str] = []
        self.previous: dict[int, Var] = {}  # for each pre(...) node a variable
        self.starts: dict[int, tuple[Any, bool]] = {}  # start value of each unknown, and whether it was given
        self.fixed: list[tuple[Any, Any, str]] = []
        self._collect()
        self.done: dict[int, Any] = {}
        # Everything that can have a value of its own.
        self.unknown: list[Var] = [*s.all_states, *s.unknowns, *(v for v, _, _ in s.discrete), *s.parameters]
        self.equations: list[Equation] = []
        self.choices: list[list[Var] | None] = []
        for e in (*s.equations, *s.constraints):
            self._add(e.left, e.right, e.at)
        for v, value, at in s.discrete:
            self._add(v, value, at, True)
        first = len(self.equations)
        for e in s.initial:
            self._add(e.left, e.right, e.at or "an initial equation")
        for expression, value, name in self.fixed:
            self._add(expression, value, f"the start value of {name}")
        for i in range(first, len(self.equations)):
            e = self.equations[i]
            kinds = {g.kind(x) for x in (e.left, e.right) if isinstance(x, Node)}  # the 0 of "0 = x - 2 y" is a number
            if kinds != {"R"}:
                self.choices[i] = [x for x in (e.left, e.right) if isinstance(x, Var)]
        self.unknown += self.previous.values()
        self.extra: list[Equation] = []
        self.groups = self._sort()

    # ------------------------------------------------------------------------------------------- start values

    def _collect(self) -> None:
        """Start values of the variables of the model, for the variables that are left."""
        s = self.system
        for v in s.flat.variables:
            if v.name in s.flat.open:
                continue
            x = s.value_of(v)
            sign = 1
            if isinstance(x, Node) and x.op == "neg":
                x, sign = x.args[0], -1
            if v.start is not None and isinstance(x, Var):
                given = g.neg(v.start) if sign < 0 else v.start
                old = self.starts.get(x.id)
                if old is None or v is x or v.fixed is True:
                    if old is None or not old[1] or v.fixed is True:
                        self.starts[x.id] = (given, v.fixed is True)
            if x is not v and isinstance(x, Var):
                for name in ("nominal", "min", "max"):
                    if getattr(x, name) is None and sign > 0:
                        setattr(x, name, getattr(v, name))
                if not x.select or _SELECT.get(x.select, 0) < _SELECT.get(v.select, 0):
                    x.select = v.select
            if v.fixed is True and v.variability != "parameter":
                value = v.start if v.start is not None else default(v)
                if not isinstance(x, Node):
                    if not isinstance(value, Node) and abs(g.rank(x) - g.rank(value)) > 1e-9:
                        self.warnings.append(f"{v.name!r} is constant, so its start value {g.text(value)} cannot hold.")
                    continue
                value = g.neg(value) if sign < 0 else value
                if discrete(v) and x.op == "var":
                    x = g.node("pre", (x,), x.type)
                self.fixed.append((x, value, v.name))
            elif v.fixed is True:
                self.fixed.append((v, v.start if v.start is not None else default(v), v.name))

    def start_of(self, v: Var) -> Any:
        found = self.starts.get(v.id)
        if found is not None:
            return found[0]
        return v.start if v.start is not None else default(v)

    # ---------------------------------------------------------------------------------------------- equations

    def _new(self, n: Node) -> Any:
        if n.op == "initial":
            return True
        if n.op in ("edge", "terminal", "sample"):
            return False
        if n.op == "delay":
            return n.args[0]
        if n.op == "belt":
            return n.extra[2][-1 if n.extra[0] else 0]
        if n.op == "pre":
            v = self.previous.get(n.id)
            if v is None:
                x = n.args[0]
                v = self.previous[n.id] = Var(f"pre({g.text(x)})", n.type, "discrete")
                v.enum = getattr(x, "enum", None)
                if isinstance(x, Var):
                    v.start = self.start_of(x)
                slot = self.program.slot(n)
                self.program.slots[v.id] = slot
            return v
        return None

    def _add(self, left: Any, right: Any, at: str, one: bool = False) -> None:
        left, right = replace([left, right], self._new, self.done)
        if not isinstance(left, Node) and not isinstance(right, Node):
            if g.rank(left) != g.rank(right) and not (
                g.kind(left) in "RI" and abs(left - right) <= 1e-9 * max(abs(left), abs(right))
            ):
                raise NotDetermined(f"The initial equations contradict each other: {g.text(left)} = {g.text(right)} ({at}).")
            return
        self.equations.append(Equation(left, right, at))
        choice = None
        if one:
            choice = [left] + ([right] if isinstance(right, Var) and right.id in {v.id for v in self.previous.values()} else [])
        self.choices.append(choice)

    # ------------------------------------------------------------------------------------------------ sorting

    def _sort(self) -> list[Group]:
        unknown = self.unknown
        number = {v.id: k for k, v in enumerate(unknown)}
        uses = Uses(lambda n: 1 << number[n.id] if n.op == "var" and n.id in number else 0)
        needs = [
            bits(uses(e.left, e.right)) if c is None else [number[v.id] for v in c if v.id in number]
            for e, c in zip(self.equations, self.choices)
        ]
        # A variable can only be computed from an equation in which it does not stand below a condition alone;
        # numerical trouble of that kind shows when the equations are solved.
        owner = [-1] * len(unknown)

        def place(i: int) -> bool:
            """Find an unknown for equation i, moving others if needed (breadth first)."""
            came: dict[int, int] = {}
            queue = [i]
            for e in queue:
                for k in needs[e]:
                    if k in came:
                        continue
                    came[k] = e
                    if owner[k] < 0:
                        while True:
                            e = came[k]
                            before = held.get(e)
                            owner[k] = e
                            held[e] = k
                            if e == i:
                                return True
                            k = before  # type: ignore[assignment]
                    queue.append(owner[k])
            return False

        held: dict[int, int] = {}
        for i, e in enumerate(list(self.equations)):
            if not place(i):
                text = f"{e.at}: " if e.at else ""
                self.warnings.append(f"The initial conditions are more than needed; not used: {text}{str(e)[:150]}")
                self.extra.append(e)
        self.chosen: list[str] = []
        self.assumed: list[str] = []  # states whose start values the model leaves open
        for v in self._candidates():
            k = number[v.id]
            needs.append([k])
            self.equations.append(Equation(v, self.start_of(v), f"the start value of {v.name}"))
            if place(len(needs) - 1):
                self.chosen.append(v.name)
            if all(o >= 0 for o in owner):
                break
        alone = set()
        equations = list(self.equations)
        for k, v in enumerate(unknown):
            i = owner[k]
            e = equations[i]
            choice = self.choices[i] if i < len(self.choices) else [v]
            if choice is not None and (e.left is v or e.right is v):
                if e.left is not v:
                    equations.append(Equation(v, e.left, e.at))
                    owner[k] = len(equations) - 1
                alone.add(k)
        return groups_of(unknown, equations, owner, alone)

    def joint(self) -> tuple[list[Group], list[Var], list[Equation], list[Group]]:
        """The same without a choice: discrete assignments, real unknowns, and all equations for these at once, with those
        that seemed to be too many and without the start values that were only guesses. What merely follows from the others,
        like the angle of a vector for the report, comes last."""
        chosen = set(self.chosen)
        steps, unknown, equations = [], [], []
        for group in self.groups:
            for x in group.inner or [group]:
                if not x.discrete:
                    unknown += x.unknown
                    equations += x.equations
                elif x.unknown[0].name in chosen and x.unknown[0].type == "R" and x.unknown[0].id not in self.pre_ids():
                    unknown += x.unknown
                else:
                    steps.append(Group(x.unknown, x.equations, discrete=True))
        equations += [e for e in self.extra if g.kind(e.left) in "RI" and g.kind(e.right) in "RI"]
        number = {v.id: k for k, v in enumerate(unknown)}
        uses = Uses(lambda n: 1 << number[n.id] if n.op == "var" and n.id in number else 0)
        needs = [bits(uses(e.left, e.right)) for e in equations]
        users: list[set[int]] = [set() for _ in unknown]
        for i, ks in enumerate(needs):
            for k in ks:
                users[k].add(i)
        last: list[Group] = []
        todo = [k for k, u in enumerate(users) if len(u) == 1]
        gone, over = set(), set()
        while todo:
            k = todo.pop()
            v = unknown[k]
            if len(users[k]) != 1:
                continue
            (i,) = users[k]
            e = equations[i]
            value = e.right if e.left is v else e.left if e.right is v else None
            if value is None or uses(value) >> k & 1:
                continue
            last.append(Group([v], [Equation(v, value, e.at)], discrete=True))
            gone.add(k)
            over.add(i)
            for j in needs[i]:
                users[j].discard(i)
                if len(users[j]) == 1:
                    todo.append(j)
        unknown = [v for k, v in enumerate(unknown) if k not in gone]
        equations = [e for i, e in enumerate(equations) if i not in over]
        return steps, unknown, equations, last[::-1]

    def pre_ids(self) -> set[int]:
        return {v.id for v in self.previous.values()}

    def _candidates(self) -> list[Var]:
        """Unknowns in the order in which their start values are taken."""
        s = self.system
        level = {v.id: k for chain in s.chains for k, v in enumerate(chain)}
        given = {i for i in self.starts}
        if self.given:
            every = [*s.all_states, *s.unknowns]
            first = [v for v in every if v.type == "R" and (v.id in given or v.start is not None)]
            known = {v.id for v in first}
            first.sort(key=lambda v: (-_SELECT.get(v.select, 0), level.get(v.id, 0)))
            rest = [*s.parameters, *(v for v, _, _ in s.discrete), *(v for v in every if v.id not in known)]
            return [*self.previous.values(), *first, *rest]
        self.assumed = [v.name for v in s.states if v.id not in given and v.start is None]
        states = sorted(
            s.all_states, key=lambda v: (-_SELECT.get(v.select, 0), v.id not in given and v.start is None, level[v.id])
        )  # fmt: skip
        return [*self.previous.values(), *states, *s.parameters, *(v for v, _, _ in s.discrete), *s.unknowns]
