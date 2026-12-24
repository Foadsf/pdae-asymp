"""Algorithms of a model whose loops, indices or sizes depend on variables.

Such an algorithm has no fixed formula, like the functions in `trace.py`, and it is treated like them: as one operation with
the values that it reads as arguments and the variables that it assigns as results, which is run anew when it is needed.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from . import graph as g, syntax as s
from .graph import ModelError, Node, Unsupported, Var
from .trace import Family, Oracle
from .values import elements

if TYPE_CHECKING:
    from .evaluate import Env
    from .flatten import Flattener

ONCE = {"edge", "change", "delay", "spatialDistribution", "sample", "terminate", "reinit", "inStream", "actualStream"}
VALUES = {"der", "pre", "initial", "terminal"}  # their results count as something that is read


def read(body: Any, assigned: set[str]) -> list[Any]:
    """Expressions without subscripts for all that statements read, except for what they assign."""
    found: dict[str, Any] = {}

    def note(e: Any) -> None:
        found.setdefault(s.show(e), e)

    def bare(ref: Any) -> Any:
        return s.Ref(tuple((n, None) for n, _ in ref.parts), ref.root, ref.at)

    def visit(x: Any, inner: frozenset[str]) -> None:
        if isinstance(x, (list, tuple)):
            for y in x:
                visit(y, inner)
        elif isinstance(x, s.Ref):
            visit([subs for _, subs in x.parts if subs], inner)
            if x.root or x.parts[0][0] not in assigned and x.parts[0][0] not in inner:
                note(bare(x))
        elif isinstance(x, s.When):
            raise Unsupported("A loop whose end depends on variables cannot stand beside a when clause.")
        elif isinstance(x, (s.Call, s.Partial)):
            name = s.dotted(x.name)
            if name in ONCE or name.startswith("Connections."):
                raise Unsupported(f"{name}(...) cannot stand in an algorithm whose loops depend on variables.")
            if name in VALUES and all(isinstance(a, s.Ref) for a in x.args):
                if x.args and x.args[0].parts[0][0] in assigned:
                    raise Unsupported(f"{s.show(x)} is assigned by the same algorithm, whose loops depend on variables.")
                note(s.Call(x.name, [bare(a) for a in x.args], [], None, x.at))
                visit([subs for a in x.args for _, subs in a.parts if subs], inner)
                return
            if isinstance(x, s.Call):
                inner = inner | {n for n, _ in x.loops or ()}
                visit([r for _, r in x.loops or ()], inner)
                visit(x.args, inner)
            visit([v for _, v in x.named], inner)
        elif isinstance(x, s.Do) and s.dotted(x.call.name) != "assert":
            raise Unsupported(f"{s.show(x.call)} cannot stand in an algorithm whose loops depend on variables.")
        elif isinstance(x, (s.For, s.Array)):
            inner = inner | {n for n, _ in x.loops or ()}
            visit([r for _, r in x.loops or ()], inner)
            visit(x.body if isinstance(x, s.For) else x.items, inner)
        elif isinstance(x, s.Tree):
            visit([getattr(x, n, None) for n in type(x).__slots__], inner)

    visit(body, frozenset())
    return list(found.values())


class Whole:
    """An algorithm as one operation; it answers like a call of a function (`evaluate.OpaqueCall`)."""

    guard = None
    closed = False

    def __init__(self, world: Flattener, body: list, env: Env, start: dict[str, Any], before: dict[str, Any], name: str) -> None:
        from .evaluate import _collect

        self.world, self.body, self.env, self.start, self.before, self.name = world, body, env, start, before, name
        self.args: list[Node] = []
        for v in before.values():
            _collect(v, self.args)
        for e in read(body, set(start)):
            _collect(self._value(e), self.args)
        self.targets: list[Var] = []
        for v in start.values():
            _collect(v, self.targets)
        self.count = len(self.targets)
        self.family = Family()
        self.wanted = self.family.wanted
        self.type = SimpleNamespace(elem=SimpleNamespace(path=name, tree=SimpleNamespace(purity="pure")))

    def _value(self, e: Any) -> Any:
        """What is read; a component stands for all its variables."""
        from .instance import Comp

        v = self.world.refer(e, self.env) if isinstance(e, s.Ref) else self.world.ev(e, self.env)
        return self.world.ev(e, self.env) if isinstance(v, Comp) else v

    def results(self) -> list[Node]:
        return [g.node("call", tuple(self.args), v.type, (self, k)) for k, v in enumerate(self.targets)]

    def slope(self, part: Any, k: int) -> int:
        """The number of a derivative among the results."""
        n = self.count
        way = (part, (k,)) if part < n else (self.wanted[part - n][0], (*self.wanted[part - n][1], k))
        if way not in self.wanted:
            self.wanted.append(way)
        return n + self.wanted.index(way)

    def formula(self, values: list[Any], oracle: Oracle) -> list[Any]:
        """All results as expressions on the course that the oracle decides."""
        g.share(self.args)
        new = dict(zip((a.id for a in self.args), values))
        oracle.values.update({i: oracle.value(v) for i, v in new.items()})
        results = self._run(oracle)
        done: dict[int, Any] = {}
        decisions = dict(oracle.decisions)
        oracle.decisions.clear()
        for n, v in decisions.values():
            (n,) = g.substitute([n], new, done)
            if isinstance(n, Node):
                oracle.decisions[n.id] = n, v
        oracle.solved[:] = [(us, g.substitute(rests, new, done), x) for us, rests, x in oracle.solved]
        return g.substitute(results, new, done)

    def compute(self, values: list[Any], oracle: Oracle | None = None) -> list[Any]:
        """All results for given numbers."""
        if oracle is not None:
            return self.formula(values, oracle)
        with g.apart():
            g.share(self.args)
            oracle = Oracle(dict(zip((a.id for a in self.args), values)))
            return [oracle.value(v) for v in self._run(oracle)]

    def _run(self, oracle: Oracle) -> list[Any]:
        from .evaluate import Env, Frame

        w = self.world
        state = {k: getattr(w, k) for k in ("oracle", "guard", "in_when", "flowing", "procedure", "frame_start")}
        frame = Frame()
        frame.values.update(self.before)
        frame.body, frame.results = self.body, set(self.start)
        w.oracle, w.guard, w.in_when, w.procedure, w.frame_start = oracle, True, False, None, self.start
        try:
            w.execute(self.body, Env(self.env.scope, self.env.names, False, frame))
        finally:
            for k, v in state.items():
                setattr(w, k, v)
        out: list[Any] = []

        def gather(old: Any, new: Any) -> None:
            if type(old).__name__ == "Rec":
                for k, x in old.fields.items():
                    gather(x, new.fields[k])
            elif isinstance(old, Var):
                out.append(w.convert(new, old.type, old.name, old.enum))
            elif hasattr(old, "shape"):
                if getattr(new, "shape", None) != old.shape:
                    raise ModelError("An algorithm changes the size of an array")
                for x, y in zip(elements(old), elements(new)):
                    gather(x, y)

        for name, old in self.start.items():
            gather(old, frame.values[name])
        return out
