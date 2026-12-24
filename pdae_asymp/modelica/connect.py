"""Connections: equal potentials, sums of flows, streams, expandable connectors and spanning trees (chapters 9 and 15)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from . import graph as g
from . import syntax as s
from .graph import ModelError, Node, Var
from .instance import DISABLED, Comp, Elem, component
from .rules import check_end, check_pair, check_sources
from .values import Rec, array, elements

if TYPE_CHECKING:
    from .evaluate import Env
    from .flatten import Flattener


class _Missing(Exception):
    """A member of an expandable connector that no connection has defined yet."""

    def __init__(self, bus: Comp, name: str, subs: Any) -> None:
        super().__init__(name)
        self.bus, self.name, self.subs = bus, name, subs


class Sets:
    """Disjoint sets of keys."""

    def __init__(self) -> None:
        self.parent: dict[Any, Any] = {}

    def root(self, k: Any) -> Any:
        parent = self.parent
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def join(self, a: Any, b: Any) -> bool:
        a, b = self.root(a), self.root(b)
        self.parent[b] = a
        return a != b

    def groups(self) -> list[list[Any]]:
        out: dict[Any, list[Any]] = {}
        for k in self.parent:
            out.setdefault(self.root(k), []).append(k)
        return list(out.values())


class Connections:
    def __init__(self, world: Flattener) -> None:
        self.world = world
        self.stated: list[tuple[s.Connect, Env]] = []
        self.sets = Sets()
        self.vars: dict[int, Var] = {}
        self.counts: dict[int, int] = {}
        self.known: list[tuple[Any, Any, str]] = []  # equal values that are not variables
        self.owner: dict[int, Comp] = {}  # the connector of a stream or flow variable
        self.branches: list[tuple[Comp, Comp]] = []
        self.roots: dict[int, tuple[Comp, float | None]] = {}
        self.optional: list[tuple[Comp, Comp, list]] = []
        self.above: dict[int, Comp | None] = {}
        self.parts: list[Comp] = []
        self.buses: dict[int, Comp] = {}
        self.undefined: set[int] = set()

    # ---------------------------------------------------------------------------------------- what is stated

    def add(self, e: s.Connect, env: Env) -> None:
        self.stated.append((e, env))

    def statement(self, call: s.Call, env: Env) -> None:
        """Connections.root, .potentialRoot and .branch"""
        word = call.name.parts[1][0]
        if word not in ("root", "potentialRoot", "branch"):
            raise ModelError(f"Connections.{word}(...) is not a statement{self.world.place(call, env.scope)}.")
        self.world.optional_allowed = True
        ends = [self.world.refer(a, env) for a in call.args[: 2 if word == "branch" else 1] if isinstance(a, s.Ref)]
        self.world.optional_allowed = False
        if any(c is DISABLED for c in ends):
            return
        if not ends or not all(isinstance(c, Comp) for c in ends):
            raise ModelError(f"Connections.{word}(...) needs overdetermined variables of connectors.")
        if word == "branch":
            self.branches.append((ends[0], ends[1]))
        else:
            named = dict(call.named)
            tree = call.args[1] if len(call.args) > 1 else named.get("priority")
            priority = float(self.world.ev(tree, env)) if tree is not None else 0.0
            self.roots[id(ends[0])] = (ends[0], None if word == "root" else priority)

    def question(self, call: s.Call, env: Env) -> Any:
        """Connections.isRoot and .rooted, answered when the tree is known."""
        word = call.name.parts[1][0]
        if word not in ("isRoot", "rooted"):
            raise ModelError(f"Connections.{word}(...) gives no value.")
        self.world.optional_allowed = True
        c = self.world.refer(call.args[0], env)
        self.world.optional_allowed = False
        if c is DISABLED:
            return False
        if word == "isRoot":
            return self.above.get(id(c), c) is None
        for a, b in self.branches:
            if c is a or c is b:
                other = b if c is a else a
                return self.above.get(id(other)) is c
        raise ModelError(f"rooted({c.name}): there is no Connections.branch(...) for it.")

    def cardinality(self, c: Any) -> int:
        return self.counts.get(id(c), 0)

    # --------------------------------------------------------------------------------------------- resolving

    def build(self, parts: list[Comp]) -> None:
        """Join the variables of all connections; new members of expandable connectors appear on the way."""
        self.parts = parts
        waiting = self.stated
        pairs: list[tuple[Any, Any, bool, bool, str]] = []
        buses: list[tuple[Comp, Comp]] = []
        while waiting:
            left: list[tuple[s.Connect, Env]] = []
            for e, env in waiting:
                found = self._try(e, env, final=False)
                if found is None:
                    left.append((e, env))
                    continue
                pairs.append(found)
                a, b = found[0], found[1]
                if isinstance(a, Comp) and isinstance(b, Comp) and self._expandable(a) and self._expandable(b):
                    buses.append((a, b))
            self._spread(buses)
            if len(left) == len(waiting):
                for e, env in left:
                    pairs.append(self._try(e, env, final=True))
                break
            waiting = left
        self._spread(buses)
        for found in pairs:
            if found is not None:
                self._join(*found)
        self._span()

    def _expandable(self, c: Any) -> bool:
        return isinstance(c, Comp) and c.scope is not None and c.scope.is_expandable()

    def _try(self, e: s.Connect, env: Env, final: bool) -> Any:
        at = self.world.place(e, env.scope)
        ends: list[Any] = []
        missing: list[_Missing | None] = []
        for tree in (e.left, e.right):
            self.world.optional_allowed = True
            try:
                ends.append(self._end(tree, env))
                missing.append(None)
            except _Missing as exc:
                ends.append(None)
                missing.append(exc)
            finally:
                self.world.optional_allowed = False
        if any(x is DISABLED for x in ends):
            return (DISABLED, DISABLED, False, False, at)
        for k in (0, 1):
            if missing[k] is not None:
                if missing[1 - k] is not None:
                    if not final:
                        return None
                    raise ModelError(f"Neither side of connect({s.show(e.left)}, {s.show(e.right)}) is declared{at}.")
                self._define(missing[k], ends[1 - k], env)
                self.world.optional_allowed = True
                ends[k] = self._end((e.left, e.right)[k], env)
                self.world.optional_allowed = False
        sides = [self._is_outside(t, env) for t in (e.left, e.right)]
        for x in ends:
            if isinstance(x, Comp):
                self.counts[id(x)] = self.counts.get(id(x), 0) + 1
        return (*ends, *sides, at)

    def _end(self, tree: s.Ref, env: Env) -> Any:
        """The connector that a reference means."""
        world = self.world
        name, subs = tree.parts[0]
        if name in env.names:
            raise ModelError(f"{s.show(tree)!r} is not a connector.")
        found = env.scope.lookup(name)
        if found is None:
            raise ModelError(f"{s.show(tree)!r} is not known in {env.scope.path!r}{world.place(tree, env.scope)}.")
        if found.is_class:
            raise ModelError(f"{s.show(tree)!r} is not a connector{world.place(tree, env.scope)}.")
        cur: Any = world._subscript(component(found), subs, tree, env)
        for name, subs in tree.parts[1:]:
            if isinstance(cur, Comp) and self._expandable(cur) and cur.member(name) is None:
                raise _Missing(cur, name, subs)
            if isinstance(cur, Comp) and self._expandable(cur) and subs and name in cur.extra:
                self._grow(cur, name, world.subscripts(subs, None, env))
            cur = world._subscript(world._step(cur, name, tree), subs, tree, env)
        if isinstance(cur, Rec) or not isinstance(cur, (Comp, np.ndarray, Var)) and cur is not DISABLED:
            raise ModelError(f"{s.show(tree)!r} is not a connector{world.place(tree, env.scope)}.")
        check_end(cur, tree, world.place(tree, env.scope))
        return cur

    def _is_outside(self, tree: s.Ref, env: Env) -> bool:
        """Whether this is a connector of the component whose equations are read, and not one of its parts."""
        first = component(env.scope.lookup(tree.parts[0][0]))
        if isinstance(first, np.ndarray):
            first = first.flat[0] if first.size else None
        return isinstance(first, Comp) and (first.is_connector or bool(first.kind)) and first.parent is env.scope.top.comp

    # --------------------------------------------------------------------------------- expandable connectors

    def _define(self, m: _Missing, other: Any, env: Env) -> None:
        """Add a member to an expandable connector with the type of what is connected to it."""
        subs = self.world.subscripts(m.subs, None, env) if m.subs else None
        if m.name in m.bus.extra and subs:
            self._grow(m.bus, m.name, subs)
            return
        m.bus.extra[m.name] = self._copy(other, f"{m.bus.name}.{m.name}", m.name, m.bus, subs)

    def _grow(self, bus: Comp, name: str, subs: list[Any]) -> None:
        old = bus.extra[name]
        if isinstance(old, np.ndarray) and all(isinstance(i, int) for i in subs) and any(i > n for i, n in zip(subs, old.shape)):
            model = old.flat[0]
            shape = tuple(max(i, n) for i, n in zip(subs, old.shape))
            bus.extra[name] = self._array(model, f"{bus.name}.{name}", name, bus, shape, old)

    def _array(self, model: Any, full: str, name: str, bus: Comp, shape: tuple, old: Any = None) -> np.ndarray:
        out = np.empty(shape, dtype=object)
        for idx in np.ndindex(*shape):
            if old is not None and all(i < n for i, n in zip(idx, old.shape)):
                out[idx] = old[idx]
            else:
                out[idx] = self._copy(model, f"{full}[{','.join(str(i + 1) for i in idx)}]", name, bus, None)
        return out

    def _copy(self, other: Any, full: str, name: str, bus: Comp, subs: Any) -> Any:
        if subs:
            if not all(isinstance(i, int) for i in subs):
                raise ModelError(f"The size of {full!r} is not known.")
            return self._array(other, full, name, bus, tuple(subs))
        if isinstance(other, np.ndarray):
            if other.size and isinstance(other.flat[0], Comp):
                return self._array(other.flat[0], full, name, bus, other.shape)
            c = self._copy(other.flat[0], full, name, bus, None)
            c.dims, c.constraints = other.shape, None
            return c
        if isinstance(other, Var):
            c = Comp(full, self._elem(other, name), bus)
            c.kind, c.enum, c.dims, c.flow = other.type, other.enum, (), other.flow
            return c
        elem = Elem(name, other.elem.tree, other.elem.up, None, bus.scope)
        c = Comp(full, elem, bus)
        c.type, c.variability, c.flow = other.type, other.variability, other.flow
        if other.kind:
            c.kind, c.enum = other.kind, other.enum
            c.dims, c.constraints = self.world.leaf_dims(other), None
            c.attributes = {k: v for k, v in other.attributes.items() if k in ("unit", "quantity")}
            return c
        c.scope = other.type.scope(other.mod.sub if other.mod else {}, c)
        c.scope.open()
        return c

    @staticmethod
    def _elem(v: Var, name: str) -> Elem:
        tree = s.Component()
        tree.name = name

        class _Plain:
            __slots__ = ("tree", "first", "name", "protected", "mod", "comp")

        e: Any = _Plain()
        e.tree = e.first = tree
        e.name, e.protected, e.mod, e.comp = name, False, None, None
        return e

    def _spread(self, buses: list[tuple[Comp, Comp]]) -> None:
        """Connected expandable connectors have the same members."""
        changed = True
        while changed:
            changed = False
            for a, b in buses:
                for x, y in ((a, b), (b, a)):
                    for name in self._names(x):
                        if y.member(name) is None:
                            y.extra[name] = self._copy(x.member(name), f"{y.name}.{name}", name, y, None)
                            changed = True
                        else:
                            one, two = x.member(name), y.member(name)
                            if (
                                self._expandable(one)
                                and self._expandable(two)
                                and all(one is not p or two is not q for p, q in buses)
                            ):
                                buses.append((one, two))
                                changed = True

    @staticmethod
    def _names(c: Comp) -> list[str]:
        return [*(e.name for e in c.scope.components()), *c.extra]

    # ----------------------------------------------------------------------------------------------- joining

    def _join(self, a: Any, b: Any, out_a: bool, out_b: bool, at: str) -> None:
        """Join two connectors, element by element and member by member."""
        if a is DISABLED or b is DISABLED:
            return
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            x = self._as_array(a)
            y = self._as_array(b)
            if x.shape != y.shape:
                raise ModelError(f"connect(...) joins arrays of the sizes {list(x.shape)} and {list(y.shape)}{at}.")
            for p, q in zip(x.flat, y.flat):
                self._join(p, q, out_a, out_b, at)
            return
        if isinstance(a, Comp) and not a.kind:
            if not isinstance(b, Comp) or b.kind:
                raise ModelError(f"connect(...) joins connectors with different variables{at}.")
            self._join_parts(a, b, out_a, out_b, at)
            return
        if isinstance(a, Comp) and isinstance(b, Comp):
            check_pair(a, b, at)
        va, vb = self._values(a), self._values(b)
        if isinstance(b, Comp) and not b.kind or np.shape(va) != np.shape(vb):
            raise ModelError(f"connect(...) joins connectors of different sizes: {self._name(a)} and {self._name(b)}{at}.")
        for x, y in zip(elements(va), elements(vb)):
            if not isinstance(x, Var) or not isinstance(y, Var):
                self.known.append((x, y, at))
                continue
            if x.type != y.type:
                raise ModelError(f"connect(...) joins {x.name!r} and {y.name!r}, which have different types{at}.")
            if x.flow != y.flow:
                raise ModelError(
                    f"connect(...) joins {x.name!r} and {y.name!r}, but only one of them is a {x.flow or y.flow} variable{at}."
                )
            self.vars[x.id], self.vars[y.id] = x, y
            self.sets.join((x.id, out_a), (y.id, out_b))

    @staticmethod
    def _name(c: Any) -> str:
        return repr(getattr(c, "name", "an array"))

    def _as_array(self, a: Any) -> np.ndarray:
        if isinstance(a, np.ndarray):
            return a
        v = self._values(a) if isinstance(a, Var) or a.kind else None
        if not isinstance(v, np.ndarray):
            raise ModelError(f"connect(...) joins a single connector and an array: {self._name(a)}.")
        return v

    def _values(self, a: Any) -> Any:
        return self.world.comp_value(a) if isinstance(a, Comp) else a

    def _join_parts(self, a: Comp, b: Comp, out_a: bool, out_b: bool, at: str) -> None:
        names = self._names(a)
        others = self._names(b)
        if self._expandable(a) or self._expandable(b):
            names = [n for n in names if n in others]
        elif set(names) != set(others):
            one = sorted(set(names) ^ set(others))[0]
            raise ModelError(
                f"connect({a.name}, {b.name}) joins connectors with different variables: {one!r} is in only one of them{at}."
            )
        for n in names:
            x, y = a.member(n), b.member(n)
            if x is DISABLED or y is DISABLED:
                if x is not y:
                    raise ModelError(f"connect({a.name}, {b.name}): {n!r} is switched off in only one of them{at}.")
                continue
            if isinstance(x, Comp) and isinstance(y, Comp) and self._equality(x) is not None:
                self.optional.append((x, y, [x, y, out_a, out_b, at]))
                continue
            self._join(x, y, out_a, out_b, at)

    # ---------------------------------------------------------------------------------------- spanning trees

    def _equality(self, c: Comp) -> Elem | None:
        """`equalityConstraint` of an overdetermined type or record."""
        cls = c.type
        while cls is not None:
            scope = cls.static()
            found = scope.local("equalityConstraint")
            if found is not None and found.is_class and found.tree.kind == "function":
                return found
            if cls.tree.form != "short":
                return None
            cls = cls.up.find_class(cls.tree.base)
        return None

    def _span(self) -> None:
        """Break loops of overdetermined connectors: there the weaker constraint replaces the equations."""
        nodes: dict[int, Comp] = {}
        edges: dict[int, list[Comp]] = {}
        tree = Sets()

        def link(a: Comp, b: Comp) -> None:
            edges.setdefault(id(a), []).append(b)
            edges.setdefault(id(b), []).append(a)

        for a, b in self.branches:
            nodes[id(a)], nodes[id(b)] = a, b
            tree.join(id(a), id(b))
            link(a, b)
        for key, (c, _) in self.roots.items():
            nodes[key] = c
            tree.root(key)
        top = "root"
        for key, (_, priority) in self.roots.items():
            if priority is None and not tree.join(top, key):
                raise ModelError(f"Two definite roots are joined by Connections.branch(...): {nodes[key].name}.")
        self.residues: list[tuple[Comp, Comp]] = []
        for a, b, plain in self.optional:
            nodes[id(a)], nodes[id(b)] = a, b
            if tree.join(id(a), id(b)):
                link(a, b)
                self._join(*plain)
            else:
                self.residues.append((a, b))
        chosen = [key for key, (_, priority) in self.roots.items() if priority is None]
        rooted = {tree.root(top)} if chosen else set()
        for key, (_, priority) in sorted(self.roots.items(), key=lambda x: x[1][1] if x[1][1] is not None else -1.0):
            if priority is not None and tree.root(key) not in rooted:
                rooted.add(tree.root(key))
                chosen.append(key)
        for key, c in nodes.items():
            if tree.root(key) not in rooted:
                rooted.add(tree.root(key))
                chosen.append(key)
                if any(key in (id(a), id(b)) for a, b in self.branches):
                    self.world.warnings.append(f"No root is stated for the connectors around {c.name!r}; it was chosen.")
        for key in chosen:
            self.above.setdefault(key, None)
        stack = [nodes[k] for k in chosen]
        while stack:
            c = stack.pop()
            for other in edges.get(id(c), ()):
                if id(other) not in self.above:
                    self.above[id(other)] = c
                    stack.append(other)

    # --------------------------------------------------------------------------------------------- equations

    def equations(self, out: list) -> None:
        from .flatten import Equation

        world = self.world
        for x, y, at in self.known:
            if not isinstance(x, Node) and not isinstance(y, Node):
                if x != y:
                    raise ModelError(f"Connected parameters differ: {x!r} and {y!r}{at}.")
            else:
                out.append(Equation(x, y, "connect" + at))
        flows: set[int] = set()
        for group in self.sets.groups():
            members = [(self.vars[k], outside) for k, outside in group]
            first = members[0][0]
            if first.flow == "flow":
                total: Any = 0.0
                for v, outside in members:
                    total = g.sub(total, v) if outside else g.add(total, v)
                    if not outside:
                        flows.add(v.id)
                out.append(Equation(total, 0.0, "connect"))
            elif first.flow != "stream":
                names = list(dict.fromkeys(v for v, _ in members))
                several = [v for v, outside in members if v.causality == "output" and not outside]
                if world.transitions and len(several) > 1:
                    world.merged.append((several, [v for v in names if v not in several]))
                    continue
                check_sources(members)
                outputs = [v for v in names if v.causality == "output"]
                lead = outputs[0] if outputs else names[0]
                for v in names:
                    if v is not lead:
                        out.append(Equation(v, lead, "connect"))
        for a, b in self.residues:
            f = self._equality(a)
            rest = world.call_vectorized(f, [world.comp_value(a), world.comp_value(b)], {})
            for v in elements(rest):
                out.append(Equation(v, 0.0, "equalityConstraint"))
        for c in self.parts:
            for m in self._flows_of_part(c):
                for v in elements(world.comp_value(m)):
                    if isinstance(v, Var) and v.id not in flows:
                        out.append(Equation(v, 0.0, "not connected"))

    def _flows_of_part(self, c: Comp) -> Iterator[Comp]:
        """Flow variables of the connectors that the component `c` shows to the outside."""
        if c.is_connector:
            return
        for m in c.members():
            for x in m.flat if isinstance(m, np.ndarray) else [m]:
                if isinstance(x, Comp) and x.is_connector:
                    yield from _flow_leaves(x)

    # ----------------------------------------------------------------------------------------------- streams

    def flow_of(self, v: Var) -> Var:
        """The flow variable that belongs to a stream variable."""
        c = self._stream_owner(v)
        found = [x for x in _flow_leaves(c)]
        if len(found) != 1:
            raise ModelError(f"The connector {c.name!r} with stream variables needs exactly one flow variable.")
        flow = self.world.comp_value(found[0])
        if isinstance(flow, np.ndarray):
            raise ModelError(f"The flow variable of {c.name!r} must be a single value.")
        return flow

    def _stream_owner(self, v: Var) -> Comp:
        if v.id not in self.owner:
            for c in self.parts:
                if c.is_connector and not c.kind:
                    for m in c.members():
                        for x in m.flat if isinstance(m, np.ndarray) else [m]:
                            if isinstance(x, Comp) and x.kind and x.flow == "stream":
                                for y in elements(self.world.comp_value(x)):
                                    self.owner[y.id] = c
        if v.id not in self.owner:
            raise ModelError(f"{v.name!r} is not a stream variable of a connector.")
        return self.owner[v.id]

    def streams(self) -> dict[int, Any]:
        """What inStream(...) stands for, by the id of the node (15.2)."""
        flat = self.world.flat
        wanted: dict[int, Node] = {}
        roots = [x for e in (*flat.equations, *flat.initial) for x in (e.left, e.right)]
        roots += [x for c in flat.checks for x in (c.guard, c.test)]
        for n in g.walk(roots):
            if n.op == "instream":
                wanted[n.id] = n
        groups: dict[int, list[tuple[Var, bool]]] = {}
        outside_sets: list[list[tuple[Var, bool]]] = []
        for group in self.sets.groups():
            members = [(self.vars[k], outside) for k, outside in group]
            if members[0][0].flow == "stream":
                for v, outside in members:
                    if not outside:
                        groups[v.id] = members
                if any(outside for _, outside in members):
                    outside_sets.append(members)
        from .flatten import Equation

        done: dict[int, Any] = {}

        def inside(v: Var) -> Any:
            """inStream for an inside connector (or one of the whole model)."""
            if v.id in done:
                return done[v.id]
            done[v.id] = v
            members = groups.get(v.id)
            if members is None:
                return v
            done[v.id] = mix([m for m in members if m[0] is not v or m[1]])
            return done[v.id]

        def mix(others: list[tuple[Var, bool]]) -> Any:
            """The mixture of everything that can flow out of the other connectors."""
            sources = []
            for v, outside in others:
                flow = self.flow_of(v)
                if not outside and isinstance(flow.min, (int, float)) and flow.min >= 0:
                    continue  # nothing ever comes out of this one
                if outside and isinstance(flow.max, (int, float)) and flow.max <= 0:
                    continue
                sources.append((v, outside, flow))
            if not sources:
                return others[0][0] if others else 0.0
            values = [outer(v) if outside else v for v, outside, _ in sources]
            if len(sources) == 1:
                return values[0]
            top: Any = 0.0
            total: Any = 0.0
            for h, (_, outside, flow) in zip(values, sources):
                weight = g.maximum(flow if outside else g.neg(flow), 1e-10)
                top = g.add(top, g.mul(weight, h))
                total = g.add(total, weight)
            return g.div(top, total)

        def outer(v: Var) -> Any:
            """inStream of an outside connector: what arrives there from further out."""
            return inside(v)

        for members in outside_sets:
            for v, outside in members:
                if outside:
                    flat.equations.append(Equation(v, mix([m for m in members if not (m[0] is v and m[1])]), "stream"))
        return {k: inside(n.args[0]) for k, n in wanted.items()}

    def may_vanish(self, v: Var) -> bool:
        """A variable of an expandable connector that nothing refers to does not exist."""
        name = v.name.rpartition(".")[0]
        while name:
            if name in self._bus_names():
                return True
            name = name.rpartition(".")[0]
        return False

    def _bus_names(self) -> set[str]:
        if not hasattr(self, "_buses_found"):
            self._buses_found = {c.name for c in self.parts if self._expandable(c)}
            self._buses_found |= {c.name for c in self.world._instances(self.world.top) if self._expandable(c)}
        return self._buses_found


def _flow_leaves(c: Any) -> Iterator[Comp]:
    if isinstance(c, np.ndarray):
        for x in c.flat:
            yield from _flow_leaves(x)
    elif isinstance(c, Comp):
        if c.kind:
            if c.flow == "flow":
                yield c
        else:
            for m in c.members():
                yield from _flow_leaves(m)


__all__ = ["Connections", "Sets", "array"]
