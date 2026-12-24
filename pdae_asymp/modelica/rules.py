"""What the language forbids although it could be computed: restrictions of specialized classes, prefixes and connectors."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from . import syntax as s
from .graph import ModelError

if TYPE_CHECKING:
    from .instance import Comp, Elem, Scope

RESERVED = {"Real", "Integer", "Boolean", "String"}
_MODELS = ("model", "block")
# Which specialized class may extend which (7.1.3); all may extend `class`, and `class` is left as it is.
_BASES = {
    "package": {"package"}, "operator": {"operator"}, "function": {"function"}, "type": {"type"}, "record": {"record"},
    "connector": {"type", "record", "connector"}, "block": {"record", "block"}, "model": {"record", "block", "model"},
}  # fmt: skip
_PREFIXES_OF_PARTS = {"record": ("flow", "causality", "inner", "outer"), "connector": ("inner", "outer")}


def check_class(scope: Scope) -> None:
    """The declaration of a class, once for each class."""
    tree, world = scope.tree, scope.world
    if id(tree) in world.checked or tree.form in ("builtin", "enum", "der"):
        return
    world.checked.add(id(tree))
    kind = scope.kind() if tree.form != "long" else tree.kind
    place = lambda e: world.place(e, scope)  # noqa: E731
    for e in tree.elements:
        if isinstance(e, s.Element) and e.constraint and not e.redeclare and e.replaceable:
            world.later.append(lambda e=e: check_constraint(scope, e, place(e)))
    if tree.name in RESERVED:
        raise ModelError(f"{tree.name!r} is the name of a predefined type and cannot be declared{place(tree)}.")
    if kind in ("record", "connector", "type", "operator", "package") and tree.sections:
        raise ModelError(f"The {kind} {scope.path!r} cannot have equations or algorithms{place(tree)}.")
    for e in tree.elements:
        if not isinstance(e, s.Element):
            continue
        if e.name in RESERVED:
            raise ModelError(f"{e.name!r} is the name of a predefined type and cannot be declared{place(e)}.")
        if kind in ("record", "connector") and e.protected:
            raise ModelError(f"The {kind} {scope.path!r} cannot have the protected element {e.name!r}{place(e)}.")
        if kind == "operator" and not (isinstance(e, s.Class) and e.kind == "function"):
            raise ModelError(f"The operator {scope.path!r} can contain functions only, not {e.name!r}{place(e)}.")
        if isinstance(e, s.Component):
            for name in _PREFIXES_OF_PARTS.get(kind, ()):
                if word := getattr(e, name):
                    word = word if isinstance(word, str) else name
                    raise ModelError(f"{e.name!r} in the {kind} {scope.path!r} cannot have the prefix {word!r}{place(e)}.")
            if e.flow == "stream" and kind not in ("connector", "class"):
                raise ModelError(f"{e.name!r} has the prefix 'stream', but {scope.path!r} is no connector{place(e)}.")
            if e.flow and tree.expandable:
                raise ModelError(
                    f"{e.name!r} in the expandable connector {scope.path!r} cannot have the prefix {e.flow!r}{place(e)}."
                )
    for word, _, body in tree.sections:
        if word == "algorithm":
            for jump in _stray(body, False):
                raise ModelError(f"'{jump.word}' has no loop around it{place(jump)}.")


def _stray(body: Iterable[Any], loop: bool) -> Iterator[s.Jump]:
    """`break` outside loops."""
    for st in body:
        if isinstance(st, s.Jump):
            if st.word == "break" and not loop:
                yield st
        elif isinstance(st, (s.For, s.While)):
            yield from _stray(st.body, True)
        elif isinstance(st, (s.IfBlock, s.When)):
            for _, inner in st.branches:
                yield from _stray(inner, loop)


def check_base(scope: Scope, base: Elem, ref: Any) -> None:
    """Whether a class may extend another one (7.1.3, 7.1.4)."""
    world, tree = scope.world, scope.tree
    if tree.form == "builtin" or tree.kind == "class":
        return
    found = "type" if base.tree.form in ("builtin", "enum") else base.static().kind()
    if found != "class" and found not in _BASES.get(tree.kind, {found}):
        raise ModelError(f"The {tree.kind} {scope.path!r} cannot extend the {found} {base.path!r}{world.place(ref, scope)}.")
    others = [e for e in tree.elements if isinstance(e, (s.Extends, s.Component))]
    if tree.form == "long" and base.tree.form == "short" and (base.tree.subs or base.tree.base_prefix) and len(others) > 1:
        raise ModelError(
            f"{base.path!r} has dimensions or a prefix, so {scope.path!r} can have no other elements{world.place(ref, scope)}."
        )
    if base.tree.operator and found == "record" and tree.form == "long":
        raise ModelError(
            f"The operator record {base.path!r} can be extended by a short class definition only{world.place(ref, scope)}."
        )
    if any(isinstance(e, s.Class) and e.operator and e.kind == "record" for e in base.tree.elements) and tree.form == "long":
        raise ModelError(f"{base.path!r} contains an operator record and cannot be extended{world.place(ref, scope)}.")


def check_enumeration(tree: s.Class, path: str) -> None:
    for name, _ in tree.literals or ():
        if name in ("quantity", "min", "max", "start", "fixed"):
            raise ModelError(f"{name!r} is an attribute, so it cannot be a value of the enumeration {path!r}.")


# --------------------------------------------------------------------------------------------- components


def is_partial(cls: Elem) -> bool:
    """A short class of a partial class is partial, too."""
    while not cls.tree.partial and cls.tree.form == "short":
        cls = cls.up.find_class(cls.tree.base)
    return cls.tree.partial


def check_prefixes(c: Comp, cls: Elem, at: str) -> None:
    """Prefixes of a component with parts (4.4.2.2, 9.3)."""
    kind = c.scope.kind()
    trees = (c.elem.tree, c.elem.first)
    words = [w for w in ("variability", "flow", "causality") if any(getattr(t, w) for t in trees)]
    if kind in _MODELS and words:
        word = next(getattr(t, words[0]) for t in trees if getattr(t, words[0]))
        raise ModelError(f"{c.name!r} is a {kind}, so it cannot have the prefix {word!r}{at}.")
    if kind == "connector" and any(t.variability in ("constant", "parameter") for t in trees):
        raise ModelError(f"The connector {c.name!r} cannot be a parameter or constant{at}.")
    if "flow" in words and c.scope.tree.operator and kind == "record":
        for name in ("'+'", "'-'", "'0'"):
            if c.scope.local(name) is None:
                raise ModelError(f"The operator record {cls.path!r} of the flow variable {c.name!r} has no operator {name}{at}.")
    category = "flow" if c.flow and "flow" in words else ""
    causal = bool(c.causality)
    if category or causal:
        for e in c.scope.components():
            for t in (e.tree, e.first):
                if category and t.flow or causal and t.causality:
                    raise ModelError(
                        f"{c.name!r} has the prefix {c.flow if category and t.flow else c.causality!r}, but its part {e.name!r} "
                        f"has the prefix {(category and t.flow) or t.causality!r}{at}."
                    )


def check_leaf(c: Comp, at: str) -> None:
    if c.flow and c.kind != "R":
        raise ModelError(f"{c.name!r} has the prefix {c.flow!r}, but is not Real{at}.")


def check_connector(c: Comp, value: Any) -> None:
    """As many flows as potentials (9.3.1), and one flow for streams (15.1). `value` gives the variables of a component."""
    flows = potentials = streams = causal = known = 0

    def size(m: Comp) -> int:
        return int(np.prod(np.shape(value(m)), dtype=int))

    def visit(m: Any, flow: str, causality: str) -> None:
        nonlocal flows, potentials, streams, causal, known
        if isinstance(m, np.ndarray):
            for x in m.flat:
                visit(x, flow, causality)
            return
        if not hasattr(m, "kind"):
            return
        flow, causality = m.flow or flow, m.causality or causality
        if m.variability in ("constant", "parameter"):
            known += 1
            return
        if not m.kind:
            if not flow and not causality and (residue := _residue(m)) is not None:
                potentials += residue
                return
            for x in m.members():
                visit(x, flow, causality)
            return
        n = size(m)
        if flow == "flow":
            flows += n
        elif flow == "stream":
            streams += n
        elif causality:
            causal += n
        elif (residue := _residue(m)) is not None:
            potentials += residue
        else:
            potentials += n

    for m in c.members():
        visit(m, "", "")
    if streams and flows != 1:
        raise ModelError(f"The connector {c.name!r} has streams, so it must have exactly one flow variable, not {flows}.")
    if (flows or causal or streams) and flows != potentials:
        raise ModelError(
            f"The connector {c.name!r} has {flows} flow and {potentials} potential variable(s); there must be as many of both."
        )


def _residue(m: Comp) -> int | None:
    """The number of conditions between two overdetermined variables, from their function `equalityConstraint`."""
    cls = m.type
    while cls is not None and cls.tree.form != "builtin":
        scope = cls.static()
        found = scope.local("equalityConstraint")
        if found is not None and found.is_class and found.tree.kind == "function":
            for e in found.static().components():
                if e.tree.causality == "output":
                    subs = [*(e.tree.subs or ()), *(e.tree.type_subs or ())]
                    n = 1
                    for x in subs:
                        n *= int(found.up.world.evaluate(x, found.static()))
                    return n
        if cls.tree.form != "short":
            return None
        cls = cls.up.find_class(cls.tree.base)
    return None


def check_block(c: Comp) -> None:
    """The public connectors of a block need a direction (4.7)."""
    from .instance import DISABLED, component

    for e in c.scope.components():
        if e.protected:
            continue
        m = component(e)
        if m is DISABLED:
            continue
        m = m.flat[0] if isinstance(m, np.ndarray) and m.size else m
        if hasattr(m, "kind") and not m.kind and m.is_connector and not m.causality and not m.scope.is_expandable():
            for x in m.scope.components():
                if not (x.tree.causality or x.first.causality or x.tree.variability in ("constant", "parameter")):
                    part = component(x)
                    if hasattr(part, "kind") and part.kind and not part.causality:
                        raise ModelError(
                            f"{m.name!r} belongs to the block {c.scope.path!r}, but {x.name!r} is neither input nor output."
                        )


# ------------------------------------------------------------------------------------------------- names


def check_step(e: Elem, name: str, at: str) -> None:
    """An element that is reached with a dot must be public (4.1)."""
    if e.protected:
        raise ModelError(f"{name!r} is protected and cannot be used from outside {e.home.path!r}{at}.")


def check_optional(e: Elem, at: str) -> None:
    """A component with a condition may be modified and connected, but not used otherwise (4.4.5)."""
    if e.first.__class__ is s.Component and (e.first.condition is not None or e.tree.condition is not None):
        raise ModelError(f"{e.name!r} has a condition, so it can be used in connections only{at}.")


def check_short(f: Elem) -> None:
    """`class g = f` is a class and not a function, even if f is one (4.6)."""
    while f.is_class and f.tree.form == "short" and f.tree.base is not None:
        base = f.up.find_class(f.tree.base)
        if f.tree.kind == "class" and base.static().kind() == "function":
            raise ModelError(f"{f.path!r} is declared as a class, so it cannot be called; write 'function {f.name} = ...'.")
        f = base


def check_through_outer(e: Elem, name: str, at: str) -> None:
    """Only what the class of the outer element has can be used, although the inner one may have more (5.4)."""
    cls = e.up.find_class(e.tree.type)
    if cls.simple() or cls.static().open().is_expandable():
        return
    if cls.static().local(name) is None:
        raise ModelError(f"The outer element {e.name!r} is of the class {cls.path!r}, which has no {name!r}{at}.")


def check_constant(c: Comp, mod: Any) -> None:
    """The value of a constant may not depend on parameters or variables (3.8.2)."""
    tree, scope = getattr(mod.source, "tree", None), getattr(mod.source, "scope", None)
    if not isinstance(tree, s.Ref) or scope is None or tree.root or len(tree.parts) > 1:
        return
    e = scope.lookup(tree.parts[0][0])
    if e is None or e.is_class or e.tree.variability == "constant" or e.first.variability == "constant" or e.first.outer:
        return
    raise ModelError(f"The constant {c.name!r} cannot depend on {s.show(tree)!r}, which is no constant{mod.at}.")


def like_a_package(scope: Scope) -> bool:
    """Whether a class has only what a package may have (5.3.2)."""
    if scope.tree.kind in ("package", "function", "operator") or scope.tree.form in ("builtin", "enum"):
        return True
    scope.open()
    return all(e.is_class or e.tree.variability == "constant" for e in scope.elems.values()) and not any(
        x.tree.sections for x in scope.classes_inherited()
    )


def check_inside(found: Elem, inner: Elem, at: str) -> None:
    """A class inside a class that is no package must be encapsulated to be used by its full name."""
    check_step(inner, inner.name, at)
    if inner.is_class and not inner.tree.encapsulated and not like_a_package(found.static()):
        raise ModelError(f"{found.path!r} is no package, so its class {inner.name!r} cannot be used from outside{at}.")


def check_import(world: Any, target: tuple, found: Elem, at: str) -> None:
    """Only elements of packages can be imported (13.2)."""
    if len(target) > 1:
        above = world.absolute(target[:-1])
        if above is not None and above.tree.kind != "package" and above.static().kind() != "package":
            raise ModelError(f"{'.'.join(target)!r} cannot be imported, because {above.path!r} is no package{at}.")
    check_step(found, ".".join(target), at)


def check_extended(scope: Scope, ref: Any, at: str) -> None:
    """The name of a base class may not be inherited itself, nor lead through something replaceable (5.6.1, 7.1.4)."""
    first = ref.parts[0][0]
    if not ref.root and first in scope.elems and first not in scope.own:
        raise ModelError(f"{s.dotted(ref)!r} is inherited, so {scope.path!r} cannot extend it{at}.")
    found = scope.world.root.lookup(first) if ref.root else scope.lookup(first)
    for name, _ in (*ref.parts[1:], ("", None)):
        if found is None or not found.is_class:
            return
        if found.tree.replaceable:
            raise ModelError(f"{found.name!r} is replaceable, so {scope.path!r} cannot extend {s.dotted(ref)!r}{at}.")
        found = found.static().local(name) if name else None


# ----------------------------------------------------------------------------------------- redeclarations


def misfit(a: Elem, b: Elem, deep: bool = True) -> str:
    """Why the class `a` cannot stand where `b` is expected, or an empty text (chapter 6, names and kinds only)."""
    if a.tree is b.tree:
        return ""
    x, y = a.simple(), b.simple()
    if x or y:
        if bool(x) != bool(y) or x[0] != y[0]:
            return f"{a.path!r} and {b.path!r} are of different kinds"
        return ""
    old, new = b.static(), a.static()
    old.open()
    for name, e in old.elems.items():
        if e.protected:
            continue
        other = new.local(name)
        if other is None:
            return f"{a.path!r} has no {name!r}, which {b.path!r} has"
        if deep and not e.is_class and not other.is_class:
            p, q = other.up.find_class(other.tree.type), e.up.find_class(e.tree.type)
            u, v = p.simple(), q.simple()
            if bool(u) != bool(v) or u and u[0] != v[0]:
                return f"{name!r} is of different kinds in {a.path!r} and {b.path!r}"
    return ""


def check_replacement(new: Any, scope: Scope, old: Any, up: Scope, at: str) -> None:
    """The new class must fit the constraining class of the old one (7.3.2)."""
    from .instance import Elem

    def class_of(e: Any, where: Scope) -> Elem:
        return where.find_class(e.type) if isinstance(e, s.Component) else Elem(e.name, e, where, None, where)

    def bound(e: Any, where: Scope) -> Elem:
        return where.find_class(e.constraint[0]) if e.constraint else class_of(e, where)

    if isinstance(new, s.Class) and new.form == "extends" or isinstance(old, s.Class) and old.form == "extends":
        return
    least = bound(old, up)
    for found in (class_of(new, scope), bound(new, scope)) if new.replaceable else (class_of(new, scope),):
        if why := misfit(found, least):
            raise ModelError(f"{old.name!r} cannot be redeclared: {why}{at}.")


def check_constraint(scope: Scope, e: s.Element, at: str) -> None:
    """What is declared as replaceable must fit its own constraining class."""
    from .instance import Elem

    own = scope.find_class(e.type) if isinstance(e, s.Component) else Elem(e.name, e, scope, None, scope)
    if why := misfit(own, scope.find_class(e.constraint[0])):
        raise ModelError(f"{e.name!r} does not fit its constraining class: {why}{at}.")


def check_outer(e: Elem, made: Any, value: Any, at: str) -> None:
    """The inner element must have a subtype of the outer one (5.4)."""
    if not e.first.inner and (e.tree.mod is not None or e.mod is not None and (e.mod.source or e.mod.sub)):
        raise ModelError(f"{e.name!r} is an outer element, so it cannot be modified{at}.")
    cls = e.up.find_class(e.tree.type)
    first = made.flat[0] if isinstance(made, np.ndarray) and made.size else made
    if getattr(first, "type", None) is None:
        return
    if why := misfit(first.type, cls):
        raise ModelError(f"The inner and the outer element {e.name!r} do not fit: {why}{at}.")
    spec = tuple((x, e.up) for x in (e.tree.subs, e.tree.type_subs) if x)
    simple = cls.simple()
    spec = (*spec, *simple[2]) if simple else spec
    if first.kind:
        there = first.constraints or ()
        if sum(len(x) for x, _ in spec) != sum(len(x) for x, _ in there):
            raise ModelError(f"The inner and the outer element {e.name!r} have different numbers of dimensions{at}.")
        if spec:
            world = e.up.world
            if not any(isinstance(x, s.Colon) for subs, _ in spec for x in subs) and world.dims(spec, first) != np.shape(
                value(first)
            ):
                raise ModelError(f"The inner and the outer element {e.name!r} have different sizes{at}.")
        if first.enum is not None and simple[3] is not None and first.enum.names != simple[3].names:
            raise ModelError(f"The inner and the outer element {e.name!r} are different enumerations{at}.")


# --------------------------------------------------------------------------------------------- connections


def check_end(c: Any, tree: s.Ref, at: str) -> None:
    """Only connectors can be connected: `c1.c2...` or `m.c` (9.1)."""
    first = c.flat[0] if isinstance(c, np.ndarray) and c.size else c
    if not hasattr(first, "is_connector"):
        return
    above = first.parent
    if above is not None and above.scope is not None and above.scope.is_expandable():
        return
    if not first.is_connector:
        raise ModelError(f"{s.show(tree)!r} is not a connector{at}.")
    models = 0
    while above is not None and len(tree.parts) > 1 and models < len(tree.parts) - 1:
        if above.is_connector:
            break
        models += 1
        above = above.parent
    if models > 1:
        raise ModelError(f"{s.show(tree)!r} is a connector inside a part of a part and cannot be connected from here{at}.")


def check_pair(a: Comp, b: Comp, at: str) -> None:
    """Variables that are connected must be alike (9.3)."""
    if any(x.parent is not None and x.parent.scope is not None and x.parent.scope.is_expandable() for x in (a, b)):
        return
    fixed = ("constant", "parameter")
    if a.variability != b.variability and (a.variability in fixed or b.variability in fixed):
        raise ModelError(
            f"connect(...) joins {a.name!r} and {b.name!r}, but only one of them is a {a.variability or b.variability}{at}."
        )
    if bool(a.causality) != bool(b.causality):
        raise ModelError(f"connect(...) joins {a.name!r} and {b.name!r}, but only one of them is an input or output{at}.")


def check_sources(members: list) -> None:
    """A connection has at most one source of a signal: an output inside, or an input outside."""
    sources = {
        v.id: v for v, outside in members if v.causality == ("input" if outside else "output") and not (outside and v.protected)
    }
    if len(sources) > 1:
        names = ", ".join(repr(v.name) for v in list(sources.values())[:3])
        raise ModelError(f"A connection has several sources of its signal: {names}.")
