"""The instance tree: classes with their modifications, inheritance, redeclarations and name lookup (chapters 5 and 7).

A `Scope` is one instance of a class: a package, the type of a component, or a base class inside another scope. It is
opened when somebody looks into it, so that only the used part of a library costs time.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import product
from typing import Any

import numpy as np

from . import syntax as s
from .graph import EnumType, Literal, ModelError, Var
from .library import Library
from .rules import check_base, check_class, check_enumeration, check_leaf, check_prefixes, is_partial
from .rules import check_extended, check_import, check_inside, check_outer, check_replacement

VARIABILITY = {"constant": 0, "parameter": 1, "discrete": 2, "": 3}
ATTRIBUTES = {
    "R": {"value", "quantity", "unit", "displayUnit", "min", "max", "start", "fixed", "nominal", "unbounded", "stateSelect"},
    "I": {"value", "quantity", "min", "max", "start", "fixed"},
    "B": {"value", "quantity", "start", "fixed"},
    "S": {"value", "quantity", "start", "fixed"},
    "E": {"value", "quantity", "min", "max", "start", "fixed"},
    "C": set(),
    "X": set(),
    "G": set(),
    "D": {"L", "N", "x0", "start", "end", "center", "order"},
}
_DOMAIN_ATTRIBUTES = frozenset({"start", "end", "center", "order"})
_FIELD_ATTRIBUTES = frozenset({"domain"})
_BUILTIN = {"Real": "R", "Integer": "I", "Boolean": "B", "String": "S", "Clock": "C", "ExternalObject": "X"}
_ENUMS = {
    "StateSelect": ["never", "avoid", "default", "prefer", "always"],
    "AssertionLevel": ["warning", "error"],
}


class Source:
    """An expression and the scope in which it is written; its value is computed once."""

    __slots__ = ("tree", "scope", "value", "done")

    def __init__(self, tree: Any, scope: Scope) -> None:
        self.tree, self.scope, self.value, self.done = tree, scope, None, False

    def get(self) -> Any:
        if not self.done:
            self.value = self.scope.world.evaluate(self.tree, self.scope)
            self.done = True
        return self.value


class Part:
    """The value of one field of a record whose value is given as a whole."""

    __slots__ = ("whole", "name", "done", "value")

    def __init__(self, whole: Mod, name: str) -> None:
        self.whole, self.name, self.done, self.value = whole, name, False, None

    def get(self) -> Any:
        if not self.done:
            self.value = self.whole.scope_world().field(self.whole.get(), self.name)
            self.done = True
        return self.value


class Given:
    """A value that is known from outside, for example a parameter on the command line."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value

    def get(self) -> Any:
        return self.value


BREAK = Given(None)


class Mod:
    """What the outside wants to be different about one element."""

    __slots__ = ("source", "sub", "each", "final", "new", "picks", "at", "used", "clash")

    def __init__(self, source=None, sub=None, each=False, final=False, new=None, picks=(), at="") -> None:
        self.source, self.sub, self.each, self.final, self.new, self.picks = source, sub or {}, each, final, new, picks
        self.at = at  # for messages
        self.used = False
        self.clash = ""

    def get(self) -> Any:
        value = self.source.get()
        for pick in self.picks:
            value = _pick(value, pick, self.at)
        return value

    def scope_world(self) -> World:
        source = self.source
        while isinstance(source, Part):
            source = source.whole.source
        if isinstance(source, Given):
            raise ModelError(f"A component cannot be replaced by a value{self.at}.")
        return source.scope.world

    def element(self, idx: tuple[int, ...]) -> Mod:
        """The modification of one element of an array of components."""
        if self.each:
            return self
        out = Mod(self.source, {k: m.element(idx) for k, m in self.sub.items()}, False, self.final, self.new, self.picks, self.at)
        if self.source is not None and self.source is not BREAK:
            out.picks = (*self.picks, idx)
        return out


def _pick(value: Any, idx: tuple[int, ...], at: str) -> Any:
    if not isinstance(value, np.ndarray) or value.ndim < len(idx):
        raise ModelError(f"The modification of an array of components needs one value per element, or the word 'each'{at}.")
    try:
        out = value[tuple(i - 1 for i in idx)]
    except IndexError:
        raise ModelError(f"The modification of an array of components has too few elements{at}.") from None
    return out.item() if isinstance(out, np.generic) else out


def merge(outer: Mod | None, inner: Mod | None) -> Mod | None:
    """Both modifications of one element; the outer one wins."""
    if outer is None:
        return inner
    if inner is None:
        return outer
    if inner.final and (outer.source is not None or outer.new or outer.sub):
        raise ModelError(f"A final element cannot be modified{outer.at}.")
    out = Mod(at=outer.at or inner.at)
    first = outer if outer.source is not None else inner
    out.source, out.each, out.picks = first.source, first.each, first.picks
    out.final = outer.final or inner.final
    out.new = outer.new or inner.new
    if outer.new and inner.new:
        out.new = _stacked(outer.new, inner.new)
        (tree, scope), (old, up) = outer.new[:2], inner.new[:2]
        if tree is not old:
            if not old.replaceable:
                raise ModelError(f"{old.name!r} was redeclared without 'replaceable' and cannot be redeclared again{outer.at}.")
            scope.world.later.append(lambda: check_replacement(tree, scope, old, up, outer.at))
    out.sub = merge_all(outer.sub, inner.sub)
    if outer.new and inner.new and inner.new[0].constraint and inner.new[0].constraint[1] is not None:
        # What the redeclaration before demanded of all that follow, unless the new declaration says something else.
        own = getattr(outer.new[0], "mod", None)
        said = {a.name[0] for a in own.args if isinstance(a, s.Set)} if own is not None else set()
        weak = read_mods(inner.new[0].constraint[1], inner.new[1])
        out.sub = merge_all(out.sub, {k: m for k, m in weak.items() if k not in said})
    if outer.source is None and inner.source is not None and outer.sub:
        out.clash = outer.at
    return out


def _stacked(outer: tuple, inner: tuple) -> tuple:
    """`redeclare model extends X` extends what was there before, which may be a redeclaration itself."""
    tree, scope, *below = outer
    if not isinstance(tree, s.Class) or tree.form != "extends":
        return outer
    return tree, scope, _stacked(below[0], inner) if below else inner


def merge_all(outer: dict[str, Mod], inner: dict[str, Mod]) -> dict[str, Mod]:
    if not outer:
        return inner
    if not inner:
        return outer
    out = dict(inner)
    for name, m in outer.items():
        out[name] = merge(m, inner.get(name))
    return out


def read_mods(tree: s.Mod | None, scope: Scope) -> dict[str, Mod]:
    """The arguments of a class modification, whose expressions belong to `scope`."""
    out: dict[str, Mod] = {}
    if tree is None:
        return out
    for a in tree.args:
        if isinstance(a, s.Replace):
            e = a.element
            m = Mod(new=(e, scope), each=a.each, final=a.final, at=scope.world.place(a, scope))
            name = e.name
        else:
            name = a.name[0]
            m = read_mod(a.mod, scope, a.each, a.final, a)
            if len(a.name) > 1:
                for part in reversed(a.name[1:]):
                    m = Mod(sub={part: m}, at=m.at)
        if name in out:
            old = out[name]
            if old.source is not None and m.source is not None or old.new and m.new or _overlap(old.sub, m.sub):
                raise ModelError(f"{name!r} is modified twice{m.at}.")
            m = Mod(
                old.source or m.source,
                _joined(old.sub, m.sub),
                old.each or m.each,
                old.final or m.final,
                old.new or m.new,
                at=m.at,
            )
        out[name] = m
    return out


def _overlap(a: dict[str, Mod], b: dict[str, Mod]) -> bool:
    return any(a[k].source is not None and b[k].source is not None or _overlap(a[k].sub, b[k].sub) for k in a.keys() & b.keys())


def _joined(a: dict[str, Mod], b: dict[str, Mod]) -> dict[str, Mod]:
    out = a | b
    for k in a.keys() & b.keys():
        x, y = a[k], b[k]
        out[k] = Mod(x.source or y.source, _joined(x.sub, y.sub), x.each or y.each, x.final or y.final, x.new or y.new, at=x.at)
    return out


def read_mod(tree: s.Mod | None, scope: Scope, each: bool = False, final: bool = False, where: s.Tree | None = None) -> Mod:
    at = scope.world.place(where or tree, scope) if where or tree else ""
    if tree is None:
        return Mod(each=each, final=final, at=at)
    source = None if tree.value is None else BREAK if tree.value == "break" else Source(tree.value, scope)
    return Mod(source, read_mods(tree, scope), each, final, at=at)


class Elem:
    """A named element of a scope: its declaration, the scope for its names, and its modification from outside."""

    __slots__ = (
        "name",
        "tree",
        "up",
        "mod",
        "first",
        "home",
        "base",
        "protected",
        "_static",
        "_simple",
        "comp",
        "constraint",
        "default",
    )

    def __init__(self, name: str, tree: s.Element, up: Scope, mod: Mod | None, home: Scope) -> None:
        self.name, self.tree, self.up, self.mod, self.home = name, tree, up, mod, home
        self.first = tree  # the original declaration, before any redeclaration
        self.base: Elem | None = None  # what `redeclare model extends` extends
        self.protected = tree.protected
        self._static: Scope | None = None
        self._simple: Any = False
        self.comp: Any = None
        self.constraint: dict[str, Mod] = {}
        self.default: Mod | None = None  # the value in the original declaration
        if mod is not None and mod.new:
            self._redeclare(tree, up, mod)
        elif tree.constraint and tree.constraint[1] is not None and isinstance(tree, s.Component):
            self.constraint = read_mods(tree.constraint[1], up)

    def _redeclare(self, tree: s.Element, up: Scope, mod: Mod) -> None:
        new, scope = mod.new[:2]
        below = mod.new[2] if len(mod.new) > 2 else None
        world = scope.world
        if isinstance(new, s.Class) != isinstance(tree, s.Class):
            raise ModelError(f"{self.name!r} is redeclared as something of another kind{mod.at}.")
        if tree.final:
            raise ModelError(f"{self.name!r} is final and cannot be redeclared{mod.at}.")
        if isinstance(tree, s.Component) and tree.variability == "constant":
            raise ModelError(f"{self.name!r} is a constant and cannot be redeclared{mod.at}.")
        if not tree.replaceable:
            self._check_same_type(new, scope, tree, up, mod)
        else:
            world.later.append(lambda: check_replacement(new, scope, tree, up, mod.at))
        if tree.constraint:
            self.constraint = read_mods(tree.constraint[1], up)
        elif tree.mod is not None:
            self.default = read_mod(tree.mod, up)
            self.constraint = self.default.sub
        if isinstance(new, s.Class) and new.form == "extends":
            self.base = Elem(self.name, tree, up, Mod(new=below) if below else None, self.home)
        self.tree, self.up = new, scope
        world.redeclared = True

    def _check_same_type(self, new, scope, tree, up, mod) -> None:
        if isinstance(tree, s.Component):
            a, b = scope.find_class(new.type), up.find_class(tree.type)
            if a.tree is b.tree:
                return
            sa, sb = a.simple(), b.simple()
            if sa and sb and sa[0] == sb[0]:
                return
        elif tree is new:
            return
        raise ModelError(f"{self.name!r} is not replaceable and cannot be redeclared{mod.at}.")

    @property
    def is_class(self) -> bool:
        return isinstance(self.tree, s.Class)

    def mods(self) -> dict[str, Mod]:
        """Modifications from outside for the contents."""
        return self.mod.sub if self.mod is not None else {}

    def scope(self, mods: dict[str, Mod], comp: Comp | None = None) -> Scope:
        """A new instance of this class."""
        out = Scope(self.up.world, self.tree, self.up, merge_all(mods, self.mods()), comp)
        out.elem = self
        return out

    def static(self) -> Scope:
        """The class itself as a place in which names are looked up."""
        if self._static is None:
            self._static = self.scope({})
        return self._static

    @property
    def path(self) -> str:
        above = self.up.path
        return f"{above}.{self.name}" if above else self.name

    def simple(self) -> tuple[str, dict[str, Mod], tuple, Any] | None:
        """Kind, attributes and dimensions if this is Real, a type derived from it, or the like."""
        if self._simple is False:
            self._simple = None
            t = self.tree
            if t.form == "builtin":
                self._simple = (t.kind, {}, (), None)
            elif t.form == "enum":
                if t.literals is None:
                    self._simple = ("E", {}, (), EnumType(self.path, []))
                else:
                    self._simple = ("E", {}, (), self.up.world.enum(t, self.path))
            elif t.form == "short":
                base = self.up.find_class(t.base)
                found = base.simple()
                if found:
                    own = merge_all(self.mods(), merge_all(read_mods(t.mod, self.up), self.constraint))
                    if self.final_type():
                        own = {k: merge(Mod(final=True), m) if not m.final else m for k, m in own.items()}
                    _check_attributes(own, found[0], self.path)
                    dims = ((t.subs, self.up),) if t.subs else ()
                    self._simple = (found[0], merge_all(own, found[1]), (*dims, *found[2]), found[3])
            elif t.form in ("long", "extends") and t.kind in ("type", "class", "connector") and not t.sections:
                scope = self.static()
                scope.open()
                if scope.simple_base:
                    self._simple = scope.simple_base
        return self._simple

    def final_type(self) -> bool:
        return False


def _check_attributes(mods: Iterable[str], kind: str, path: str) -> None:
    for name in mods:
        if name not in ATTRIBUTES[kind] or name == "value":
            raise ModelError(f"{path!r} has no attribute {name!r}.")


class Scope:
    """An instance of a class: a namespace in which names are looked up."""

    __slots__ = (
        "world", "tree", "up", "mods", "top", "comp", "elem", "elems", "order", "bases", "imports", "wild", "opened", "path",
        "own", "simple_base", "cut", "without", "coordinates", "__weakref__",
    )  # fmt: skip

    def __init__(self, world: World, tree: s.Class, up: Scope | None, mods: dict[str, Mod], comp=None, top=None) -> None:
        self.world, self.tree, self.up, self.mods, self.comp = world, tree, up, mods, comp
        self.top = top or self  # the instance to which a base class belongs
        self.elem: Elem | None = None
        self.elems: dict[str, Elem] = {}
        self.order: list[Elem] = []
        self.bases: list[Scope] = []
        self.imports: dict[str, tuple] = {}
        self.wild: list[tuple] = []
        self.opened = 0
        self.own: set[str] = set()
        self.simple_base: Any = None
        self.cut: list[s.Connect] = []  # connections removed by `break connect(...)`
        self.without: set[str] = set()
        self.coordinates: list[s.Coordinates] = []
        above = up.path if up is not None else ""
        self.path = f"{above}.{tree.name}" if above else tree.name

    def __repr__(self) -> str:
        return f"<{self.path}{' in ' + self.comp.name if self.comp else ''}>"

    # --------------------------------------------------------------------------------------------- opening

    def open(self) -> Scope:
        if self.opened == 2:
            return self
        if self.opened == 1:
            return self  # its own elements are there, the inherited ones not yet
        self.opened = 1
        if self.world.depth > 150:
            raise ModelError(f"Class {self.path!r} contains itself.")
        self.world.depth += 1
        try:
            self._open()
        finally:
            self.world.depth -= 1
        self.opened = 2
        check_class(self)
        return self

    def _open(self) -> None:
        tree, world = self.tree, self.world
        if tree.form == "builtin":
            self.simple_base = (tree.kind, self.mods, (), None)
            return
        if tree.form == "enum":
            return
        if tree.form == "der":
            return
        if tree.form == "short":
            base = self.up.find_class(tree.base)
            check_base(self, base, tree.base)
            given = read_mods(tree.mod, self.up)
            if self.elem is not None and self.elem.constraint:
                given = merge_all(given, self.elem.constraint)
            self._inherit(base, given, tree.base)
            return
        redeclared: dict[str, Mod] = {}
        slots: list[Any] = []
        for e in tree.elements:
            if isinstance(e, s.Extends):
                slots.append(e)
            elif isinstance(e, s.Import):
                self._note_import(e)
            elif isinstance(e, s.Coordinates):
                self.coordinates.append(e)
            elif e.redeclare or isinstance(e, s.Class) and e.form == "extends":
                redeclared[e.name] = Mod(new=(e, self), final=e.final, at=world.place(e, self))
                if e.mod is not None and isinstance(e, s.Component):
                    pass  # read when the component is made
                slots.append(e.name)
            else:
                if e.name in self.own:
                    raise ModelError(f"{e.name!r} is declared twice in {self.path!r}{world.place(e, self)}.")
                self.own.add(e.name)
                mod = self.mods.get(e.name)
                if mod is not None:
                    mod.used = True
                    if e.final and (mod.source or mod.new or mod.sub):
                        raise ModelError(f"{e.name!r} is final and cannot be modified{mod.at}.")
                elem = Elem(e.name, e, self, mod, self)
                self.elems[e.name] = elem
                slots.append(elem)
        inherited: list[Scope] = []
        for e in slots if tree.form != "extends" else [None, *slots]:
            if isinstance(e, Elem):
                self.order.append(e)
            elif not isinstance(e, str):
                if e is None:  # `redeclare model extends X`
                    base, given, ref = self.elem.base if self.elem else None, read_mods(tree.mod, self), None
                    if base is None:
                        raise ModelError(f"{tree.name!r} extends an element that is not inherited{world.place(tree, self)}.")
                else:
                    base, given, ref = self._find_base(e), read_mods(e.mod, self), e
                for name, m in redeclared.items():
                    if name in given and given[name].new:
                        raise ModelError(f"{name!r} is redeclared twice{m.at}.")
                given = merge_all(redeclared, given)
                b = self._inherit(base, given, ref)
                if b is not None:
                    inherited.append(b)
                    if isinstance(e, s.Extends) and e.protected:
                        for x in b.order:
                            x.protected = True
                    for br in e.breaks if isinstance(e, s.Extends) else ():
                        self._break(b, br)
        for name, m in redeclared.items():
            if name not in self.elems:
                raise ModelError(f"{name!r} is redeclared but not inherited{m.at}.")
            if self.elems[name].first.protected != m.new[0].protected:
                raise ModelError(f"{name!r} is {'public' if m.new[0].protected else 'protected'} and must stay so{m.at}.")

    def _break(self, base: Scope, br: s.Break) -> None:
        """Selective model extension: leave out a component or a connection of the base class."""
        if isinstance(br.what, str):
            if br.what not in base.elems:
                raise ModelError(f"'break {br.what}': the base class has no such component{self.world.place(br, self)}.")
            gone = base.elems[br.what]
            for table in (base, self):
                if table.elems.get(br.what) is gone:
                    del table.elems[br.what]
                    table.order = [e for e in table.order if e is not gone]
            base.without.add(br.what)
        else:
            base.cut.append(br.what)

    def _find_base(self, e: s.Extends) -> Elem:
        check_extended(self, e.base, self.world.place(e, self))
        base = self.find_class(e.base)
        if base.tree is self.tree:
            raise ModelError(f"{self.path!r} extends itself{self.world.place(e, self)}.")
        check_base(self, base, e.base)
        return base

    def _inherit(self, base: Elem, given: dict[str, Mod], ref: Any) -> Scope | None:
        mods = merge_all(self.mods, given)
        found = base.simple() if base.tree.form in ("builtin", "enum", "short") else None
        if found:
            if any(not x.is_class for x in self.elems.values()) or self.bases:
                raise ModelError(f"{self.path!r} extends a predefined type and cannot have elements.")
            _check_attributes(mods, found[0], self.path)
            dims = ((self.tree.subs, self.up),) if self.tree.form == "short" and self.tree.subs else ()
            self.simple_base = (found[0], merge_all(mods, found[1]), (*dims, *found[2]), found[3])
            return None
        b = Scope(self.world, base.tree, base.up, merge_all(mods, base.mods()), self.comp, self.top)
        b.elem = base
        b.open()
        if b.simple_base:
            self.simple_base = b.simple_base
            return None
        self.bases.append(b)
        self.coordinates.extend(b.coordinates)
        gone = {x.what for x in getattr(ref, "breaks", None) or () if isinstance(x.what, str)}
        for e in b.order:
            old = self.elems.get(e.name)
            if old is not None and e.name in gone:
                continue
            if old is None:
                self.elems[e.name] = e
                self.order.append(e)
            elif not self._same(old, e):
                raise ModelError(f"{e.name!r} is inherited and declared again in a different way in {self.path!r}.")
            elif old is not e:  # one component for both declarations
                for scope in b.classes_inherited():
                    if scope.elems.get(e.name) is e:
                        scope.elems[e.name] = old
                        scope.order = [old if x is e else x for x in scope.order]
        return b

    def _same(self, a: Elem, b: Elem) -> bool:
        """Whether two inherited elements are the same declaration."""
        if a.tree is b.tree:
            return True
        if a.is_class != b.is_class:
            return False
        if a.is_class:
            if a.tree.form != b.tree.form:
                return False
            if a.tree.form == "short":
                return s.dotted(a.tree.base) == s.dotted(b.tree.base)
            return repr((a.tree.elements, a.tree.sections, a.tree.literals)) == repr(
                (b.tree.elements, b.tree.sections, b.tree.literals)
            )
        x, y = a.tree, b.tree
        return (
            a.up.find_class(x.type).tree is b.up.find_class(y.type).tree
            and (x.flow, x.variability, x.causality) == (y.flow, y.variability, y.causality)
            and repr(getattr(x.mod, "value", None)) == repr(getattr(y.mod, "value", None))
            and repr(x.subs) == repr(y.subs)
        )

    def _note_import(self, e: s.Import) -> None:
        if e.names == "*":
            self.wild.append(e.name)
        elif e.names:
            for n in e.names:
                self._import_as(n, (*e.name, n), e)
        else:
            self._import_as(e.alias or e.name[-1], e.name, e)

    def _import_as(self, name: str, target: tuple, e: s.Import) -> None:
        if name in self.imports:
            raise ModelError(f"{name!r} is imported twice in {self.path!r}{self.world.place(e, self)}.")
        self.imports[name] = target

    # ---------------------------------------------------------------------------------------------- lookup

    def local(self, name: str) -> Elem | None:
        """An element of this class, inherited ones included."""
        self.open()
        found = self.elems.get(name)
        if found is None and self.tree.children and name in self.tree.children:
            tree = self.world.library.member(self.tree, name)
            if tree is not None:
                found = Elem(name, tree, self, self.mods.get(name), self)
                self.elems[name] = found
                self.order.append(found)
        if found is None and self.tree.children is None and self.bases:
            for b in self.bases:  # packages in files of their own
                if b.tree.children and (found := b.local(name)):
                    self.elems[name] = found
                    break
        return found

    def lookup(self, name: str) -> Elem | None:
        """A simple name, here or in the classes around (5.3.1)."""
        scope: Scope | None = self
        while scope is not None:
            found = scope.local(name)
            if found is None and name in scope.imports:
                found = self.world.absolute(scope.imports[name])
                if found is None:
                    raise ModelError(f"The import {'.'.join(scope.imports[name])!r} in {scope.path!r} does not exist.")
                check_import(self.world, scope.imports[name], found, f" in {scope.path!r}")
            if found is None and scope.wild:
                hits = {}
                for target in scope.wild:
                    package = self.world.absolute(target)
                    if package is None:
                        raise ModelError(f"The import {'.'.join(target)!r} in {scope.path!r} does not exist.")
                    if package.static().kind() != "package":
                        raise ModelError(f"The import {'.'.join(target)}.* in {scope.path!r} does not name a package.")
                    hit = package.static().local(name)
                    if hit is not None and not hit.protected:
                        hits[id(hit)] = hit
                if len(hits) > 1:
                    raise ModelError(f"{name!r} is imported from several packages in {scope.path!r}.")
                found = next(iter(hits.values()), None)
            if found is not None:
                return found
            if scope.tree.encapsulated:
                return self.world.builtin(name)
            scope = scope.up
        return None

    def find_class(self, ref: s.Ref) -> Elem:
        """The class that a (dotted) name means here."""
        found = self.try_class(ref)
        if found is None:
            raise ModelError(
                f"Class {s.dotted(ref)!r} is not known in {self.path or 'the model'!r}{self.world.place(ref, self)}."
            )
        return found

    def try_class(self, ref: s.Ref) -> Elem | None:
        parts = [n for n, _ in ref.parts]
        found = self.world.root.lookup(parts[0]) if ref.root else self.lookup(parts[0])
        if found is None:
            return None
        for name in parts[1:]:
            if not found.is_class:
                return None
            inner = found.static().local(name)
            if inner is None:
                return None
            check_inside(found, inner, self.world.place(ref, self))
            found = inner
        if not found.is_class:
            raise ModelError(f"{s.dotted(ref)!r} is a component, not a class{self.world.place(ref, self)}.")
        return found

    # ------------------------------------------------------------------------------------------ properties

    def classes_inherited(self) -> Iterator[Scope]:
        """This scope and all its base classes, bases first."""
        for b in self.bases:
            yield from b.classes_inherited()
        yield self

    def kind(self) -> str:
        """model, block, connector, record, ..."""
        t = self.tree
        if t.form in ("short", "extends") and t.kind in ("class", "type") and self.bases:
            return self.bases[0].kind()
        return t.kind

    def is_expandable(self) -> bool:
        self.open()
        return self.tree.expandable or any(b.is_expandable() for b in self.bases)

    def components(self) -> list[Elem]:
        self.open()
        return [e for e in self.order if not e.is_class]


class World:
    """Everything that belongs to one translation: the library, the predefined classes and the evaluator."""

    def __init__(self, library: Library) -> None:
        self.library = library
        self.depth = 0
        self.in_when = False
        self.flowing = False  # whether the expression belongs to a continuous equation
        self.redeclared = False
        self.later: list[Any] = []  # checks that need classes which are not open yet
        self.checked: set[int] = set()  # classes whose declaration is known to be valid
        self.allow_protected = False
        self.warnings: list[str] = []
        self._enums: dict[int, EnumType] = {}
        root = s.Class()
        root.kind = "package"
        self.root = _Root(self, root, None, {})
        self.predefined = {n: self._elem(n, k) for n, k in _BUILTIN.items()}
        for name, literals in _ENUMS.items():
            tree = s.Class()
            tree.name, tree.kind, tree.form = name, "type", "enum"
            tree.literals = [(x, "") for x in literals]
            self.predefined[name] = Elem(name, tree, self.root, None, self.root)
        self.evaluate: Any = None  # set by the evaluator
        self.field: Any = None

    def _elem(self, name: str, kind: str) -> Elem:
        tree = s.Class()
        tree.name, tree.kind, tree.form = name, kind, "builtin"
        return Elem(name, tree, self.root, None, self.root)

    def enum(self, tree: s.Class, path: str) -> EnumType:
        if id(tree) not in self._enums:
            check_enumeration(tree, path)
            self._enums[id(tree)] = EnumType(path, [n for n, _ in tree.literals])
        return self._enums[id(tree)]

    def builtin(self, name: str) -> Elem | None:
        return self.predefined.get(name)

    def absolute(self, path: tuple[str, ...]) -> Elem | None:
        """A class or constant by its full name."""
        found = self.root.lookup(path[0])
        for name in path[1:]:
            if found is None or not found.is_class:
                return None
            found = found.static().local(name)
        return found

    def place(self, tree: Any, scope: Scope | None) -> str:
        """` at line 3 of File.mo`"""
        while scope is not None and scope.tree.source is None:
            scope = scope.up
        if scope is None or tree is None or isinstance(tree, str):
            return ""
        at = getattr(tree, "at", 0)
        return f" at {scope.tree.source.where(at)}" if at < len(scope.tree.source.text) else ""


class _Root(Scope):
    """The unnamed class around all others."""

    __slots__ = ()

    def __init__(self, world: World, tree: s.Class, up: None, mods: dict) -> None:
        super().__init__(world, tree, up, mods)
        self.opened = 2

    def local(self, name: str) -> Elem | None:
        if name in self.world.predefined:
            return self.world.predefined[name]
        found = self.elems.get(name)
        if found is None:
            tree = self.world.library.find(name)
            if tree is None:
                return None
            found = self.elems[name] = Elem(name, tree, self, self.mods.get(name), self)
        return found


# ------------------------------------------------------------------------------------------------ components


class Comp:
    """A component of the model: a variable (or an array of them), or an instance of a class with parts."""

    __slots__ = (
        "name", "elem", "parent", "scope", "kind", "attributes", "dims", "mod", "variability", "flow", "causality", "inner",
        "protected", "enum", "type", "vars", "state", "value", "extra", "line", "constraints", "parts", "each_part",
        "pde_role", "domain_args",
    )  # fmt: skip

    def __init__(self, name: str, elem: Elem, parent: Comp | None) -> None:
        self.name, self.elem, self.parent = name, elem, parent
        self.scope: Scope | None = None
        self.kind = ""  # R, I, B, S, E, C (clock), X (external object), G (STEP geometry), or "" for a class with parts
        self.attributes: dict[str, Mod] = {}
        self.dims: tuple[int, ...] | None = ()
        self.mod: Mod | None = None
        self.variability, self.flow, self.causality = "", "", ""
        self.inner = self.protected = False
        self.enum: EnumType | None = None
        self.type: Elem | None = None
        self.vars: Any = None
        self.state = 0  # 1 while the value is being computed, 2 when it is known
        self.value: Any = None
        self.extra: dict[str, Any] = {}  # members that an expandable connector got by connections
        self.line = 0
        self.constraints = None
        self.parts: Any = None
        self.each_part = False
        self.pde_role = ""
        self.domain_args: list[Any] | None = None

    def __repr__(self) -> str:
        return f"<{self.name}>"

    @property
    def world(self) -> World:
        return self.elem.up.world

    @property
    def is_connector(self) -> bool:
        return (
            self.scope is not None
            and self.scope.kind() == "connector"
            or self.type is not None
            and self.type.tree.kind == "connector"
        )

    def member(self, name: str) -> Any:
        """A component inside this one: `Comp`, an array of them, or None."""
        if name in self.extra:
            return self.extra[name]
        if self.scope is None:
            return None
        e = self.scope.local(name)
        return None if e is None else component(e)

    def members(self) -> Iterator[Any]:
        for e in self.scope.components():
            c = component(e)
            if c is not DISABLED:
                yield c
        yield from self.extra.values()


class _Disabled:
    name = "a disabled component"

    def __repr__(self) -> str:
        return "<disabled>"


DISABLED = _Disabled()
_BUSY = object()


def component(e: Elem) -> Any:
    """The component(s) that an element declares; made at the first use."""
    c = e.comp
    if c is None:
        e.comp = _BUSY
        try:
            c = e.comp = _build(e)
        except BaseException:
            e.comp = None
            raise
    elif c is _BUSY:
        raise ModelError(f"{e.name!r} in {e.home.path!r} depends on itself.")
    return c


def _build(e: Elem) -> Any:
    first = e.first
    parent = e.home.top.comp
    if e.mod is not None:
        e.mod.used = True
    if first.outer and not first.inner:
        found = _find_inner(e, parent)
        if found is not None:
            return found
    if first.outer and first.inner and parent is not None and parent.parent is not None:
        # One element for the parts inside, while the class itself means the one outside.
        key = f"inner {e.name}"
        if key not in parent.extra:
            parent.extra[key] = _own(e)
        return _find_inner(e, parent)
    return _own(e)


def _own(e: Elem) -> Any:
    tree, up, home = e.tree, e.up, e.home
    world, first = up.world, e.first
    parent = home.top.comp
    condition = tree.condition or first.condition
    if condition is not None:
        value = world.evaluate(condition, e.home if first.condition is not None else up)
        if not isinstance(value, bool):
            raise ModelError(f"The condition of {e.name!r} must be a Boolean parameter{world.place(tree, up)}.")
        if not value:
            return DISABLED
    prefix = f"{parent.name}." if parent is not None and parent.name else f"{home.top.path}." if parent is None else ""
    own = read_mod(tree.mod, up) if tree.mod is not None else None
    if e.constraint or e.default is not None:
        weak = Mod(e.default.source if e.default is not None else None, e.constraint)
        own = merge(own, weak) if own else weak
        own.clash = ""
    given = e.mod
    if given is not None and given.new:
        given = Mod(given.source, given.sub, given.each, given.final, None, given.picks, given.at)
    mod = merge(given, own) if own is not None or given is not None else None
    tname = s.dotted(tree.type)
    if (tree.pde_role == "domain" and tname == "geometry") or (
        tname == "geometry"
        and tree.mod is not None
        and isinstance(tree.mod.value, s.Call)
        and s.dotted(tree.mod.value.name) == "transclude"
        and up.lookup("geometry") is None
    ):
        cls = world._elem("geometry", "G")
    elif tname == "DomainLineSegment1D" and up.lookup("DomainLineSegment1D") is None:
        cls = world._elem("DomainLineSegment1D", "D")
    else:
        cls = up.find_class(tree.type)
    if tree.type_subs or tree.subs or first.subs or first.type_subs:
        dims = [(tree.subs, up), (tree.type_subs, up)]
        if tree is not first and not tree.subs and not tree.type_subs:
            dims = [(first.subs, home), (first.type_subs, home)]
        spec = tuple(d for d in dims if d[0])
    else:
        spec = ()
    made = _Maker(e, parent, cls, mod, first, tree, prefix + e.name)
    simple = cls.simple()
    if simple:
        return made.leaf(simple, spec)
    return made.structured(spec)


def _find_inner(e: Elem, parent: Comp | None) -> Any:
    """The nearest `inner` element of this name in the instances around (5.4)."""
    c = parent
    while c is not None:
        above = c.parent
        if above is None:
            break
        found = above.scope.local(e.name) if above.scope is not None else None
        if found is not None and not found.is_class and found.first.inner:
            made = component(found)
            made = above.extra.get(f"inner {e.name}", made)
            world = e.up.world
            check_outer(e, made, world.comp_value, world.place(e.tree, e.up))
            return made
        c = above
    world = e.up.world
    if parent is None:
        raise ModelError(f"No inner element for 'outer {e.name}'.")
    top = c
    made = top.extra.get(e.name)
    if made is None:
        cls = e.up.find_class(e.tree.type)
        if cls.tree.partial:
            raise ModelError(f"No inner element for 'outer {e.name}' of the partial class {cls.path!r}.")
        maker = _Maker(e, top, cls, None, e.first, e.tree, e.name)
        simple = cls.simple()
        made = top.extra[e.name] = maker.leaf(simple, ()) if simple else maker.structured(())
        world.warnings.append(f"An inner element {e.name!r} of {cls.path!r} was added at the top, because no model declares one.")
    elif made.type is not None and made.type.tree is not e.up.find_class(e.tree.type).tree:
        raise ModelError(f"The outer elements {e.name!r} have different classes, so the model must declare the inner one.")
    return made


class _Maker:
    """Makes the component(s) of one declaration."""

    def __init__(self, e: Elem, parent: Comp | None, cls: Elem, mod: Mod | None, first, tree, name: str) -> None:
        self.e, self.parent, self.cls, self.mod, self.first, self.tree, self.name = e, parent, cls, mod, first, tree, name

    def _new(self, name: str) -> Comp:
        e, tree, first, parent = self.e, self.tree, self.first, self.parent
        c = Comp(name, e, parent)
        c.type = self.cls
        c.variability = tree.variability or first.variability
        c.flow = tree.flow or first.flow
        c.causality = tree.causality or first.causality or self.cls.tree.base_prefix
        c.pde_role = getattr(tree, "pde_role", "") or getattr(first, "pde_role", "")
        c.domain_args = getattr(tree, "domain_args", None) or getattr(first, "domain_args", None)
        c.inner = first.inner
        c.protected = e.protected or bool(parent and parent.protected)
        if parent is not None:
            if parent.variability and VARIABILITY[parent.variability] < VARIABILITY[c.variability]:
                c.variability = parent.variability
            c.flow = c.flow or parent.flow
        return c

    def leaf(self, simple: tuple, spec: tuple) -> Comp:
        c = self._new(self.name)
        kind, attributes, more, enum = simple
        c.kind, c.enum = kind, enum
        mod = self.mod
        if mod is not None:
            allowed = ATTRIBUTES[kind]
            if c.pde_role == "domain":
                allowed = allowed | _DOMAIN_ATTRIBUTES
            elif c.pde_role == "field":
                allowed = allowed | _FIELD_ATTRIBUTES
            for name, m in mod.sub.items():
                if name not in allowed or name == "value":
                    raise ModelError(f"{self.name!r} has no attribute {name!r}{m.at}.")
            attributes = merge_all(mod.sub, attributes) if attributes else mod.sub
            if mod.new:
                raise ModelError(f"{self.name!r} cannot be redeclared{mod.at}.")
        c.attributes, c.mod = attributes, mod
        if c.flow:
            check_leaf(c, self.e.up.world.place(self.tree, self.e.up))
        spec = (*spec, *more)
        if spec:
            c.dims = None
            c.constraints = spec
        return c

    def structured(self, spec: tuple) -> Any:
        cls, tree = self.cls, self.cls.tree
        world = self.e.up.world
        if tree.kind in ("function", "package", "operator"):
            raise ModelError(f"{cls.path!r} is a {tree.kind}, not the class of a component{world.place(self.tree, self.e.up)}.")
        if is_partial(cls) and not world.allow_partial(self):
            raise ModelError(
                f"{cls.path!r} is partial and cannot be the class of {self.name!r}{world.place(self.tree, self.e.up)}."
            )
        class_dims = _class_dims(cls)
        dims = world.dims((*spec, *class_dims), self) if spec or class_dims else ()
        if not dims:
            return self._instance(self.name, self.mod)
        out = np.empty(dims, dtype=object)
        for idx in product(*(range(1, d + 1) for d in dims)):
            mod = self.mod.element(idx) if self.mod is not None else None
            out[tuple(i - 1 for i in idx)] = self._instance(f"{self.name}[{','.join(map(str, idx))}]", mod)
        return out

    def _instance(self, name: str, mod: Mod | None) -> Comp:
        c = self._new(name)
        c.mod = mod
        given = mod.sub if mod is not None else {}
        if mod is not None and mod.source is not None and mod.source is not BREAK:
            if mod.clash:
                raise ModelError(f"{name!r} has a value of its own, so its parts cannot be modified{mod.clash}.")
        depth = 0
        p = self.parent
        while p is not None:
            depth += 1
            if depth > 60:
                raise ModelError(f"Class {self.cls.path!r} contains itself.")
            p = p.parent
        c.scope = self.cls.scope(given, c)
        c.scope.open()
        check_prefixes(c, self.cls, self.e.up.world.place(self.tree, self.e.up))
        if mod is not None and mod.source is not None and mod.source is not BREAK:
            for e in c.scope.order:
                if not e.is_class:
                    whole = Mod(Part(mod, e.name), at=mod.at)
                    e.mod = merge(whole, _attributes_only(e.mod)) if e.mod is not None else whole
        else:
            check_used(given, c.scope, name)
        return c


def _attributes_only(m: Mod) -> Mod:
    return Mod(None, m.sub, m.each, False, m.new, (), m.at)


def check_used(mods: dict[str, Mod], scope: Scope, name: str) -> None:
    """Every modification must have an element to modify."""
    for key, m in mods.items():
        e = scope.elems.get(key) or scope.local(key)
        if e is None:
            raise ModelError(f"{name!r} ({scope.path}) has no element {key!r}{m.at}.")
        if e.protected and not scope.world.allow_protected:
            raise ModelError(f"{key!r} of {name!r} is protected and cannot be modified{m.at}.")


def _class_dims(cls: Elem) -> tuple:
    """Dimensions from `connector Pins = Pin[3]`."""
    out = []
    while cls.tree.form == "short":
        if cls.tree.subs:
            out.append((cls.tree.subs, cls.up))
        cls = cls.up.find_class(cls.tree.base)
    return tuple(out)


def leaves(c: Any) -> Iterator[Comp]:
    """All variables below a component."""
    if isinstance(c, np.ndarray):
        for x in c.flat:
            yield from leaves(x)
    elif c is DISABLED:
        return
    elif c.kind:
        yield c
    else:
        for m in c.members():
            yield from leaves(m)


__all__ = ["Comp", "DISABLED", "Elem", "Given", "Literal", "Mod", "Scope", "Source", "Var", "World", "component", "leaves"]
