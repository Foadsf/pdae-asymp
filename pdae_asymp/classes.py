"""Modelica classes: where each one is defined in the text, and what a use of it modifies."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from .expressions import BinExpr, CallExpr, IdentExpr, ParseError, Token

KINDS = {"model", "class", "block", "connector", "record", "function", "package", "type"}
_PREFIXES = {"partial", "encapsulated", "final", "replaceable", "expandable", "operator", "pure", "impure"}
_BLOCKS = {"if", "for", "when", "while"}


@dataclass(eq=False)
class ClassDef:
    """A class definition; positions count tokens."""

    kind: str
    name: str
    parent: ClassDef | None = None
    partial: bool = False
    body: int = 0  # first token after the name
    end: int = 0  # `end` of the class, or `;` of a short definition
    after: int = 0
    short: bool = False  # `type Voltage = Real(unit="V");`
    classes: dict[str, ClassDef] = field(default_factory=dict)
    function: Any = None  # the parsed text of a function

    @property
    def path(self) -> str:
        above = self.parent.path if self.parent else ""
        return f"{above}.{self.name}" if above else self.name

    def lookup(self, name: str) -> ClassDef | None:
        """Find a class by its possibly dotted name, here or further out."""
        first, *rest = name.split(".")
        scope: ClassDef | None = self
        while scope is not None:
            if first in scope.classes:
                found: ClassDef | None = scope.classes[first]
                for part in rest:
                    found = found.classes.get(part) if found else None
                return found
            scope = scope.parent
        return None

    def walk(self) -> Iterator[ClassDef]:
        for c in self.classes.values():
            yield c
            yield from c.walk()


def scan_classes(tokens: list[Token]) -> tuple[ClassDef, dict[int, ClassDef]]:
    """All class definitions of a file as a tree, and by the position at which they start."""
    root = ClassDef("package", "", end=len(tokens) - 1)
    starts: dict[int, ClassDef] = {}

    def at(k: int) -> str:
        return tokens[k].value if k < len(tokens) and tokens[k].kind != "STRING" else ""

    def definition(k: int) -> int | None:
        """Position of the class keyword if a definition starts at token k."""
        while at(k) in _PREFIXES:
            k += 1
        return k if at(k) in KINDS and tokens[k + 1].kind == "IDENT" else None

    def read(k: int, parent: ClassDef) -> int:
        """Read the definition that starts at token k; returns the position after it."""
        start = k
        key = definition(k)
        cls = ClassDef(at(key), at(key + 1), parent, any(at(j) == "partial" for j in range(k, key)), key + 2)
        line = tokens[key].line
        if cls.name in parent.classes:
            raise ParseError(f"Class {cls.name!r} is defined twice (line {line}).")
        parent.classes[cls.name] = starts[start] = cls
        k = cls.body
        if at(k) == "=":
            cls.short, cls.body = True, k + 1
            while tokens[k].kind != "EOF" and at(k) != ";":
                k += 1
            cls.end, cls.after = k, k + 1
            return cls.after
        fresh = True  # at the start of a statement
        while tokens[k].kind != "EOF":
            if fresh and definition(k) is not None:
                k = read(k, cls)
                continue
            if at(k) == "end" and tokens[k + 1].kind == "IDENT" and at(k + 1) not in _BLOCKS and at(k + 2) == ";":
                if at(k + 1) != cls.name:
                    raise ParseError(f"Model end identifier {at(k + 1)!r} does not match model name {cls.name!r}")
                cls.end, cls.after = k, k + 3
                return cls.after
            fresh = at(k) in (";", "protected", "public") or tokens[k].kind == "STRING" and k == cls.body
            k += 1
        cls.end = cls.after = k
        return k

    k = 0
    if at(0) == "within":
        while at(k) != ";" and tokens[k].kind != "EOF":
            k += 1
        k += 1
    while tokens[k].kind != "EOF":
        if definition(k) is None:
            tok = tokens[k]
            if root.classes:
                raise ParseError(f"Unexpected trailing token {tok.value!r} at line {tok.line}")
            raise ParseError(f"Expected 'model', got {tok.value!r} at line {tok.line}, col {tok.col}")
        k = read(k, root)
    if not root.classes:
        raise ParseError("Expected 'model', got end of input")
    return root, starts


@dataclass(eq=False)
class Frame:
    """Local variables of a function while it runs."""

    names: set[str] = field(default_factory=set)
    values: dict[str, Any] = field(default_factory=dict)
    arrays: dict[str, tuple[int, ...]] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Scope:
    """Where names are looked up: a component by its prefix (`circuit.r1.`), or the inside of a function."""

    prefix: str = ""
    cls: ClassDef | None = None
    frame: Frame | None = None


@dataclass(frozen=True)
class ScopedExpr:
    """An expression written in one component and used in another, such as the value of a modifier."""

    node: Any
    scope: Scope


@dataclass
class Modifier:
    """`name(attributes) = value`"""

    value: Any = None
    inner: dict[str, Modifier] = field(default_factory=dict)


def modifiers(pos_args: list[Any], kw_args: Mapping[str, Any], scope: Scope) -> dict[str, Modifier]:
    """Read parsed arguments as modifiers whose expressions belong to `scope`."""
    out = {}
    for name, node in kw_args.items():
        out[name] = Modifier(node if isinstance(node, (ScopedExpr, sp.Basic)) else ScopedExpr(node, scope))
    for node in pos_args:
        value = None
        if isinstance(node, BinExpr) and node.op == "=":
            node, value = node.left, ScopedExpr(node.right, scope)
        if not (isinstance(node, CallExpr) and isinstance(node.callee, IdentExpr)):
            raise ParseError("Modifiers must have the form name=value or name(...).")
        out[node.callee.name] = Modifier(value, modifiers(node.args, node.kwargs, scope))
    return out


def merged(outer: Mapping[str, Modifier], inner: Mapping[str, Modifier]) -> dict[str, Modifier]:
    """Both sets of modifiers; the outer one wins."""
    out = dict(inner)
    for name, m in outer.items():
        old = inner.get(name, Modifier())
        out[name] = Modifier(m.value if m.value is not None else old.value, merged(m.inner, old.inner))
    return out
