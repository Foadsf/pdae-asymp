"""The syntax tree of Modelica: expressions, equations, statements, elements and classes."""

from __future__ import annotations

from typing import Any


class Tree:
    """Base of all nodes. `at` is the position in the text; it says nothing about the meaning."""

    __slots__ = ("at",)

    def __repr__(self) -> str:
        names = [n for c in type(self).__mro__ for n in getattr(c, "__slots__", ()) if n not in ("at", "source")]
        return f"{type(self).__name__}({', '.join(repr(getattr(self, n, None)) for n in names)})"


def _node(name: str, fields: str, doc: str) -> type:
    """A node class whose constructor takes the fields in order."""
    names = fields.split()
    body = "".join(f"\n    self.{n} = {n}" for n in names)
    space: dict[str, Any] = {}
    exec(f"def __init__({', '.join(['self', *names])}, at=0):{body}\n    self.at = at", space)  # noqa: S102 - fixed text
    return type(name, (Tree,), {"__slots__": tuple(names), "__init__": space["__init__"], "__doc__": doc})


# ------------------------------------------------------------------------------------------- expressions

Num = _node("Num", "value unit", "A number; Integer if its value is an `int`. `unit` as in `3'mm'`, or None.")
Str = _node("Str", "value", "A string.")
Bool = _node("Bool", "value", "`true` or `false`")
Ref = _node("Ref", "parts root", "`a.b[1].c`: pairs of a name and its subscripts or None; `root` for a leading dot.")
Unary = _node("Unary", "op arg", "`-`, `+`, `.-`, `.+` or `not`")
Binary = _node("Binary", "op left right", "An operator with two operands.")
If = _node("If", "branches other", "`if c then a elseif ... else b`; branches are pairs of a condition and a value.")
Call = _node("Call", "name args named loops", "`f(a, b, c = d)`, or `sum(e for i in r)` with loops.")
Array = _node("Array", "items loops", "`{a, b}`, or `{e for i in r}` with loops")
Matrix = _node("Matrix", "rows", "`[a, b; c, d]`")
Range = _node("Range", "start step stop", "`a:b` or `a:s:b`")
Tuple = _node("Tuple", "items", "`(a, , b)`; a missing item is None")
End = _node("End", "", "`end` inside a subscript")
Colon = _node("Colon", "", "`:` as a subscript")
Partial = _node("Partial", "name named", "`function f(a = 1)` as an argument")
Index = _node("Index", "base subs", "`(e)[i]`")
Member = _node("Member", "base name", "`(e).x`")

# ------------------------------------------------------------------------------------------ modifications

Mod = _node("Mod", "args value", "`(args) = value`; the value may be the word `break`")
Set = _node("Set", "name each final mod", "`each final a.b(...) = value`; the name is a tuple")
Replace = _node("Replace", "element each final redeclare", "`redeclare model M = N` and the like, also `replaceable`")
Break = _node("Break", "what", "`break x` or `break connect(a, b)` in an extends clause")

# ------------------------------------------------------------------------------------ equations, statements

Equal = _node("Equal", "left right", "`a = b`")
Assign = _node("Assign", "left right", "`a := b`")
IfBlock = _node("IfBlock", "branches", "Pairs of a condition (None for else) and a list of equations or statements.")
For = _node("For", "loops body", "Loops are pairs of a name and a range or None.")
While = _node("While", "test body", "`while test loop ...`")
When = _node("When", "branches", "Pairs of a condition and a list of equations or statements.")
Connect = _node("Connect", "left right", "`connect(a, b)`")
Do = _node("Do", "call", "A call for its effect, such as `assert(...)`.")
Jump = _node("Jump", "word", "`break` or `return`")
Placed = _node("Placed", "places body", "Boundary/point placement: `at(x=0): ...` or `on(Part.face): ...`")
Indomain = _node("Indomain", "body domain selector", "OpenModelica PDE suffix: `eq indomain omega.left`")
Coordinates = _node("Coordinates", "names expr comment annotation", "`coordinates (x, y) = polar(r, phi);`")
StepBinding = _node("StepBinding", "key value", "STEP parameter binding in `params=(#30.radius = 3, R = 2)`")

# ---------------------------------------------------------------------------------------------- elements


class Import(Tree):
    """`import A = B.C;`, `import B.C;`, `import B.*;` or `import B.{C, D};`"""

    __slots__ = ("alias", "name", "names")

    def __init__(self, alias, name, names, at=0) -> None:
        self.alias, self.name, self.names, self.at = alias, name, names, at  # names: None, "*" or a list


class Extends(Tree):
    __slots__ = ("base", "mod", "breaks", "protected", "annotation")

    def __init__(self, base, mod, breaks, protected, annotation, at=0) -> None:
        self.base, self.mod, self.breaks, self.protected, self.annotation = base, mod, breaks, protected, annotation
        self.at = at


class Element(Tree):
    """What classes and components have in common."""

    __slots__ = (
        "name", "protected", "final", "inner", "outer", "replaceable", "redeclare", "constraint", "comment", "annotation",
    )  # fmt: skip

    def __init__(self) -> None:
        self.protected = self.final = self.inner = self.outer = self.replaceable = self.redeclare = False
        self.constraint = None  # a pair of a type and a modification
        self.name = self.comment = ""
        self.annotation = None
        self.at = 0


class Component(Element):
    __slots__ = ("type", "type_subs", "subs", "flow", "variability", "causality", "mod", "condition", "pde_role", "domain_args")

    def __init__(self) -> None:
        super().__init__()
        self.flow = self.variability = self.causality = self.pde_role = ""
        self.type_subs = self.subs = self.mod = self.condition = self.domain_args = None


class Class(Element):
    """`form` is long, short, enum, der or extends."""

    __slots__ = (
        "kind", "form", "partial", "encapsulated", "operator", "expandable", "purity",
        "elements", "sections", "external",  # long and extends
        "base", "base_prefix", "subs", "mod",  # short, der and extends
        "literals", "source", "children",
    )  # fmt: skip

    def __init__(self) -> None:
        super().__init__()
        self.form = "long"
        self.partial = self.encapsulated = self.operator = self.expandable = False
        self.kind = self.purity = self.base_prefix = ""
        self.elements: list[Tree] = []
        self.sections: list[tuple[str, bool, list[Tree]]] = []  # equation or algorithm, initial, content
        self.external = self.base = self.subs = self.mod = self.literals = self.source = None
        self.children = None  # classes in other files, see `library.py`


class External(Tree):
    __slots__ = ("language", "output", "function", "args", "annotation")

    def __init__(self, language, output, function, args, annotation, at=0) -> None:
        self.language, self.output, self.function, self.args, self.annotation = language, output, function, args, annotation
        self.at = at


def dotted(ref: Ref | tuple) -> str:
    """A name as text."""
    if isinstance(ref, tuple):
        return ".".join(ref)
    return ("." if ref.root else "") + ".".join(p for p, _ in ref.parts)


def operations(e: Any) -> tuple[Any, list[Tree]]:
    """The first operand of `a + b - c * d ...`, and the operations that follow it in the order in which they are done.

    In a long sum every operation holds all those before it as its left side, so the tree is as deep as the sum has terms.
    """
    steps = []
    while isinstance(e, Binary):
        steps.append(e)
        e = e.left
    return e, steps[::-1]


def show(e: Any) -> str:
    """An expression as Modelica text, for messages."""
    if e is None:
        return ""
    if isinstance(e, Num):
        return repr(e.value) + (f"'{e.unit}'" if e.unit is not None else "")
    if isinstance(e, Str):
        return f'"{e.value}"'
    if isinstance(e, Bool):
        return "true" if e.value else "false"
    if isinstance(e, Ref):
        return ("." if e.root else "") + ".".join(
            n + (f"[{', '.join(map(show, s))}]" if s is not None else "") for n, s in e.parts
        )
    if isinstance(e, Unary):
        return f"{e.op} {show(e.arg)}" if e.op == "not" else f"{e.op}{_group(e.arg)}"
    if isinstance(e, Binary):
        first, steps = operations(e)
        text = _group(first)
        for k, step in enumerate(steps):
            text = f"{f'({text})' if k else text} {step.op} {_group(step.right)}"
        return text
    if isinstance(e, If):
        text = " elseif ".join(f"{show(c)} then {show(v)}" for c, v in e.branches)
        return f"if {text} else {show(e.other)}"
    if isinstance(e, Call):
        items = [show(a) for a in e.args] + [f"{k} = {show(v)}" for k, v in e.named]
        return f"{show(e.name)}({', '.join(items)}{_loops(e.loops)})"
    if isinstance(e, Array):
        return f"{{{', '.join(map(show, e.items))}{_loops(e.loops)}}}"
    if isinstance(e, Matrix):
        return f"[{'; '.join(', '.join(map(show, r)) for r in e.rows)}]"
    if isinstance(e, Range):
        return ":".join(_group(x) for x in (e.start, e.step, e.stop) if x is not None)
    if isinstance(e, Tuple):
        return f"({', '.join(map(show, e.items))})"
    if isinstance(e, Index):
        return f"({show(e.base)})[{', '.join(map(show, e.subs))}]"
    if isinstance(e, Member):
        return f"({show(e.base)}).{e.name}"
    if isinstance(e, Partial):
        return f"function {show(e.name)}({', '.join(f'{k} = {show(v)}' for k, v in e.named)})"
    if isinstance(e, StepBinding):
        return f"{e.key} = {show(e.value)}"
    return {"End": "end", "Colon": ":"}.get(type(e).__name__, str(e))


def _group(e: Any) -> str:
    return f"({show(e)})" if isinstance(e, (Binary, If, Range, Unary)) else show(e)


def _loops(loops: Any) -> str:
    if not loops:
        return ""
    return " for " + ", ".join(n if r is None else f"{n} in {show(r)}" for n, r in loops)
