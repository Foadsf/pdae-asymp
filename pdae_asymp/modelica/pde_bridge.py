"""Unified Modelica 3.7 -> PDE-Modelica (`ModelSpec`) bridge.

Elaborates a PDE-Modelica model through the full Modelica 3.7 front-end (`library.py`, `grammar.py`, `instance.py`,
`evaluate.py`, `units.py`) so multi-file packages/MSL libraries, `import`, `extends`, `redeclare`, `replaceable`,
`Modelica.Units.SI.*` types, records, conditional components, functions, and unit checks work natively inside PDE
models alongside `domain`, `field`, `eigenvalue`, `coordinates`, `boundary equation/algorithm`, causal `:=`, and
STEP `transclude`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ..ast_nodes import ModelSpec
from ..errors import ParseError
from . import syntax as s
from .evaluate import Env, Evaluator, Frame, Opaque
from .flatten import Flattener, _as_mods
from .grammar import parse_text
from .graph import Literal, ModelError
from .instance import BREAK, DISABLED, Comp, Elem, Scope, component
from .library import Library, split_name
from .units import Checker

_PDE_BUILTINS = frozenset(
    {
        "pder", "nder", "der", "grad", "div", "curl", "laplacian", "integral", "transclude", "extrapolateField",
        "polar", "cylindrical", "spherical", "elliptic", "parabolic", "bipolar", "toroidal",
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "exp", "log", "ln", "log10", "sqrt", "abs", "sign", "min", "max", "erf", "erfc", "gamma",
        "besselj", "bessely", "besseli", "besselk", "sum", "product", "transpose", "cross", "diagonal", "identity",
        "fill", "zeros", "ones", "linspace", "size", "pre", "sample", "reinit", "noEvent", "smooth", "assert",
        "time", "pi", "e", "n",
    }
)


# `a - b + c` means `(a - b) + c`, so a long sum or product needs no parentheses, which would nest as deep as it is long.
_FROM_THE_LEFT = frozenset("+-"), frozenset("*/")


def class_has_pde(cls: s.Class) -> bool:
    """Fast syntactic check: whether a parsed class directly contains PDE-Modelica constructs."""
    for kind, _, _ in cls.sections:
        if kind.startswith("boundary "):
            return True
    for e in cls.elements:
        if isinstance(e, s.Coordinates):
            return True
        if isinstance(e, s.Component):
            if e.pde_role:
                return True
            tname = s.dotted(e.type)
            if tname == "DomainLineSegment1D":
                return True
            if (
                tname == "geometry"
                and e.mod is not None
                and isinstance(e.mod.value, s.Call)
                and s.dotted(e.mod.value.name) == "transclude"
            ):
                return True
        elif isinstance(e, s.Class) and class_has_pde(e):
            return True
    return False


def source_has_pde(text: str, name: str = "") -> bool:
    """Whether Modelica/PDE-Modelica text contains any PDE-Modelica construct."""
    _, classes = parse_text(text, name)
    return any(class_has_pde(c) for c in classes)


def scope_has_pde(scope: Scope, seen: set[int] | None = None) -> bool:
    """Deep semantic check across an instantiated Scope, its bases, and its sub-components."""
    seen = set() if seen is None else seen
    if id(scope) in seen:
        return False
    seen.add(id(scope))
    scope.open()
    for base in scope.classes_inherited():
        if base.coordinates:
            return True
        if any(kind.startswith("boundary ") for kind, _, _ in base.tree.sections):
            return True
    for e in scope.components():
        if getattr(e.tree, "pde_role", "") or getattr(e.first, "pde_role", ""):
            return True
        if s.dotted(e.tree.type) == "DomainLineSegment1D":
            return True
        c = component(e)
        if c is DISABLED:
            continue
        items = list(c.flat) if isinstance(c, np.ndarray) else [c]
        for item in items:
            if isinstance(item, Comp) and item.scope is not None and scope_has_pde(item.scope, seen):
                return True
    return False


def needs_unified_elaboration(classes: list[s.Class], library: Iterable[str | Path] = ()) -> bool:
    """Whether the source uses Modelica 3.7 features that only the unified front-end resolves."""
    if tuple(library):
        return True
    for cls in classes:
        if _class_needs_unified(cls):
            return True
    return False


def _class_needs_unified(cls: s.Class) -> bool:
    if cls.form == "enum" or cls.kind == "record":
        return True
    for e in cls.elements:
        if isinstance(e, s.Import):
            return True
        if isinstance(e, s.Extends) and e.breaks:
            return True
        if isinstance(e, s.Element) and (e.redeclare or e.replaceable):
            return True
        if isinstance(e, s.Component):
            if e.condition is not None:
                return True
            if e.mod is not None and _mod_has_redeclare(e.mod):
                return True
        if isinstance(e, s.Class):
            if e.form == "enum" or e.kind == "record":
                return True
            if _class_needs_unified(e):
                return True
    return False


def _mod_has_redeclare(mod: s.Mod) -> bool:
    for a in mod.args:
        if isinstance(a, s.Replace):
            return True
        if isinstance(a, s.Set) and a.mod is not None and _mod_has_redeclare(a.mod):
            return True
    return False


def _select_target(classes: list[s.Class], model_name: str | None) -> str:
    """Choose the target model class name (explicit, or the last complete non-partial model/class/block)."""
    if model_name:
        return model_name
    candidates = [
        c.name for c in classes if c.kind in ("model", "class", "block") and not c.partial and c.form in ("long", "extends")
    ]
    if not candidates:
        candidates = [c.name for c in classes if c.kind not in ("function", "connector", "type", "record")]
    if not candidates:
        raise ParseError("No model class found in source.")
    return candidates[-1]


def elaborate_pde(
    source: str | Path,
    model_name: str | None = None,
    *,
    base_dir: Path | None = None,
    library: str | Path | Iterable[str | Path] = (),
    param_overrides: Mapping[str, Any] | None = None,
    step_param_overrides: Mapping[str, Any] | None = None,
    symbolic_params: Iterable[str] = (),
    check_units: bool = False,
) -> ModelSpec:
    """Parse and elaborate a PDE-Modelica model via the unified Modelica 3.7 front-end into `ModelSpec`."""
    from ..parser import PDEModelicaParser

    lib = Library()
    libs = (library,) if isinstance(library, (str, Path)) else tuple(library)
    places = [Path(p).expanduser() for p in libs]
    for p in places:
        if not p.exists():
            raise ModelError(f"The library {str(p)!r} does not exist.")
        if p.is_file() or (p / "package.mo").is_file():
            lib.add_file(p)
    lib.paths = list(dict.fromkeys([*(p for p in places if p.is_dir() and not (p / "package.mo").is_file()), *lib.paths]))

    if isinstance(source, Path):
        resolved_dir = base_dir or source.parent
        text = source.read_text(encoding="utf-8-sig")
        _, top_classes = parse_text(text, source.name)
        lib.add_file(source)
    else:
        resolved_dir = base_dir or Path.cwd()
        text = source
        _, top_classes = parse_text(text)
        lib.add_text(text)

    target_name = _select_target(top_classes, model_name)
    ev = Flattener(lib)
    found = ev.absolute(tuple(split_name(target_name)))
    if found is None or not found.is_class:
        raise ModelError(f"Model {target_name!r} was not found.")

    changes = {k: str(v) for k, v in (param_overrides or {}).items()}
    top = Comp("", found, None)
    top.type = found
    top.scope = found.scope(_as_mods(changes, ev.root), top)
    top.scope.open()

    unit_conflicts: list[str] | None = None
    if check_units:
        parts = _collect_parts(top)
        checker = Checker(ev)
        unit_conflicts = checker.check(parts)
        if checker.literals:
            raise ModelError(f"{checker.literals[0]} Numbers with units are converted in declarations only.")

    emitter = _Emitter(ev, top, set(symbolic_params))
    flat_source = emitter.emit()
    model = PDEModelicaParser(
        flat_source,
        base_dir=resolved_dir,
        step_param_overrides=step_param_overrides,
        param_overrides=None,  # already applied during Modelica instantiation
        symbolic_params=symbolic_params,
        model_name=found.name,
    ).parse()
    if unit_conflicts is not None:
        model.metadata["unit_conflicts"] = unit_conflicts
    return model


def _collect_parts(root: Comp) -> list[Comp]:
    out: list[Comp] = []

    def visit(c: Any) -> None:
        if isinstance(c, np.ndarray):
            for x in c.flat:
                visit(x)
            return
        if c is DISABLED or not isinstance(c, Comp) or c.kind:
            return
        out.append(c)
        for m in c.members():
            visit(m)

    visit(root)
    return out


class _Emitter:
    """Emits an instantiated Modelica 3.7 + PDE Scope hierarchy as flat canonical PDE-Modelica."""

    def __init__(self, ev: Evaluator, top: Comp, symbolic_params: set[str]) -> None:
        self.ev = ev
        self.top = top
        self.symbolic_params = symbolic_params
        self._counter = 0
        self._defs: list[str] = []
        self._functions: dict[int, str] = {}
        self._inner_classes: dict[int, str] = {}
        self._top_domains = self._find_top_domains(top.scope)

    def _fresh(self, prefix: str) -> str:
        self._counter += 1
        return f"__{prefix}_{self._counter}"

    @staticmethod
    def _find_top_domains(scope: Scope) -> set[str]:
        out: set[str] = set()
        for e in scope.components():
            if getattr(e.tree, "pde_role", "") == "domain":
                out.add(e.name)
        return out

    def emit(self) -> str:
        body = self._emit_class_body(self.top, self.top.scope, is_top=True)
        head = f"model {self.top.type.name}"
        if self.top.type.tree.comment:
            head += f' "{self._escape(self.top.type.tree.comment)}"'
        model_text = "\n".join([head, *body, f"end {self.top.type.name};"])
        return "\n\n".join([*self._defs, model_text])

    # -------------------------------------------------------------------------------- class & component emission

    def _emit_class_body(self, comp: Comp, scope: Scope, *, is_top: bool) -> list[str]:
        lines: list[str] = []
        comp_lines: list[str] = []
        # 1. Components (preserving order: parameters/domains/geometries/fields/subcomponents)
        for e in scope.components():
            c = component(e)
            if c is DISABLED:
                continue
            if isinstance(c, np.ndarray):
                comp_lines.extend(self._emit_array_component(e, c, scope))
            elif c.kind:
                comp_lines.append(self._emit_leaf(e, c, scope))
            elif c.scope is not None and c.scope.kind() == "record":
                continue  # record parameters are folded directly at reference sites
            else:
                comp_lines.append(self._emit_structured(e, c))
        lines.extend(comp_lines)

        # 2. Coordinate systems
        for coord in scope.coordinates:
            names = ", ".join(coord.names)
            expr = self._expr(coord.expr, scope, set())
            lines.append(f"  coordinates ({names}) = {expr};")

        # 3. Sections from all inherited scopes (bases first, matching Modelica semantics)
        for base in scope.classes_inherited():
            for kind, initial, items in base.tree.sections:
                header = f"initial {kind}" if initial else kind
                emitted: list[str] = []
                for st in items:
                    emitted.extend(self._emit_items(st, base, scope, kind, set()))
                if emitted:
                    lines.append(header)
                    lines.extend(f"  {x};" for x in emitted)

        # 4. Preserve __pdae and experiment annotations on the class
        for base in scope.classes_inherited():
            if base.tree.annotation is not None:
                text = self._annotation_text(base.tree.annotation)
                if text and ("__pdae" in text or (is_top and "experiment" in text)):
                    lines.append(f"  {text};")

        return lines

    def _emit_structured(self, e: Elem, c: Comp) -> str:
        prefix = ""
        if getattr(e.first, "inner", False):
            prefix += "inner "
        if getattr(e.first, "outer", False):
            prefix += "outer "
        if getattr(e.first, "outer", False) and not getattr(e.first, "inner", False) and id(c) in self._inner_classes:
            return f"  {prefix}{self._inner_classes[id(c)]} {e.name};"
        cls_kind = "connector" if c.is_connector else "model"
        cls_name = self._fresh("C" if cls_kind == "connector" else "M")
        if getattr(e.first, "inner", False):
            self._inner_classes[id(c)] = cls_name
        body = self._emit_class_body(c, c.scope, is_top=False)
        self._defs.append("\n".join([f"{cls_kind} {cls_name}", *body, f"end {cls_name};"]))
        return f"  {prefix}{cls_name} {e.name};"

    def _emit_array_component(self, e: Elem, arr: np.ndarray, scope: Scope) -> list[str]:
        # Array of structured components: emit homogeneous or per-element wrapper if needed
        first = arr.flat[0] if arr.size else None
        if isinstance(first, Comp) and not first.kind:
            # Check if every element has identical class body; emit concrete class for the array
            bodies = [self._emit_class_body(item, item.scope, is_top=False) for item in arr.flat]
            if len(set(map(tuple, bodies))) == 1:
                cls_kind = "connector" if first.is_connector else "model"
                cls_name = self._fresh("C" if cls_kind == "connector" else "M")
                self._defs.append("\n".join([f"{cls_kind} {cls_name}", *bodies[0], f"end {cls_name};"]))
                dims = ", ".join(str(d) for d in arr.shape)
                return [f"  {cls_name} {e.name}[{dims}];"]
            # Heterogeneous redeclarations across array elements are rare; emit indexed components
            raise ModelError(f"Heterogeneous component array {e.name!r} in PDE model is not yet supported.")
        return []

    def _emit_leaf(self, e: Elem, c: Comp, scope: Scope) -> str:
        # 1. STEP geometry domain
        if c.kind == "G":
            expr_src = self._geometry_rhs(c, scope)
            return f"  domain geometry {e.name} = {expr_src};"

        # 1b. OpenModelica 1D line-segment domain
        if c.kind == "D":
            attrs = [
                f"{key} = {self._mod_expr(c.attributes[key])}"
                for key in ("L", "N", "x0", "start", "end", "center", "order")
                if key in c.attributes
            ]
            mod_str = f"({', '.join(attrs)})" if attrs else ""
            prefix = f"{c.variability} " if c.variability else ""
            return f"  {prefix}DomainLineSegment1D {e.name}{mod_str};"

        # 2. Coordinate domain
        if c.pde_role == "domain":
            attrs = []
            for key in ("start", "end", "center", "order"):
                if key in c.attributes:
                    attrs.append(f"{key} = {self._mod_expr(c.attributes[key])}")
            mod_str = f"({', '.join(attrs)})" if attrs else ""
            return f"  domain Real {e.name}{mod_str};"

        # 3. Eigenvalue
        if c.pde_role == "eigenvalue":
            return f"  eigenvalue Real {e.name};"

        # 4. Field declaration
        if c.pde_role == "field":
            dims = self._dims_str(c)
            args = [self._expr(a, e.up, set()) for a in (c.domain_args or ())]
            for key in ("domain", "start", "fixed"):
                if key in c.attributes:
                    args.append(f"{key} = {self._mod_expr(c.attributes[key])}")
            arg_str = f"({', '.join(args)})" if args else ""
            bind = ""
            if c.mod is not None and c.mod.source not in (None, BREAK):
                bind = f" = {self._mod_expr(c.mod)}"
            return f"  field Real {e.name}{dims}{arg_str}{bind};"

        # 5. Parameter or constant (evaluated through full Modelica 3.7 Evaluator!)
        if c.variability in ("parameter", "constant"):
            type_name = {"R": "Real", "I": "Integer", "B": "Boolean", "S": "String", "E": "Integer"}.get(c.kind, "Real")
            dims = self._dims_str(c)
            if c.name in self.symbolic_params or e.name in self.symbolic_params:
                val = self._mod_expr(c.mod) if c.mod is not None and c.mod.source not in (None, BREAK) else "1"
                return f"  {c.variability} {type_name} {e.name}{dims} = {val};"
            val_text = self._eval_constant_text(c)
            return f"  {c.variability} {type_name} {e.name}{dims} = {val_text};"

        # 6. Regular Real/Integer/Boolean unknown (including connector variables)
        prefixes = [p for p in (c.flow, c.variability, c.causality) if p]
        type_name = {"R": "Real", "I": "Integer", "B": "Boolean", "E": "Integer"}.get(c.kind, "Real")
        dims = self._dims_str(c)
        attrs = []
        for key in ("start", "fixed"):
            if key in c.attributes:
                attrs.append(f"{key} = {self._mod_expr(c.attributes[key])}")
        attr_str = f"({', '.join(attrs)})" if attrs else ""
        bind = ""
        if c.mod is not None and c.mod.source not in (None, BREAK):
            bind = f" = {self._mod_expr(c.mod)}"
        prefix_str = " ".join(prefixes) + (" " if prefixes else "")
        return f"  {prefix_str}{type_name} {e.name}{dims}{attr_str}{bind};"

    def _dims_str(self, c: Comp) -> str:
        if c.dims is None and c.constraints:
            dims = self.ev.dims(c.constraints, c)
            c.dims = dims
        if c.dims:
            return "[" + ", ".join(str(d) for d in c.dims) + "]"
        return ""

    def _eval_constant_text(self, c: Comp) -> str:
        try:
            v = self.ev.comp_value(c)
            return self._literal(v)
        except (ModelError, Opaque, ArithmeticError):
            if c.mod is not None and c.mod.source not in (None, BREAK):
                return self._mod_expr(c.mod)
            return "0"

    def _geometry_rhs(self, c: Comp, scope: Scope) -> str:
        if c.mod is None or c.mod.source is None or c.mod.source is BREAK:
            raise ModelError(f"Geometry domain {c.name!r} must be bound to transclude(...).")
        src = c.mod.source
        return self._expr(src.tree, getattr(src, "scope", scope), set())

    def _mod_expr(self, m: Any) -> str:
        src = m.source
        if hasattr(src, "value") and not hasattr(src, "tree"):
            return self._literal(src.value)
        if hasattr(src, "tree"):
            # Try constant evaluation first when there are no symbolic domains/fields involved
            try:
                v = src.get()
                if isinstance(v, (int, float, bool, Literal, np.ndarray)):
                    return self._literal(v)
            except (ModelError, Opaque, ArithmeticError, TypeError):
                pass
            return self._expr(src.tree, src.scope, set())
        return "0"

    def _literal(self, v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, Literal):
            return str(v.index)
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            return repr(float(v))
        if isinstance(v, str):
            return f'"{self._escape(v)}"'
        if isinstance(v, np.ndarray):
            return "{" + ", ".join(self._literal(x) for x in v) + "}"
        return str(v)

    @staticmethod
    def _escape(text: str) -> str:
        return text.replace("\\", "\\\\").replace('"', '\\"')

    @staticmethod
    def _annotation_text(ann: Any) -> str:
        tokens = ann.tokens
        start = ann.start
        pos, depth = start, 0
        while pos < len(tokens.kinds):
            k = tokens.kinds[pos]
            depth += (k == "(") - (k == ")")
            pos += 1
            if not depth:
                break
        begin_off = tokens.places[start]
        end_off = tokens.places[pos - 1] + len(tokens.values[pos - 1])
        return "annotation" + tokens.text[begin_off:end_off]

    # -------------------------------------------------------------------------------- statements & equations

    def _is_cut(self, node: s.Connect, base: Scope, owner: Scope) -> bool:
        """Whether a connect(...) was removed by `extends Base(break connect(...))` or targets a DISABLED component."""
        names = {s.show(node.left), s.show(node.right)}
        for sc in (base, owner):
            if sc.without and ({node.left.parts[0][0], node.right.parts[0][0]} & sc.without):
                return True
            if any({s.show(x.left), s.show(x.right)} == names for x in sc.cut):
                return True
        for side in (node.left, node.right):
            head = side.parts[0][0]
            el = owner.local(head) or base.local(head)
            if el is not None and component(el) is DISABLED:
                return True
        return False

    def _emit_items(
        self, node: s.Tree, scope: Scope, owner: Scope, section_kind: str, locals_: set[str]
    ) -> list[str]:
        if isinstance(node, s.Connect):
            if self._is_cut(node, scope, owner):
                return []
            return [f"connect({s.show(node.left)}, {s.show(node.right)})"]
        if isinstance(node, s.IfBlock) and not locals_:
            # Evaluate compile-time / parameter-conditional if-equations (supports enum, conditional connect, BCs)
            taken: list[s.Tree] | None = None
            all_static = True
            for cond, body in node.branches:
                if cond is None:
                    taken = body
                    break
                try:
                    val = self.ev.ev(cond, Env(owner, frame=Frame()))
                except (ModelError, Opaque, ArithmeticError, TypeError):
                    all_static = False
                    break
                if not isinstance(val, (bool, np.bool_, int, np.integer)):
                    all_static = False
                    break
                if bool(val):
                    taken = body
                    break
            if all_static:
                if taken is None:
                    return []
                out: list[str] = []
                for sub in taken:
                    out.extend(self._emit_items(sub, scope, owner, section_kind, locals_))
                return out
        item = self._item(node, scope, section_kind, locals_)
        return [item] if item else []

    def _item(self, node: s.Tree, scope: Scope, section_kind: str, locals_: set[str]) -> str:
        if isinstance(node, s.Placed):
            prefix = self._places(node.places, scope, locals_)
            return f"{prefix}: {self._item(node.body, scope, section_kind, locals_)}"
        if isinstance(node, s.Indomain):
            inner = self._item(node.body, scope, section_kind, locals_)
            sel = f".{node.selector}" if node.selector else ""
            return f"{inner} indomain {node.domain}{sel}"
        if isinstance(node, s.Equal):
            return f"{self._expr(node.left, scope, locals_)} = {self._expr(node.right, scope, locals_)}"
        if isinstance(node, s.Assign):
            return f"{self._expr(node.left, scope, locals_)} := {self._expr(node.right, scope, locals_)}"
        if isinstance(node, s.Connect):
            return f"connect({s.show(node.left)}, {s.show(node.right)})"
        if isinstance(node, s.Do):
            return self._expr(node.call, scope, locals_)
        if isinstance(node, s.Jump):
            return node.word
        if isinstance(node, s.For):
            inner_locals = locals_ | {n for n, _ in node.loops}
            head = ", ".join(f"{n} in {self._expr(r, scope, locals_)}" if r is not None else n for n, r in node.loops)
            body = " ".join(f"{self._item(x, scope, section_kind, inner_locals)};" for x in node.body)
            return f"for {head} loop {body} end for"
        if isinstance(node, s.While):
            cond = self._expr(node.test, scope, locals_)
            body = " ".join(f"{self._item(x, scope, section_kind, locals_)};" for x in node.body)
            return f"while {cond} loop {body} end while"
        if isinstance(node, s.IfBlock):
            parts = []
            for k, (cond, body) in enumerate(node.branches):
                b = " ".join(f"{self._item(x, scope, section_kind, locals_)};" for x in body)
                if cond is None:
                    parts.append(f"else {b}")
                else:
                    kw = "elseif" if k else "if"
                    parts.append(f"{kw} {self._expr(cond, scope, locals_)} then {b}")
            return " ".join(parts) + " end if"
        if isinstance(node, s.When):
            parts = []
            for k, (cond, body) in enumerate(node.branches):
                kw = "elsewhen" if k else "when"
                b = " ".join(f"{self._item(x, scope, section_kind, locals_)};" for x in body)
                parts.append(f"{kw} {self._expr(cond, scope, locals_)} then {b}")
            return " ".join(parts) + " end when"
        return s.show(node)

    def _places(self, places: list[tuple[str, Any]], scope: Scope, locals_: set[str]) -> str:
        out = []
        for kind, payload in places:
            if kind == "at":
                inner = ", ".join(f"{k} = {self._expr(v, scope, locals_)}" for k, v in payload)
                out.append(f"at({inner})")
            else:
                geom, sel = payload
                out.append(f"on({geom})" if sel == "boundary" else f"on({geom}.{sel})")
        return ", ".join(out)

    # -------------------------------------------------------------------------------- expressions

    def _expr(self, e: Any, scope: Scope, locals_: set[str]) -> str:
        if e is None:
            return ""
        if isinstance(e, s.Num):
            return repr(e.value)
        if isinstance(e, s.Str):
            return f'"{self._escape(e.value)}"'
        if isinstance(e, s.Bool):
            return "true" if e.value else "false"
        if isinstance(e, s.Colon):
            return ":"
        if isinstance(e, s.End):
            return "end"
        if isinstance(e, s.Unary):
            arg = self._group(e.arg, scope, locals_)
            return f"not {arg}" if e.op == "not" else f"{e.op}{arg}"
        if isinstance(e, s.Binary):
            first, steps = s.operations(e)
            text = self._group(first, scope, locals_)
            for k, step in enumerate(steps):
                if k and not any({steps[k - 1].op, step.op} <= same for same in _FROM_THE_LEFT):
                    text = f"({text})"
                text = f"{text} {step.op} {self._group(step.right, scope, locals_)}"
            return text
        if isinstance(e, s.If):
            br = " elseif ".join(
                f"{self._expr(c, scope, locals_)} then {self._expr(v, scope, locals_)}" for c, v in e.branches
            )
            return f"if {br} else {self._expr(e.other, scope, locals_)}"
        if isinstance(e, s.Array):
            items = ", ".join(self._expr(x, scope, locals_) for x in e.items)
            if e.loops:
                il = locals_ | {n for n, _ in e.loops}
                items = ", ".join(self._expr(x, scope, il) for x in e.items)
                loops = " for " + ", ".join(f"{n} in {self._expr(r, scope, locals_)}" for n, r in e.loops)
                return f"{{{items}{loops}}}"
            return f"{{{items}}}"
        if isinstance(e, s.Matrix):
            return "[" + "; ".join(", ".join(self._expr(x, scope, locals_) for x in row) for row in e.rows) + "]"
        if isinstance(e, s.Range):
            parts = [self._group(x, scope, locals_) for x in (e.start, e.step, e.stop) if x is not None]
            return ":".join(parts)
        if isinstance(e, s.Tuple):
            return "(" + ", ".join(self._expr(x, scope, locals_) for x in e.items) + ")"
        if isinstance(e, s.Index):
            subs = ", ".join(self._expr(x, scope, locals_) for x in e.subs)
            return f"({self._expr(e.base, scope, locals_)})[{subs}]"
        if isinstance(e, s.Member):
            return f"({self._expr(e.base, scope, locals_)}).{e.name}"
        if isinstance(e, s.Call):
            return self._call(e, scope, locals_)
        if isinstance(e, s.Ref):
            return self._ref(e, scope, locals_)
        return s.show(e)

    def _group(self, e: Any, scope: Scope, locals_: set[str]) -> str:
        text = self._expr(e, scope, locals_)
        return f"({text})" if isinstance(e, (s.Binary, s.If, s.Range, s.Unary)) else text

    def _call(self, e: s.Call, scope: Scope, locals_: set[str]) -> str:
        if isinstance(e.name, s.Call):
            callee = self._call(e.name, scope, locals_)
        else:
            raw = s.dotted(e.name)
            if raw == "transclude":
                return self._transclude_call(e, scope, locals_)
            if raw in _PDE_BUILTINS or (raw.startswith("Modelica.Math.") and raw.split(".")[-1] in _PDE_BUILTINS):
                callee = raw.split(".")[-1] if raw.startswith("Modelica.Math.") else raw
            else:
                callee = self._resolve_callee(e.name, scope, locals_)
        args = [self._expr(a, scope, locals_) for a in e.args]
        named = [f"{k} = {self._expr(v, scope, locals_)}" for k, v in e.named]
        if e.loops:
            il = locals_ | {n for n, _ in e.loops}
            args = [self._expr(a, scope, il) for a in e.args]
            loops = " for " + ", ".join(f"{n} in {self._expr(r, scope, locals_)}" for n, r in e.loops)
            return f"{callee}({', '.join(args)}{loops})"
        return f"{callee}({', '.join([*args, *named])})"

    def _transclude_call(self, e: s.Call, scope: Scope, locals_: set[str]) -> str:
        args = [self._expr(a, scope, locals_) for a in e.args]
        named = []
        for k, v in e.named:
            if k == "params" and isinstance(v, list):
                binds = ", ".join(f"{b.key} = {self._expr(b.value, scope, locals_)}" for b in v)
                named.append(f"params = ({binds})")
            else:
                named.append(f"{k} = {self._expr(v, scope, locals_)}")
        return f"transclude({', '.join([*args, *named])})"

    def _resolve_callee(self, ref: s.Ref, scope: Scope, locals_: set[str]) -> str:
        name = ref.parts[0][0]
        if name in locals_ or scope.local(name) is not None or name in self._top_domains:
            return self._ref(ref, scope, locals_)
        try:
            f = self.ev._function_elem(ref, Env(scope))
        except ModelError:
            return self._ref(ref, scope, locals_)
        if isinstance(f, Elem) and f.is_class and f.tree.kind == "function":
            return self._emit_function(f)
        return self._ref(ref, scope, locals_)

    def _emit_function(self, f: Elem) -> str:
        if id(f.tree) in self._functions:
            return self._functions[id(f.tree)]
        fname = self._fresh(f.name)
        self._functions[id(f.tree)] = fname
        fscope = f.static()
        fscope.open()
        local_names = {e.name for e in fscope.components()}
        lines = [f"function {fname}"]
        for e in fscope.components():
            t = e.tree
            if not isinstance(t, s.Component):
                continue
            role = f"{t.causality} " if t.causality else ""
            if t.protected:
                lines.append("protected")
            dims = ""
            if t.subs:
                dims = "[" + ", ".join(self._expr(x, fscope, local_names) for x in t.subs) + "]"
            bind = ""
            if t.mod is not None and t.mod.value is not None:
                bind = f" = {self._expr(t.mod.value, fscope, local_names)}"
            type_name = "Real"
            try:
                cls = e.up.find_class(t.type)
                simple = cls.simple()
                if simple:
                    type_name = {"R": "Real", "I": "Integer", "B": "Boolean"}.get(simple[0], "Real")
            except ModelError:
                pass
            lines.append(f"  {role}{type_name} {e.name}{dims}{bind};")
        for base in fscope.classes_inherited():
            for kind, _, body in base.tree.sections:
                if kind == "algorithm":
                    lines.append("algorithm")
                    for st in body:
                        lines.append(f"  {self._item(st, base, 'algorithm', local_names)};")
        lines.append(f"end {fname};")
        self._defs.append("\n".join(lines))
        return fname

    def _ref(self, e: s.Ref, scope: Scope, locals_: set[str]) -> str:
        head = e.parts[0][0]
        if not e.root and (head in locals_ or head in _PDE_BUILTINS):
            return self._format_ref(e, scope, locals_)
        # Local component/variable in this scope (or top-level domain)
        local_el = None if e.root else scope.local(head)
        if local_el is not None:
            # Fold record parameter field references (e.g. mat.k) directly to their evaluated constant values
            if len(e.parts) > 1 and head not in self.symbolic_params:
                c = component(local_el)
                if isinstance(c, Comp) and not c.kind and c.scope is not None and c.scope.kind() == "record":
                    try:
                        val = self.ev.ev(e, Env(scope, frame=Frame()))
                        if isinstance(val, (int, float, bool, Literal, np.ndarray)):
                            return self._literal(val)
                    except (ModelError, Opaque, ArithmeticError, TypeError):
                        pass
            return self._format_ref(e, scope, locals_)
        if not e.root and head in self._top_domains:
            return self._format_ref(e, scope, locals_)
        # Otherwise it comes from an import, outer package, enum, or MSL constant (e.g. Modelica.Constants.pi, Materials.k)
        try:
            val = self.ev.ev(e, Env(scope, frame=Frame()))
            if isinstance(val, (int, float, bool, Literal, np.ndarray)):
                return self._literal(val)
        except (ModelError, Opaque, ArithmeticError, TypeError):
            pass
        return self._format_ref(e, scope, locals_)

    def _format_ref(self, e: s.Ref, scope: Scope, locals_: set[str]) -> str:
        parts = []
        for n, subs in e.parts:
            if subs is not None:
                s_text = ", ".join(self._expr(x, scope, locals_) for x in subs)
                parts.append(f"{n}[{s_text}]")
            else:
                parts.append(n)
        return ("." if e.root else "") + ".".join(parts)


__all__ = ["class_has_pde", "elaborate_pde", "needs_unified_elaboration", "scope_has_pde", "source_has_pde"]
