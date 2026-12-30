"""Parser for PDE-Modelica models with native STEP transclusion.

Components, inheritance, connections, algorithms and functions are resolved while reading: the result is a flat list
of variables, equations and events, in which the variable `v` of component `r1` is called `r1.v`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from itertools import product
import math
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
from sympy.core.function import AppliedUndef

from .algorithms import AlgorithmReader, Assign, Place, as_number, is_truth, place_at
from .arrays import ArrayReader, UndeclaredName, equation_pairs
from .ast_nodes import (
    DomainDecl,
    EquationSpec,
    FieldDecl,
    GeometryDecl,
    ManifoldRef,
    ModelSpec,
    NormalDerivative,
    ParameterDecl,
    Sample,
)
from .classes import ClassDef, Modifier, Scope, ScopedExpr, merged, modifiers, scan_classes
from .definitions import insert, usable
from .expressions import (
    CONSTANTS,
    ArrayExpr,
    BinExpr,
    CallExpr,
    ExpressionLowering,
    ExpressionParser,
    IdentExpr,
    IndexExpr,
    MemberExpr,
    NumExpr,
    ParseError,
    StrExpr,
    Token,
    TupleExpr,
    parse_expression,
    readable,
    strip_modelica_prefix,
    unquote,
)
from .geometry import load_step_geometry
from .jets import JetSpace, NotApplicable
from .systems import KNOWN, CoordinateSystem, cartesian, cleared, seams, without_normals

__all__ = ["PDEModelicaParser", "ParseError", "parse_modelica_file", "parse_modelica_source"]

INTEGRAL = sp.Function("integral")  # stands in a condition until `_mean` replaces it
_QUALIFIERS = {
    "parameter",
    "constant",
    "domain",
    "geometry",
    "field",
    "input",
    "output",
    "eigenvalue",
    "final",
    "discrete",
    "flow",
    "inner",
    "outer",
    "replaceable",
}
_IGNORED_ATTRIBUTES = {"unit", "displayUnit", "quantity", "min", "max", "nominal", "stateSelect"}
_UNSUPPORTED = {
    "stream": "stream connectors",
    "redeclare": "redeclarations",
    "constrainedby": "redeclarations",
    "external": "external functions",
}
_ELEMENTARY = {"Real": "", "Integer": "", "Boolean": "Boolean"}
def _expressions(given: Mapping[str, Any] | None) -> dict[str, sp.Expr]:
    """Accept numbers, SymPy expressions and text such as "R" or "2*pi"."""
    return {
        k: parse_expression(v, allow_free=True) if isinstance(v, str) else sp.sympify(v) for k, v in (given or {}).items()
    }


class PDEModelicaParser(AlgorithmReader, ArrayReader, ExpressionParser, ExpressionLowering):
    """Parses PDE-Modelica source (including STEP transclusion) into a `ModelSpec`."""

    def __init__(
        self,
        source: str,
        base_dir: Path | None = None,
        step_param_overrides: Mapping[str, sp.Expr | float | str] | None = None,
        param_overrides: Mapping[str, sp.Expr | float | str] | None = None,
        symbolic_params: Iterable[str] = (),
        model_name: str | None = None,
    ) -> None:
        super().__init__(source)
        self.base_dir = base_dir or Path.cwd()
        self.step_param_overrides = _expressions(step_param_overrides)
        self.param_overrides = _expressions(param_overrides)
        self.symbolic_params = set(symbolic_params)
        self.model = ModelSpec(name="")
        self._loop_vars: dict[str, sp.Integer] = {}
        self._arrays: dict[str, tuple[int, ...]] = {}
        self._bindings: list[tuple[str, Any, int]] = []
        self._defined: dict[str, tuple[FieldDecl, sp.Expr]] = {}  # fields that are names for expressions
        self._implicit_time = False
        self._segments: dict[str, str] = {}  # PDEModelica domains and their coordinates
        self._skipping = False
        self._undecided = False  # inside an if-equation whose condition depends on the unknowns
        self.model_name = model_name
        self.scope = Scope()
        self._reading: list[ClassDef] = []
        self._mods: dict[str, Modifier] = {}
        self._seen: set[str] = set()  # names declared by the class being read
        self._sections: list[tuple[int, int, Scope]] = []
        self._components: dict[str, ClassDef] = {}
        self._aliases: dict[str, str] = {}  # outer elements and what they refer to
        self._inner: dict[str, None] = {}
        self._flows: dict[str, None] = {}
        self._booleans: dict[str, None] = {}
        self._system: CoordinateSystem | None = None
        self._system_text: tuple[tuple[str, ...], Any, int] | None = None  # names, map and line, before it is needed
        self._as_is = False  # an expression to evaluate, not an equation
        self._box: tuple[Any, Any] | None = None  # a STEP part that is a box in these coordinates, and its faces
        self._connections: list[tuple[str, str, str, int]] = []
        # State of a running algorithm, see AlgorithmReader.
        self._assigned: dict[Any, Any] = {}
        self._held: dict[str, int] = {}  # variables that change only in when clauses
        self._in_when = self._in_event = self._raw_booleans = False
        self._steps = self._depth = self._groups = 0

    # ------------------------------------------------------------------ model structure

    def parse(self) -> ModelSpec:
        self._root, self._class_at = scan_classes(self.tokens)
        main = self._main_class()
        self.model.name = main.name
        self.scope = Scope("", main)
        self._setup_implicit_time(main)
        for cls in self._root.walk():
            if cls.kind == "package" and not cls.short:
                self._instantiate(cls, Scope(f"{cls.path}.", cls), {})
        self._instantiate(main, self.scope, {})
        if self.tokens[main.body].kind == "STRING":
            self.model.metadata["description"] = unquote(self.tokens[main.body].value)
        if self._system_text:
            self.model.metadata["system"] = self.system
        for start, stop, scope in self._sections:
            with self._within(scope):
                self.pos = start
                while self.pos < stop:
                    self._parse_section()
                if self.cur.kind == "EOF":
                    self.expect("IDENT", "end")
        self._close_connections()
        self._finish()
        self._extend_moving_domains()
        self.model.metadata["reader"] = self.quantity
        return self.model

    def _main_class(self) -> ClassDef:
        """The model to solve: the one asked for, or the last complete one."""
        if self.model_name:
            found = self._root.lookup(self.model_name)
            if found is None:
                known = ", ".join(c.path for c in self._root.walk() if c.kind in ("model", "class", "block"))
                raise ParseError(f"No model {self.model_name!r}; the file defines: {known or 'none'}")
            return found
        models = [c for c in self._root.walk() if c.kind in ("model", "class", "block") and not c.partial]
        top = [c for c in models if c.parent is self._root]
        if not models:
            raise ParseError("Expected 'model': the file defines no complete model.")
        return (top or models)[-1]

    def _instantiate(self, cls: ClassDef, scope: Scope, mods: Mapping[str, Modifier]) -> set[str]:
        """Declare everything in a class; its equations follow when all names are known. Returns the names."""
        if len(self._reading) > 40:
            raise ParseError(f"Class {cls.path!r} contains itself.")
        saved = self.pos, self.scope, self._mods, self._seen
        self._reading.append(cls)
        self.scope, self._mods, self._seen, self.pos = scope, dict(mods), set(), cls.body
        try:
            if cls.short:
                self._parse_short_class(cls)
            else:
                self.match("STRING")
                self._parse_declarations(cls.end)
                if self.pos < cls.end:
                    self._sections.append((self.pos, cls.end, scope))
            return self._seen
        finally:
            self._reading.pop()
            self.pos, self.scope, self._mods, self._seen = saved

    def _parse_short_class(self, cls: ClassDef) -> None:
        """`model Fast = Slow(tau=0.1);`"""
        base, mods, _, _ = self._short_definition(cls)
        if base is None:
            raise ParseError(f"{cls.path!r} is a type, not a model.")
        self._seen |= self._instantiate(base, Scope(self.scope.prefix, base), merged(self._mods, mods))

    def _short_definition(self, cls: ClassDef) -> tuple[ClassDef | None, dict[str, Modifier], set[str], str]:
        """Base class, modifiers, qualifiers and elementary type of `type A = B(...)`."""
        saved, self.pos = self.pos, cls.body
        qualifiers = set()
        while self.cur.value in ("input", "output", "flow"):
            qualifiers.add(self.advance().value)
        name, line = self.parse_dotted_name(), self.cur.line
        if self.at("OP", "["):
            raise ParseError(f"Array types such as {cls.path!r} are not supported (line {line}).")
        mods: dict[str, Modifier] = {}
        if self.match("OP", "("):
            if name == "enumeration":
                raise ParseError(f"Enumerations are not supported (line {line}).")
            mods = modifiers(*self.parse_arguments(), Scope("", cls.parent))
        self.pos = saved
        base = (cls.parent or self._root).lookup(name)
        if base is not None and base is not cls and base.short:
            further, inner, more, kind = self._short_definition(base)
            return further, merged(mods, inner), qualifiers | more, kind
        if base is None or base is cls:
            return None, mods, qualifiers, self._elementary(name, line)
        return base, mods, qualifiers, ""

    @staticmethod
    def _elementary(name: str, line: int) -> str:
        if name not in _ELEMENTARY and not {"SI", "SIunits"} & set(name.split(".")[:-1]):
            raise ParseError(f"Unsupported type {name!r} at line {line}; use Real, an SI unit type or a class of this file.")
        return _ELEMENTARY.get(name, "")

    def quantity(self, text: str) -> EquationSpec:
        """Read an expression in the unknowns, such as "on(Part.face): pder(T, n)", after the model has been parsed."""
        ExpressionParser.__init__(self, f"{text} = 0;")
        self._as_is = True
        found = self._parse_equation("boundary")
        if self.cur.kind != "EOF":
            raise ParseError(f"Unexpected {self.cur.value!r} in {text!r}.")
        if len(found) != 1:
            raise ParseError(f"{text!r} is not a single value.")
        if found[0].whole:
            raise ParseError("integral(...) stands in conditions only; ask for the integral of an expression with --integral.")
        return self._inserted(found[0])

    def _inserted(self, eq: EquationSpec) -> EquationSpec:
        return replace(eq, **{side: insert(getattr(eq, side), self.model, self._defined) for side in ("lhs", "rhs")})

    def _parse_declarations(self, stop: int) -> None:
        """Declarations may refer to later ones, as everywhere in Modelica."""
        waiting: list[tuple[int, UndeclaredName]] = []
        m = self.model
        tables = (m.parameters, m.domains, m.fields, m.geometries, self._arrays, self._segments, self._components,
                  self._aliases, self._inner, self._flows, self._booleans)  # fmt: skip

        def attempt(start: int) -> UndeclaredName | None:
            sizes = [len(d) for d in tables]
            lists = self._bindings, self._sections
            lengths, seen = [len(x) for x in lists], set(self._seen)
            self.pos = start
            try:
                self._parse_declaration()
            except UndeclaredName as exc:
                for table, size in zip(tables, sizes):
                    while len(table) > size:
                        table.popitem()
                for items, length in zip(lists, lengths):
                    del items[length:]
                self._seen = seen
                return exc
            return None

        while self.pos < stop and not self._at_section_start():
            start = self.pos
            if exc := attempt(start):
                waiting.append((start, exc))
                self.pos = start
                while self.pos < stop and not self.match("OP", ";"):
                    self.advance()
        end = self.pos
        while waiting:
            left = [(start, exc) for start, _ in waiting if (exc := attempt(start))]
            if len(left) == len(waiting):
                raise left[0][1]
            waiting = left
        self.pos = end

    def _extend_moving_domains(self) -> None:
        """The coordinates of a moving part range over all of its positions."""
        clocks = {d.symbol: d for d in self.model.domains.values()}
        for g in self.model.geometries.values():
            moving = g.geometry.moving_symbols
            if len(moving) != 1 or not moving <= set(clocks):
                continue
            time = clocks[next(iter(moving))]
            lo, hi = g.geometry.swept_box(time.symbol, time.start, time.end)
            for c, a, b in zip(g.coord_names, lo, hi):
                self.model.domains[c] = replace(self.model.domains[c], start=float(a), end=float(b))

    def _setup_implicit_time(self, main: ClassDef) -> None:
        """Standard Modelica has no declared independent variable; provide `time`."""
        words = {t.value for t in self.tokens if t.kind == "IDENT"}
        if ("domain" in words and "DomainLineSegment1D" not in words) or not words & {"der", "time", "when"}:
            return
        limits = {"StartTime": 0.0, "StopTime": 1.0}
        for i in range(main.body, min(main.end, len(self.tokens) - 3)):
            tok = self.tokens[i]
            if tok.value in limits and self.tokens[i + 1].value == "=":
                sign = -1.0 if self.tokens[i + 2].value == "-" else 1.0
                number = self.tokens[i + 3] if sign < 0 else self.tokens[i + 2]
                if number.kind == "NUMBER":
                    limits[tok.value] = sign * float(number.value)
        start, end = limits["StartTime"], limits["StopTime"]
        if end <= start:
            raise ParseError("annotation(experiment(...)): StopTime must exceed StartTime.")
        self._implicit_time = True
        self.model.domains["time"] = DomainDecl(
            name="time",
            symbol=sp.Symbol("time", real=True),
            start=start,
            end=end,
            center=sp.nsimplify(start, rational=True),
        )

    def _at_section_start(self) -> bool:
        if self.at("IDENT", "equation") or self.at("IDENT", "algorithm"):
            return True
        return self.cur.kind == "IDENT" and (
            self.cur.value in ("boundary", "initial") and self.peek().value in ("equation", "algorithm")
        )

    def _skip_annotation(self) -> bool:
        if not (self.at("IDENT", "annotation") or self.at("IDENT", "import")):
            return False
        while not self.at("OP", ";"):
            if self.cur.kind == "EOF":
                raise ParseError("Unterminated annotation or import.")
            if self.at("IDENT", "__pdae"):
                self._read_own_annotation()
                continue
            self.advance()
        self.advance()
        return True

    def _read_own_annotation(self) -> None:
        """`__pdae(series(x = "Fourier", u(x = "sine")))` or `__pdae(series = "Chebyshev")`: the series that the user chose."""

        def value(name: Token) -> str:
            self.expect("OP", "=")
            if self.cur.kind != "STRING":
                raise ParseError(f"The series for {name.value!r} at line {name.line} must be a text such as \"Fourier\".")
            return unquote(self.advance().value)

        def read(path: str) -> None:
            self.expect("OP", "(")
            while not self.match("OP", ")"):
                name = self.expect("IDENT")
                inner = f"{path}{name.value}"
                if self.at("OP", "("):
                    read(f"{inner}.")
                else:
                    chosen[inner] = value(name)
                if not self.at("OP", ")"):
                    self.expect("OP", ",")

        self.advance()
        chosen: dict[str, str] = {}
        self.expect("OP", "(")
        word = self.expect("IDENT", "series")
        if self.at("OP", "="):
            text = value(word)
            own = [f for f in self.model.fields if f.startswith(self.scope.prefix)]
            chosen.update(dict.fromkeys(own, text) if self.scope.prefix else {"": text})
        else:
            read(self.scope.prefix)
        self.expect("OP", ")")
        self.model.metadata.setdefault("series", {}).update(chosen)

    def _reject_unsupported(self) -> None:
        if self.cur.kind == "IDENT" and self.cur.value in _UNSUPPORTED:
            raise ParseError(
                f"{_UNSUPPORTED[self.cur.value]} are not supported (line {self.cur.line})."
            )

    # --------------------------------------------------------------------- declarations

    def _parse_declaration(self) -> None:
        if self._skip_annotation() or self.match("IDENT", "protected") or self.match("IDENT", "public"):
            return
        if self.pos in self._class_at:
            self.pos = self._class_at[self.pos].after
            return
        if self.at("IDENT", "coordinates") and self.peek().value == "(":
            self._parse_coordinates()
            return
        if self.match("IDENT", "extends"):
            self._parse_extends()
            return
        self._reject_unsupported()

        qualifiers: set[str] = set()
        while self.cur.kind == "IDENT" and self.cur.value in _QUALIFIERS:
            qualifiers.add(self.advance().value)
        if self.match("IDENT", "DomainLineSegment1D"):
            self._declare_segments()
            return
        cls, type_mods, type_dims = self._parse_type(qualifiers)

        while True:
            name_tok = self.expect("IDENT")
            dims = type_dims + self._parse_dims()
            pos_args: list[Any] = []
            kw_args: dict[str, Any] = {}
            while self.match("OP", "("):  # `u(x, t)` and `u(x, t)(start=0)` are both accepted
                more_pos, more_kw = self.parse_arguments()
                self.expect("OP", ")")
                pos_args += more_pos
                kw_args.update(more_kw)
            assigned = self.parse_expr() if self.match("OP", "=") else None
            desc = unquote(self.advance().value) if self.cur.kind == "STRING" else ""
            self._seen.add(name_tok.value)
            if "outer" in qualifiers:
                self._declare_outer(name_tok)
            elif cls is not None:
                if assigned is not None:
                    raise ParseError(f"Component {name_tok.value!r} at line {name_tok.line} cannot be given a value.")
                mods = merged(modifiers(pos_args, kw_args, self.scope), type_mods)
                self._declare_component(name_tok, cls, qualifiers, dims, mods)
            else:
                if type_mods:
                    kw_args = {k: m.value for k, m in type_mods.items()} | kw_args
                self._declare(name_tok, qualifiers, dims, pos_args, kw_args, assigned, desc)
            if not self.match("OP", ","):
                break
        if self.at("IDENT", "annotation"):
            self._skip_annotation()
        else:
            self.expect("OP", ";")

    def _parse_coordinates(self) -> None:
        """`coordinates (x, y) = polar(r, phi);` or, with a map of one's own, `coordinates (x, y) = (r*cos(phi), r*sin(phi));`"""
        line = self.advance().line
        names, given = self._parse_primary(), (self.expect("OP", "="), self.parse_expr())[1]
        if not isinstance(names, TupleExpr) or not all(isinstance(n, IdentExpr) for n in names.items):
            raise ParseError(f"Write coordinates (x, y) = ... or coordinates (x, y, z) = ... at line {line}.")
        if self.scope.prefix or self._system_text:
            raise ParseError(f"Only the model itself can declare coordinates, and only once (line {line}).")
        self._system_text = tuple(n.name for n in names.items), given, line
        self._skip_annotation() or self.expect("OP", ";")

    @property
    def system(self) -> CoordinateSystem:
        """The declared coordinates; without a declaration x, y and z, or those of a part."""
        if self._system is None:
            domains = self.model.domains
            if self._system_text:
                self._system = self._read_system(*self._system_text)
            else:
                part = next(iter(self.model.geometries.values()), None)
                names = part.coord_names if part else tuple(n for n in ("x", "y", "z") if n in domains)
                if not names:
                    raise ParseError("grad, div, curl and laplacian need coordinates x, y, z, or a line such as "
                                     "coordinates (x, y) = polar(r, phi);")  # fmt: skip
                self._system = cartesian(names, domains)
        return self._system

    def _read_system(self, names: tuple[str, ...], given: Any, line: int) -> CoordinateSystem:
        domains, saved = self.model.domains, self._system_text
        part = next(iter(self.model.geometries.values()), None)
        if part and (len(self.model.geometries) > 1 or part.coord_names != names):
            raise ParseError(f"Other coordinates need one part, with the coordinates {', '.join(names)} (line {line}).")
        self._system_text = None  # x is no name of a coordinate in its own definition
        try:
            if isinstance(given, TupleExpr):
                place = [sp.nsimplify(self.lower(e), rational=True) for e in given.items]
                used = set().union(*(e.free_symbols for e in place))
                own = [n for n, d in domains.items() if d.symbol in used]
                kind, hidden = "own map", {}
            elif isinstance(given, CallExpr) and isinstance(given.callee, IdentExpr) and given.callee.name in KNOWN:
                kind = given.callee.name
                size, function, ranges = KNOWN[kind]
                further = function.__code__.co_argcount - size
                if len(given.args) != size + further or not all(isinstance(a, IdentExpr) for a in given.args[:size]):
                    more = " and a length" * further
                    raise ParseError(f"{kind}(...) takes the names of {size} coordinates{more} (line {line}).")
                own = [a.name for a in given.args[:size]]
                if part and not set(own) & (set(domains) - set(names)):  # the part has them all
                    for n in own:
                        domains.setdefault(n, DomainDecl(n, sp.Symbol(n, real=True)))
                hidden = {n: ranges[k] for k, n in enumerate(own) if n not in domains and k in ranges}
                missing = [n for n in own if n not in domains and n not in hidden]
                if missing or len(hidden) == size:
                    raise UndeclaredName(f"{kind}(...) at line {line} needs a domain {(missing or own)[0]!r}.")
                symbols = [domains[n].symbol if n in domains else sp.Symbol(n, real=True) for n in own]
                more = [sp.nsimplify(self.lower(a), rational=True) for a in given.args[size:]]
                place = [sp.sympify(e) for e in function(*symbols, *more)]
            else:
                raise ParseError(f"Unknown coordinates at line {line}; there are {', '.join(KNOWN)}, or a map (..., ...).")
            if len(place) != len(names):
                raise ParseError(f"{len(names)} names for {len(place)} Cartesian coordinates at line {line}.")
        finally:
            self._system_text = saved
        for name, value in zip(names, place):
            if not part and name in domains and value != domains[name].symbol:
                raise ParseError(f"{name!r} is a domain and a Cartesian coordinate with another meaning (line {line}).")
        symbols = tuple(domains[n].symbol if n in domains else sp.Symbol(n, real=True) for n in own)
        ends = [(domains[n].start, domains[n].end) if n in domains else hidden[n] for n in own]
        if part:
            from .systems_step import NATURAL, whole_range

            ends = whole_range(kind, part.geometry) if kind in NATURAL else ends
        lo, hi = zip(*ends) if ends else ((), ())
        system = CoordinateSystem(kind, names, tuple(own), symbols, tuple(place), lo, hi, frozenset(hidden))
        return self._part_as_box(part, system) if part else system

    def _part_as_box(self, part: GeometryDecl, system: CoordinateSystem) -> CoordinateSystem:
        """A STEP part gives the ends of the coordinates and is not needed any more."""
        from .systems_step import as_box

        model, box = self.model, as_box(part.geometry, system)
        self._box, system = (part, box), box.system
        model.metadata["part"] = part
        for n in system.cartesian:
            if n not in system.names:
                model.domains.pop(n, None)
        for n, lo, hi in zip(system.names, system.lo, system.hi):
            if n not in system.hidden:
                middle = sp.Integer(0) if lo <= 0 <= hi else sp.nsimplify(0.5 * (lo + hi), rational=True)
                model.domains[n] = replace(model.domains[n], start=lo, end=hi, center=middle)
        own = tuple(n for n in system.names if n not in system.hidden)
        for name, f in model.fields.items():
            if f.geometry == part.name:
                rest = [n for n in f.domain_args if n not in part.coord_names]
                model.fields[name] = replace(f, domain_args=(*own, *rest), geometry=None)
        model.geometries.clear()
        return system

    def _operator(self, name: str, args: list[Any]) -> Any:
        """grad, div, curl and laplacian of a value or an array, in the coordinates of the model."""
        if len(args) != 1:
            raise ParseError(f"{name}(...) takes one argument.")
        given, system = self._evaluate(args[0]), self.system
        size = len(system.names)
        plain = _as_list(given)
        rank = 0 if not isinstance(plain, list) else 2 if isinstance(plain[0], list) else 1
        if rank and (len(plain) != size or rank == 2 and any(len(r) != size for r in plain)):
            raise ParseError(f"{name}(...) needs arrays of size {size}, one element for each of {', '.join(system.names)}.")
        self._note_directions(plain, ())
        allowed = {"grad": (0, 1), "div": (1, 2), "curl": (1,), "laplacian": (0, 1)}[name]
        if rank not in allowed:
            words = ("a single value", "an array", "a matrix")
            raise ParseError(f"{name}(...) takes {' or '.join(words[r] for r in allowed)}, not {words[rank]}.")
        if name == "grad":
            out = system.vector_gradient(plain) if rank else system.gradient(plain)
        elif name == "div":
            out = system.tensor_divergence(plain) if rank == 2 else system.divergence(plain)
        elif name == "curl":
            out = system.curl(plain)
        else:
            out = system.tensor_divergence(system.vector_gradient(plain)) if rank else system.laplacian(plain)
        return _as_array(out)

    def _note_directions(self, value: Any, index: tuple[int, ...]) -> None:
        """Which unknowns are components of vectors; they change their sign where the direction turns around."""
        if isinstance(value, list):
            for k, item in enumerate(value):
                self._note_directions(item, (*index, k))
        elif isinstance(value, sp.core.function.AppliedUndef) and value.func.__name__ in self.model.fields:
            self.model.metadata.setdefault("directions", {})[value.func.__name__] = index

    def _parse_extends(self) -> None:
        line, name = self.cur.line, self.parse_dotted_name()
        base = self.scope.cls.lookup(name) if self.scope.cls else None
        if base is None or base is self.scope.cls:
            raise ParseError(f"Unknown base class {name!r} at line {line}.")
        given: dict[str, Modifier] = {}
        if self.match("OP", "("):
            given = modifiers(*self.parse_arguments(), self.scope)
            self.expect("OP", ")")
        names = self._instantiate(base, Scope(self.scope.prefix, base), merged(self._mods, given))
        self._check_modifiers(given, names, name, line)
        self._seen |= names
        self._skip_annotation() or self.expect("OP", ";")

    @staticmethod
    def _check_modifiers(mods: Mapping[str, Modifier], names: set[str], label: str, line: int) -> None:
        unknown = sorted(set(mods) - names)
        if unknown:
            raise ParseError(f"{label!r} at line {line} has no element {unknown[0]!r}.")

    def _declare_outer(self, tok: Token) -> None:
        """`outer World world;` is another name for the nearest `inner` one further out."""
        prefix = self.scope.prefix
        while prefix:
            above = prefix[:-1].rpartition(".")[0]
            prefix = f"{above}." if above else ""
            if prefix + tok.value in self._inner:
                self._aliases[self.scope.prefix + tok.value] = prefix + tok.value
                return
        raise UndeclaredName(f"No inner element for 'outer {tok.value}' at line {tok.line}.")

    def _declare_component(
        self, tok: Token, cls: ClassDef, qualifiers: set[str], dims: tuple[int, ...], mods: dict[str, Modifier]
    ) -> None:
        full = self._new_name(tok)
        if cls.kind in ("function", "package"):
            raise ParseError(f"{cls.path!r} is a {cls.kind}, not the class of a component (line {tok.line}).")
        if cls.partial:
            raise ParseError(f"{cls.path!r} is partial: extend it instead (component {tok.value!r}, line {tok.line}).")
        if "inner" in qualifiers:
            self._inner[full] = None
        if tok.value in self._mods:
            mods = merged(self._mods[tok.value].inner, mods)
        if dims:
            self._arrays[full] = dims
        self._components[full] = cls
        for idx in product(*(range(1, d + 1) for d in dims)):
            element = f"{full}[{','.join(map(str, idx))}]" if idx else full
            if idx:
                self._components[element] = cls
            chosen = self._pick_modifiers(mods, idx, tok.value) if idx else mods
            names = self._instantiate(cls, Scope(f"{element}.", cls), chosen)
            self._check_modifiers(mods, names, cls.path, tok.line)

    def _pick_modifiers(self, mods: Mapping[str, Modifier], idx: tuple[int, ...], name: str) -> dict[str, Modifier]:
        """The modifiers of one element of an array of components."""
        return {
            k: Modifier(_pick_element(self._expand(m.value), idx, name), self._pick_modifiers(m.inner, idx, name))
            for k, m in mods.items()
        }

    def _new_name(self, tok: Token) -> str:
        full = self.scope.prefix + tok.value
        taken = (self.model.parameters, self.model.domains, self.model.fields, self.model.geometries)
        if any(full in group for group in (*taken, self._arrays, self._components)):
            raise ParseError(f"{full!r} is declared twice (line {tok.line}).")
        return full

    def _declare_segments(self) -> None:
        """`DomainLineSegment1D omega(x0 = 0, L = 1, N = 100);` of OpenModelica's PDEModelica; N has no meaning here."""
        while True:
            tok = self.expect("IDENT")
            kw: dict[str, Any] = {}
            if self.match("OP", "("):
                _, kw = self.parse_arguments()
                self.expect("OP", ")")
            self._check_attributes(tok.value, tok, kw, {"x0", "L", "N"})
            if self._segments:
                raise ParseError(f"Only one DomainLineSegment1D per model is supported (line {tok.line}).")
            limits = {"start": kw.get("x0", NumExpr("0"))}
            limits["end"] = BinExpr("+", limits["start"], kw.get("L", NumExpr("1")))
            others = dict(self.model.domains)
            self.model.domains.clear()
            self._declare_domain("x", tok, limits, unquote(self.advance().value) if self.cur.kind == "STRING" else "")
            self.model.domains.update(others)
            self._segments[tok.value] = "x"
            if not self.match("OP", ","):
                break
        self.expect("OP", ";")

    def _parse_type(self, qualifiers: set[str]) -> tuple[ClassDef | None, dict[str, Modifier], tuple[int, ...]]:
        """An optional type name (`Real`, `Modelica.Units.SI.Mass`, `Real[3]`) or a class of this file."""
        start = self.pos
        if self.cur.kind != "IDENT":
            return None, {}, ()
        line, type_name = self.cur.line, self.parse_dotted_name()
        cls = self.scope.cls.lookup(type_name) if self.scope.cls else None
        dims = self._parse_dims() if cls or type_name in _ELEMENTARY or "." in type_name or self._typed_array() else ()
        if self.cur.kind != "IDENT":  # that was the variable name itself
            self.pos = start
            return None, {}, ()
        mods: dict[str, Modifier] = {}
        if cls is not None and cls.short:
            cls, mods, more, kind = self._short_definition(cls)
            qualifiers |= more
        elif cls is None:
            kind = self._elementary(type_name, line)
        if cls is None and kind:
            qualifiers.add(kind)
        return cls, mods, dims

    def _typed_array(self) -> bool:
        """At the brackets of `Voltage[3] v`, not of `v[3];`"""
        k = self.pos
        while self.tokens[k].value != "]" and self.tokens[k].kind != "EOF":
            k += 1
        return self.at("OP", "[") and k + 1 < len(self.tokens) and self.tokens[k + 1].kind == "IDENT"

    def _parse_dims(self) -> tuple[int, ...]:
        if not self.match("OP", "["):
            return ()
        dims = [self._lower_int(self.parse_expr(), "Array size")]
        while self.match("OP", ","):
            dims.append(self._lower_int(self.parse_expr(), "Array size"))
        self.expect("OP", "]")
        if min(dims) < 1:
            raise ParseError(f"Array sizes must be positive (line {self.cur.line}).")
        return tuple(dims)

    def _declare(
        self,
        tok: Token,
        qualifiers: set[str],
        dims: tuple[int, ...],
        pos_args: list[Any],
        kw_args: dict[str, Any],
        assigned: Any,
        desc: str,
    ) -> None:
        name = self._new_name(tok)
        if tok.value in self._mods:  # what the user of this class wants
            given = self._mods[tok.value]
            assigned = given.value if given.value is not None else assigned
            kw_args = kw_args | {k: m.value for k, m in given.inner.items()}
        if "inner" in qualifiers:
            self._inner[name] = None
        if not dims:
            self._declare_one(name, tok, qualifiers, pos_args, kw_args, assigned, desc)
            return
        if "domain" in qualifiers or "geometry" in qualifiers:
            raise ParseError(f"A domain cannot be an array (line {tok.line}).")
        self._arrays[name] = dims
        kw_args = {k: self._expand(v) for k, v in kw_args.items()}
        assigned = self._expand(assigned)
        for idx in product(*(range(1, d + 1) for d in dims)):
            pick = {k: _pick_element(v, idx, name) for k, v in kw_args.items()}
            element = f"{name}[{','.join(map(str, idx))}]"
            self._declare_one(
                element, tok, qualifiers, pos_args, pick, _pick_element(assigned, idx, name), desc
            )

    def _declare_one(
        self,
        name: str,
        tok: Token,
        qualifiers: set[str],
        pos_args: list[Any],
        kw_args: dict[str, Any],
        assigned: Any,
        desc: str,
    ) -> None:
        if self.scope.cls is not None and self.scope.cls.kind == "package" and not qualifiers & {"parameter", "constant"}:
            raise ParseError(f"A package can only hold classes and constants, not {name!r} (line {tok.line}).")
        for word, names in (("flow", self._flows), ("Boolean", self._booleans)):
            if word in qualifiers:
                names[name] = None
        if qualifiers & {"parameter", "constant"}:
            self._declare_parameter(name, tok, kw_args, assigned, desc)
        elif "geometry" in qualifiers or (
            isinstance(assigned, CallExpr)
            and isinstance(assigned.callee, IdentExpr)
            and assigned.callee.name == "transclude"
        ):
            self._declare_geometry(name, assigned, desc, tok)
        elif "domain" in qualifiers:
            self._declare_domain(name, tok, kw_args, desc)
        else:
            self._declare_field(name, tok, qualifiers, pos_args, kw_args, assigned, desc)

    def _declare_parameter(
        self, name: str, tok: Token, kw_args: dict[str, Any], assigned: Any, desc: str
    ) -> None:
        self._check_attributes(name, tok, kw_args, {"start", "fixed"} | _IGNORED_ATTRIBUTES)
        if name in self.param_overrides:
            value = sp.sympify(self.param_overrides[name])
        elif assigned is not None:
            value = sp.sympify(self.lower(self._expand(assigned)))
        elif "start" in kw_args:
            value = sp.sympify(self.lower(self._expand(kw_args["start"])))
        else:
            raise ParseError(f"Parameter {name!r} at line {tok.line} must have a value.")
        if name in self.symbolic_params:
            self.model.metadata.setdefault("symbolic_params", {})[name] = value
            value = sp.Symbol(name, real=True)
        self.model.parameters[name] = ParameterDecl(name=name, value=value, description=desc)

    def _declare_domain(self, name: str, tok: Token, kw_args: dict[str, Any], desc: str) -> None:
        allowed = {"start", "end", "center", "order"} | _IGNORED_ATTRIBUTES
        self._check_attributes(name, tok, kw_args, allowed)
        start = self._lower_float(kw_args["start"], f"start of {name!r}") if "start" in kw_args else 0.0
        end = self._lower_float(kw_args["end"], f"end of {name!r}") if "end" in kw_args else 1.0
        if end <= start:
            raise ParseError(f"Domain {name!r} at line {tok.line} needs end > start.")
        if "center" in kw_args:
            center = self.lower(kw_args["center"])
        elif start <= 0.0 <= end:
            center = sp.Integer(0)
        else:
            center = sp.nsimplify((start + end) / 2, rational=True)
        order = self._lower_int(kw_args["order"], "order") if "order" in kw_args else None
        if order is not None and order < 0:
            raise ParseError(f"Domain {name!r}: order must be non-negative.")
        self.model.domains[name] = DomainDecl(
            name=name,
            symbol=sp.Symbol(name, real=True),
            start=start,
            end=end,
            center=center,
            order=order,
            description=desc,
        )

    def _declare_field(
        self,
        name: str,
        tok: Token,
        qualifiers: set[str],
        pos_args: list[Any],
        kw_args: dict[str, Any],
        assigned: Any,
        desc: str,
    ) -> None:
        self._check_attributes(name, tok, kw_args, {"start", "guess", "fixed", "domain"} | _IGNORED_ATTRIBUTES)
        domain_args: list[str] = []
        part: str | None = None
        if "domain" in kw_args:
            segment = kw_args["domain"].name if isinstance(kw_args["domain"], IdentExpr) else ""
            if segment not in self._segments:
                raise UndeclaredName(f"Field {name!r} at line {tok.line} refers to an undeclared domain {segment!r}.")
            domain_args = [self._segments[segment], *(["time"] if self._implicit_time else [])]
        for arg in pos_args:
            if not isinstance(arg, IdentExpr):
                raise ParseError(f"Field {name!r} at line {tok.line} has an invalid domain argument.")
            found = self._find(arg.name)
            if found in self.model.geometries:
                part = found
                domain_args.extend(self.model.geometries[found].coord_names)
            elif found in self.model.domains:
                domain_args.append(found)
            else:
                raise UndeclaredName(
                    f"Field {name!r} at line {tok.line} references undeclared domain/geometry {arg.name!r}."
                )
        if len(set(domain_args)) != len(domain_args):
            raise ParseError(f"Field {name!r} at line {tok.line} repeats a domain argument.")

        eigen = "eigenvalue" in qualifiers
        if not domain_args and not eigen and ("field" in qualifiers or self._implicit_time):
            domain_args = list(self.model.domains) if "field" in qualifiers else ["time"]
        if not domain_args and not eigen and self.scope.prefix and self._clock() and not pos_args:
            domain_args = [self._clock()]  # components of a model with a time of its own
        start_ast = kw_args.get("start", kw_args.get("guess"))
        fixed = False
        if "fixed" in kw_args:
            flag = self.lower(self._expand(kw_args["fixed"]))
            if flag not in (sp.true, sp.false):
                raise ParseError(f"fixed= of {name!r} must be true or false (line {tok.line}).")
            fixed = bool(flag)
        self.model.fields[name] = FieldDecl(
            name=name,
            domain_args=tuple(domain_args),
            symbol_or_func=sp.Function(name) if domain_args else sp.Symbol(name),
            is_algebraic_scalar=not domain_args,
            description=desc,
            start=as_number(self.lower(self._expand(start_ast))) if start_ast is not None else None,
            fixed=fixed,
            is_eigenvalue=eigen,
            geometry=part,
        )
        if assigned is not None:
            self._bindings.append((name, ScopedExpr(assigned, self.scope), tok.line))

    @staticmethod
    def _check_attributes(name: str, tok: Token, kw_args: dict[str, Any], allowed: set[str]) -> None:
        unknown = sorted(set(kw_args) - allowed)
        if unknown:
            raise ParseError(f"Unknown attribute(s) {unknown} for {name!r} at line {tok.line}.")

    def _lower_float(self, node: Any, what: str) -> float:
        value = sp.sympify(self.lower(node))
        try:
            result = float(value)
        except TypeError:
            raise ParseError(f"{what} must be a number, got {value}.") from None
        if not math.isfinite(result):
            raise ParseError(f"{what} must be finite; truncate or map unbounded domains.")
        return result

    def _lower_int(self, node: Any, what: str) -> int:
        value = sp.sympify(self.lower(node))
        if not value.is_Integer:
            raise ParseError(f"{what} must be an integer, got {value}.")
        return int(value)

    # ------------------------------------------------------------------- STEP geometry

    def _declare_geometry(self, name: str, assigned: Any, desc: str, tok: Token) -> None:
        if not (
            isinstance(assigned, CallExpr)
            and isinstance(assigned.callee, IdentExpr)
            and assigned.callee.name == "transclude"
        ):
            raise ParseError(
                f'Geometry declaration {name!r} at line {tok.line} must use transclude("path.step", ...).'
            )
        if not assigned.args or not isinstance(assigned.args[0], StrExpr):
            raise ParseError(f"transclude(...) at line {tok.line} expects a STEP file path string.")
        kw = assigned.kwargs
        unknown = sorted(set(kw) - {"coords", "params", "center", "order"})
        if unknown:
            raise ParseError(f"Unknown transclude(...) argument(s) {unknown} at line {tok.line}.")

        raw_path = assigned.args[0].value
        cand = Path(raw_path).expanduser()
        resolved = cand.resolve()
        if not cand.is_absolute() and (self.base_dir / cand).is_file():
            resolved = (self.base_dir / cand).resolve()

        coord_names: tuple[str, ...] = ("x", "y", "z")
        if "coords" in kw:
            items = _tuple_items(kw["coords"])
            if not all(isinstance(i, IdentExpr) for i in items):
                raise ParseError(f"coords in transclude(...) must be identifiers (line {tok.line}).")
            coord_names = tuple(i.name for i in items)
        known = [self._find(c) for c in coord_names]
        coord_names = tuple(k if k in self.model.domains else self.scope.prefix + c for k, c in zip(known, coord_names))

        bindings: dict[str, sp.Expr] = {}
        if "params" in kw:
            pnode = kw["params"]
            if not isinstance(pnode, TupleExpr) or not pnode.kwargs:
                raise ParseError(
                    f"params in transclude(...) at line {tok.line} must use key=expr pairs, e.g. params=(R=1.0)."
                )
            bindings = {k: self.lower(v) for k, v in pnode.kwargs.items()}
        bindings.update(self.step_param_overrides)

        center: tuple[sp.Expr, ...] | None = None
        if "center" in kw:
            center = tuple(self.lower(i) for i in _tuple_items(kw["center"]))
            if len(center) != len(coord_names):
                raise ParseError("center tuple length must match coords length in transclude(...).")
        order = self._lower_int(kw["order"], "order") if "order" in kw else None

        coord_syms = tuple(
            self.model.domains[c].symbol if c in self.model.domains else sp.Symbol(c, real=True)
            for c in coord_names
        )
        geom = load_step_geometry(
            step_path=resolved,
            name=name,
            coord_names=coord_names,
            coord_symbols=coord_syms,
            param_overrides=bindings,
            reference_values={d.symbol: d.start for d in self.model.domains.values()},
        )
        for i, (cname, csym) in enumerate(zip(coord_names, coord_syms)):
            lo, hi = geom.bbox[cname]
            if cname in self.model.domains:
                known = self.model.domains[cname]
                if any(cname in g.coord_names for g in self.model.geometries.values()):  # around all parts
                    self.model.domains[cname] = replace(known, start=min(lo, known.start), end=max(hi, known.end))
                continue
            self.model.domains[cname] = DomainDecl(
                name=cname,
                symbol=csym,
                start=lo,
                end=hi,
                center=center[i] if center is not None else geom.centroid[cname],
                order=order,
                description=f"Transcluded from STEP geometry {name}",
            )
        self.model.geometries[name] = GeometryDecl(
            name=name,
            raw_path=raw_path,
            resolved_path=resolved,
            coord_names=coord_names,
            param_bindings=bindings,
            center_override=center,
            order_override=order,
            geometry=geom,
            description=desc,
        )

    # ------------------------------------------------------------------------ equations

    def _parse_section(self) -> None:
        line = self.cur.line
        if self.match("IDENT", "boundary"):
            kind, target = "boundary", self.model.boundary_equations
        elif self.match("IDENT", "initial"):
            kind, target = "initial", self.model.initial_equations
        else:
            kind, target = "equation", self.model.equations
        self._assigned, self._steps = {}, 0
        found: list[EquationSpec] = []
        if self.match("IDENT", "algorithm"):
            self._run(self._parse_statements())
        elif not self.match("IDENT", "equation"):
            raise ParseError(f"Expected section header at line {line}, got {self.cur.value!r}")
        while self.cur.kind != "EOF" and not self._at_section_start() and not self.at("IDENT", "end"):
            if not self._skip_annotation():
                found += self._parse_equation_or_loop(kind)
        for equation in (*found, *self._assigned_equations(kind)):
            (self.model.boundary_equations if equation.kind == "boundary" else target).append(equation)
        self._assigned = {}

    def _parse_equation_or_loop(self, kind: str) -> list[EquationSpec]:
        if self.match("IDENT", "if"):
            return self._parse_if_equation(kind)
        if self.at("IDENT", "when") or self.cur.value in ("assert", "connect") and self.peek().value == "(":
            line = self.cur.line
            if self.at("IDENT", "connect"):
                self._parse_connection()
                return []
            if self.at("IDENT", "when") and self._undecided and not self._skipping:
                raise ParseError(f"A when clause cannot depend on the condition of an if-equation (line {line}).")
            statement = self._parse_statement()
            if not self._skipping:
                self._run([statement])
            return []
        if not self.match("IDENT", "for"):
            self._reject_unsupported()
            return self._parse_equation(kind)
        var, bounds = self.parse_iterator()
        self.expect("IDENT", "loop")
        values = self._loop_values(bounds) if not self._skipping else []

        body = self.pos
        out: list[EquationSpec] = []
        shadowed = self._loop_vars.get(var)
        for value in values:
            self.pos = body
            self._loop_vars[var] = value
            while not self.at("IDENT", "end"):
                out.extend(self._parse_equation_or_loop(kind))
        self._loop_vars.pop(var, None)
        if shadowed is not None:
            self._loop_vars[var] = shadowed
        if not values:
            self._skip_loop_body()
        self.expect("IDENT", "end")
        self.expect("IDENT", "for")
        self.expect("OP", ";")
        return out

    def _loop_values(self, bounds: list[Any]) -> list[sp.Expr]:
        """The values of a loop over `1:n`, `n`, or the elements of an array."""
        if len(bounds) == 1:
            given = self._expand(bounds[0])
            if isinstance(given, ArrayExpr):
                return [sp.sympify(self.lower(v)) for v in given.items]
        return [sp.Integer(k) for k in self._range(bounds)]

    def _range(self, given: list[Any]) -> range:
        bounds = [self._lower_int(b, "Loop bound") for b in given]
        if len(bounds) == 1:
            bounds = [1, bounds[0]]
        if len(bounds) > 3 or (len(bounds) == 3 and bounds[1] == 0):
            raise ParseError(f"Invalid loop range at line {self.cur.line}.")
        step = bounds[1] if len(bounds) == 3 else 1
        return range(bounds[0], bounds[-1] + (1 if step > 0 else -1), step)

    def _parse_if_equation(self, kind: str) -> list[EquationSpec]:
        """Conditions on parameters select a branch; others give equations with an if-expression."""
        line, outer, before = self.cur.line, self._skipping, self._undecided
        branches: list[tuple[Any, list[EquationSpec]]] = []
        condition: Any = self._branch_condition(outer)
        self.expect("IDENT", "then")
        while True:
            decided = any(c == True for c, _ in branches)  # noqa: E712 - SymPy booleans
            self._skipping = outer or decided or condition == False  # noqa: E712
            body: list[EquationSpec] = []
            undecided, self._undecided = self._undecided, self._undecided or condition not in (sp.true, sp.false)
            while not (self.cur.kind == "IDENT" and self.cur.value in ("elseif", "else", "end")):
                if self.cur.kind == "EOF":
                    raise ParseError(f"The if-equation at line {line} is not closed.")
                body += self._parse_equation_or_loop(kind)
            if not self._skipping:
                branches.append((condition, body))
            self._undecided = undecided or any(c != True for c, _ in branches)  # noqa: E712
            self._skipping = outer
            if self.match("IDENT", "elseif"):
                condition = self._branch_condition(outer)
                self.expect("IDENT", "then")
            elif self.match("IDENT", "else"):
                condition = sp.true
            else:
                break
        self._undecided = before
        self.expect("IDENT", "end")
        self.expect("IDENT", "if")
        self.expect("OP", ";")
        if outer or not branches:
            return []
        if branches[0][0] == True:  # noqa: E712
            return branches[0][1]
        if branches[-1][0] != True or len({len(b) for _, b in branches}) != 1:  # noqa: E712
            raise ParseError(f"The if-equation at line {line} needs an else branch and equally many equations in all branches.")
        out = []
        for group in zip(*(b for _, b in branches)):
            if any(e.manifold_ref for e in group):
                raise ParseError(f"on(...) cannot be used inside the if-equation at line {line}.")
            residual = sp.Piecewise(*((e.lhs - e.rhs, c) for e, (c, _) in zip(group, branches)))
            out.append(EquationSpec(residual, sp.Integer(0), kind, raw_text=f"{readable(residual)} = 0", line=line))
        return out

    def _branch_condition(self, skip: bool) -> Any:
        node = self.parse_expr()
        return sp.false if skip else sp.sympify(self.lower(self._expand(node)))

    def _skip_loop_body(self) -> None:
        depth = 0
        while self.cur.kind != "EOF":
            if self.at("IDENT", "end") and self.peek().value == "for":
                if depth == 0:
                    return
                depth -= 1
                self.advance()
            elif self.at("IDENT", "for"):
                depth += 1
            self.advance()

    def _parse_place(self) -> Place:
        """`at(x = 0):` and `on(Part.face):` in front of a condition."""
        line, fixed, manifold = self.cur.line, [], None
        while self.cur.value in ("at", "on") and self.cur.kind == "IDENT" and self.peek().value == "(":
            prefix = self.advance().value
            self.expect("OP", "(")
            if prefix == "at":
                while True:
                    var = self.parse_dotted_name()
                    if self._find(var) not in self.model.domains:
                        raise ParseError(f"Unknown domain variable {var!r} in at(...) at line {line}")
                    self.expect("OP", "=")
                    fixed.append((var, self.parse_expr()))
                    if not self.match("OP", ","):
                        break
            else:
                name = self.parse_dotted_name()
                parts = {self._box[0].name: self._box[0]} if self._box else self.model.geometries
                part, selector = name if self._box else self._find(name), "boundary"
                if part not in parts and "." in name:
                    name, _, selector = name.rpartition(".")
                    part = name if self._box else self._find(name)
                if part not in parts:
                    raise ParseError(f"Unknown transcluded geometry {name!r} in on(...) at line {line}")
                if self.match("OP", "."):
                    selector = self.expect("STEP_ID").value
                manifold = ManifoldRef(geometry_name=part, selector=selector)
            self.expect("OP", ")")
            self.expect("OP", ":")
        return Place(tuple(fixed), manifold)

    def _domain(self, name: str) -> sp.Symbol:
        return self.model.domains[self._find(name)].symbol

    def _parse_equation(self, kind: str) -> list[EquationSpec]:
        line, first = self.cur.line, self.pos
        place = self._parse_place()
        lhs_ast = self.parse_expr()
        causal = self.match("ASSIGN") is not None
        if not causal:
            self.expect("OP", "=")
        rhs_ast = self.parse_expr()
        if causal:
            statement = Assign(lhs_ast, rhs_ast, place, line, self._end_of_statement())
            if self._undecided and not self._skipping:
                raise ParseError(f"':=' under a condition that is not known in advance needs an algorithm section (line {line}).")
            if not self._skipping:
                self._run([statement])
            return []
        fixed: dict[sp.Symbol, sp.Expr] = {}
        if self.match("IDENT", "indomain"):
            segment, _, region = self.parse_dotted_name().partition(".")
            if segment not in self._segments or region not in ("", "interior", "left", "right"):
                raise ParseError(f"Unknown region {segment}.{region} after indomain at line {line}.")
            if region in ("left", "right"):
                axis = self.model.domains[self._segments[segment]]
                fixed[axis.symbol] = sp.nsimplify(axis.start if region == "left" else axis.end, rational=True)
                kind = "boundary"
        desc = self._end_of_statement()
        if self._skipping:
            return []
        if any(tok.value == "extrapolateField" for tok in self.tokens[first : self.pos]):
            return []  # only difference formulas need a value where the equation prescribes none
        where, ref, ends = self._ends(place.manifold)
        out = []
        try:
            fixed |= {self._domain(n): self.lower(v) for n, v in place.fixed}
            if isinstance(lhs_ast, TupleExpr):
                values = self._outputs(rhs_ast, len(lhs_ast.items), line)
                pairs = [p for t, v in zip(lhs_ast.items, values) for p in self._pairs(t, v, line)]
            else:
                pairs = equation_pairs(self._expand(lhs_ast), self._expand(rhs_ast), line)
            given = fixed
            for (left, right), end in product(pairs, ends):
                fixed = given | end
                lhs, rhs = sp.sympify(self.lower(left)), sp.sympify(self.lower(right))
                if is_truth(lhs) or is_truth(rhs):
                    lhs, rhs = self._without_truth(lhs), self._without_truth(rhs)
                if ref is None and (lhs.has(NormalDerivative) or rhs.has(NormalDerivative)):
                    lhs, rhs = self._without_normals(lhs, fixed, line), self._without_normals(rhs, fixed, line)
                if whole := bool((lhs - rhs).atoms(INTEGRAL)):
                    at = ", ".join(f"{v} = {readable(p)}" for v, p in fixed.items())
                    text = f"{where}{f'at({at}): ' if at else ''}{readable(lhs)} = {readable(rhs)}"
                    lhs, rhs = place_at(self._mean(lhs - rhs, fixed, ref), fixed), sp.Integer(0)
                    out.append(EquationSpec(lhs, rhs, kind, ref, text, desc, line, whole))
                    continue
                inside = {} if self._box and where else fixed
                text = f"{where}{readable(place_at(lhs, inside))} = {readable(place_at(rhs, inside))}"
                lhs, rhs = self._comparable(lhs, rhs)
                out.append(EquationSpec(place_at(lhs, fixed), place_at(rhs, fixed), kind, ref, text, desc, line))
        except ParseError as exc:
            text = str(exc)
            raise ParseError(text if " line " in text else f"{text} (equation at line {line})") from None
        return out

    def _ends(self, ref: ManifoldRef | None) -> tuple[str, ManifoldRef | None, list[dict[sp.Symbol, sp.Expr]]]:
        """The text of `on(Part.face): `, the face, or the ends of coordinates that it stands for if the part is a box in them."""
        where = f"on({ref.geometry_name}.{ref.selector}): " if ref else ""
        if not ref or not self._box:
            return where, ref, [{}]
        found = self._box[1].places(self._box[0].geometry, ref.selector)
        return where, None, [{self._domain(n): sp.Integer(int(v)) if v == int(v) else sp.Float(v, 17)} for n, v in found]

    def _comparable(self, lhs: sp.Expr, rhs: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
        """Both sides of an equation; in other coordinates than Cartesian ones without the common denominator."""
        if self._system_text and not self._as_is:
            return cleared(lhs - rhs, self.system), sp.Integer(0)
        return lhs, rhs

    def _without_normals(self, value: sp.Expr, fixed: Mapping[sp.Symbol, sp.Expr], line: int) -> sp.Expr:
        """`at(r = 1): pder(T, n)` is the derivative along the outward normal of the surface r = 1."""
        ends = [d for d in self.model.domains.values() if d.symbol in fixed and d.name in self.system.names]
        if len(ends) != 1:
            raise ParseError(f"pder(..., n) at line {line} needs on(Part.face): or at(coordinate = end): in front.")
        place, d = float(fixed[ends[0].symbol]), ends[0]
        if min(abs(place - d.start), abs(place - d.end)) > 1e-9 * (d.end - d.start):
            raise ParseError(f"{d.name} = {place:g} at line {line} is no end of the domain, so it has no outward normal.")
        return without_normals(value, self.system, d.name, 1 if abs(place - d.end) < abs(place - d.start) else -1)

    def _mean(self, residual: sp.Expr, fixed: Mapping[sp.Symbol, sp.Expr], ref: ManifoldRef | None) -> sp.Expr:
        """What has the mean zero over the place of a condition such as `integral(e) = Q`: e - Q / size of the place."""
        calls = sorted(residual.atoms(INTEGRAL), key=str)
        names = {c: sp.Dummy() for c in calls}
        plain = sp.expand(residual.subs(names))
        factors = [plain.diff(s) for s in names.values()]
        rest = plain.subs({s: 0 for s in names.values()})
        axes = {d.symbol for d in self.model.domains.values()}
        if any(f.free_symbols & {*names.values(), *axes} or f.atoms(AppliedUndef) for f in factors):
            raise ParseError("integral(...) can only be multiplied by numbers.")
        if rest.free_symbols & axes or rest.atoms(AppliedUndef):
            raise ParseError("Next to integral(...) only numbers and unknowns without coordinates may stand.")
        inside = [c.args[0] for c in calls]
        used = set().union(*(e.free_symbols & axes for e in inside)) - set(fixed)
        geometry = self.model.geometries[ref.geometry_name] if ref else None
        if geometry is None:
            geometry = next((g for g in self.model.geometries.values() if used & {self._domain(c) for c in g.coord_names}), None)
        spatial = {self._domain(c) for c in geometry.coord_names} if geometry else set()
        system, size = self.system if self._system_text and not geometry else None, 1.0
        own = {self.model.domains[n].symbol for n in system.names if n in self.model.domains} if system else set()
        if own & (used | set(fixed)):
            spatial = own  # true lengths, areas and volumes
            size = system.size({str(v): float(p) for v, p in fixed.items() if str(v) in system.names})
        others = [d for d in self.model.domains.values() if d.symbol in used - spatial]
        if any(d.name in ("t", "time") for d in others) or geometry and geometry.geometry.moving_symbols:
            raise ParseError("integral(...) in a condition needs a problem without time.")
        size *= float(np.prod([d.end - d.start for d in others]))
        if geometry:
            from .polynomial import measure

            size *= measure(geometry.geometry, ref.selector if ref else None)
        return sum((f * e for f, e in zip(factors, inside)), rest / sp.Float(size, 17))

    def _without_truth(self, value: sp.Basic) -> sp.Expr:
        """Truth values as numbers; a Boolean variable, read as `b > 1/2`, becomes the variable itself."""
        if isinstance(value, sp.Gt) and value.rhs == sp.Rational(1, 2):
            if str(value.lhs.func if value.lhs.args else value.lhs) in self._booleans:
                return value.lhs
        return as_number(value)

    # ---------------------------------------------------------------------- connections

    def _parse_connection(self) -> None:
        line = self.advance().line
        self.expect("OP", "(")
        ends, _ = self.parse_arguments()
        self.expect("OP", ")")
        self._end_of_statement()
        if len(ends) != 2:
            raise ParseError(f"connect(...) at line {line} takes 2 connectors.")
        if self._skipping:
            return
        if self._undecided:
            raise ParseError(f"connect(...) at line {line} cannot depend on the unknowns.")
        a, b = (self._path(e) for e in ends)
        self._connections.append((self.scope.prefix, a, b, line))

    def _close_connections(self) -> None:
        """Connected potentials are equal, connected flows add up to zero, and unconnected flows are zero."""
        connectors = {n: c for n, c in self._components.items() if c.kind == "connector" and n not in self._arrays}
        group: dict[tuple[str, bool], tuple[str, bool]] = {}

        def root(k: tuple[str, bool]) -> tuple[str, bool]:
            while group[k] != k:
                k = group[k]
            return k

        def end(prefix: str, name: str, line: int) -> list[tuple[str, tuple[str, bool]]]:
            full = self._unaliased(prefix + name)
            if full not in connectors and full not in self.model.fields:
                raise ParseError(f"{name!r} at line {line} is not a connector.")
            own = prefix + name.partition(".")[0]  # a connector of the class itself, not of one of its components
            inside = own not in connectors and own not in self.model.fields
            parts = {n[len(full) :] for n in self.model.fields if n.startswith(f"{full}.")} if full in connectors else {""}
            return [(part, (full + part, inside)) for part in sorted(parts)]

        for prefix, a, b, line in self._connections:
            one, two = end(prefix, a, line), end(prefix, b, line)
            if [p for p, _ in one] != [p for p, _ in two]:
                raise ParseError(f"connect({a}, {b}) at line {line} joins connectors with different variables.")
            for (_, k), (_, m) in zip(one, two):
                group.setdefault(k, k)
                group.setdefault(m, m)
                group[root(m)] = root(k)

        sets: dict[tuple[str, bool], list[tuple[str, bool]]] = {}
        for k in group:
            sets.setdefault(root(k), []).append(k)

        def add(lhs: sp.Expr, rhs: sp.Expr) -> None:
            self.model.equations.append(EquationSpec(lhs, rhs, "equation", raw_text=f"{readable(lhs)} = {readable(rhs)}"))

        for members in sets.values():
            if members[0][0] in self._flows:
                add(sp.Add(*(self._field(n) if inside else -self._field(n) for n, inside in members)), sp.Integer(0))
                continue
            names = list(dict.fromkeys(n for n, _ in members))
            for name in names[1:]:
                add(self._field(name), self._field(names[0]))
        for name in self._flows:
            owner = next((c for c in connectors if name.startswith(f"{c}.") and not self._inside_connector(c, connectors)), None)
            if owner and "." in owner and (name, True) not in group:
                add(self._field(name), sp.Integer(0))

    @staticmethod
    def _inside_connector(name: str, connectors: Mapping[str, ClassDef]) -> bool:
        return any(name.startswith(f"{c}.") for c in connectors)

    def _finish(self) -> None:
        """Resolve binding equations, `start`/`fixed` attributes, and unused overrides."""
        model = self.model
        bound = [(n, self._without_truth(sp.sympify(self.lower(self._expand(node)))), line) for n, node, line in self._bindings]
        self._defined = usable(model, {n: (model.fields[n], value) for n, value, _ in bound})
        if self._defined:
            for equations in (model.equations, model.boundary_equations, model.initial_equations):
                equations[:] = [self._inserted(e) for e in equations]
            model.fields = {n: d for n, d in model.fields.items() if n not in self._defined}
            model.metadata["defined"] = self._defined
        for name, rhs, line in bound:
            if name in self._defined:
                continue
            lhs, rhs = self._field(name), insert(rhs, model, self._defined)
            model.equations.append(EquationSpec(lhs, rhs, "equation", raw_text=f"{readable(lhs)} = {readable(rhs)}", line=line))
        if model.events and (len(model.domains) > 1 or not self._clock()):
            raise NotApplicable("when clauses need a model in which everything depends on time only.")
        for name, line in self._held.items():
            decl = model.fields[name]
            if len(decl.domain_args) != 1 or decl.domain_args[0] != self._clock():
                raise ParseError(f"{name!r} is set in a when clause at line {line} and must be a function of time only.")
            slope = sp.Derivative(self._field(name), model.domains[self._clock()].symbol)
            text = f"{name} is constant between events"
            model.equations.append(EquationSpec(slope, sp.Integer(0), "equation", raw_text=text, line=line))
            if decl.start is None:
                model.fields[name] = replace(decl, start=sp.Integer(0))

        for what, given in (("parameter", self.param_overrides), ("parameter", self.symbolic_params)):
            unknown = sorted(set(given) - set(model.parameters))
            if unknown:
                known = ", ".join(model.parameters) or "none"
                raise ParseError(f"Unknown {what}(s) {unknown}; the model declares: {known}")
        if self.step_param_overrides and not model.geometries and not self._box:
            raise ParseError("STEP parameters were given but the model transcludes no geometry.")
        if not model.fields:
            raise ParseError(f"Model {model.name!r} declares no unknowns.")

        if self._system_text:
            model.boundary_equations += seams(model, self.system, JetSpace(model))

        # `x = 1` in an initial equation means the value at the start of the time axis.
        clock = next((model.domains[n] for n in ("time", "t") if n in model.domains), None)
        if clock is not None:
            start = sp.nsimplify(clock.start, rational=True)
            for k, eq in enumerate(model.initial_equations):
                if clock.symbol in eq.residual.free_symbols:
                    lhs, rhs = (sp.Subs(e, clock.symbol, start) if e.has(clock.symbol) else e for e in (eq.lhs, eq.rhs))
                    model.initial_equations[k] = replace(eq, lhs=lhs, rhs=rhs)

        differentiated: dict[str, sp.Symbol] = {}
        for eq in model.equations:
            for deriv in eq.residual.atoms(sp.Derivative):
                func = deriv.expr
                if isinstance(func, sp.Function) and len(func.args) == 1:
                    differentiated[func.func.__name__] = func.args[0]
        mentioned = {
            f.func.__name__ for eq in model.initial_equations for f in eq.residual.atoms(sp.Function)
        }
        for eq in model.boundary_equations:
            mentioned |= {f.func.__name__ for f in eq.residual.atoms(sp.Function)}
        for name, decl in model.fields.items():
            if decl.start is None or len(decl.domain_args) != 1:
                continue
            dom = model.domains[decl.domain_args[0]]
            value = sp.nsimplify(dom.start, rational=True)
            lhs = sp.Subs(decl.symbol_or_func(dom.symbol), dom.symbol, value)
            rhs = decl.start.subs(dom.symbol, value)
            if decl.fixed:
                model.initial_equations.append(
                    EquationSpec(lhs, rhs, "initial", raw_text=f"{name}({value}) = {rhs}")
                )
            elif name in differentiated and name not in mentioned:
                model.start_equations.append(
                    EquationSpec(lhs, rhs, "start", raw_text=f"{name}({value}) = {rhs}")
                )

    # ------------------------------------------------------------------------- lowering

    def _clock(self) -> str | None:
        return next((n for n in ("time", "t") if n in self.model.domains), None)

    def _unaliased(self, full: str) -> str:
        for alias, target in self._aliases.items():
            if full == alias or full.startswith((f"{alias}.", f"{alias}[")):
                return target + full[len(alias) :]
        return full

    def _find(self, name: str) -> str | None:
        """The full name of something declared, as seen from the present component."""
        m, scope = self.model, self.scope
        tables = (m.fields, m.parameters, m.domains, m.geometries, self._arrays, self._components, self._defined)
        if scope.frame is None:
            full = self._unaliased(scope.prefix + name)
            if any(full in t for t in tables):
                return full
            prefix = scope.prefix
            while prefix:  # coordinates of the models around
                above = prefix[:-1].rpartition(".")[0]
                prefix = f"{above}." if above else ""
                if prefix + name in m.domains:
                    return prefix + name
        cls = scope.cls
        while cls is not None:  # constants of the packages around
            full = f"{cls.path}.{name}" if cls.path else name
            if cls.kind == "package" and (full in m.parameters or full in self._arrays):
                return full
            cls = cls.parent
        return None

    def _field(self, full: str) -> sp.Expr:
        decl = self.model.fields[full] if full in self.model.fields else self._defined[full][0]
        if decl.is_algebraic_scalar:
            return decl.symbol_or_func
        return decl.symbol_or_func(*[self.model.domains[d].symbol for d in decl.domain_args])

    def lower(self, node: Any) -> Any:
        if isinstance(node, ScopedExpr):
            with self._within(node.scope):
                return self.lower(node.node)
        return super().lower(node)

    def resolve_name(self, name: str) -> sp.Expr:
        model, frame = self.model, self.scope.frame
        segment, _, member = name.partition(".")
        if segment in self._segments and member == self._segments[segment]:
            return model.domains[member].symbol
        if name in self._loop_vars:
            return self._loop_vars[name]
        if frame is not None:
            if name in frame.values:
                return frame.values[name]
            if name.partition("[")[0] in frame.names:
                raise ParseError(f"{name!r} is used in a function before it has a value.")
        full = self._find(name)
        if full in model.parameters:
            return model.parameters[full].value
        if full in model.domains:
            return model.domains[full].symbol
        if full in model.fields or full in self._defined:
            value = self._field(full)
            return value > sp.Rational(1, 2) if full in self._booleans and not self._raw_booleans else value
        if full is None and self._system_text and name in self._system_text[0]:
            return self.system.place[self._system_text[0].index(name)]
        short = strip_modelica_prefix(name)
        if short in CONSTANTS:
            return CONSTANTS[short]
        if name in ("true", "false"):
            return sp.true if name == "true" else sp.false
        if full in self._components:
            raise ParseError(f"Component {name!r} cannot be used as a value.")
        if full in self._arrays:
            raise ParseError(f"Array {name!r} must be indexed, e.g. {name}[1].")
        if name == "time" and frame is None and self._clock():
            return model.domains[self._clock()].symbol
        raise UndeclaredName(f"Undeclared identifier {name!r} in model {model.name!r}")

    def lower_index(self, node: IndexExpr | MemberExpr) -> sp.Expr:
        if isinstance(node, IndexExpr) and not isinstance(node.base, (IdentExpr, MemberExpr)):
            raise ParseError("Only declared arrays can be indexed.")
        return self.resolve_name(self._path(node))

    def lower_call(self, node: CallExpr) -> sp.Expr:
        if isinstance(node.callee, IdentExpr):
            name = node.callee.name
            if name == "pder":
                return self._lower_pder(node.args)
            if name == "integral" and self._find(name) is None and self._function_of(node) is None:
                if len(node.args) != 1:
                    raise ParseError("integral(...) takes one expression; at(...) or on(...) before the condition says where.")
                return INTEGRAL(self.lower(node.args[0]))
            if name in ("pre", "sample") and self._find(name) is None:
                return self._lower_event_call(name, node.args)
            if name == "size" and node.args and (dims := self._dims(self._path(node.args[0]))):
                axis = self._lower_int(node.args[1], "size(..., dimension)") if len(node.args) == 2 else 1
                if not 1 <= axis <= len(dims):
                    raise ParseError(f"{self._path(node.args[0])!r} has {len(dims)} dimension(s).")
                return sp.Integer(dims[axis - 1])
            if name in ("nder", "der"):
                if len(node.args) != 1:
                    raise ParseError(f"{name}(...) takes exactly 1 argument.")
                target = self.lower(node.args[0])
                if name == "nder":
                    return NormalDerivative(target)
                return sp.Derivative(target, self._infer_time_var(target))
            cls = self._function_of(node)
            if cls is not None:
                value = self._call_function(cls, node)[0]
                if isinstance(value, ArrayExpr):
                    raise ParseError(f"{name}(...) gives an array where one number is needed.")
                return value
            full = self._find(name)
            if full not in self.model.fields and full not in self._defined:
                return self.lower_function(name, node)
            if full in self.model.fields and self.model.fields[full].is_algebraic_scalar:
                raise ParseError(f"Scalar algebraic variable {name!r} cannot be called.")

        inner = self.lower(node.callee)
        point = tuple(self.lower(a) for a in node.args)
        return place_at(inner, dict(zip(self._evaluation_variables(inner, len(point)), point)))

    def _lower_event_call(self, name: str, args: list[Any]) -> sp.Basic:
        if name == "sample":
            if len(args) != 2:
                raise ParseError("sample(start, interval) takes 2 arguments.")
            start, interval = (self._lower_float(a, "sample(...)") for a in args)
            if interval <= 0:
                raise ParseError("The interval of sample(...) must be positive.")
            return Sample(sp.nsimplify(start, rational=True), sp.nsimplify(interval, rational=True))
        full = self._find(self._path(args[0])) if len(args) == 1 else None
        if full not in self.model.fields:
            raise ParseError("pre(...) takes one variable.")
        if not self._in_event:
            raise ParseError(f"pre({full}) has a meaning only inside a when clause.")
        before = sp.Symbol(f"pre({full})", real=True)
        return before > sp.Rational(1, 2) if full in self._booleans else before

    def _lower_pder(self, args: list[Any]) -> sp.Expr:
        domains = self.model.domains
        if len(args) < 2:
            raise ParseError("pder(expr, var[, order, ...]) requires at least 2 arguments.")
        target = self.lower(args[0])
        if len(args) == 2 and isinstance(args[1], IdentExpr) and args[1].name == "n" and self._find("n") not in domains:
            return NormalDerivative(target)
        wrt: list[tuple[sp.Symbol, int]] = []
        i = 1
        while i < len(args):
            arg = args[i]
            axis = self._find(arg.name) if isinstance(arg, IdentExpr) else None
            if axis not in domains:
                shown = arg.name if isinstance(arg, IdentExpr) else "an expression"
                raise ParseError(f"Expected a domain variable in pder(...), got {shown}")
            order = 1
            if i + 1 < len(args) and isinstance(args[i + 1], NumExpr):
                order = self._lower_int(args[i + 1], "Derivative order")
                if order < 1:
                    raise ParseError("Derivative order in pder(...) must be >= 1.")
                i += 1
            i += 1
            wrt.append((domains[axis].symbol, order))
        return sp.Derivative(target, *wrt)

    def _infer_time_var(self, target: sp.Expr) -> sp.Symbol:
        domains = self.model.domains
        for name in ("t", "time"):
            if name in domains:
                return domains[name].symbol
        if len(domains) == 1:
            return next(iter(domains.values())).symbol
        args = {f.args for f in target.atoms(sp.Function) if f.func.__name__ in self.model.fields}
        if len(args) == 1:
            (only,) = args
            if len(only) == 1 and isinstance(only[0], sp.Symbol):
                return only[0]
        raise ParseError("Cannot infer variable for der(...): declare 't' or use pder(u, var).")

    def _evaluation_variables(self, expr: sp.Expr, n_args: int) -> tuple[sp.Symbol, ...]:
        model = self.model
        candidates = {
            model.fields[f.func.__name__].domain_args
            for f in expr.atoms(sp.Function)
            if f.func.__name__ in model.fields
        }
        matching = sorted(c for c in candidates if len(c) == n_args)
        if len(matching) > 1:
            raise ParseError("Ambiguous evaluation point: fields have different domains; use at(...).")
        if matching:
            return tuple(model.domains[d].symbol for d in matching[0])
        if not candidates and len(model.domains) == n_args:
            return tuple(d.symbol for d in model.domains.values())
        expected = " or ".join(str(len(c)) for c in sorted(candidates)) or str(len(model.domains))
        raise ParseError(f"Evaluation point has {n_args} argument(s), expected {expected}.")


def _as_array(value: Any) -> Any:
    return ArrayExpr([_as_array(v) for v in value]) if isinstance(value, list) else value


def _as_list(value: Any) -> Any:
    return [_as_list(v) for v in value.items] if isinstance(value, ArrayExpr) else value


def _tuple_items(node: Any) -> list[Any]:
    return node.items if isinstance(node, TupleExpr) else [node]


def _pick_element(node: Any, idx: tuple[int, ...], name: str) -> Any:
    """Pick one array element from `{...}` literals; scalars broadcast."""
    for i in idx:
        if not isinstance(node, ArrayExpr):
            return node
        if i > len(node.items):
            raise ParseError(f"Array literal for {name!r} has too few elements.")
        node = node.items[i - 1]
    return node


def parse_modelica_source(
    source: str,
    base_dir: Path | None = None,
    step_param_overrides: Mapping[str, sp.Expr | float | str] | None = None,
    param_overrides: Mapping[str, sp.Expr | float | str] | None = None,
    symbolic_params: Iterable[str] = (),
    model_name: str | None = None,
    *,
    library: str | Path | Iterable[str | Path] = (),
    check_units: bool = False,
) -> ModelSpec:
    """Parse PDE-Modelica text into a `ModelSpec`; `model_name` chooses one of several models.

    When `library` or `check_units` is supplied, or the PDE model uses Modelica 3.7 features (`import`,
    `replaceable`/`redeclare`, `extends` with `break`, conditional components, `record`, `enumeration`),
    the model is elaborated through the unified Modelica 3.7 front-end (`pdae_asymp.modelica.pde_bridge`).
    """
    libs = (library,) if isinstance(library, (str, Path)) else tuple(library)
    use_unified = bool(libs) or check_units
    if not use_unified:
        from .modelica.grammar import parse_text
        from .modelica.pde_bridge import class_has_pde, needs_unified_elaboration

        try:
            _, top_classes = parse_text(source)
            use_unified = any(class_has_pde(c) for c in top_classes) and needs_unified_elaboration(top_classes)
        except (ParseError, SyntaxError, ValueError):
            use_unified = False
    if use_unified:
        from .modelica.pde_bridge import elaborate_pde

        return elaborate_pde(
            source,
            model_name=model_name,
            base_dir=base_dir,
            library=libs,
            param_overrides=param_overrides,
            step_param_overrides=step_param_overrides,
            symbolic_params=symbolic_params,
            check_units=check_units,
        )
    return PDEModelicaParser(
        source,
        base_dir=base_dir,
        step_param_overrides=step_param_overrides,
        param_overrides=param_overrides,
        symbolic_params=symbolic_params,
        model_name=model_name,
    ).parse()


def parse_modelica_file(
    path: str | Path,
    step_param_overrides: Mapping[str, sp.Expr | float | str] | None = None,
    param_overrides: Mapping[str, sp.Expr | float | str] | None = None,
    symbolic_params: Iterable[str] = (),
    model_name: str | None = None,
    *,
    library: str | Path | Iterable[str | Path] = (),
    check_units: bool = False,
) -> ModelSpec:
    """Load and parse a PDE-Modelica file from a relative or absolute path."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Model file not found: {resolved}")
    spec = parse_modelica_source(
        resolved.read_text(encoding="utf-8-sig"),
        base_dir=resolved.parent,
        step_param_overrides=step_param_overrides,
        param_overrides=param_overrides,
        symbolic_params=symbolic_params,
        model_name=model_name,
        library=library,
        check_units=check_units,
    )
    spec.metadata["source_path"] = str(resolved)
    return spec
