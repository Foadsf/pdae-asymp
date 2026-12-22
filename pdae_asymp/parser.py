"""Parser for PDE-Modelica models with native STEP transclusion."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from itertools import product
import math
from pathlib import Path
from typing import Any

import sympy as sp

from .ast_nodes import (
    DomainDecl,
    EquationSpec,
    FieldDecl,
    GeometryDecl,
    ManifoldRef,
    ModelSpec,
    NormalDerivative,
    ParameterDecl,
)
from .expressions import (
    CONSTANTS,
    ArrayExpr,
    BinExpr,
    CallExpr,
    ComprehensionExpr,
    ExpressionLowering,
    ExpressionParser,
    IdentExpr,
    IndexExpr,
    NumExpr,
    ParseError,
    StrExpr,
    Token,
    TupleExpr,
    UnaryExpr,
    parse_expression,
    strip_modelica_prefix,
    unquote,
)
from .geometry import load_step_geometry

__all__ = ["PDEModelicaParser", "ParseError", "parse_modelica_file", "parse_modelica_source"]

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
}
_IGNORED_ATTRIBUTES = {"unit", "displayUnit", "quantity", "min", "max", "nominal", "stateSelect"}
_UNSUPPORTED = {
    "algorithm": "algorithm sections",
    "when": "when-equations (hybrid events)",
    "connect": "connect-equations",
    "extends": "inheritance",
    "function": "function definitions",
    "discrete": "discrete variables",
}


class UndeclaredName(ParseError):
    """A name that may still be declared further down."""


def _expressions(given: Mapping[str, Any] | None) -> dict[str, sp.Expr]:
    """Accept numbers, SymPy expressions and text such as "R" or "2*pi"."""
    return {
        k: parse_expression(v, allow_free=True) if isinstance(v, str) else sp.sympify(v) for k, v in (given or {}).items()
    }


class PDEModelicaParser(ExpressionParser, ExpressionLowering):
    """Parses PDE-Modelica source (including STEP transclusion) into a `ModelSpec`."""

    def __init__(
        self,
        source: str,
        base_dir: Path | None = None,
        step_param_overrides: Mapping[str, sp.Expr | float | str] | None = None,
        param_overrides: Mapping[str, sp.Expr | float | str] | None = None,
        symbolic_params: Iterable[str] = (),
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
        self._implicit_time = False
        self._segments: dict[str, str] = {}  # PDEModelica domains and their coordinates
        self._skipping = False

    # ------------------------------------------------------------------ model structure

    def parse(self) -> ModelSpec:
        self.expect("IDENT", "model")
        self.model.name = self.expect("IDENT").value
        if self.cur.kind == "STRING":
            self.model.metadata["description"] = unquote(self.advance().value)
        self._setup_implicit_time()

        self._parse_declarations()
        while self.cur.kind != "EOF" and not self.at("IDENT", "end"):
            self._parse_section()

        self.expect("IDENT", "end")
        end_name = self.expect("IDENT").value
        if end_name != self.model.name:
            raise ParseError(
                f"Model end identifier {end_name!r} does not match model name {self.model.name!r}"
            )
        self.expect("OP", ";")
        if self.cur.kind != "EOF":
            raise ParseError(f"Unexpected trailing token {self.cur.value!r} at line {self.cur.line}")
        self._finish()
        self._extend_moving_domains()
        self.model.metadata["reader"] = self.quantity
        return self.model

    def quantity(self, text: str) -> EquationSpec:
        """Read an expression in the unknowns, such as "on(Part.face): pder(T, n)", after the model has been parsed."""
        ExpressionParser.__init__(self, f"{text} = 0;")
        spec = self._parse_equation("boundary")
        if self.cur.kind != "EOF":
            raise ParseError(f"Unexpected {self.cur.value!r} in {text!r}.")
        return spec

    def _parse_declarations(self) -> None:
        """Declarations may refer to later ones, as everywhere in Modelica."""
        waiting: list[tuple[int, UndeclaredName]] = []

        def attempt(start: int) -> UndeclaredName | None:
            m = self.model
            tables = (m.parameters, m.domains, m.fields, m.geometries, self._arrays, self._segments)
            before, bindings = [dict(d) for d in tables], len(self._bindings)
            self.pos = start
            try:
                self._parse_declaration()
            except UndeclaredName as exc:
                for table, old in zip(tables, before):
                    table.clear()
                    table.update(old)
                del self._bindings[bindings:]
                return exc
            return None

        while self.cur.kind != "EOF" and not self._at_section_start() and not self.at("IDENT", "end"):
            start = self.pos
            if exc := attempt(start):
                waiting.append((start, exc))
                self.pos = start
                while self.cur.kind != "EOF" and not self.match("OP", ";"):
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

    def _setup_implicit_time(self) -> None:
        """Standard Modelica has no declared independent variable; provide `time`."""
        words = {t.value for t in self.tokens if t.kind == "IDENT"}
        if ("domain" in words and "DomainLineSegment1D" not in words) or not words & {"der", "time"}:
            return
        limits = {"StartTime": 0.0, "StopTime": 1.0}
        for i, tok in enumerate(self.tokens[:-3]):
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
            self.advance()
        self.advance()
        return True

    def _reject_unsupported(self) -> None:
        if self.cur.kind == "IDENT" and self.cur.value in _UNSUPPORTED:
            raise ParseError(
                f"{_UNSUPPORTED[self.cur.value]} are not supported (line {self.cur.line})."
            )

    # --------------------------------------------------------------------- declarations

    def _parse_declaration(self) -> None:
        if self._skip_annotation() or self.match("IDENT", "protected") or self.match("IDENT", "public"):
            return
        self._reject_unsupported()

        qualifiers: set[str] = set()
        while self.cur.kind == "IDENT" and self.cur.value in _QUALIFIERS:
            qualifiers.add(self.advance().value)
        if self.match("IDENT", "DomainLineSegment1D"):
            self._declare_segments()
            return
        type_dims = self._parse_type()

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
            self._declare(name_tok, qualifiers, dims, pos_args, kw_args, assigned, desc)
            if not self.match("OP", ","):
                break
        if self.at("IDENT", "annotation"):
            self._skip_annotation()
        else:
            self.expect("OP", ";")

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

    def _parse_type(self) -> tuple[int, ...]:
        """Consume an optional type name (`Real`, `Modelica.Units.SI.Mass`, `Real[3]`)."""
        start = self.pos
        if self.cur.kind != "IDENT":
            return ()
        tok = self.cur
        type_name = self.parse_dotted_name()
        dims = self._parse_dims()
        if self.cur.kind != "IDENT":  # that was the variable name itself
            self.pos = start
            return ()
        if type_name not in ("Real", "Integer", "Boolean") and not {"SI", "SIunits"} & set(type_name.split(".")[:-1]):
            raise ParseError(f"Unsupported type {type_name!r} at line {tok.line}; use Real or an SI unit type.")
        return dims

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
        name = tok.value
        taken = (self.model.parameters, self.model.domains, self.model.fields, self.model.geometries)
        if any(name in group for group in taken) or name in self._arrays:
            raise ParseError(f"{name!r} is declared twice (line {tok.line}).")
        if not dims:
            self._declare_one(name, tok, qualifiers, pos_args, kw_args, assigned, desc)
            return
        if "domain" in qualifiers or "geometry" in qualifiers:
            raise ParseError(f"A domain cannot be an array (line {tok.line}).")
        self._arrays[name] = dims
        kw_args = {k: self._expand_array(v) for k, v in kw_args.items()}
        assigned = self._expand_array(assigned)
        for idx in product(*(range(1, d + 1) for d in dims)):
            pick = {k: _pick_element(v, idx, name) for k, v in kw_args.items()}
            element = f"{name}[{','.join(map(str, idx))}]"
            self._declare_one(
                element, tok, qualifiers, pos_args, pick, _pick_element(assigned, idx, name), desc
            )

    def _expand_array(self, node: Any) -> Any:
        """Write array constructors and array names as `{...}` literals; anything else is returned unchanged."""
        if isinstance(node, IdentExpr) and node.name in self._arrays:

            def items(prefix: tuple[int, ...], dims: tuple[int, ...]) -> Any:
                if not dims:
                    return IdentExpr(f"{node.name}[{','.join(map(str, prefix))}]")
                return ArrayExpr([items((*prefix, k), dims[1:]) for k in range(1, dims[0] + 1)])

            return items((), self._arrays[node.name])
        if isinstance(node, ArrayExpr):
            return ArrayExpr([self._expand_array(i) for i in node.items])
        if isinstance(node, ComprehensionExpr):
            out, shadowed = [], self._loop_vars.get(node.name)
            for value in self._range(node.bounds):
                self._loop_vars[node.name] = sp.Integer(value)
                inner = self._expand_array(node.item)
                out.append(inner if isinstance(inner, ArrayExpr) else self.lower(inner))
            self._loop_vars.pop(node.name, None)
            if shadowed is not None:
                self._loop_vars[node.name] = shadowed
            return ArrayExpr(out)
        if isinstance(node, UnaryExpr):
            inner = self._expand_array(node.operand)
            return _elementwise(lambda v: UnaryExpr(node.op, v), inner)
        if isinstance(node, BinExpr):
            return _elementwise(
                lambda a, b: BinExpr(node.op, a, b), self._expand_array(node.left), self._expand_array(node.right)
            )
        if isinstance(node, CallExpr) and isinstance(node.callee, IdentExpr) and not node.kwargs:
            name, args = node.callee.name, node.args
            if name == "array" and args:
                return self._expand_array(args[0] if isinstance(args[0], ComprehensionExpr) else ArrayExpr(args))
            if name == "linspace" and len(args) == 3:
                lo, hi, n = self.lower(args[0]), self.lower(args[1]), self._lower_int(args[2], "Array size")
                return ArrayExpr([lo + (hi - lo) * sp.Rational(k, max(n - 1, 1)) for k in range(n)])
            if name in ("fill", "zeros", "ones") and len(args) > (name == "fill"):
                value = args[0] if name == "fill" else NumExpr("1" if name == "ones" else "0")
                for size in reversed(args[1:] if name == "fill" else args):
                    value = ArrayExpr([value] * self._lower_int(size, "Array size"))
                return value
        return node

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
            value = sp.sympify(self.lower(assigned))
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
            if arg.name in self.model.geometries:
                part = arg.name
                domain_args.extend(self.model.geometries[arg.name].coord_names)
            elif arg.name in self.model.domains:
                domain_args.append(arg.name)
            else:
                raise UndeclaredName(
                    f"Field {name!r} at line {tok.line} references undeclared domain/geometry {arg.name!r}."
                )
        if len(set(domain_args)) != len(domain_args):
            raise ParseError(f"Field {name!r} at line {tok.line} repeats a domain argument.")

        eigen = "eigenvalue" in qualifiers
        if not domain_args and not eigen and ("field" in qualifiers or self._implicit_time):
            domain_args = list(self.model.domains) if "field" in qualifiers else ["time"]
        start_ast = kw_args.get("start", kw_args.get("guess"))
        fixed = False
        if "fixed" in kw_args:
            flag = kw_args["fixed"]
            if not isinstance(flag, IdentExpr) or flag.name not in ("true", "false"):
                raise ParseError(f"fixed= of {name!r} must be true or false (line {tok.line}).")
            fixed = flag.name == "true"
        self.model.fields[name] = FieldDecl(
            name=name,
            domain_args=tuple(domain_args),
            symbol_or_func=sp.Function(name) if domain_args else sp.Symbol(name),
            is_algebraic_scalar=not domain_args,
            description=desc,
            start=sp.sympify(self.lower(start_ast)) if start_ast is not None else None,
            fixed=fixed,
            is_eigenvalue=eigen,
            geometry=part,
        )
        if assigned is not None:
            self._bindings.append((name, assigned, tok.line))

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
        self._reject_unsupported()
        if not self.match("IDENT", "equation"):
            raise ParseError(f"Expected section header at line {line}, got {self.cur.value!r}")
        while self.cur.kind != "EOF" and not self._at_section_start() and not self.at("IDENT", "end"):
            if not self._skip_annotation():
                for equation in self._parse_equation_or_loop(kind):
                    (self.model.boundary_equations if equation.kind == "boundary" else target).append(equation)

    def _parse_equation_or_loop(self, kind: str) -> list[EquationSpec]:
        if self.match("IDENT", "if"):
            return self._parse_if_equation(kind)
        if not self.match("IDENT", "for"):
            self._reject_unsupported()
            equation = self._parse_equation(kind)
            return [equation] if equation else []
        var, bounds = self.parse_iterator()
        self.expect("IDENT", "loop")
        values = self._range(bounds) if not self._skipping else range(0)

        body = self.pos
        out: list[EquationSpec] = []
        shadowed = self._loop_vars.get(var)
        for value in values:
            self.pos = body
            self._loop_vars[var] = sp.Integer(value)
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
        line, outer = self.cur.line, self._skipping
        branches: list[tuple[Any, list[EquationSpec]]] = []
        condition: Any = sp.sympify(self.lower(self.parse_expr())) if not outer else sp.false
        self.expect("IDENT", "then")
        while True:
            decided = any(c == True for c, _ in branches)  # noqa: E712 - SymPy booleans
            self._skipping = outer or decided or condition == False  # noqa: E712
            body: list[EquationSpec] = []
            while not (self.cur.kind == "IDENT" and self.cur.value in ("elseif", "else", "end")):
                if self.cur.kind == "EOF":
                    raise ParseError(f"The if-equation at line {line} is not closed.")
                body += self._parse_equation_or_loop(kind)
            if not self._skipping:
                branches.append((condition, body))
            self._skipping = outer
            if self.match("IDENT", "elseif"):
                condition = sp.sympify(self.lower(self.parse_expr())) if not outer else sp.false
                self.expect("IDENT", "then")
            elif self.match("IDENT", "else"):
                condition = sp.true
            else:
                break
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
            out.append(EquationSpec(residual, sp.Integer(0), kind, raw_text=f"{residual} = 0", line=line))
        return out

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

    def _parse_equation(self, kind: str) -> EquationSpec | None:
        line, first = self.cur.line, self.pos
        at_subs: dict[sp.Symbol, sp.Expr] = {}
        manifold_ref: ManifoldRef | None = None

        while self.cur.value in ("at", "on") and self.cur.kind == "IDENT" and self.peek().value == "(":
            prefix = self.advance().value
            self.expect("OP", "(")
            if prefix == "at":
                while True:
                    var = self.expect("IDENT").value
                    if var not in self.model.domains:
                        raise ParseError(f"Unknown domain variable {var!r} in at(...) at line {line}")
                    self.expect("OP", "=")
                    at_subs[self.model.domains[var].symbol] = self.lower(self.parse_expr())
                    if not self.match("OP", ","):
                        break
            else:
                geom = self.expect("IDENT").value
                if geom not in self.model.geometries:
                    raise ParseError(f"Unknown transcluded geometry {geom!r} in on(...) at line {line}")
                selector = "boundary"
                if self.match("OP", "."):
                    selector = (self.match("STEP_ID") or self.expect("IDENT")).value
                manifold_ref = ManifoldRef(geometry_name=geom, selector=selector)
            self.expect("OP", ")")
            self.expect("OP", ":")

        lhs_ast = self.parse_expr()
        self.expect("OP", "=")
        rhs_ast = self.parse_expr()
        if self.match("IDENT", "indomain"):
            segment, _, region = self.parse_dotted_name().partition(".")
            if segment not in self._segments or region not in ("", "interior", "left", "right"):
                raise ParseError(f"Unknown region {segment}.{region} after indomain at line {line}.")
            if region in ("left", "right"):
                axis = self.model.domains[self._segments[segment]]
                at_subs[axis.symbol] = sp.nsimplify(axis.start if region == "left" else axis.end, rational=True)
                kind = "boundary"
        desc = unquote(self.advance().value) if self.cur.kind == "STRING" else ""
        self._skip_annotation() or self.expect("OP", ";")
        if self._skipping:
            return None
        if any(tok.value == "extrapolateField" for tok in self.tokens[first : self.pos]):
            return None  # only difference formulas need a value where the equation prescribes none
        try:
            lhs, rhs = sp.sympify(self.lower(lhs_ast)), sp.sympify(self.lower(rhs_ast))
        except ParseError as exc:
            text = str(exc)
            raise ParseError(text if " line " in text else f"{text} (equation at line {line})") from None
        if at_subs:
            variables, values = tuple(at_subs), tuple(at_subs.values())
            lhs, rhs = sp.Subs(lhs, variables, values), sp.Subs(rhs, variables, values)
        where = f"on({manifold_ref.geometry_name}.{manifold_ref.selector}): " if manifold_ref else ""
        return EquationSpec(
            lhs=lhs,
            rhs=rhs,
            kind=kind,
            manifold_ref=manifold_ref,
            raw_text=f"{where}{lhs} = {rhs}",
            description=desc,
            line=line,
        )

    def _finish(self) -> None:
        """Resolve binding equations, `start`/`fixed` attributes, and unused overrides."""
        model = self.model
        for name, node, line in self._bindings:
            lhs = self.resolve_name(name)
            rhs = sp.sympify(self.lower(node))
            model.equations.append(EquationSpec(lhs, rhs, "equation", raw_text=f"{lhs} = {rhs}", line=line))

        for what, given in (("parameter", self.param_overrides), ("parameter", self.symbolic_params)):
            unknown = sorted(set(given) - set(model.parameters))
            if unknown:
                known = ", ".join(model.parameters) or "none"
                raise ParseError(f"Unknown {what}(s) {unknown}; the model declares: {known}")
        if self.step_param_overrides and not model.geometries:
            raise ParseError("STEP parameters were given but the model transcludes no geometry.")
        if not model.fields:
            raise ParseError(f"Model {model.name!r} declares no unknowns.")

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

    def resolve_name(self, name: str) -> sp.Expr:
        model = self.model
        segment, _, member = name.partition(".")
        if segment in self._segments and member == self._segments[segment]:
            return model.domains[member].symbol
        if name in self._loop_vars:
            return self._loop_vars[name]
        if name in model.parameters:
            return model.parameters[name].value
        if name in model.domains:
            return model.domains[name].symbol
        if name in model.fields:
            decl = model.fields[name]
            if decl.is_algebraic_scalar:
                return decl.symbol_or_func
            return decl.symbol_or_func(*[model.domains[d].symbol for d in decl.domain_args])
        short = strip_modelica_prefix(name)
        if short in CONSTANTS:
            return CONSTANTS[short]
        if name in ("true", "false"):
            return sp.true if name == "true" else sp.false
        if name in self._arrays:
            raise ParseError(f"Array {name!r} must be indexed, e.g. {name}[1].")
        raise UndeclaredName(f"Undeclared identifier {name!r} in model {model.name!r}")

    def lower_index(self, node: IndexExpr) -> sp.Expr:
        if not isinstance(node.base, IdentExpr):
            raise ParseError("Only declared arrays can be indexed.")
        if node.base.name not in self._arrays:
            raise UndeclaredName(f"{node.base.name!r} is not a declared array.")
        name, dims = node.base.name, self._arrays[node.base.name]
        idx = [self._lower_int(i, "Array index") for i in node.indices]
        if len(idx) != len(dims) or any(not 1 <= i <= d for i, d in zip(idx, dims)):
            raise ParseError(f"Index {idx} is out of range for {name}{list(dims)}.")
        return self.resolve_name(f"{name}[{','.join(map(str, idx))}]")

    def lower_call(self, node: CallExpr) -> sp.Expr:
        if isinstance(node.callee, IdentExpr):
            name = node.callee.name
            if name == "pder":
                return self._lower_pder(node.args)
            if name == "size" and node.args and isinstance(node.args[0], IdentExpr) and node.args[0].name in self._arrays:
                dims = self._arrays[node.args[0].name]
                axis = self._lower_int(node.args[1], "size(..., dimension)") if len(node.args) == 2 else 1
                if not 1 <= axis <= len(dims):
                    raise ParseError(f"{node.args[0].name!r} has {len(dims)} dimension(s).")
                return sp.Integer(dims[axis - 1])
            if name in ("nder", "der"):
                if len(node.args) != 1:
                    raise ParseError(f"{name}(...) takes exactly 1 argument.")
                target = self.lower(node.args[0])
                if name == "nder":
                    return NormalDerivative(target)
                return sp.Derivative(target, self._infer_time_var(target))
            if name not in self.model.fields:
                return self.lower_function(name, node)
            if self.model.fields[name].is_algebraic_scalar:
                raise ParseError(f"Scalar algebraic variable {name!r} cannot be called.")

        inner = self.lower(node.callee)
        point = tuple(self.lower(a) for a in node.args)
        variables = self._evaluation_variables(inner, len(point))
        if point == variables:
            return inner
        return sp.Subs(inner, variables, point)

    def _lower_pder(self, args: list[Any]) -> sp.Expr:
        domains = self.model.domains
        if len(args) < 2:
            raise ParseError("pder(expr, var[, order, ...]) requires at least 2 arguments.")
        target = self.lower(args[0])
        if len(args) == 2 and isinstance(args[1], IdentExpr) and args[1].name == "n" and "n" not in domains:
            return NormalDerivative(target)
        wrt: list[tuple[sp.Symbol, int]] = []
        i = 1
        while i < len(args):
            arg = args[i]
            if not isinstance(arg, IdentExpr) or arg.name not in domains:
                shown = arg.name if isinstance(arg, IdentExpr) else "an expression"
                raise ParseError(f"Expected a domain variable in pder(...), got {shown}")
            order = 1
            if i + 1 < len(args) and isinstance(args[i + 1], NumExpr):
                order = self._lower_int(args[i + 1], "Derivative order")
                if order < 1:
                    raise ParseError("Derivative order in pder(...) must be >= 1.")
                i += 1
            i += 1
            wrt.append((domains[arg.name].symbol, order))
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


def _tuple_items(node: Any) -> list[Any]:
    return node.items if isinstance(node, TupleExpr) else [node]


def _elementwise(combine, *nodes: Any) -> Any:
    sizes = {len(n.items) for n in nodes if isinstance(n, ArrayExpr)}
    if not sizes:
        return combine(*nodes)
    if len(sizes) > 1:
        raise ParseError(f"Arrays of different sizes {sorted(sizes)} cannot be combined.")
    rows = zip(*(n.items if isinstance(n, ArrayExpr) else [n] * max(sizes) for n in nodes))
    return ArrayExpr([_elementwise(combine, *row) for row in rows])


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
) -> ModelSpec:
    """Parse a PDE-Modelica string into a `ModelSpec`."""
    return PDEModelicaParser(
        source,
        base_dir=base_dir,
        step_param_overrides=step_param_overrides,
        param_overrides=param_overrides,
        symbolic_params=symbolic_params,
    ).parse()


def parse_modelica_file(
    path: str | Path,
    step_param_overrides: Mapping[str, sp.Expr | float | str] | None = None,
    param_overrides: Mapping[str, sp.Expr | float | str] | None = None,
    symbolic_params: Iterable[str] = (),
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
    )
    spec.metadata["source_path"] = str(resolved)
    return spec
