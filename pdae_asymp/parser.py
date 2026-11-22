"""Lexer and recursive-descent parser for PDE-Modelica with native STEP transclusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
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
from .geometry import load_step_geometry


class ParseError(SyntaxError):
    """Raised when PDE-Modelica source code cannot be parsed."""


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int


_TOKEN_SPEC = [
    ("COMMENT_ML", r"/\*[\s\S]*?\*/"),
    ("COMMENT_SL", r"//[^\n]*"),
    ("STRING", r'"(?:\\.|[^"\\])*"'),
    ("STEP_ID", r"#\d+"),
    ("NUMBER", r"(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?"),
    ("POW", r"\*\*|\^"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("OP", r"[+\-*/=(),;:.]"),
    ("NEWLINE", r"\n"),
    ("SKIP", r"[ \t\r]+"),
    ("MISMATCH", r"."),
]

_MASTER_RE = re.compile(
    "|".join(f"(?P<{name}>{pattern})" for name, pattern in _TOKEN_SPEC)
)

_SYMPY_FUNCS: dict[str, Any] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
}

_SYMPY_CONSTS: dict[str, sp.Expr] = {
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
}


def tokenize(source: str) -> list[Token]:
    """Tokenize PDE-Modelica source text into a stream of `Token` objects."""
    tokens: list[Token] = []
    line = 1
    line_start = 0
    for mo in _MASTER_RE.finditer(source):
        kind = mo.lastgroup
        value = mo.group()
        col = mo.start() - line_start + 1
        if kind == "NEWLINE":
            line += 1
            line_start = mo.end()
        elif kind in ("SKIP", "COMMENT_SL"):
            continue
        elif kind == "COMMENT_ML":
            newlines = value.count("\n")
            if newlines:
                line += newlines
                line_start = mo.start() + value.rfind("\n") + 1
        elif kind == "MISMATCH":
            raise ParseError(f"Unexpected character {value!r} at line {line}, col {col}")
        else:
            tokens.append(Token(kind, value, line, col))
    tokens.append(Token("EOF", "", line, 1))
    return tokens


@dataclass(frozen=True)
class NumExpr:
    value: str


@dataclass(frozen=True)
class StrExpr:
    value: str


@dataclass(frozen=True)
class IdentExpr:
    name: str


@dataclass(frozen=True)
class UnaryExpr:
    op: str
    operand: Any


@dataclass(frozen=True)
class BinExpr:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class CallExpr:
    callee: Any
    args: list[Any]
    kwargs: dict[str, Any]


@dataclass(frozen=True)
class TupleExpr:
    items: list[Any]
    kwargs: dict[str, Any]


class PDEModelicaParser:
    """Parses PDE-Modelica source (including STEP transclusion) into a `ModelSpec`."""

    def __init__(
        self,
        source: str,
        base_dir: Path | None = None,
        step_param_overrides: dict[str, sp.Expr] | None = None,
    ) -> None:
        self.source = source
        self.base_dir = base_dir or Path.cwd()
        self.step_param_overrides = dict(step_param_overrides or {})
        self.tokens = tokenize(source)
        self.pos = 0
        self.model: ModelSpec | None = None

    @property
    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def expect(self, kind: str, value: str | None = None) -> Token:
        tok = self.cur
        if tok.kind != kind or (value is not None and tok.value != value):
            expected = f"{kind}({value!r})" if value else kind
            raise ParseError(
                f"Expected {expected}, got {tok.kind}({tok.value!r}) "
                f"at line {tok.line}, col {tok.col}"
            )
        return self.advance()

    def match(self, kind: str, value: str | None = None) -> Token | None:
        tok = self.cur
        if tok.kind == kind and (value is None or tok.value == value):
            return self.advance()
        return None

    def parse(self) -> ModelSpec:
        self.expect("IDENT", "model")
        model_name = self.expect("IDENT").value
        self.model = ModelSpec(name=model_name)

        if self.cur.kind == "STRING":
            self.model.metadata["description"] = self._unquote(self.advance().value)

        while self.cur.kind != "EOF":
            if self._at_section_start() or (
                self.cur.kind == "IDENT" and self.cur.value == "end"
            ):
                break
            self._parse_declaration()

        while self.cur.kind != "EOF":
            if self.cur.kind == "IDENT" and self.cur.value == "end":
                break
            self._parse_section()

        self.expect("IDENT", "end")
        end_name = self.expect("IDENT").value
        if end_name != model_name:
            raise ParseError(
                f"Model end identifier {end_name!r} does not match model name {model_name!r}"
            )
        self.expect("OP", ";")
        if self.cur.kind != "EOF":
            raise ParseError(
                f"Unexpected trailing token {self.cur.value!r} at line {self.cur.line}"
            )
        return self.model

    def _at_section_start(self) -> bool:
        if self.cur.kind != "IDENT":
            return False
        if self.cur.value == "equation":
            return True
        if self.cur.value in ("boundary", "initial") and self.peek().value == "equation":
            return True
        return False

    def _parse_declaration(self) -> None:
        assert self.model is not None
        qualifiers: set[str] = set()
        while self.cur.kind == "IDENT" and self.cur.value in (
            "parameter",
            "constant",
            "domain",
            "geometry",
            "field",
            "input",
            "output",
        ):
            qualifiers.add(self.advance().value)

        if self.cur.kind == "IDENT" and self.cur.value in ("Real", "Integer"):
            self.advance()

        while True:
            name_tok = self.expect("IDENT")
            name = name_tok.value
            pos_args: list[Any] = []
            kw_args: dict[str, Any] = {}

            if self.match("OP", "("):
                pos_args, kw_args = self._parse_arg_and_kw_list()
                self.expect("OP", ")")

            assigned_expr = None
            if self.match("OP", "="):
                assigned_expr = self._parse_expr()

            desc = ""
            if self.cur.kind == "STRING":
                desc = self._unquote(self.advance().value)

            self._register_declaration(
                name=name,
                qualifiers=qualifiers,
                pos_args=pos_args,
                kw_args=kw_args,
                assigned_expr=assigned_expr,
                description=desc,
                tok=name_tok,
            )

            if not self.match("OP", ","):
                break
        self.expect("OP", ";")

    def _parse_arg_and_kw_list(self) -> tuple[list[Any], dict[str, Any]]:
        pos_args: list[Any] = []
        kw_args: dict[str, Any] = {}
        if self.cur.kind == "OP" and self.cur.value == ")":
            return pos_args, kw_args

        while True:
            if (
                self.cur.kind == "IDENT"
                and self.peek().kind == "OP"
                and self.peek().value == "="
            ):
                key = self.advance().value
                self.advance()
                kw_args[key] = self._parse_expr()
            else:
                pos_args.append(self._parse_expr())
            if not self.match("OP", ","):
                break
        return pos_args, kw_args

    def _register_declaration(
        self,
        name: str,
        qualifiers: set[str],
        pos_args: list[Any],
        kw_args: dict[str, Any],
        assigned_expr: Any,
        description: str,
        tok: Token,
    ) -> None:
        assert self.model is not None

        if "parameter" in qualifiers or "constant" in qualifiers:
            if assigned_expr is None:
                raise ParseError(
                    f"Parameter {name!r} at line {tok.line} must have a value."
                )
            val = self._lower_scalar_expr(assigned_expr)
            self.model.parameters[name] = ParameterDecl(
                name=name, value=val, description=description
            )
            return

        if "geometry" in qualifiers or (
            isinstance(assigned_expr, CallExpr)
            and isinstance(assigned_expr.callee, IdentExpr)
            and assigned_expr.callee.name == "transclude"
        ):
            self._register_transcluded_geometry(name, assigned_expr, description, tok)
            return

        if "domain" in qualifiers:
            sym = sp.Symbol(name, real=True)
            start = (
                float(self._lower_scalar_expr(kw_args["start"]))
                if "start" in kw_args
                else 0.0
            )
            end = (
                float(self._lower_scalar_expr(kw_args["end"]))
                if "end" in kw_args
                else 1.0
            )
            center = (
                self._lower_scalar_expr(kw_args["center"])
                if "center" in kw_args
                else sp.Integer(0)
            )
            order = (
                int(self._lower_scalar_expr(kw_args["order"]))
                if "order" in kw_args
                else None
            )
            self.model.domains[name] = DomainDecl(
                name=name,
                symbol=sym,
                start=start,
                end=end,
                center=center,
                order=order,
                description=description,
            )
            return

        domain_arg_names: list[str] = []
        for arg in pos_args:
            if not isinstance(arg, IdentExpr):
                raise ParseError(
                    f"Field {name!r} at line {tok.line} has invalid domain arg {arg!r}."
                )
            if arg.name in self.model.geometries:
                domain_arg_names.extend(self.model.geometries[arg.name].coord_names)
            elif arg.name in self.model.domains:
                domain_arg_names.append(arg.name)
            else:
                raise ParseError(
                    f"Field {name!r} at line {tok.line} references undeclared domain/geometry {arg.name!r}."
                )

        if "field" in qualifiers and not domain_arg_names:
            domain_arg_names = list(self.model.domains.keys())

        if domain_arg_names:
            func = sp.Function(name)
            self.model.fields[name] = FieldDecl(
                name=name,
                domain_args=tuple(domain_arg_names),
                symbol_or_func=func,
                is_algebraic_scalar=False,
                description=description,
            )
        else:
            sym = sp.Symbol(name)
            self.model.fields[name] = FieldDecl(
                name=name,
                domain_args=(),
                symbol_or_func=sym,
                is_algebraic_scalar=True,
                description=description,
            )

    def _register_transcluded_geometry(
        self,
        name: str,
        assigned_expr: Any,
        description: str,
        tok: Token,
    ) -> None:
        assert self.model is not None
        if not (
            isinstance(assigned_expr, CallExpr)
            and isinstance(assigned_expr.callee, IdentExpr)
            and assigned_expr.callee.name == "transclude"
        ):
            raise ParseError(
                f'Geometry declaration {name!r} at line {tok.line} must use transclude("path.step", ...).'
            )
        if not assigned_expr.args or not isinstance(assigned_expr.args[0], StrExpr):
            raise ParseError(
                f"transclude(...) at line {tok.line} expects a STEP file path string."
            )

        raw_path = assigned_expr.args[0].value
        cand = Path(raw_path).expanduser()
        if not cand.is_absolute():
            rel_to_model = (self.base_dir / cand).resolve()
            resolved = rel_to_model if rel_to_model.is_file() else cand.resolve()
        else:
            resolved = cand.resolve()

        kw = assigned_expr.kwargs

        coord_names: tuple[str, ...] = ("x", "y", "z")
        if "coords" in kw:
            cnode = kw["coords"]
            items = cnode.items if isinstance(cnode, TupleExpr) else [cnode]
            names = []
            for item in items:
                if not isinstance(item, IdentExpr):
                    raise ParseError(
                        f"coords in transclude(...) must be identifiers, got {item!r}"
                    )
                names.append(item.name)
            coord_names = tuple(names)

        param_bindings: dict[str, sp.Expr] = {}
        if "params" in kw:
            pnode = kw["params"]
            if not isinstance(pnode, TupleExpr) or not pnode.kwargs:
                raise ParseError(
                    f"params in transclude(...) at line {tok.line} must use key=expr pairs, e.g. params=(R=1.0)."
                )
            for pkey, pexpr in pnode.kwargs.items():
                param_bindings[pkey] = self._lower_expr(pexpr)

        param_bindings.update(self.step_param_overrides)

        center_override: tuple[sp.Expr, ...] | None = None
        if "center" in kw:
            cnode = kw["center"]
            items = cnode.items if isinstance(cnode, TupleExpr) else [cnode]
            center_override = tuple(self._lower_scalar_expr(i) for i in items)
            if len(center_override) != len(coord_names):
                raise ParseError(
                    "center tuple length must match coords length in transclude(...)."
                )

        order_override: int | None = None
        if "order" in kw:
            order_override = int(self._lower_scalar_expr(kw["order"]))

        coord_syms = tuple(
            self.model.domains[c].symbol
            if c in self.model.domains
            else sp.Symbol(c, real=True)
            for c in coord_names
        )
        step_geom = load_step_geometry(
            step_path=resolved,
            name=name,
            coord_names=coord_names,
            coord_symbols=coord_syms,
            param_overrides=param_bindings,
        )

        for idx, (cname, csym) in enumerate(zip(coord_names, coord_syms)):
            lo, hi = step_geom.bbox[cname]
            ctr = (
                center_override[idx]
                if center_override is not None
                else step_geom.centroid[cname]
            )
            if cname not in self.model.domains:
                self.model.domains[cname] = DomainDecl(
                    name=cname,
                    symbol=csym,
                    start=lo,
                    end=hi,
                    center=ctr,
                    order=order_override,
                    description=f"Transcluded from STEP geometry {name}",
                )

        self.model.geometries[name] = GeometryDecl(
            name=name,
            raw_path=raw_path,
            resolved_path=resolved,
            coord_names=coord_names,
            param_bindings=param_bindings,
            center_override=center_override,
            order_override=order_override,
            geometry=step_geom,
            description=description,
        )

    def _parse_section(self) -> None:
        assert self.model is not None
        if self.match("IDENT", "equation"):
            kind = "equation"
            target = self.model.equations
        elif self.match("IDENT", "boundary"):
            self.expect("IDENT", "equation")
            kind = "boundary"
            target = self.model.boundary_equations
        elif self.match("IDENT", "initial"):
            self.expect("IDENT", "equation")
            kind = "initial"
            target = self.model.initial_equations
        else:
            raise ParseError(
                f"Expected section header at line {self.cur.line}, got {self.cur.value!r}"
            )

        while self.cur.kind != "EOF":
            if self._at_section_start() or (
                self.cur.kind == "IDENT" and self.cur.value == "end"
            ):
                break
            target.append(self._parse_equation(kind))

    def _parse_equation(self, kind: str) -> EquationSpec:
        assert self.model is not None
        start_tok = self.cur

        at_subs: dict[sp.Symbol, sp.Expr] = {}
        manifold_ref: ManifoldRef | None = None

        while self.cur.kind == "IDENT" and self.cur.value in ("at", "on"):
            kw_kind = self.advance().value
            self.expect("OP", "(")
            if kw_kind == "at":
                while True:
                    var_name = self.expect("IDENT").value
                    if var_name not in self.model.domains:
                        raise ParseError(
                            f"Unknown domain variable {var_name!r} in at(...) at line {start_tok.line}"
                        )
                    self.expect("OP", "=")
                    val_ast = self._parse_expr()
                    at_subs[self.model.domains[var_name].symbol] = self._lower_expr(
                        val_ast
                    )
                    if not self.match("OP", ","):
                        break
            else:
                geom_name = self.expect("IDENT").value
                if geom_name not in self.model.geometries:
                    raise ParseError(
                        f"Unknown transcluded geometry {geom_name!r} in on(...) at line {start_tok.line}"
                    )
                if self.match("OP", "."):
                    if self.cur.kind == "STEP_ID":
                        selector = self.advance().value
                    else:
                        selector = self.expect("IDENT").value
                else:
                    selector = "boundary"
                manifold_ref = ManifoldRef(geometry_name=geom_name, selector=selector)
            self.expect("OP", ")")
            self.expect("OP", ":")

        lhs_ast = self._parse_expr()
        self.expect("OP", "=")
        rhs_ast = self._parse_expr()

        desc = ""
        if self.cur.kind == "STRING":
            desc = self._unquote(self.advance().value)
        self.expect("OP", ";")

        lhs = self._lower_expr(lhs_ast)
        rhs = self._lower_expr(rhs_ast)

        if at_subs:
            subs_vars = tuple(at_subs.keys())
            subs_vals = tuple(at_subs.values())
            lhs = sp.Subs(lhs, subs_vars, subs_vals)
            rhs = sp.Subs(rhs, subs_vars, subs_vals)

        prefix = (
            f"on({manifold_ref.geometry_name}.{manifold_ref.selector}): "
            if manifold_ref
            else ""
        )
        return EquationSpec(
            lhs=lhs,
            rhs=rhs,
            kind=kind,
            manifold_ref=manifold_ref,
            raw_text=f"{prefix}{lhs} = {rhs}",
            description=desc,
        )

    def _parse_expr(self) -> Any:
        return self._parse_add()

    def _parse_add(self) -> Any:
        node = self._parse_mul()
        while self.cur.kind == "OP" and self.cur.value in ("+", "-"):
            op = self.advance().value
            node = BinExpr(op, node, self._parse_mul())
        return node

    def _parse_mul(self) -> Any:
        node = self._parse_unary()
        while self.cur.kind == "OP" and self.cur.value in ("*", "/"):
            op = self.advance().value
            node = BinExpr(op, node, self._parse_unary())
        return node

    def _parse_unary(self) -> Any:
        if self.cur.kind == "OP" and self.cur.value in ("+", "-"):
            op = self.advance().value
            return UnaryExpr(op, self._parse_unary())
        return self._parse_power()

    def _parse_power(self) -> Any:
        base = self._parse_postfix()
        if self.cur.kind == "POW":
            self.advance()
            return BinExpr("^", base, self._parse_unary())
        return base

    def _parse_postfix(self) -> Any:
        node = self._parse_primary()
        while self.match("OP", "("):
            pos_args, kw_args = self._parse_arg_and_kw_list()
            self.expect("OP", ")")
            node = CallExpr(node, pos_args, kw_args)
        return node

    def _parse_primary(self) -> Any:
        tok = self.cur
        if tok.kind == "NUMBER":
            self.advance()
            return NumExpr(tok.value)
        if tok.kind == "STRING":
            self.advance()
            return StrExpr(self._unquote(tok.value))
        if tok.kind == "IDENT":
            self.advance()
            return IdentExpr(tok.value)
        if self.match("OP", "("):
            pos_args, kw_args = self._parse_arg_and_kw_list()
            self.expect("OP", ")")
            if kw_args or len(pos_args) != 1:
                return TupleExpr(pos_args, kw_args)
            return pos_args[0]
        raise ParseError(
            f"Unexpected token {tok.kind}({tok.value!r}) at line {tok.line}, col {tok.col}"
        )

    def _lower_scalar_expr(self, node: Any) -> sp.Expr:
        return sp.sympify(self._lower_expr(node))

    def _lower_expr(self, node: Any) -> sp.Expr:
        assert self.model is not None

        if isinstance(node, NumExpr):
            if "." in node.value or "e" in node.value.lower():
                return (
                    sp.Rational(node.value)
                    if "e" not in node.value.lower()
                    else sp.Float(node.value)
                )
            return sp.Integer(int(node.value))

        if isinstance(node, IdentExpr):
            name = node.name
            if name in self.model.parameters:
                return self.model.parameters[name].value
            if name in self.model.domains:
                return self.model.domains[name].symbol
            if name in self.model.fields:
                fdecl = self.model.fields[name]
                if fdecl.is_algebraic_scalar:
                    return fdecl.symbol_or_func
                dom_syms = [self.model.domains[d].symbol for d in fdecl.domain_args]
                return fdecl.symbol_or_func(*dom_syms)
            if name in _SYMPY_CONSTS:
                return _SYMPY_CONSTS[name]
            raise ParseError(
                f"Undeclared identifier {name!r} in model {self.model.name!r}"
            )

        if isinstance(node, UnaryExpr):
            val = self._lower_expr(node.operand)
            return -val if node.op == "-" else val

        if isinstance(node, BinExpr):
            left = self._lower_expr(node.left)
            right = self._lower_expr(node.right)
            if node.op == "+":
                return left + right
            if node.op == "-":
                return left - right
            if node.op == "*":
                return left * right
            if node.op == "/":
                return left / right
            if node.op == "^":
                return left**right
            raise ParseError(f"Unknown binary operator {node.op!r}")

        if isinstance(node, CallExpr):
            return self._lower_call(node)

        raise ParseError(f"Unsupported AST node: {node!r}")

    def _lower_call(self, node: CallExpr) -> sp.Expr:
        assert self.model is not None

        if isinstance(node.callee, IdentExpr):
            fname = node.callee.name

            if fname == "pder":
                return self._lower_pder(node.args)

            if fname == "nder":
                if len(node.args) != 1:
                    raise ParseError("nder(expr) takes exactly 1 argument.")
                return NormalDerivative(self._lower_expr(node.args[0]))

            if fname == "der":
                if len(node.args) != 1:
                    raise ParseError("der(...) takes exactly 1 argument.")
                target = self._lower_expr(node.args[0])
                return sp.Derivative(target, self._infer_time_var(target))

            if fname in _SYMPY_FUNCS:
                return _SYMPY_FUNCS[fname](*[self._lower_expr(a) for a in node.args])

            if fname in self.model.fields:
                fdecl = self.model.fields[fname]
                if fdecl.is_algebraic_scalar:
                    raise ParseError(
                        f"Scalar algebraic variable {fname!r} cannot be called."
                    )
                if len(node.args) != len(fdecl.domain_args):
                    raise ParseError(
                        f"Field {fname!r} expects {len(fdecl.domain_args)} arguments, got {len(node.args)}."
                    )
                dom_syms = tuple(
                    self.model.domains[d].symbol for d in fdecl.domain_args
                )
                call_vals = tuple(self._lower_expr(a) for a in node.args)
                base_call = fdecl.symbol_or_func(*dom_syms)
                if call_vals == dom_syms:
                    return base_call
                return sp.Subs(base_call, dom_syms, call_vals)

            raise ParseError(f"Unknown function or field {fname!r}")

        inner = self._lower_expr(node.callee)
        call_vals = tuple(self._lower_expr(a) for a in node.args)
        target_vars = self._infer_domain_vars_for_eval(inner, len(call_vals))
        return sp.Subs(inner, target_vars, call_vals)

    def _lower_pder(self, args: list[Any]) -> sp.Expr:
        assert self.model is not None
        if len(args) < 2:
            raise ParseError(
                "pder(expr, var[, order, ...]) requires at least 2 arguments."
            )
        target = self._lower_expr(args[0])

        if (
            len(args) == 2
            and isinstance(args[1], IdentExpr)
            and args[1].name == "n"
            and "n" not in self.model.domains
        ):
            return NormalDerivative(target)

        wrt: list[tuple[sp.Symbol, int]] = []
        i = 1
        while i < len(args):
            arg = args[i]
            if not isinstance(arg, IdentExpr) or arg.name not in self.model.domains:
                raise ParseError(f"Expected domain variable in pder(...), got {arg!r}")
            var_sym = self.model.domains[arg.name].symbol
            order = 1
            if i + 1 < len(args) and isinstance(args[i + 1], NumExpr):
                order = int(args[i + 1].value)
                if order < 1:
                    raise ParseError("Derivative order in pder(...) must be >= 1.")
                i += 2
            else:
                i += 1
            wrt.append((var_sym, order))
        return sp.Derivative(target, *wrt)

    def _infer_time_var(self, target: sp.Expr) -> sp.Symbol:
        assert self.model is not None
        if "t" in self.model.domains:
            return self.model.domains["t"].symbol
        if len(self.model.domains) == 1:
            return next(iter(self.model.domains.values())).symbol
        applied_funcs = list(target.atoms(sp.Function))
        if len(applied_funcs) == 1 and len(applied_funcs[0].args) == 1:
            if isinstance(applied_funcs[0].args[0], sp.Symbol):
                return applied_funcs[0].args[0]
        raise ParseError(
            "Cannot infer variable for der(...): declare 't' or use pder(u, var)."
        )

    def _infer_domain_vars_for_eval(
        self, expr: sp.Expr, n_args: int
    ) -> tuple[sp.Symbol, ...]:
        assert self.model is not None
        applied_funcs = [
            f for f in expr.atoms(sp.Function) if f.func.__name__ in self.model.fields
        ]
        if applied_funcs:
            fdecl = self.model.fields[applied_funcs[0].func.__name__]
            if len(fdecl.domain_args) == n_args:
                return tuple(self.model.domains[d].symbol for d in fdecl.domain_args)
        if len(self.model.domains) == n_args:
            return tuple(d.symbol for d in self.model.domains.values())
        raise ParseError(
            f"Evaluation point has {n_args} arguments, mismatching declared domains."
        )

    @staticmethod
    def _unquote(s: str) -> str:
        return bytes(s[1:-1], "utf-8").decode("unicode_escape")


def parse_modelica_source(
    source: str,
    base_dir: Path | None = None,
    step_param_overrides: dict[str, sp.Expr] | None = None,
) -> ModelSpec:
    """Parse a PDE-Modelica string into a `ModelSpec`."""
    return PDEModelicaParser(
        source,
        base_dir=base_dir,
        step_param_overrides=step_param_overrides,
    ).parse()


def parse_modelica_file(
    path: str | Path,
    step_param_overrides: dict[str, sp.Expr] | None = None,
) -> ModelSpec:
    """Load and parse a PDE-Modelica file from a relative or absolute path."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Model file not found: {resolved}")
    source = resolved.read_text(encoding="utf-8")
    spec = parse_modelica_source(
        source,
        base_dir=resolved.parent,
        step_param_overrides=step_param_overrides,
    )
    spec.metadata["source_path"] = str(resolved)
    return spec
