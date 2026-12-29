"""Tokenizer, expression grammar, and `eval`-free lowering to SymPy.

Everything that turns *text* into a SymPy expression goes through this module: model
files, command-line values, and formulas embedded in STEP files. `sympy.sympify` is
deliberately not used on text because it evaluates arbitrary Python.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import Any

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.printing.str import StrPrinter

from .errors import ParseError


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int


_TOKEN_SPEC = [
    ("COMMENT_ML", r"/\*[\s\S]*?\*/"),
    ("COMMENT_SL", r"//[^\n]*"),
    ("STRING", r'"(?:\\[\s\S]|[^"\\])*"'),
    ("STEP_ID", r"#\d+"),
    # `1.` must not swallow the dot of an element-wise operator or a range.
    ("NUMBER", r"(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?"),
    # The dot of an element-wise operator only matters in a product: `*` of two arrays is a matrix product.
    ("ELEMENTWISE", r"\.[+\-*/^]"),
    ("POW", r"\*\*|\^"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("REL", r"<=|>=|<>|==|<|>"),
    ("ASSIGN", r":="),
    ("OP", r"[+\-*/=(),;:.\[\]{}]"),
    ("NEWLINE", r"\n"),
    ("SKIP", r"[ \t\r\ufeff]+"),
    ("MISMATCH", r"."),
]

_MASTER_RE = re.compile("|".join(f"(?P<{name}>{pattern})" for name, pattern in _TOKEN_SPEC))


def _sign(x: sp.Expr) -> sp.Expr:
    return sp.sign(x)


FUNCTIONS: dict[str, tuple[Any, tuple[int, ...]]] = {
    "sin": (sp.sin, (1,)),
    "cos": (sp.cos, (1,)),
    "tan": (sp.tan, (1,)),
    "asin": (sp.asin, (1,)),
    "acos": (sp.acos, (1,)),
    "atan": (sp.atan, (1,)),
    "atan2": (sp.atan2, (2,)),
    "sinh": (sp.sinh, (1,)),
    "cosh": (sp.cosh, (1,)),
    "tanh": (sp.tanh, (1,)),
    "asinh": (sp.asinh, (1,)),
    "acosh": (sp.acosh, (1,)),
    "atanh": (sp.atanh, (1,)),
    "exp": (sp.exp, (1,)),
    "log": (sp.log, (1,)),
    "ln": (sp.log, (1,)),
    "log10": (lambda x: sp.log(x) / sp.log(10), (1,)),
    "sqrt": (sp.sqrt, (1,)),
    "abs": (sp.Abs, (1,)),
    "sign": (_sign, (1,)),
    "min": (sp.Min, (2, 3, 4)),
    "max": (sp.Max, (2, 3, 4)),
    "erf": (sp.erf, (1,)),
    "erfc": (sp.erfc, (1,)),
    "gamma": (sp.gamma, (1,)),
    "besselj": (sp.besselj, (2,)),
    "bessely": (sp.bessely, (2,)),
    "besseli": (sp.besseli, (2,)),
    "besselk": (sp.besselk, (2,)),
}

CONSTANTS: dict[str, sp.Expr] = {"pi": sp.pi, "E": sp.E, "e": sp.E}

# Longest prefixes first; stripped from dotted references such as `Modelica.Math.sin`.
_MODELICA_PREFIXES = ("Modelica.Constants.", "Modelica.Math.", "Math.", "Constants.")


def tokenize(source: str) -> list[Token]:
    """Tokenize PDE-Modelica source text into a stream of `Token` objects."""
    tokens: list[Token] = []
    line = 1
    line_start = 0
    for mo in _MASTER_RE.finditer(source):
        kind = mo.lastgroup or "MISMATCH"
        value = mo.group()
        col = mo.start() - line_start + 1
        if kind == "NEWLINE":
            line += 1
            line_start = mo.end()
            continue
        if kind in ("SKIP", "COMMENT_SL"):
            continue
        if kind == "ELEMENTWISE":
            kind, value = ("POW", "^") if value == ".^" else ("OP", value if value == ".*" else value[1:])
        if kind == "MISMATCH":
            raise ParseError(f"Unexpected character {value!r} at line {line}, col {col}")
        if kind != "COMMENT_ML":
            tokens.append(Token(kind, value, line, col))
        newlines = value.count("\n")
        if newlines:
            line += newlines
            line_start = mo.start() + value.rfind("\n") + 1
    tokens.append(Token("EOF", "", line, 1))
    return tokens


_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "'": "'", "?": "?"}


def unquote(s: str) -> str:
    """Strip quotes and resolve Modelica escapes, leaving non-ASCII text intact."""
    return re.sub(r"\\([\s\S])", lambda m: _ESCAPES.get(m.group(1), m.group(0)), s[1:-1])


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


@dataclass(frozen=True)
class IndexExpr:
    base: Any
    indices: list[Any]


@dataclass(frozen=True)
class MemberExpr:
    """`base.name` after an index, such as `cell[2].T`"""

    base: Any
    name: str


@dataclass(frozen=True)
class RangeExpr:
    """`a:b`, `a:step:b` or a bare `:` as an array index"""

    bounds: list[Any]


@dataclass(frozen=True)
class ArrayExpr:
    items: list[Any]


@dataclass(frozen=True)
class ComprehensionExpr:
    """`item for name in bounds`"""

    item: Any
    name: str
    bounds: list[Any]


@dataclass(frozen=True)
class IfExpr:
    branches: list[tuple[Any, Any]]
    otherwise: Any


def operations(node: Any) -> tuple[Any, list[BinExpr]]:
    """The first operand of `a + b - c * d ...`, and the operations that follow it in the order in which they are done.

    In a long sum every operation holds all those before it as its left side, so the tree is as deep as the sum has terms.
    """
    steps = []
    while isinstance(node, BinExpr):
        steps.append(node)
        node = node.left
    return node, steps[::-1]


class ExpressionParser:
    """Recursive-descent parser for the expression subset of PDE-Modelica."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.tokens = tokenize(source)
        self.pos = 0

    @property
    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        return self.tokens[min(self.pos + offset, len(self.tokens) - 1)]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def at(self, kind: str, value: str | None = None) -> bool:
        return self.cur.kind == kind and (value is None or self.cur.value == value)

    def match(self, kind: str, value: str | None = None) -> Token | None:
        return self.advance() if self.at(kind, value) else None

    def expect(self, kind: str, value: str | None = None) -> Token:
        if not self.at(kind, value):
            tok = self.cur
            expected = repr(value) if value else kind.lower()
            found = repr(tok.value) if tok.kind != "EOF" else "end of input"
            raise ParseError(f"Expected {expected}, got {found} at line {tok.line}, col {tok.col}")
        return self.advance()

    # Precedence: if < or < and < not < relation < add < mul < unary < power < postfix.
    def parse_expr(self) -> Any:
        if self.match("IDENT", "if"):
            branches = []
            cond = self.parse_expr()
            self.expect("IDENT", "then")
            branches.append((cond, self.parse_expr()))
            while self.match("IDENT", "elseif"):
                cond = self.parse_expr()
                self.expect("IDENT", "then")
                branches.append((cond, self.parse_expr()))
            self.expect("IDENT", "else")
            return IfExpr(branches, self.parse_expr())
        return self._parse_or()

    def _parse_or(self) -> Any:
        node = self._parse_and()
        while self.match("IDENT", "or"):
            node = BinExpr("or", node, self._parse_and())
        return node

    def _parse_and(self) -> Any:
        node = self._parse_not()
        while self.match("IDENT", "and"):
            node = BinExpr("and", node, self._parse_not())
        return node

    def _parse_not(self) -> Any:
        if self.match("IDENT", "not"):
            return UnaryExpr("not", self._parse_not())
        node = self._parse_add()
        if self.cur.kind == "REL":
            op = self.advance().value
            node = BinExpr(op, node, self._parse_add())
        return node

    def _parse_add(self) -> Any:
        node = self._parse_mul()
        while self.at("OP", "+") or self.at("OP", "-"):
            op = self.advance().value
            node = BinExpr(op, node, self._parse_mul())
        return node

    def _parse_mul(self) -> Any:
        node = self._parse_unary()
        while self.cur.kind == "OP" and self.cur.value in ("*", "/", ".*"):
            op = self.advance().value
            node = BinExpr(op, node, self._parse_unary())
        return node

    def _parse_unary(self) -> Any:
        if self.at("OP", "+") or self.at("OP", "-"):
            op = self.advance().value
            return UnaryExpr(op, self._parse_unary())
        return self._parse_power()

    def _parse_power(self) -> Any:
        base = self._parse_postfix()
        if self.match("POW"):
            return BinExpr("^", base, self._parse_unary())
        return base

    def _parse_postfix(self) -> Any:
        node = self._parse_primary()
        while True:
            if self.match("OP", "("):
                pos_args, kw_args = self.parse_arguments()
                self.expect("OP", ")")
                node = CallExpr(node, pos_args, kw_args)
            elif self.match("OP", "["):
                indices = [self._parse_index()]
                while self.match("OP", ","):
                    indices.append(self._parse_index())
                self.expect("OP", "]")
                node = IndexExpr(node, indices)
            elif isinstance(node, (IndexExpr, MemberExpr)) and self.at("OP", ".") and self.peek().kind == "IDENT":
                self.advance()
                node = MemberExpr(node, self.advance().value)
            else:
                return node

    def _parse_index(self) -> Any:
        if self.match("OP", ":"):
            return RangeExpr([])
        bounds = [self.parse_expr()]
        while self.match("OP", ":"):
            bounds.append(self.parse_expr())
        return bounds[0] if len(bounds) == 1 else RangeExpr(bounds)

    def _parse_primary(self) -> Any:
        tok = self.cur
        if tok.kind == "NUMBER":
            self.advance()
            return NumExpr(tok.value)
        if tok.kind == "STRING":
            self.advance()
            return StrExpr(unquote(tok.value))
        if tok.kind == "IDENT":
            return IdentExpr(self.parse_dotted_name())
        if self.match("OP", "("):
            pos_args, kw_args = self.parse_arguments()
            self.expect("OP", ")")
            if kw_args or len(pos_args) != 1:
                return TupleExpr(pos_args, kw_args)
            return pos_args[0]
        if self.match("OP", "{"):
            items = [self.parse_expr()]
            if self.match("IDENT", "for"):
                loop = ComprehensionExpr(items[0], *self.parse_iterator())
                self.expect("OP", "}")
                return loop
            while self.match("OP", ","):
                items.append(self.parse_expr())
            self.expect("OP", "}")
            return ArrayExpr(items)
        found = repr(tok.value) if tok.kind != "EOF" else "end of input"
        raise ParseError(f"Unexpected {found} at line {tok.line}, col {tok.col}")

    def parse_dotted_name(self) -> str:
        name = self.expect("IDENT").value
        while self.at("OP", ".") and self.peek().kind == "IDENT":
            self.advance()
            name += "." + self.advance().value
        return name

    def parse_iterator(self) -> tuple[str, list[Any]]:
        """`i in 1:n` or `i in 1:2:n` after `for`."""
        name = self.expect("IDENT").value
        self.expect("IDENT", "in")
        bounds = [self.parse_expr()]
        while self.match("OP", ":"):
            bounds.append(self.parse_expr())
        return name, bounds

    def _parse_key(self) -> str | None:
        """The name before `=`: an identifier, or a dimension in a STEP file such as `#20.radius`."""
        if self.cur.kind == "IDENT":
            return self.advance().value
        if self.cur.kind != "STEP_ID":
            return None
        key = self.advance().value
        if self.match("OP", "."):
            key += "." + self.expect("IDENT").value
        if self.match("OP", "["):
            key += f"[{self.expect('NUMBER').value}]"
            self.expect("OP", "]")
        return key

    def _restart(self, pos: int) -> bool:
        self.pos = pos
        return True

    def _at_modifier(self) -> bool:
        """At `name(...) =`"""
        if self.cur.kind != "IDENT" or self.peek().value != "(":
            return False
        depth, k = 0, self.pos + 1
        while k < len(self.tokens):
            depth += {"(": 1, ")": -1}.get(self.tokens[k].value, 0) if self.tokens[k].kind == "OP" else 0
            k += 1
            if depth == 0:
                break
        return k < len(self.tokens) and self.tokens[k].kind == "OP" and self.tokens[k].value == "="

    def parse_arguments(self) -> tuple[list[Any], dict[str, Any]]:
        pos_args: list[Any] = []
        kw_args: dict[str, Any] = {}
        if self.at("OP", ")"):
            return pos_args, kw_args
        while True:
            while self.match("IDENT", "each") or self.match("IDENT", "final"):
                pass
            line, start = self.cur.line, self.pos
            if (key := self._parse_key()) is not None and self.match("OP", "="):
                if key in kw_args:
                    raise ParseError(f"Duplicate argument {key!r} at line {line}")
                kw_args[key] = self.parse_expr()
            elif self._restart(start) and self._at_modifier():  # `v(start=1) = 2` modifies an attribute and the value
                target = self._parse_postfix()
                self.expect("OP", "=")
                pos_args.append(BinExpr("=", target, self.parse_expr()))
            else:
                item = self.parse_expr()
                pos_args.append(ComprehensionExpr(item, *self.parse_iterator()) if self.match("IDENT", "for") else item)
            if not self.match("OP", ","):
                return pos_args, kw_args


class ExpressionLowering:
    """Lower an expression AST to SymPy; subclasses resolve names and extra calls."""

    def resolve_name(self, name: str) -> sp.Expr:
        raise ParseError(f"Undeclared identifier {name!r}")

    def lower_call(self, node: CallExpr) -> sp.Expr:
        if isinstance(node.callee, IdentExpr):
            return self.lower_function(node.callee.name, node)
        raise ParseError("Only named functions can be called here.")

    def lower_index(self, node: IndexExpr) -> sp.Expr:
        raise ParseError("Array indexing is not available in this context.")

    def lower_function(self, name: str, node: CallExpr) -> sp.Expr:
        short = strip_modelica_prefix(name)
        if short not in FUNCTIONS:
            raise ParseError(f"Unknown function or field {name!r}")
        if node.kwargs:
            raise ParseError(f"{name}(...) does not take named arguments.")
        func, arity = FUNCTIONS[short]
        if len(node.args) not in arity:
            raise ParseError(f"{name}(...) takes {' or '.join(map(str, arity))} argument(s), got {len(node.args)}.")
        return func(*[self.lower(a) for a in node.args])

    def lower(self, node: Any) -> Any:
        if isinstance(node, sp.Basic):
            return node
        if isinstance(node, NumExpr):
            text = node.value.lower()
            if "e" in text:
                mantissa, exponent = text.split("e")
                # Exact while the integer stays small; Float beyond that.
                if abs(int(exponent)) <= 30:
                    return sp.Rational(mantissa) * sp.Integer(10) ** int(exponent)
                return sp.Float(text)
            return sp.Rational(text) if "." in text else sp.Integer(int(text))
        if isinstance(node, IdentExpr):
            return self.resolve_name(node.name)
        if isinstance(node, UnaryExpr):
            val = self.lower(node.operand)
            if node.op == "not":
                return sp.Not(val)
            return -val if node.op == "-" else val
        if isinstance(node, BinExpr):
            return self._lower_binary(node)
        if isinstance(node, IfExpr):
            pieces = [(self.lower(v), self.lower(c)) for c, v in node.branches]
            return sp.Piecewise(*pieces, (self.lower(node.otherwise), True))
        if isinstance(node, CallExpr):
            return self.lower_call(node)
        if isinstance(node, (IndexExpr, MemberExpr)):
            return self.lower_index(node)
        if isinstance(node, StrExpr):
            raise ParseError(f"Unexpected string {node.value!r} in an expression.")
        if isinstance(node, (ArrayExpr, RangeExpr)):
            raise ParseError("An array cannot be used where one number is needed.")
        raise ParseError(f"Unsupported expression: {type(node).__name__}")

    def _lower_binary(self, node: BinExpr) -> Any:
        first, steps = operations(node)
        value, terms = self.lower(first), []
        for step in steps:
            right = self.lower(step.right)
            if step.op in ("+", "-") and isinstance(value, sp.Expr) and isinstance(right, sp.Expr):
                terms.append(right if step.op == "+" else -right)  # added at once, since every addition sorts all terms
                continue
            if terms:
                value, terms = sp.Add(value, *terms), []
            value = self._combined(step.op, value, right)
        return sp.Add(value, *terms) if terms else value

    def _combined(self, op: str, left: Any, right: Any) -> Any:
        if op == "+":
            return left + right
        if op == "-":
            return left - right
        if op in ("*", ".*"):
            return left * right
        if op == "/":
            if right == 0:
                raise ParseError("Division by zero in expression.")
            return left / right
        if op == "^":
            return left**right
        if op == "and":
            return sp.And(left, right)
        if op == "or":
            return sp.Or(left, right)
        if op not in ("<", "<=", ">", ">=", "==", "<>"):
            raise ParseError(f"Unexpected {op!r} in an expression.")
        relations = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge, "==": sp.Eq, "<>": sp.Ne}
        return relations[op](left, right)


class _Readable(StrPrinter):
    """Derivatives and values at a place as they are written in a model."""

    def _print_Subs(self, expr: sp.Subs) -> str:
        inner, place = expr.expr, dict(zip(expr.variables, expr.point))
        if isinstance(inner, AppliedUndef):
            return self._print(inner.func(*[place.get(a, a) for a in inner.args]))
        return f"at({', '.join(f'{k} = {self._print(v)}' for k, v in place.items())}): {self._print(inner)}"

    def _print_Derivative(self, expr: sp.Derivative) -> str:
        orders = ", ".join(str(v) if n == 1 else f"{v}, {n}" for v, n in expr.variable_count)
        return f"pder({self._print(expr.expr)}, {orders})"

    def _print_NormalDerivative(self, expr) -> str:
        return f"pder({self._print(expr.args[0])}, n)"


def readable(expr: sp.Basic) -> str:
    """An expression as text for messages."""
    return _Readable().doprint(expr)


def strip_modelica_prefix(name: str) -> str:
    for prefix in _MODELICA_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


class _TextLowering(ExpressionLowering):
    def __init__(self, names: Mapping[str, Any], allow_free: bool) -> None:
        self.names = names
        self.allow_free = allow_free

    def resolve_name(self, name: str) -> sp.Expr:
        if name in self.names:
            return sp.sympify(self.names[name])
        short = strip_modelica_prefix(name)
        if short in CONSTANTS:
            return CONSTANTS[short]
        if self.allow_free:
            return sp.Symbol(name, real=True)
        known = ", ".join(sorted(self.names)) or "none"
        raise ParseError(f"Undeclared identifier {name!r} (known names: {known})")


def parse_expression(
    text: str,
    names: Mapping[str, Any] | None = None,
    allow_free: bool = False,
) -> sp.Expr:
    """Parse one arithmetic expression without evaluating Python code."""
    parser = ExpressionParser(str(text))
    node = parser.parse_expr()
    if parser.cur.kind != "EOF":
        raise ParseError(f"Unexpected {parser.cur.value!r} after expression {text!r}")
    return _TextLowering(names or {}, allow_free).lower(node)
