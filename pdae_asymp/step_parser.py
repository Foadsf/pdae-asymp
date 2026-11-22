"""Native pure-Python ISO 10303-21 (STEP Part 21) + ISO 10303-108 parser."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any


class StepParseError(SyntaxError):
    """Raised when a STEP Part 21 file cannot be parsed."""


@dataclass(frozen=True)
class StepRef:
    entity_id: int


@dataclass(frozen=True)
class StepEnum:
    name: str


@dataclass(frozen=True)
class StepTypedValue:
    type_name: str
    value: Any


@dataclass(frozen=True)
class StepUnset:
    """Represents `$` (unset) in STEP Part 21."""


@dataclass(frozen=True)
class StepDerived:
    """Represents `*` (derived) in STEP Part 21."""


UNSET = StepUnset()
DERIVED = StepDerived()


@dataclass
class StepEntity:
    entity_id: int
    entity_type: str
    args: list[Any]
    components: dict[str, list[Any]] = field(default_factory=dict)


@dataclass
class StepFile:
    source_path: Path | None
    header: dict[str, list[Any]]
    entities: dict[int, StepEntity]
    pragma_params: dict[str, str] = field(default_factory=dict)
    pragma_bindings: list[tuple[int, str, str]] = field(default_factory=list)


_STEP_TOKEN_SPEC = [
    ("COMMENT", r"/\*[\s\S]*?\*/"),
    ("MARKER", r"(?:END-)?ISO-10303-21\s*;"),
    ("STRING", r"'(?:''|[^'])*'"),
    ("REF", r"#\d+"),
    ("ENUM", r"\.[A-Za-z0-9_]+\."),
    ("FLOAT", r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+"),
    ("INT", r"[+-]?\d+"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("PUNCT", r"[=(),;$*]"),
    ("WS", r"[ \t\r\n]+"),
    ("BAD", r"."),
]

_STEP_RE = re.compile("|".join(f"(?P<{k}>{v})" for k, v in _STEP_TOKEN_SPEC))
_PRAGMA_PARAM_RE = re.compile(r"@param\s+([A-Za-z_]\w*)\s*=\s*([^\n*]+)")
_PRAGMA_BIND_RE = re.compile(r"@bind\s+#(\d+)\.([A-Za-z_][\w\[\]]*)\s*=\s*([^\n*]+)")


@dataclass(frozen=True)
class _Tok:
    kind: str
    value: str


def _tokenize_step(
    text: str,
) -> tuple[list[_Tok], dict[str, str], list[tuple[int, str, str]]]:
    tokens: list[_Tok] = []
    pragma_params: dict[str, str] = {}
    pragma_bindings: list[tuple[int, str, str]] = []

    for mo in _STEP_RE.finditer(text):
        kind = mo.lastgroup
        val = mo.group()
        if kind in ("WS", "MARKER"):
            continue
        if kind == "COMMENT":
            for m in _PRAGMA_PARAM_RE.finditer(val):
                pragma_params[m.group(1).strip()] = m.group(2).strip()
            for m in _PRAGMA_BIND_RE.finditer(val):
                pragma_bindings.append(
                    (int(m.group(1)), m.group(2).strip(), m.group(3).strip())
                )
            continue
        if kind == "BAD":
            raise StepParseError(f"Unexpected character in STEP file: {val!r}")
        tokens.append(_Tok(kind, val))
    tokens.append(_Tok("EOF", ""))
    return tokens, pragma_params, pragma_bindings


class _StepTokenStream:
    def __init__(self, tokens: list[_Tok]) -> None:
        self.tokens = tokens
        self.pos = 0

    @property
    def cur(self) -> _Tok:
        return self.tokens[self.pos]

    def advance(self) -> _Tok:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def expect(self, kind: str, value: str | None = None) -> _Tok:
        tok = self.cur
        if tok.kind != kind or (value is not None and tok.value != value):
            raise StepParseError(f"Expected {kind}({value}), got {tok}")
        return self.advance()

    def match(self, kind: str, value: str | None = None) -> _Tok | None:
        tok = self.cur
        if tok.kind == kind and (value is None or tok.value == value):
            return self.advance()
        return None


def _parse_arg_list(stream: _StepTokenStream) -> list[Any]:
    stream.expect("PUNCT", "(")
    items: list[Any] = []
    if stream.match("PUNCT", ")"):
        return items
    while True:
        items.append(_parse_value(stream))
        if not stream.match("PUNCT", ","):
            break
    stream.expect("PUNCT", ")")
    return items


def _parse_value(stream: _StepTokenStream) -> Any:
    tok = stream.cur
    if tok.kind == "REF":
        stream.advance()
        return StepRef(int(tok.value[1:]))
    if tok.kind == "STRING":
        stream.advance()
        return tok.value[1:-1].replace("''", "'")
    if tok.kind == "ENUM":
        stream.advance()
        return StepEnum(tok.value[1:-1].upper())
    if tok.kind == "INT":
        stream.advance()
        return int(tok.value)
    if tok.kind == "FLOAT":
        stream.advance()
        return float(tok.value)
    if tok.kind == "PUNCT" and tok.value == "$":
        stream.advance()
        return UNSET
    if tok.kind == "PUNCT" and tok.value == "*":
        stream.advance()
        return DERIVED
    if tok.kind == "PUNCT" and tok.value == "(":
        return _parse_arg_list(stream)
    if tok.kind == "IDENT":
        name = stream.advance().value.upper()
        if stream.cur.kind == "PUNCT" and stream.cur.value == "(":
            args = _parse_arg_list(stream)
            val = args[0] if len(args) == 1 else args
            return StepTypedValue(name, val)
        return name
    raise StepParseError(f"Unexpected STEP value token: {tok}")


def _pick_primary_complex_type(components: dict[str, list[Any]]) -> str:
    priority = (
        "B_SPLINE_SURFACE_WITH_KNOTS",
        "B_SPLINE_SURFACE",
        "B_SPLINE_CURVE_WITH_KNOTS",
        "B_SPLINE_CURVE",
        "CYLINDRICAL_SURFACE",
        "SPHERICAL_SURFACE",
        "CONICAL_SURFACE",
        "TOROIDAL_SURFACE",
        "PLANE",
        "CIRCLE",
        "ELLIPSE",
        "LINE",
    )
    for p in priority:
        if p in components:
            return p
    return next(iter(components.keys()))


def parse_step_source(text: str, source_path: Path | None = None) -> StepFile:
    """Parse an ISO 10303-21 STEP string into a structured `StepFile`."""
    tokens, pragma_params, pragma_bindings = _tokenize_step(text)
    stream = _StepTokenStream(tokens)

    header: dict[str, list[Any]] = {}
    entities: dict[int, StepEntity] = {}

    while stream.cur.kind != "EOF":
        if stream.cur.kind == "IDENT" and stream.cur.value.upper() == "HEADER":
            stream.advance()
            stream.expect("PUNCT", ";")
            while stream.cur.kind != "EOF":
                if stream.cur.kind == "IDENT" and stream.cur.value.upper() == "ENDSEC":
                    stream.advance()
                    stream.expect("PUNCT", ";")
                    break
                h_name = stream.expect("IDENT").value.upper()
                h_args = _parse_arg_list(stream)
                stream.expect("PUNCT", ";")
                header[h_name] = h_args

        elif stream.cur.kind == "IDENT" and stream.cur.value.upper() == "DATA":
            stream.advance()
            if stream.cur.kind == "PUNCT" and stream.cur.value == "(":
                _parse_arg_list(stream)
            stream.expect("PUNCT", ";")

            while stream.cur.kind != "EOF":
                if stream.cur.kind == "IDENT" and stream.cur.value.upper() == "ENDSEC":
                    stream.advance()
                    stream.expect("PUNCT", ";")
                    break
                ref_tok = stream.expect("REF")
                eid = int(ref_tok.value[1:])
                stream.expect("PUNCT", "=")

                if stream.match("PUNCT", "("):
                    components: dict[str, list[Any]] = {}
                    while not stream.match("PUNCT", ")"):
                        ctype = stream.expect("IDENT").value.upper()
                        cargs = _parse_arg_list(stream)
                        components[ctype] = cargs
                    stream.expect("PUNCT", ";")
                    primary_type = _pick_primary_complex_type(components)
                    entities[eid] = StepEntity(
                        entity_id=eid,
                        entity_type=primary_type,
                        args=components.get(primary_type, []),
                        components=components,
                    )
                else:
                    etype = stream.expect("IDENT").value.upper()
                    eargs = _parse_arg_list(stream)
                    stream.expect("PUNCT", ";")
                    entities[eid] = StepEntity(
                        entity_id=eid,
                        entity_type=etype,
                        args=eargs,
                    )
        else:
            stream.advance()

    return StepFile(
        source_path=source_path,
        header=header,
        entities=entities,
        pragma_params=pragma_params,
        pragma_bindings=pragma_bindings,
    )


def parse_step_file(path: str | Path) -> StepFile:
    """Read and parse a STEP Part 21 file from a relative or absolute path."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"STEP file not found: {resolved}")
    return parse_step_source(resolved.read_text(encoding="utf-8"), source_path=resolved)
