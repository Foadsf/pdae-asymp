"""Splits Modelica text into tokens (chapter 2 of the Modelica Language Specification).

Whole libraries pass through here, so tokens are three parallel lists instead of objects: the kind, the text and the
position. The kind of a keyword or an operator is its own text.
"""

from __future__ import annotations

from bisect import bisect_right
import re

from ..expressions import ParseError

KEYWORDS = frozenset(
    """algorithm and annotation block break class connect connector constant constrainedby der discrete each else elseif
    elsewhen encapsulated end enumeration equation expandable extends external false final flow for function if import
    impure in initial inner input loop model not operator or outer output package parameter partial protected public pure
    record redeclare replaceable return stream then true type when while within""".split()
)

_SKIP = r"[ \t\r\n\f\v\ufeff]+|//[^\n]*|/\*[^*]*\*+(?:[^/*][^*]*\*+)*/"
_TOKEN = re.compile(
    rf"(?:{_SKIP})*(?:"
    r"(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<OP>\.[*/^+\-]|:=|<=|>=|<>|==|/(?!\*)|[-+*^=<>(){}\[\],;:]|\.(?!\d))"
    r"|(?P<NUM>(?:\d+(?:\.(?![*/^+\-])\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<STR>\"[^\"\\]*(?:\\[\s\S][^\"\\]*)*\")"
    r"|(?P<QIDENT>'(?:[^'\\\n]|\\.)+')"
    r"|(?P<EOF>\Z)"
    r"|(?P<BAD>[\s\S]))"
)

_ESCAPES = {
    "n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "f": "\f", "v": "\v", '"': '"', "\\": "\\", "'": "'", "?": "?",
}  # fmt: skip


class Tokens:
    """The tokens of one text. The last one has the kind `EOF`."""

    __slots__ = ("kinds", "values", "places", "text", "name", "_lines")

    def __init__(self, text: str, name: str = "") -> None:
        kinds: list[str] = []
        values: list[str] = []
        places: list[int] = []
        self.kinds, self.values, self.places, self.text, self.name = kinds, values, places, text, name
        self._lines: list[int] | None = None
        keywords = KEYWORDS
        for m in _TOKEN.finditer(text):
            group = m.lastgroup
            value = m.group(group)
            if group == "IDENT":
                kinds.append(value if value in keywords else "IDENT")
            elif group == "OP":
                kinds.append(value)
            elif group == "QIDENT":
                kinds.append("IDENT")
            elif group == "BAD":
                place = self.where(m.start(group))
                if value == '"':
                    raise ParseError(f"A string is not closed at {place}.")
                if text.startswith("/*", m.start(group)):
                    raise ParseError(f"A comment is not closed at {place}.")
                raise ParseError(f"Unexpected character {value!r} at {place}.")
            else:
                kinds.append(group)
            values.append(value)
            places.append(m.start(group))
            if group == "EOF":
                break

    def line(self, offset: int) -> tuple[int, int]:
        """Line and column, counted from 1."""
        if self._lines is None:
            self._lines = [0, *(m.end() for m in re.finditer("\n", self.text))]
        k = bisect_right(self._lines, offset)
        return k, offset - self._lines[k - 1] + 1

    def where(self, offset: int) -> str:
        line, col = self.line(offset)
        return f"line {line}, col {col}" + (f" of {self.name}" if self.name else "")


def unquote(text: str) -> str:
    """The value of a string literal."""
    if "\\" not in text:
        return text[1:-1]

    def value(m: re.Match) -> str:
        if m.group(1) not in _ESCAPES:
            raise ParseError(f"Unknown escape sequence {m.group(0)!r} in the string {text[:40]}.")
        return _ESCAPES[m.group(1)]

    return re.sub(r"\\([\s\S])", value, text[1:-1])
