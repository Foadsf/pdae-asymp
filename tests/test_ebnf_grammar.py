"""Formal ISO/IEC 14977 EBNF meta-validation and unified PDE-Modelica grammar conformance."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import re

import pytest

from pdae_asymp.modelica import lexer, syntax as s
from pdae_asymp.modelica.api import simulate
from pdae_asymp.modelica.grammar import parse_text

ROOT = Path(__file__).parents[1]
EBNF_PATH = ROOT / "spec/pdae-modelica.ebnf"
SPEC_PATH = ROOT / "spec/pdae-modelica-spec.md"

SOFT_KEYWORDS = frozenset({"domain", "field", "geometry", "eigenvalue", "coordinates", "boundary", "at", "on", "indomain"})
REQUIRED_EXTENSIONS = frozenset(
    {
        "pde-prefix",
        "boundary-section",
        "coordinates-clause",
        "field-domain-and-modification",
        "place-prefix",
        "at-clause",
        "on-clause",
        "manifold-selector",
        "step-entity-id",
        "step-param-list",
        "step-param-binding",
        "indomain-clause",
        "assignment-target",
    }
)


def _strip_ebnf_comments(text: str) -> str:
    """Remove ISO 14977 (* ... *) comments while preserving quoted strings."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] in ('"', "'"):
            q = text[i]
            j = i + 1
            while j < n and text[j] != q:
                j += 2 if text[j] == "\\" and j + 1 < n else 1
            assert j < n, f"Unclosed EBNF string at offset {i}"
            out.append(text[i : j + 1])
            i = j + 1
        elif text.startswith("(*", i):
            end = text.find("*)", i + 2)
            assert end != -1, f"Unclosed EBNF comment at offset {i}"
            i = end + 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _parse_iso14977_ebnf(text: str) -> dict[str, set[str]]:
    """Parse ISO/IEC 14977 EBNF rules into {lhs: {referenced_nonterminals}}."""
    clean = _strip_ebnf_comments(text)
    token_re = re.compile(
        r'\s*(?:(?P<STR>"[^"]*"|\'[^\']*\')|(?P<ID>[A-Za-z][A-Za-z0-9-]*)|(?P<OP>[=;,|\[\]{}()])|(?P<BAD>\S))'
    )
    tokens: list[tuple[str, str]] = []
    for m in token_re.finditer(clean):
        kind = m.lastgroup
        assert kind != "BAD", f"Unexpected character in EBNF: {m.group(0)!r}"
        tokens.append((kind, m.group(kind)))

    rules: dict[str, set[str]] = {}
    i, n = 0, len(tokens)
    while i < n:
        kind, lhs = tokens[i]
        assert kind == "ID", f"Expected non-terminal on LHS, got {tokens[i]!r}"
        assert lhs not in rules, f"Duplicate EBNF rule definition: {lhs!r}"
        i += 1
        assert i < n and tokens[i] == ("OP", "="), f"Expected '=' after {lhs!r}"
        i += 1
        refs: set[str] = set()
        stack: list[str] = []
        pairs = {"(": ")", "[": "]", "{": "}"}
        while i < n and tokens[i] != ("OP", ";"):
            tk, tv = tokens[i]
            if tk == "ID":
                refs.add(tv)
            elif tk == "OP" and tv in pairs:
                stack.append(pairs[tv])
            elif tk == "OP" and tv in (")", "]", "}"):
                assert stack and stack[-1] == tv, f"Mismatched {tv!r} in rule {lhs!r}"
                stack.pop()
            i += 1
        assert i < n and tokens[i] == ("OP", ";"), f"Missing ';' at end of rule {lhs!r}"
        assert not stack, f"Unclosed delimiters {stack} in rule {lhs!r}"
        rules[lhs] = refs
        i += 1
    return rules


def test_ebnf_grammar_is_well_formed_and_complete() -> None:
    """Every non-terminal in spec/pdae-modelica.ebnf is defined once, closed, and reachable from stored-definition."""
    assert EBNF_PATH.is_file() and SPEC_PATH.is_file()
    rules = _parse_iso14977_ebnf(EBNF_PATH.read_text(encoding="utf-8"))
    assert "stored-definition" in rules
    assert REQUIRED_EXTENSIONS <= set(rules), f"Missing PDE rules: {REQUIRED_EXTENSIONS - set(rules)}"

    undefined = {ref for refs in rules.values() for ref in refs} - set(rules)
    assert not undefined, f"Undefined EBNF non-terminals: {sorted(undefined)}"

    seen = {"stored-definition"}
    queue = deque(["stored-definition"])
    while queue:
        cur = queue.popleft()
        for nxt in rules[cur]:
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    unreachable = set(rules) - seen
    assert not unreachable, f"Unreachable EBNF non-terminals: {sorted(unreachable)}"


def test_soft_pde_keywords_are_not_reserved_in_lexer() -> None:
    """Zero new reserved words are added to Modelica 3.7 lexer.KEYWORDS."""
    assert not (SOFT_KEYWORDS & lexer.KEYWORDS)
    text = """
    package P
      type field = Real;
      model M
        Real domain = 1;
        field u = 2;
        Real boundary = 3;
        Real geometry = 4;
        Real eigenvalue = 5;
        Real coordinates = 6;
        Real at = 7;
        Real on = 8;
        Real indomain = 9;
        Real total;
      equation
        total = domain + u + boundary + geometry + eigenvalue + coordinates + at + on + indomain;
      end M;
    end P;
    """
    r = simulate(text, "P.M", stop=1.0)
    assert r("total", 0.5) == pytest.approx(45.0)


def test_unified_grammar_parses_all_pde_extensions_into_ast() -> None:
    text = """
    model AllExtensions
      parameter Real R = 1;
      eigenvalue Real lam;
      domain Real r(start = 1, end = 2);
      domain Real phi(start = 0, end = 2*pi);
      domain geometry Plate = transclude("plate.step", coords = (x, y), params = (#94.radius = R, #65.coordinates[1] = 3));
      coordinates (x, y) = polar(r, phi);
      field Real u(r, phi, start = 0);
      field Real q[2](Plate) = {-pder(u, x), -pder(u, y)};
    equation
      laplacian(u) + lam*u = 0;
      pder(u, r) = 0 indomain Plate.inner;
    boundary equation
      on(Plate.inner): u = 0;
      on(Plate.#94), at(r = 2): pder(u, r)(2, phi) = 1;
    boundary algorithm
      on(Plate): u := 0;
      on(Plate.outer): u := 1;
    initial algorithm
      u(1, phi) := 0;
    end AllExtensions;
    """
    _, classes = parse_text(text)
    cls = classes[0]
    coords = [e for e in cls.elements if isinstance(e, s.Coordinates)]
    assert len(coords) == 1 and coords[0].names == ("x", "y")
    comps = {e.name: e for e in cls.elements if isinstance(e, s.Component)}
    assert comps["lam"].pde_role == "eigenvalue"
    assert comps["r"].pde_role == "domain"
    assert comps["Plate"].pde_role == "domain"
    assert comps["u"].pde_role == "field" and len(comps["u"].domain_args) == 2
    assert comps["q"].pde_role == "field" and len(comps["q"].domain_args) == 1
    assert [k for k, _, _ in cls.sections] == ["equation", "boundary equation", "boundary algorithm", "algorithm"]
    eq_body = cls.sections[0][2]
    assert isinstance(eq_body[1], s.Indomain) and eq_body[1].domain == "Plate" and eq_body[1].selector == "inner"
    bc_body = cls.sections[1][2]
    assert isinstance(bc_body[0], s.Placed) and bc_body[0].places == [("on", ("Plate", "inner"))]
    assert isinstance(bc_body[1], s.Placed) and bc_body[1].places[0] == ("on", ("Plate", "#94"))
    assert bc_body[1].places[1][0] == "at"


def test_unified_grammar_parses_entire_corpus() -> None:
    """Every .pmo and .mo file in examples/ and docs/modules/ROOT/attachments/ parses through modelica.grammar."""
    files = sorted(
        [
            *ROOT.joinpath("examples").rglob("*.pmo"),
            *ROOT.joinpath("examples").rglob("*.mo"),
            *ROOT.joinpath("docs/modules/ROOT/attachments").rglob("*.pmo"),
            *ROOT.joinpath("docs/modules/ROOT/attachments").rglob("*.mo"),
        ]
    )
    assert len(files) >= 200
    failures = []
    for path in files:
        try:
            _, classes = parse_text(path.read_text(encoding="utf-8"), path.name)
            assert classes, f"{path} produced no classes"
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{path.relative_to(ROOT)}: {exc}")
    assert not failures, "\n".join(failures[:20])
