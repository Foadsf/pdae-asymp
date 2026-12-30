"""The documentation must stay true: its models parse, its commands exist and its Python code runs."""

from __future__ import annotations

import re
import shlex
import shutil
from pathlib import Path

import pytest
import sympy as sp
from sympy.core.function import AppliedUndef

from pdae_asymp import parse_modelica_file, parse_modelica_source
from pdae_asymp.ast_nodes import ModelSpec, NormalDerivative
from pdae_asymp.cli import build_arg_parser

ROOT = Path(__file__).parents[1]
PAGES = ROOT / "docs/modules/ROOT/pages"
FILES = ROOT / "docs/modules/ROOT/attachments"
PAGE_IDS = [str(p.relative_to(PAGES)).replace("\\", "/") for p in sorted(PAGES.rglob("*.adoc"))]


WITH_EQUALS = {
    "heat_diffusion.mo": "written in the language of OpenModelica, which has no := for fields",
    "plate_strip.pmo": "a relation between two curvatures; one of them has the factor nu, which is 0 unless it is changed",
}


def given_with_equals(model: ModelSpec) -> list[str]:
    """Boundary and initial conditions that give a value to one unknown or slope, and are written with = instead of :=."""

    def of_unknowns(e: sp.Basic) -> bool:
        names = {str(f.func) for f in e.atoms(AppliedUndef)} | {str(s) for s in e.free_symbols}
        return any(n in model.fields for n in names)

    found = []
    for eq in (*model.boundary_equations, *model.initial_equations):
        left, _, right = eq.raw_text.partition(" = ")
        if eq.whole or " := " in eq.raw_text or not right or not eq.line:  # without a line: `start` in a declaration
            continue
        residual = sp.expand(sum((s.expr if isinstance(s, sp.Subs) else s for s in (eq.lhs, -eq.rhs)), sp.Integer(0)))
        terms = [t for t in sp.Add.make_args(residual) if of_unknowns(t)]
        if len(terms) == 1:
            factors = [f for f in sp.Mul.make_args(terms[0]) if of_unknowns(f)]
            if len(factors) == 1 and isinstance(factors[0], (AppliedUndef, sp.Derivative, sp.Subs, NormalDerivative, sp.Symbol)):
                found.append(eq.raw_text)
    return found


def blocks(page: str, language: str) -> list[str]:
    text = (PAGES / page).read_text(encoding="utf-8")
    return re.findall(rf"\[source,{language}\]\n----\n(.*?)\n----", text, re.S)


@pytest.mark.parametrize("path", sorted([*FILES.rglob("*.pmo"), *FILES.rglob("*.mo")]), ids=lambda p: p.name)
def test_downloads_parse(path: Path) -> None:
    model = parse_modelica_file(path)
    assert model.equations
    assert path.name in WITH_EQUALS or not given_with_equals(model), "write given conditions with :="


def test_the_examples_give_conditions_with_assignments(examples: Path) -> None:
    for path in sorted([*examples.glob("*.pmo"), *examples.glob("*.mo")]):
        assert not given_with_equals(parse_modelica_file(path)), path.name


def test_given_conditions_are_told_from_relations() -> None:
    text = "model M domain Real x(start=0, end=1); field Real u(x); equation pder(u, x, 2) = 0; {} end M;"
    for given in ("u(0) = 1;", "2*u(0) = 1;", "pder(u, x)(1) = 0;", "at(x=1): -3*pder(u, x) = 5;", "at(x=0): 0 = u;"):
        assert given_with_equals(parse_modelica_source(text.format("boundary equation " + given))), given
    relations = ("equation u(0) = u(1);", "equation at(x=1): pder(u, x) = -2*u;", "equation u(0)^2 = 1;")
    for other in (*relations, "algorithm u(0) := 1;"):
        assert not given_with_equals(parse_modelica_source(text.format("boundary " + other))), other


@pytest.mark.parametrize("page", PAGE_IDS)
def test_models_and_commands(page: str, examples: Path) -> None:
    for text in blocks(page, "modelica"):
        if re.search(r"^model \w+", text, re.M) and not text.startswith("model Name "):  # the empty skeleton
            model = parse_modelica_source(text, base_dir=examples)
            assert not given_with_equals(model), "write given conditions with :="
            original = [p for p in examples.glob("*mo") if f"model {model.name} " in p.read_text(encoding="utf-8")]
            if original and re.search(rf'^model {model.name} "', text, re.M):
                assert original[0].read_text(encoding="utf-8").strip() == text, f"{original[0].name} has changed"
    parser = build_arg_parser()
    for text in blocks(page, "console"):
        for line in text.splitlines():
            if not line.startswith("$ pdae-asymp ") or "MODEL" in line or "--version" in line:
                continue
            args = parser.parse_args(shlex.split(line)[2:])
            name = str(args.file)
            assert name == "wave.pmo" or (ROOT / name).exists() or any(FILES.rglob(name)), line


@pytest.mark.parametrize("page", [p for p in PAGE_IDS if blocks(p, "python") and "navier" not in p])
def test_python_blocks(page: str, examples: Path, tmp_path: Path, monkeypatch, capsys) -> None:
    shutil.copytree(examples, tmp_path / "examples")
    shutil.copytree(FILES, tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)
    scope: dict = {}
    for text in blocks(page, "python"):
        exec(compile(text, page, "exec"), scope)
        printed = capsys.readouterr().out
        for comment in re.findall(r"^print\(.*\)\s+# ([^:\n]+?)(?:\.\.\..*|:.*)?$", text, re.M):
            assert comment.strip() in printed
