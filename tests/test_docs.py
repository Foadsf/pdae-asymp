"""The documentation must stay true: its models parse, its commands exist and its Python code runs."""

from __future__ import annotations

import re
import shlex
import shutil
from pathlib import Path

import pytest

from pdae_asymp import parse_modelica_file, parse_modelica_source
from pdae_asymp.cli import build_arg_parser

ROOT = Path(__file__).parents[1]
PAGES = ROOT / "docs/modules/ROOT/pages"
FILES = ROOT / "docs/modules/ROOT/attachments"
PAGE_IDS = [str(p.relative_to(PAGES)).replace("\\", "/") for p in sorted(PAGES.rglob("*.adoc"))]


def blocks(page: str, language: str) -> list[str]:
    text = (PAGES / page).read_text(encoding="utf-8")
    return re.findall(rf"\[source,{language}\]\n----\n(.*?)\n----", text, re.S)


@pytest.mark.parametrize("path", sorted([*FILES.rglob("*.pmo"), *FILES.rglob("*.mo")]), ids=lambda p: p.name)
def test_downloads_parse(path: Path) -> None:
    assert parse_modelica_file(path).equations


@pytest.mark.parametrize("page", PAGE_IDS)
def test_models_and_commands(page: str, examples: Path) -> None:
    for text in blocks(page, "modelica"):
        if re.search(r"^model \w+", text, re.M) and not text.startswith("model Name "):  # the empty skeleton
            model = parse_modelica_source(text, base_dir=examples)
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
