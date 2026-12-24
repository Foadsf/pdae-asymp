"""Write `benchmarks/scoreboard.md`: what the engine can do, from tests and stored results.

usage: python benchmarks/scoreboard.py [--check]

The coverage of the language is measured now (the cases of `tests/modelica_cases.py` are run). The test collections and
the times come from `benchmarks/results/`, which `collections_run.py` and `speed.py` write. With --check nothing is
written; the exit code says whether the file is up to date and every claim has its test.
"""

# ruff: noqa: E501 - tables and texts
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "tests"), str(HERE)]  # this copy, not an installed one

from spec_rows import ROWS  # noqa: E402
from modelica_cases import CASES  # noqa: E402

OUT = HERE / "scoreboard.md"
RESULTS = HERE / "results"
WORDS = {"yes": "supported", "partly": "partly", "no": "missing", "unused": "ignored, as allowed", "text": "nothing to do"}


def passed() -> dict[str, list[bool]]:
    """For every section the outcome of its cases."""
    from pdae_asymp.modelica.api import simulate

    out: dict[str, list[bool]] = defaultdict(list)
    for section, title, text, expected in CASES:
        try:
            r = simulate(text)
            ok = isinstance(expected, dict)
            for name, value in expected.items() if ok else ():
                name, _, moment = name.partition("@")
                got = float(r(name, float(moment) if moment else r.end))
                ok = ok and abs(got - value) <= 1e-9 * max(1.0, abs(value))
        except (ValueError, SyntaxError) as exc:
            ok = isinstance(expected, str) and expected in str(exc)
        if not ok:
            print(f"wrong: {section} {title}")
        out[section].append(ok)
    return out


def below(section: str, key: str) -> bool:
    return section == key or section.startswith(key + ".")


def language() -> tuple[list[str], bool]:
    """The table of the specification, and whether every claim has its test."""
    outcome = passed()
    fine = all(all(v) for v in outcome.values())
    lines = ["| Section | Subject | State | Cases | Note |", "|---|---|---|--:|---|"]
    count: Counter[str] = Counter()
    used: set[str] = set()
    for section, title, state, note in ROWS:
        cases = [ok for s, oks in outcome.items() if below(s, section) for ok in oks]
        used |= {s for s in outcome if below(s, section)}
        elsewhere = note.partition("test: ")[2]
        if elsewhere and "::" in elsewhere:
            file, _, test = elsewhere.partition("::")
            shown = f"def {test}(" in (HERE.parent / file).read_text(encoding="utf-8")
        else:
            shown = bool(cases) or bool(elsewhere) and any(below(s, elsewhere) for s in outcome)
        if state == "yes" and not shown:
            print(f"{section} {title}: called supported without a test")
            fine = False
        count[state] += 1
        remark = note.split("; test: ")[0] if not note.startswith("test: ") else f"tested with {elsewhere}"
        lines.append(f"| {section} | {title} | {WORDS[state]} | {len(cases) or ''} | {remark} |")
    if rest := set(outcome) - used:
        print(f"no row for the cases of {sorted(rest)}")
        fine = False
    matter = sum(count[k] for k in ("yes", "partly", "no"))
    head = [
        f"Of {matter} sections that ask something of a tool, **{count['yes']} are supported**, {count['partly']} partly and "
        f"{count['no']} not; {sum(map(len, outcome.values()))} small models test them. What is not supported is refused with a message, "
        "except where the note says that it is ignored.",
        "",
    ]
    return head + lines, fine


def rows_of(name: str) -> list[dict]:
    file = RESULTS / name
    return [json.loads(x) for x in file.read_text(encoding="utf-8").splitlines()] if file.exists() else []


def chapter(sections: list[str]) -> list[int]:
    return sorted({int(s.split(".")[0]) for s in sections if s.split(".")[0].isdigit()})


def compliance() -> list[str]:
    tools = [
        (n, r)
        for n, f in (("pdae-asymp", "compliance.jsonl"), ("OpenModelica", "compliance_openmodelica.jsonl"))
        if (r := rows_of(f))
    ]
    if not tools:
        return ["Not counted yet."]
    names = {r["name"] for r in tools[0][1]}
    head = "| Chapter | " + " | ".join(f"{n}: must run | {n}: must be refused" for n, _ in tools) + " |"
    lines = [head, "|---|" + "--:|" * (2 * len(tools))]
    chapters = sorted({c for r in tools[0][1] for c in chapter(r["sections"])})
    for c in [*chapters, None]:
        cells = []
        for _, rows in tools:
            for should in (True, False):
                mine = [
                    r["ok"]
                    for r in rows
                    if r["name"] in names and r["should_pass"] == should and (c is None or c in chapter(r["sections"]))
                ]
                cells.append(f"{sum(mine)} / {len(mine)}" if mine else "")
        lines.append(f"| {'**all**' if c is None else c} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "A test may belong to several chapters, whose numbers are those of the version of the specification that the test names.",
    ]
    return lines


def library() -> list[str]:
    rows = rows_of("library_Modelica.jsonl")
    if not rows:
        return ["Not counted yet."]
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        parts = r["name"].split(".")
        groups[".".join(parts[1:3]) if parts[1] in ("Electrical", "Mechanics", "Thermal") else parts[1]].append(r)
    steps = (
        sorted({k for r in rows for k in r["reached"]}, key=["read", "translated", "run", "compared"].index)
        if "reached" in rows[0]
        else []
    )
    if steps:
        lines = ["| Part | Models | " + " | ".join(steps) + " |", "|---|--:|" + "--:|" * len(steps)]
        for name, mine in [*sorted(groups.items()), ("**all**", rows)]:
            lines.append(
                f"| {name} | {len(mine)} | " + " | ".join(str(sum(k in r["reached"] for r in mine)) for k in steps) + " |"
            )
        return lines
    lines = ["| Part | Models | Run to their end |", "|---|--:|--:|"]
    for name, mine in [*sorted(groups.items()), ("**all**", rows)]:
        lines.append(f"| {name} | {len(mine)} | {sum(r['ok'] for r in mine)} |")
    why = Counter(r["outcome"] for r in rows if not r["ok"])
    return [*lines, "", "The others end with: " + ", ".join(f"{k} ({n})" for k, n in why.most_common()) + "."]


def agreement() -> list[str]:
    rows = [r for r in rows_of("compare_Modelica.jsonl") if r.get("variables")]
    if not rows:
        return ["Not compared yet."]
    limits = (1e-6, 1e-4, 1e-3, 1e-2)
    ours = [sum(r["most"] <= x for r in rows) for x in limits]
    key = "OpenModelica at its own tolerance"
    lines = [
        f"{len(rows)} models were run with OpenModelica as well (tolerance 1e-10). The table counts the models of which nine out "
        "of ten variables differ by less than the limit, relative to the range of each variable; the neighbourhood of events is "
        "left out. The last line compares OpenModelica with itself: the tolerance of the model against 1e-10. "
        "A difference tells that the tools disagree, not which one is right.",
        "",
        "| Difference below | " + " | ".join(f"{x:.0e}" for x in limits) + " |",
        "|---|" + "--:|" * len(limits),
        "| this package | " + " | ".join(map(str, ours)) + " |",
        "| OpenModelica at the model's tolerance | "
        + " | ".join(str(sum(r[key] is not None and r[key] <= x for r in rows)) for x in limits)
        + " |",
    ]
    far = sorted((r for r in rows if r["most"] > 1e-2), key=lambda r: -r["most"])
    if far:
        lines += ["", "Above 1e-2: " + ", ".join(f"{r['name'].removeprefix('Modelica.')} ({r['most']:.0e})" for r in far) + "."]
    return lines


def speed() -> list[str]:
    file = RESULTS / "speed.json"
    if not file.exists():
        return ["Not measured yet."]
    data = json.loads(file.read_text(encoding="utf-8"))
    lines = [
        "| Model | Translate | Tolerance | Run | Error | Translate (OM) | Tolerance (OM) | Run (OM) | Error (OM) |",
        "|---|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for name, r in data["models"].items():
        if "failed" in r:
            lines.append(f"| {name} | {r['failed']} |||||||||")
            continue
        other = r.get("OpenModelica", {}).get("runs", [])
        mine = [x for x in r["runs"] if x["tolerance"] in (1e-6, 1e-10)]
        theirs = [x for x in other if x["tolerance"] in (1e-6, 1e-10)]
        for i in range(max(len(mine), len(theirs))):
            a, b = mine[i] if i < len(mine) else None, theirs[i] if i < len(theirs) else None
            left = f"{a['translate']:.2g} s | {a['tolerance']:.0e} | {a['run']:.2g} s | {a['error']:.0e}" if a else "|||"
            right = (
                f"{r['OpenModelica']['translate']:.0f} s | {b['tolerance']:.0e} | {b['run']:.2g} s | "
                + (f"{b['error']:.0e}" if b["error"] is not None else "failed")
                if b
                else "|||"
            )
            lines.append(f"| {name if not i else ''} | {left} | {right} |")
    m = data["machine"]
    lines += [
        "",
        f"Processor time of one thread, the best of several runs, on {m['processor']} ({m['system']}, Python {m['python']}"
        + (f", {m['OpenModelica']}" if "OpenModelica" in m else "")
        + "). The error is the largest deviation from a reference at about 100 moments, relative to the range of the variable. "
        "For OpenModelica, translating includes the C compiler, and its own times contain the start of its program (about 0.05 s).",
    ]
    return lines


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    table, fine = language()
    text = "\n".join(
        [
            "# Scoreboard of the Modelica engine",
            "",
            "Written by `benchmarks/scoreboard.py`; do not edit. It covers models that depend on time only. The language for fields "
            "(partial differential equations) is an extension of its own and is not counted here.",
            "",
            "## Modelica Language Specification 3.7",
            "",
            *table,
            "",
            "## Modelica compliance tests",
            "",
            "The suite of the Modelica Association (github.com/modelica/Modelica-Compliance, not part of this repository): models that must "
            "run without a failed assertion, and models that must be refused.",
            "",
            *compliance(),
            "",
            "## Modelica Standard Library 4.1.0",
            "",
            "All classes with a stop time in their `experiment` annotation.",
            "",
            *library(),
            "",
            "### Agreement with OpenModelica",
            "",
            *agreement(),
            "",
            "## Times and errors",
            "",
            *speed(),
            "",
        ]
    )
    if args.check:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        if not same:
            print("benchmarks/scoreboard.md is out of date.")
        return 0 if fine and same else 1
    if not fine:
        return 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
