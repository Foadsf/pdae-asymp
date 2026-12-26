"""Solve the examples of ElmerStudio and of three collections of documents, and write the tables of the site.

    python docs/tools/replicate.py                 # every case, three at a time
    python docs/tools/replicate.py studio          # the cases of one source
    python docs/tools/replicate.py studio:ring     # one case, the others keep their last result
    python docs/tools/replicate.py --jobs 6 studio # more at the same time
    python docs/tools/replicate.py --tables        # only write the tables again

The cases themselves are in the files `cases_*.py`. Nothing is left out: a case without a solution gets a row with
the reason.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Callable

from checkout import own_errors, shown

ROOT = Path(__file__).parents[2]
MODELS = ROOT / "docs/modules/ROOT/attachments"
RESULTS = Path(__file__).with_name("replicate_results.json")
TABLES = ROOT / "docs/modules/ROOT/partials"
SOURCES = ("studio", "series", "elmerdocs", "comsoldocs")


@dataclass
class Want:
    """A number to compare: its name, the reference with its origin, how to get it from the solution, and its format."""

    name: str
    reference: float | None
    origin: str
    of: Callable
    form: str = ".5g"


@dataclass
class Case:
    key: str
    where: str
    title: str
    model: str
    wanted: list[Want]
    options: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    remark: str = ""
    method: str = "auto"
    order: int | None = None


@dataclass
class Open:
    """A case without a solution, or one that is solved elsewhere on the site."""

    where: str
    title: str
    reason: str
    status: str = "open"


def load(source: str):
    sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[2])]  # the package of this checkout, not an installed one
    return importlib.import_module(f"cases_{source}")


def run(source: str, key: str) -> tuple[str, dict]:
    from pdae_asymp import TaylorConfig, parse_modelica_file, solve

    case = next(c for c in load(source).CASES if c.key == key)
    start = time.time()
    try:
        model = parse_modelica_file(MODELS / f"{case.model}", param_overrides=case.params or None)
        options = {"max_seconds": 600, **case.options}
        s = solve(model, case.method, order=case.order, taylor=TaylorConfig(**options))
        took = time.time() - start
        info = getattr(s.raw, "info", None) or {}
        found = {"status": s.status, "error": s.estimated_error, "seconds": round(took, 1), "degree": info.get("degree"),
                 "expansions": info.get("expansions", 1), "values": [float(w.of(s)) for w in case.wanted]}  # fmt: skip
        found["errors"] = own_errors(s, [w.of for w in case.wanted], found["values"])
    except Exception as exc:  # a failure is a result as well
        found = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "seconds": round(time.time() - start, 1)}
    return f"{source}:{key}", found


def show(source: str, name: str, found: dict) -> None:
    case = next(c for c in load(source).CASES if f"{source}:{c.key}" == name)
    if "values" not in found:
        print(f"{name:34s} FAILED {found['seconds']:.0f} s  {found['reason']}", flush=True)
        return
    error = "exact" if found["error"] is None else f"{found['error']:.0e}"
    print(f"{name:34s} {found['status']} err {error} degree {found['degree']} {found['seconds']:.0f} s", flush=True)
    for w, value in zip(case.wanted, found["values"]):
        gap = "" if not w.reference else f"  {100 * (value / w.reference - 1):+.4f} %"
        print(f"    {w.name}: {value:.8g}   reference {w.reference}{gap}", flush=True)


def tables(source: str, results: dict) -> None:
    cases = load(source)
    lines = ['[cols="2,3,3,2,2,1,1,1",options="header"]', "|===", "|Where |Case |Quantity |Reference |Here |Its error |Estimated error |Time (s)", ""]
    for c in cases.CASES:
        r = results.get(f"{source}:{c.key}")
        if r is None:
            continue
        rows = len(c.wanted) if "values" in r else 1
        span = f".{rows}+" if rows > 1 else ""
        note = " + " + "\n" + c.remark if c.remark else ""
        lines += [f"{span}|{c.where}", f"{span}|xref:attachment${c.model}[{c.title}]{note}"]
        if "values" not in r:
            lines += ["|", "|", f"|not solved: {r['reason']}".replace("\n", " "), "|", "|", f"|{r['seconds']:.0f}", ""]
            continue
        for k, (w, ours) in enumerate(zip(c.wanted, r["values"])):
            given = w.origin if w.reference is None else f"{format(w.reference, w.form) if w.reference else 0} ({w.origin})"
            lines += [f"|{w.name}", f"|{given}", f"|{ours:{w.form}}", f"|{shown(r['errors'][k])}"]
            if k == 0:
                bad = r["status"] in ("not_converged", "inconsistent", "underdetermined")
                small = r["error"] is None or r["error"] < 1e-13
                error = "none given" if r["error"] is None and c.method != "auto" else "exact" if small else format(r["error"], ".0e")
                lines += [f"{span}|{error}{', tolerance not reached' if bad else ''}"]
                lines += [f"{span}|{r['seconds']:.0f}"]
        lines.append("")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{source}-solved.adoc").write_text("\n".join([*lines, "|===", ""]), encoding="utf-8", newline="\n")
    lines = ['[cols="3,3,1,5",options="header"]', "|===", "|Where |Case |Status |Remark", ""]
    lines += [f"|{o.where} |{o.title} |{o.status} |{o.reason}" for o in cases.OPEN]
    (TABLES / f"{source}-open.adoc").write_text("\n".join([*lines, "|===", ""]), encoding="utf-8", newline="\n")


def counts(known: dict) -> None:
    """How many cases of every collection are solved, from the results of all scripts that solve cases."""
    lines = ['[cols="4,1,1,1,1,1",options="header"]', "|===", "|Collection |Rows |Solved |Tolerance not reached |Without a solution |Repeated, or nothing to solve", ""]
    total = [0, 0, 0, 0]

    def count(name: str, found: list[dict | None], left: list[str]) -> None:
        other = sum(status != "open" for status in left)
        good = sum(bool(r) and r["status"] in ("converged", "exact", "unique") for r in found)
        far = sum(bool(r) and "values" in r for r in found) - good
        row = [good, far, len(found) - good - far + len(left) - other, other]
        total[:] = [a + b for a, b in zip(total, row)]
        lines.append(f"|{name} |{sum(row)} |{row[0]} |{row[1]} |{row[2]} |{row[3]}")

    sys.path[:0] = [str(Path(__file__).parent)]
    import comsol_cases
    import elmer_cases

    for name, script in (("xref:elmer.adoc[Tutorials of Elmer]", elmer_cases), ("xref:comsol.adoc[COMSOL documents, first list]", comsol_cases)):
        found = json.loads(script.RESULTS.read_text(encoding="utf-8"))
        count(name, [found.get(c[2]) for c in script.CASES], ["open"] * len(script.OPEN))
    names = {"comsoldocs": "xref:comsol.adoc[COMSOL documents, second list]", "studio": "<<elmerstudio,ElmerStudio>>",
             "series": "<<series-solutions,Documents about series solutions>>", "elmerdocs": "<<documents-about-elmer,Documents about Elmer>>"}  # fmt: skip
    for source, name in names.items():
        cases = load(source)
        count(name, [known.get(f"{source}:{c.key}") for c in cases.CASES], [o.status for o in cases.OPEN])
    lines += [f"|*Together* |*{sum(total)}* |*{total[0]}* |*{total[1]}* |*{total[2]}* |*{total[3]}*", "|===", ""]
    (TABLES / "case-counts.adoc").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    sys.modules.setdefault("replicate", sys.modules[__name__])
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    known = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    wanted = [(s, c.key) for s in SOURCES for c in load(s).CASES if not args.names or s in args.names or f"{s}:{c.key}" in args.names]
    if not args.tables:
        with ProcessPoolExecutor(args.jobs) as pool:
            for job in as_completed([pool.submit(run, *w) for w in wanted]):
                name, found = job.result()
                show(name.split(":")[0], name, found)
                known[name] = found
                RESULTS.write_text(json.dumps(dict(sorted(known.items())), indent=1) + "\n", encoding="utf-8", newline="\n")
    for s in SOURCES:
        tables(s, known)
    counts(known)


if __name__ == "__main__":
    main()
