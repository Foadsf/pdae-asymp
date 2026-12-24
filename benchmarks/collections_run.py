"""Counts for the scoreboard: how many models of a test collection are translated, run and give the right result.

usage: python benchmarks/collections_run.py compliance DIR [--processes 2] [--limit 20] [--only PATTERN]
       python benchmarks/collections_run.py library Modelica [--path DIR] ...
       python benchmarks/collections_run.py compliance DIR --openmodelica HOME

DIR is a copy of https://github.com/modelica/Modelica-Compliance; every test there says whether it must run or be refused,
and names the sections of the specification that it belongs to. The library is found like any other library. The results
go to benchmarks/results/*.jsonl, one line for each model; finished models are not run again unless --again is given.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import faulthandler
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

RESULTS = Path(__file__).with_name("results")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this copy, not an installed one


def compliance_tests(folder: Path) -> list[dict]:
    out = []
    for file in sorted((folder / "ModelicaCompliance").rglob("*.mo")):
        text = file.read_text(encoding="utf-8-sig", errors="replace")
        found = re.search(r"TestCase\s*\((.*?)\)\s*\)", text, re.DOTALL)
        if not found or "shouldPass" not in found.group(1) or "TestCase" == file.stem:
            continue
        within = re.search(r"^\s*within\s+([\w.]+)\s*;", text, re.MULTILINE)
        name = f"{within.group(1)}.{file.stem}" if within else file.stem
        should = re.search(r"shouldPass\s*=\s*(\w+)", found.group(1)).group(1) == "true"
        sections = re.findall(r'"([\w.]+)"', found.group(1))
        out.append({"name": name, "should_pass": should, "sections": sections})
    return out


def library_models(name: str, paths: list[str]) -> list[dict]:
    """All classes with an `experiment` annotation that has a stop time, which marks the examples."""
    from pdae_asymp.modelica import syntax as s
    from pdae_asymp.modelica.library import Library, experiment

    files = Library(paths)
    out = []

    def visit(c: s.Class, path: str) -> None:
        files.load_members(c)
        if "StopTime" in experiment(c) and not c.partial and c.kind in ("model", "block", "class"):
            out.append({"name": path})
        for e in c.elements:
            if isinstance(e, s.Class):
                visit(e, f"{path}.{e.name}")

    top = files.find(name)
    if top is None:
        raise SystemExit(f"The library {name!r} is not found.")
    visit(top, name)
    return out


def attempt(test: dict, paths: list[str], limit: float) -> dict:
    """Translate and run one model."""
    from pdae_asymp.modelica.api import simulate

    faulthandler.dump_traceback_later(2 * limit + 30, exit=True)
    out = dict(test)
    begun, share = time.process_time(), None
    try:
        r = simulate(test["name"], library=paths, max_time=limit)
        out |= {"outcome": "ran", "seconds": round(sum(r.times.values()), 4), **r.counts, "stopped": r.stopped}
        share = r.times["solve"] / sum(r.times.values())
    except Exception as exc:  # noqa: BLE001 - every kind of failure is counted
        out |= {"outcome": type(exc).__name__, "message": str(exc)[:300]}
    finally:
        faulthandler.cancel_dump_traceback_later()
    out["cpu"] = round(time.process_time() - begun, 3)
    if share is not None:
        out["solve"] = round(share * out["cpu"], 4)  # the part of it after the translation
    if "should_pass" in test:
        out["ok"] = (out["outcome"] == "ran") == test["should_pass"] and out["outcome"] not in ("TimeLimit", "TimeoutError")
    else:
        out["ok"] = out["outcome"] == "ran"
    return out


def attempt_openmodelica(test: dict, folder: Path, home: str, limit: float) -> dict:
    """The same with OpenModelica: translate, compile, run."""
    import shutil
    import tempfile

    from speed import OpenModelica

    tool = OpenModelica(Path(home))
    here = Path(tempfile.mkdtemp(prefix="om"))
    out = dict(test)
    begun = time.perf_counter()
    try:
        file = (folder / "ModelicaCompliance" / "package.mo").as_posix()
        own = folder.joinpath(*test["name"].split(".")).with_suffix(".mo").read_text(encoding="utf-8-sig", errors="replace")
        library = "loadModel(Modelica);\n" if re.search(r"\bModelica\.", own) else ""
        text = f'{library}loadFile("{file}");\ngetErrorString();\n'
        text += f'buildModel({test["name"]}, fileNamePrefix="m", outputFormat="empty");\ngetErrorString();\n'
        (here / "build.mos").write_text(text)
        done = tool.start([tool.omc, "-n=1", "build.mos"], here, 6 * limit)
        program = here / ("m.exe" if os.name == "nt" else "m")
        if done is None or not program.exists():
            errors = re.findall(r"Error: ([^\n]*)", done.stdout) if done else []
            out |= {"outcome": "not translated" if done else "TimeLimit", "message": " / ".join(errors)[:300]}
        else:
            done = tool.start([program], here, limit)
            fine = (
                done is not None
                and done.returncode == 0
                and "successfully" in done.stdout
                and "assert" not in done.stdout.lower()
            )
            out |= {"outcome": "ran" if fine else "failed" if done else "TimeLimit"}
            if not fine and done:
                out["message"] = " ".join((done.stdout + done.stderr).split())[:300]
    finally:
        shutil.rmtree(here, ignore_errors=True)
    out["seconds"] = round(time.perf_counter() - begun, 1)
    out["ok"] = (out["outcome"] == "ran") == test["should_pass"] and out["outcome"] != "TimeLimit"
    return out


def follow(tests: list[dict], paths: list[str], limit: float, done: dict[str, dict]) -> None:
    """Give models to a process of its own, one after the other; a model that ends the process counts as `died`."""
    while tests:
        command = [sys.executable, "-u", __file__, "worker", json.dumps(paths), str(limit)]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as p:
            for _ in range(min(len(tests), 100)):
                test = tests.pop(0)
                line = ""
                try:
                    p.stdin.write(json.dumps(test) + "\n")
                    p.stdin.flush()
                    line = p.stdout.readline()
                except OSError:
                    pass
                done[test["name"]] = json.loads(line) if line.startswith("{") else {**test, "outcome": "died", "ok": False}
                if not line:
                    break
            p.stdin.close()


def worker(paths: list[str], limit: float) -> None:
    out, sys.stdout = sys.stdout, sys.stderr
    for line in sys.stdin:
        out.write(json.dumps(attempt(json.loads(line), paths, limit), default=str) + "\n")
        out.flush()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("collection", choices=("compliance", "library"))
    p.add_argument("source", help="directory of the compliance suite, or name of the library")
    p.add_argument("--path", action="append", default=[], help="directory with libraries (repeatable)")
    p.add_argument("--processes", type=int, default=2)
    p.add_argument("--limit", type=float, default=20.0, help="seconds for one model (default 20)")
    p.add_argument("--only", default="", help="regular expression for the names")
    p.add_argument("--again", default="", help="run models again whose name or outcome matches this regular expression")
    p.add_argument("--openmodelica", default="", metavar="HOME", help="run the compliance suite with OpenModelica instead")
    args = p.parse_args(argv)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if args.collection == "compliance":
        folder = Path(args.source).resolve()
        tests, paths, stem = compliance_tests(folder), [str(folder), *args.path], "compliance"
    else:
        tests, paths, stem = library_models(args.source, args.path), args.path, f"library_{args.source}"
    if args.openmodelica:
        if args.collection != "compliance":
            p.error("--openmodelica goes with compliance")
        stem += "_openmodelica"
    tests = [t for t in tests if re.search(args.only, t["name"])]
    RESULTS.mkdir(exist_ok=True)
    store = RESULTS / f"{stem}.jsonl"
    done = {}
    if store.exists():
        done = {r["name"]: r for r in map(json.loads, store.read_text(encoding="utf-8").splitlines())}
    if args.again:
        done = {n: r for n, r in done.items() if not re.search(args.again, f"{n} {r['outcome']}")}
    left = [t for t in tests if t["name"] not in done]
    if args.openmodelica:
        for test in left:
            done[test["name"]] = attempt_openmodelica(test, folder, args.openmodelica, args.limit)
            write(store, done)
        left = []
    parts = [left[k :: args.processes] for k in range(args.processes)]
    with ThreadPoolExecutor(args.processes) as threads:
        jobs = [threads.submit(follow, part, paths, args.limit, done) for part in parts if part]
        while any(not j.done() for j in jobs):
            time.sleep(2)
            write(store, dict(done))
        for j in jobs:
            j.result()
    write(store, done)
    known = {t["name"] for t in tests}
    results = [r for n, r in done.items() if n in known]
    print(f"{sum(r['ok'] for r in results)} of {len(results)} right")
    return 0


def without_paths(text: str) -> str:
    """Directories say something about the machine only."""
    return re.sub(r"(?<![A-Za-z])[A-Za-z]:[/\\\\]+(?:[^\s:\"'|<>\]]*[/\\\\])?|/(?:home|Users|tmp)/[^\s:\"'\]]*/", "", text)


def write(store: Path, done: dict[str, dict]) -> None:
    for r in done.values():
        if "message" in r:
            r["message"] = without_paths(r["message"])
    store.write_text("".join(json.dumps(done[n], default=str) + "\n" for n in sorted(done)), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(json.loads(sys.argv[2]), float(sys.argv[3]))
    else:
        sys.exit(main())
