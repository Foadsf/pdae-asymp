"""Processor times for the models of a library, of this package or of OpenModelica.

usage: python benchmarks/library_times.py [--openmodelica HOME] [--every 8] [--only REGEX] [--seconds 3600]

Without `--openmodelica` every model is translated and run by this package in a new process that has read nothing before, as
OpenModelica does it; written to benchmarks/results/times_here.jsonl. (The times of `collections_run.py` are those of a
process that runs many models and reads the library once.) With it:

Every model of benchmarks/results/library_Modelica.jsonl is built with OpenModelica's usual settings and run twice, with the
tolerance of the model and with 1e-10, without writing results. The times are those of all processes together, among them
the C compiler. Written to benchmarks/results/times_openmodelica.jsonl, which also tells which models OpenModelica runs.
Models that are there already are left out. Building a model takes about 45 s, so `--every 8` measures a sample: every eighth
model in the order of the names.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

OURS = """
import json, sys, time
from pdae_asymp.modelica.api import simulate
begun = time.process_time()
r = simulate(sys.argv[1], max_time=float(sys.argv[2]))
used = time.process_time() - begun
solve = used * r.times["solve"] / sum(r.times.values())
print(json.dumps({"stopped": r.stopped, "solve": solve, "process": time.process_time()}))
"""
sys.path[:0] = [str(HERE.parent), str(HERE)]


class Job:
    """The processor time of a program and all that it starts."""

    def __init__(self) -> None:
        if os.name != "nt":
            return
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.CreateJobObjectW.restype = ctypes.c_void_p
        self.job = ctypes.c_void_p(self.api.CreateJobObjectW(None, None))

    def add(self, process: subprocess.Popen) -> None:
        if os.name == "nt":
            self.api.AssignProcessToJobObject(self.job, ctypes.c_void_p(int(process._handle)))

    def seconds(self) -> float:
        if os.name != "nt":
            import resource

            use = resource.getrusage(resource.RUSAGE_CHILDREN)
            return use.ru_utime + use.ru_stime
        times = (ctypes.c_longlong * 6)()  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION begins with user and kernel time
        self.api.QueryInformationJobObject(self.job, 1, ctypes.byref(times), ctypes.sizeof(times), None)
        return (times[0] + times[1]) * 1e-7

    def end(self) -> None:
        if os.name == "nt":
            self.api.TerminateJobObject(self.job, 1)
            self.api.CloseHandle(self.job)


def timed(command: list, folder: Path, env: dict, limit: float) -> tuple[str | None, float]:
    """The output, or None after the time limit, and the processor time."""
    job = Job()
    before = 0.0 if os.name == "nt" else job.seconds()
    with subprocess.Popen(
        command, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
    ) as p:
        job.add(p)
        try:
            out = p.communicate(timeout=limit)[0]
        except subprocess.TimeoutExpired:
            out = None
            job.end()
            p.kill()
            p.communicate()
            return out, limit
    used = job.seconds() - before
    job.end()
    return out, used


def measure(name: str, tool, limit: float) -> dict:
    folder = Path(tempfile.mkdtemp(prefix="om"))
    try:
        (folder / "build.mos").write_text(
            f'loadModel(Modelica, {{"4.1.0"}});\nbuildModel({name}, fileNamePrefix="m", numberOfIntervals=500);\n'
        )
        out, used = timed([str(tool.omc), "-n=1", "build.mos"], folder, tool.env, 600)
        record = {"name": name, "outcome": "ran", "build": round(used, 3)}
        program = folder / ("m.exe" if os.name == "nt" else "m")
        if out is None or not program.exists():
            return record | {"outcome": "not built" if out is not None else "time limit"}
        for key in ("own", "tight"):
            if key == "tight":
                settings = folder / "m_init.xml"
                text = settings.read_text(encoding="utf-8")
                text = re.sub(r'\btolerance(\s*)=(\s*)"[^"]*"', 'tolerance = "1e-10"', text, count=1)
                settings.write_text(text, encoding="utf-8")
            out, used = timed([str(program), "-noemit"], folder, tool.env, limit)
            record[key] = round(used, 3) if out is not None and "successfully" in out else None
        if record["own"] is None:
            record["outcome"] = "failed"
        return record
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def measure_here(name: str, limit: float) -> dict:
    """Everything from the start of Python, and the part after the translation."""
    env = os.environ | {"PYTHONPATH": str(HERE.parent), "OPENBLAS_NUM_THREADS": "1"}
    folder = Path(tempfile.mkdtemp(prefix="pa"))
    try:
        out, used = timed([sys.executable, "-c", OURS, name, str(limit)], folder, env, 3 * limit + 60)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    last = (out or "").strip().splitlines()[-1:]
    if not last or not last[0].startswith('{"stopped"'):
        return {"name": name, "outcome": "failed" if out is not None else "time limit"}
    r = json.loads(last[0])
    return {"name": name, "outcome": "ran", "all": round(max(used, r["process"]), 3), "solve": round(r["solve"], 4)}


def main() -> int:
    from speed import OpenModelica

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--openmodelica", metavar="HOME", default="", help="measure OpenModelica instead")
    p.add_argument("--only", default="")
    p.add_argument("--every", type=int, default=1, metavar="N")
    p.add_argument("--limit", type=float, default=120.0, help="seconds for one run")
    p.add_argument("--seconds", type=float, default=float("inf"), help="stop after this time")
    args = p.parse_args()
    tool, begun = OpenModelica(Path(args.openmodelica)) if args.openmodelica else None, time.monotonic()
    store = RESULTS / ("times_openmodelica.jsonl" if tool else "times_here.jsonl")
    done = {r["name"]: r for r in map(json.loads, store.read_text(encoding="utf-8").splitlines())} if store.exists() else {}
    names = [json.loads(x)["name"] for x in (RESULTS / "library_Modelica.jsonl").read_text(encoding="utf-8").splitlines()]
    for name in sorted(names)[:: args.every]:
        if name in done or not re.search(args.only, name):
            continue
        if time.monotonic() - begun > args.seconds:
            break
        r = done[name] = measure(name, tool, args.limit) if tool else measure_here(name, args.limit)
        print(*r.values(), flush=True)
        store.write_text("".join(json.dumps(done[n]) + "\n" for n in sorted(done)), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
