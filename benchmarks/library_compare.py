"""Results of library models beside those of OpenModelica.

usage: python benchmarks/library_compare.py reference DIR --openmodelica HOME [--only REGEX] [--seconds 3600]
       python benchmarks/library_compare.py compare DIR [--only REGEX] [--limit 60]

`reference` builds every model that this package runs with OpenModelica, runs it with the tolerance 1e-10 and with the one of
the model, and keeps the tables in DIR (outside of the repository; some GB). It goes on where it was stopped. `compare`
simulates the models here and writes benchmarks/results/compare_Modelica.jsonl. The deviation of a variable is the
0.98 quantile of its differences from OpenModelica's table with the tolerance 1e-10, relative to its range, without the
neighbourhood of events. Of a model the median of its variables and the 0.9 quantile are kept. A difference tells that
the tools disagree, not which one is right.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path[:0] = [str(HERE.parent), str(HERE)]


def candidates(only: str) -> list[str]:
    rows = map(json.loads, (RESULTS / "library_Modelica.jsonl").read_text(encoding="utf-8").splitlines())
    return [r["name"] for r in rows if r["ok"] and re.search(only, r["name"])]


def table(path: Path) -> tuple[list[str], np.ndarray]:
    with open(path) as f:
        names = re.findall(r'"([^"]*)"', f.readline())
    return names, np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)[:, : len(names)]


def reference(name: str, where: Path, tool) -> dict:
    folder = Path(tempfile.mkdtemp(prefix="om"))
    record = {"name": name, "outcome": "not built"}
    try:
        build = f'buildModel({name}, outputFormat="csv", fileNamePrefix="m", numberOfIntervals=500);\n'
        (folder / "build.mos").write_text('loadModel(Modelica, {"4.1.0"});\n' + build)
        done = tool.start([tool.omc, "-n=1", "build.mos"], folder, 420)
        program = folder / ("m.exe" if os.name == "nt" else "m")
        if done is None or not program.exists():
            return record
        data = {}
        for key in ("own", "tight"):
            if key == "tight":
                settings = folder / "m_init.xml"
                text = settings.read_text(encoding="utf-8")
                settings.write_text(
                    re.sub(r'\btolerance(\s*)=(\s*)"[^"]*"', 'tolerance = "1e-10"', text, count=1), encoding="utf-8"
                )
            done = tool.start([program, f"-r={key}.csv"], folder, 120)
            if done is not None and "successfully" in done.stdout and (folder / f"{key}.csv").exists():
                try:
                    names, values = table(folder / f"{key}.csv")
                except ValueError:  # a table that was not written to its end
                    continue
                data |= {key: values, f"{key}_names": np.array(names)}
        record["outcome"] = "ok" if "tight" in data else "own tolerance only" if data else "failed"
        if data:
            np.savez_compressed(where / f"{name}.npz", **data)
        return record
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def largest_jump(result) -> float:
    """How much a state changes from the end of one step to the beginning of the next, without an event; relative to its size.
    This shows errors without any other tool."""
    states = [result.column[v.id] for v in result.system.all_states]
    if not states or len(result.begin) < 2 or result.system.reinits:
        return 0.0
    c, t = result.coefficients[:, states], result.begin[1:]

    def value(k: slice) -> np.ndarray:
        h, out = (t - result.origin[k])[:, None], 0.0
        for j in range(c.shape[2] - 1, -1, -1):
            out = out * h + c[k, :, j]
        return out

    a, b = value(slice(None, -1)), value(slice(1, None))
    quiet = ~np.isin(t, result.events)
    size = np.maximum(np.abs(a).max(axis=0), 1e-6)
    return float((np.abs(a - b) / size)[quiet].max(initial=0.0))


def deviations(result, file: Path) -> dict:
    from pdae_asymp.modelica.graph import Node

    z = np.load(file, allow_pickle=False)
    key = "tight" if "tight" in z else "own"
    names, x = z[f"{key}_names"].tolist(), z[key]
    t = x[:, 0]
    span = max(t[-1] - t[0], 1e-30)
    fine = (t >= result.begin[0]) & (t <= result.end)
    fine &= np.concatenate([[True], np.diff(t) > 0]) & np.concatenate([np.diff(t) > 0, [True]])
    for e in result.events:
        fine &= np.abs(t - e) > 1e-4 * span
    if fine.sum() < 3:
        fine = (t >= result.begin[0]) & (t <= result.end)
    other = {}
    if key == "tight" and "own" in z:
        own = z["own"]
        once = np.concatenate([[True], np.diff(own[:, 0]) > 0])
        place = {n: i for i, n in enumerate(z["own_names"].tolist())}
        other = {n: np.interp(t[fine], own[once, 0], own[once, i]) for n, i in place.items()}
    here, there = {}, {}
    for i, n in enumerate(names):
        if i == 0 or n.startswith("$") or n not in result.names or not isinstance(result.names[n], Node):
            continue
        right = x[fine, i]
        scale = max(right.max() - right.min(), 1e-6 * np.abs(right).max(), 1e-9)
        here[n] = float(np.quantile(np.abs(result(n, t[fine]) - right), 0.98) / scale)
        if n in other:
            there[n] = float(np.quantile(np.abs(other[n] - right), 0.98) / scale)
    order = sorted(here, key=lambda n: -here[n] if here[n] == here[n] else -np.inf)
    if not order:
        return {"variables": 0}
    values, others = np.array([here[n] for n in order]), sorted(there.values())
    return {
        "variables": len(order),
        "median": float(values[len(order) // 2]),
        "most": float(values[len(order) // 10]),
        "worst": [[n, here[n]] for n in order[:3]],
        "OpenModelica at its own tolerance": others[len(others) - 1 - len(others) // 10] if others else None,
    }


def one(name: str, where: Path, limit: float) -> dict:
    from pdae_asymp.modelica.api import simulate

    try:
        result = simulate(name, max_time=limit)
        return {"name": name, "outcome": "compared", **deviations(result, where / f"{name}.npz"), "jump": largest_jump(result)}
    except Exception as exc:  # noqa: BLE001 - every kind of failure is counted
        return {"name": name, "outcome": type(exc).__name__, "message": str(exc)[:200]}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=("reference", "compare", "one"))
    p.add_argument("where", type=Path)
    p.add_argument("--openmodelica", metavar="HOME", default=os.environ.get("OPENMODELICAHOME", ""))
    p.add_argument("--only", default="")
    p.add_argument("--limit", type=float, default=60.0)
    p.add_argument("--seconds", type=float, default=float("inf"), help="stop after this time")
    args = p.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if args.task == "one":
        print(json.dumps(one(args.only, args.where, args.limit)))
        return 0
    args.where.mkdir(parents=True, exist_ok=True)
    begun = time.monotonic()
    store = args.where / "log.jsonl" if args.task == "reference" else RESULTS / "compare_Modelica.jsonl"
    done = {r["name"]: r for r in map(json.loads, store.read_text(encoding="utf-8").splitlines())} if store.exists() else {}
    if args.task == "reference":
        from speed import OpenModelica

        tool = OpenModelica(Path(args.openmodelica))
    for name in candidates(args.only):
        if time.monotonic() - begun > args.seconds:
            break
        if args.task == "reference":
            if name in done:
                continue
            done[name] = reference(name, args.where, tool)
        else:
            if not (args.where / f"{name}.npz").exists():
                continue
            command = [sys.executable, __file__, "one", str(args.where), "--only", name, "--limit", str(args.limit)]
            try:
                out = subprocess.run(command, capture_output=True, text=True, timeout=3 * args.limit + 30).stdout
                done[name] = json.loads(out) if out.startswith("{") else {"name": name, "outcome": "died"}
            except subprocess.TimeoutExpired:
                done[name] = {"name": name, "outcome": "TimeLimit"}
        r = done[name]
        print(name, r["outcome"], *(f"{r[k]:.1e}" for k in ("median", "most") if k in r), flush=True)
        store.write_text("".join(json.dumps(done[n]) + "\n" for n in sorted(done)), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
