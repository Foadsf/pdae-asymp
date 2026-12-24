"""Compare with the reference results that the Modelica Association publishes for its standard library.

    python benchmarks/association_results.py fetch DIRECTORY
    python benchmarks/association_results.py compare DIRECTORY [--openmodelica-results DIRECTORY]

The association keeps one result for every example and names the signals that count (computed with Dymola, DASSL and mostly
a tolerance of 1e-6). `fetch` reads them from https://github.com/modelica/MAP-LIB_ReferenceResults and stores these signals
only. The repository names no licence, so nothing of it belongs into this project.

Two numbers for each model, both for the worst of its signals and relative to the range of the signal: `typical` is the
median of the distances at the same moments; `tube` is the largest distance from all values that our result has within
0.2 % of the simulated time, so that a jump may come slightly earlier or later. With results of OpenModelica (see
library_compare.py) the same numbers are computed for them, at the moments that these results have; the reference is
interpolated between its own moments then, which costs some accuracy. For a fair comparison `sampled` holds the numbers of
our result when it is known at the moments of OpenModelica only and measured in exactly this way.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
STORE = HERE / "results" / "association_Modelica.jsonl"
SOURCE = "https://raw.githubusercontent.com/modelica/MAP-LIB_ReferenceResults"
WIDTH = 0.002  # of the simulated time


def load(address: str) -> bytes:
    request = urllib.request.Request(address, headers={"Accept-Encoding": "gzip"})
    with urllib.request.urlopen(request, timeout=300) as answer:
        data = answer.read()
        return gzip.decompress(data) if answer.headers.get("Content-Encoding") == "gzip" else data


def fetch(name: str, version: str, where: Path) -> str:
    """Store the signals that count as DIRECTORY/NAME.npz."""
    base = "/".join([SOURCE, version, *map(urllib.parse.quote, name.split("."))])
    try:
        wanted = load(f"{base}/comparisonSignals.txt").decode().split("\n")
        lines = load(f"{base}/{name.rsplit('.', 1)[1]}.csv").decode().splitlines()
    except urllib.error.HTTPError as exc:
        return f"no reference ({exc.code})"
    header = next(csv.reader([lines[0]]))
    place = {n.replace(" ", ""): i for i, n in enumerate(header)}
    signals = [s for s in dict.fromkeys(x.strip().replace(" ", "") for x in wanted) if s and s != "time" and s in place]
    x = np.loadtxt(lines[1:], delimiter=",", usecols=[0, *(place[s] for s in signals)], ndmin=2)
    missing = [s for s in map(str.strip, wanted) if s and s.replace(" ", "") not in place]
    np.savez_compressed(where / f"{name}.npz", names=np.array(signals, dtype=str), values=x)
    return f"{len(signals)} signals, {len(x)} moments" + (f", not there: {missing[:3]}" if missing else "")


def distances(right: np.ndarray, at: np.ndarray, grid: np.ndarray, ours: np.ndarray, beside: list, scale: float) -> tuple:
    """The median distance at the same moments, and the largest one from the values of the neighbourhood."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d

    if not np.isfinite(ours).all() or not np.isfinite(beside).all():
        return float("inf"), float("inf")
    n = 2 * int(np.ceil(WIDTH * (len(grid) - 1))) + 3
    k = np.clip(np.searchsorted(grid, at), 0, len(grid) - 1)
    high, low = maximum_filter1d(ours, n, mode="nearest")[k], minimum_filter1d(ours, n, mode="nearest")[k]
    high, low = np.maximum(high, np.max(beside, axis=0)), np.minimum(low, np.min(beside, axis=0))  # the peak before a jump
    outside = np.maximum(np.maximum(right - high, low - right), 0.0)
    return float(np.median(np.abs(right - beside[0])) / scale), float(outside.max() / scale)


def size(x: np.ndarray) -> float:
    return max(x.max() - x.min(), 1e-6 * np.abs(x).max(), 1e-9)


def lasting(t: np.ndarray) -> np.ndarray:
    """Without the values that exist only while the equations are solved again and again at one moment. At the start only the
    last one counts: OpenModelica also writes those before the first event, other tools do not."""
    same = np.diff(t) <= 0
    out = ~(np.concatenate([[False], same]) & np.concatenate([same, [False]]))
    out[: np.count_nonzero(np.logical_and.accumulate(same))] = False
    return out


def measure(names: list[str], x: np.ndarray, value, end: float, sizes: dict[str, float]) -> dict:
    """The distances of the columns of x from `value(name, times)`, which may be None."""
    if x[-1, 0] > x[0, 0]:  # what happens at the very end may be shown or not
        x = x[(x[:, 0] < end - 1e-9 * (end - x[0, 0])) & lasting(x[:, 0])]
    t = x[:, 0]
    grid = np.linspace(t[0], t[-1], 20001)
    found = {}
    for i, n in enumerate(names):
        ours = value(n, grid)
        if ours is not None:
            near = [t + s * (t[-1] - t[0]) for s in (0.0, 1e-8, -1e-8, 1e-7, -1e-7, 1e-6, -1e-6, 1e-5, -1e-5)]
            beside = [np.asarray(value(n, np.clip(x, t[0], t[-1])), dtype=float) for x in near]
            found[n] = distances(x[:, i + 1], t, grid, np.asarray(ours, dtype=float), beside, sizes[n])
    if not found:
        return {"signals": 0}
    worst = sorted(found, key=lambda n: -found[n][1])
    return {
        "signals": len(found),
        "missing": [n for n in names if n not in found][:5],
        "typical": max(a for a, _ in found.values()),
        "tube": found[worst[0]][1],
        "worst": [[n, *found[n]] for n in worst[:3]],
    }


def one(name: str, where: Path, limit: float, other: Path | None) -> dict:
    from pdae_asymp.modelica.api import simulate
    from pdae_asymp.modelica.graph import Node

    z = np.load(where / f"{name}.npz", allow_pickle=False)
    names, x = z["names"].tolist(), z["values"]
    sizes = {n: size(x[:, i + 1]) for i, n in enumerate(names)}
    out: dict = {"name": name}
    y = None
    if other is not None and (other / f"{name}.npz").exists():
        o = np.load(other / f"{name}.npz", allow_pickle=False)
        key = "tight" if "tight" in o else "own"
        place, y = {n.replace(" ", ""): i for i, n in enumerate(o[f"{key}_names"].tolist())}, o[key]
        there, stays = [n for n in names if n in place], lasting(x[:, 0])

        def right(n: str, t: np.ndarray) -> np.ndarray:
            return np.interp(t, x[stays, 0], x[stays, names.index(n) + 1])

        out["OpenModelica"] = measure(there, y[:, [0, *(place[n] for n in there)]], right, x[-1, 0], sizes)
    try:
        r = simulate(name, max_time=limit)
    except Exception as exc:  # noqa: BLE001 - every kind of failure is counted
        return {**out, "outcome": type(exc).__name__, "message": str(exc)[:200]}
    known = {n.replace(" ", ""): n for n in r.names}

    def ours(n: str, t: np.ndarray) -> np.ndarray | None:
        if n not in known:
            return None
        v = r.names[known[n]]
        return (
            r(known[n], np.clip(t, r.begin[0], r.end)) if isinstance(v, Node) else np.full(len(t), float(getattr(v, "index", v)))
        )

    if y is not None:
        t, span = y[:, 0], r.end - r.begin[0]
        first, second = np.append(np.diff(t) <= 0, False), np.insert(np.diff(t) <= 0, 0, False)
        t = t + 1e-9 * span * (second.astype(float) - first)  # the two values of a jump
        columns = {n: v for n in there if (v := ours(n, t)) is not None}
        table = np.column_stack([y[:, 0], *columns.values()])
        out["sampled"] = measure(list(columns), table, right, min(float(r.end), x[-1, 0]), sizes)
    return {**out, "outcome": "compared", "end": float(r.end), **measure(names, x, ours, float(r.end), sizes)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=("fetch", "compare", "one"))
    p.add_argument("where", type=Path)
    p.add_argument("--version", default="v4.1.0", help="tag of the reference results")
    p.add_argument("--openmodelica-results", type=Path, metavar="DIRECTORY")
    p.add_argument("--only", default="")
    p.add_argument("--limit", type=float, default=90.0)
    p.add_argument("--seconds", type=float, default=float("inf"), help="stop after this time")
    args = p.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if args.task == "one":
        print(json.dumps(one(args.only, args.where, args.limit, args.openmodelica_results)))
        return 0
    args.where.mkdir(parents=True, exist_ok=True)
    begun = time.monotonic()
    if args.task == "fetch":
        from library_compare import candidates

        for name in candidates(args.only):
            if time.monotonic() - begun > args.seconds:
                break
            if not (args.where / f"{name}.npz").exists():
                print(name, fetch(name, args.version, args.where), flush=True)
        return 0
    done = {r["name"]: r for r in map(json.loads, STORE.read_text(encoding="utf-8").splitlines())} if STORE.exists() else {}
    for file in sorted(args.where.glob(f"{args.only}*.npz")):
        if time.monotonic() - begun > args.seconds:
            break
        name = file.stem
        command = [sys.executable, __file__, "one", str(args.where), "--only", name, "--limit", str(args.limit)]
        if args.openmodelica_results:
            command += ["--openmodelica-results", str(args.openmodelica_results)]
        try:
            out = subprocess.run(command, capture_output=True, text=True, timeout=3 * args.limit + 60).stdout
            done[name] = json.loads(out) if out.startswith("{") else {"name": name, "outcome": "died"}
        except subprocess.TimeoutExpired:
            done[name] = {"name": name, "outcome": "TimeLimit"}
        r, o = done[name], done[name].get("OpenModelica", {})
        print(name, r["outcome"], *(f"{x[k]:.1e}" for x in (r, o) for k in ("typical", "tube") if k in x), flush=True)
        STORE.write_text("".join(json.dumps(done[n]) + "\n" for n in sorted(done)), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
