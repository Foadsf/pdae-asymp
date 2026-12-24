"""Times and true errors of the engine for models of time only, and of OpenModelica for the same models.

usage: python benchmarks/speed.py [names...] [--library DIR] [--openmodelica DIR] [--repeat 3]

Every model is run with several tolerances. The error is the largest deviation of any variable of the comparison at 101
moments from a reference, relative to the range of that variable. The reference is a formula where there is one, else the
engine itself with the tolerance 1e-13; where OpenModelica takes part, its result with the tolerance 1e-12 is compared with
that reference as well, so a common mistake of one tool shows. Times are processor times of the fastest of several runs:
`translate` is everything before the first step (for OpenModelica including the C compiler), `run` is the rest.
"""

# ruff: noqa: E501 - tables and texts
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # this copy, not an installed one

# name: (file or None for the library, class, end, variables that are compared)
MODELS: dict[str, tuple] = {
    "pendulum": ("pendulum.mo", "Pendulum", 10.0, ["x", "y", "f"]),
    "robertson": ("robertson.mo", "Robertson", 40.0, ["a", "b", "c"]),
    "ladder 15": ("ladder.mo", "Ladder15", 100.0, ["c[1].v", "c[5].v", "c[10].v"]),
    "ladder 200": ("ladder.mo", "Ladder200", 100.0, ["c[1].v", "c[5].v", "c[10].v"]),
    "ladder 1000": ("ladder.mo", "Ladder1000", 100.0, ["c[1].v", "c[5].v", "c[10].v"]),
    "bouncing ball": ("ball.mo", "Ball", 2.0, ["h"]),
    "three bodies": ("bodies.mo", "ThreeBodies", 17.0652165601579625588917206249, ["x[1]", "y[1]"]),
    "coupled clutches": (None, "Modelica.Mechanics.Rotational.Examples.CoupledClutches", 1.5, ["J1.w", "J2.w", "J3.w", "J4.w"]),
    "Cauer low pass": (None, "Modelica.Electrical.Analog.Examples.CauerLowPassAnalog", 60.0, ["C1.v", "C5.v"]),
    "rectifier": (None, "Modelica.Electrical.Analog.Examples.Rectifier", 0.1, ["uDC", "Losses"]),
    "PID controller": (None, "Modelica.Blocks.Examples.PID_Controller", 4.0, ["inertia1.w", "inertia2.w"]),
    "double pendulum": (None, "Modelica.Mechanics.MultiBody.Examples.Elementary.DoublePendulum", 3.0, ["revolute1.phi", "revolute2.phi"]),
    "four-bar linkage": (None, "Modelica.Mechanics.MultiBody.Examples.Loops.Fourbar1", 5.0, ["j1.phi", "j2.s"]),
    "induction machine": (None, "Modelica.Electrical.Machines.Examples.InductionMachines.IMC_DOL", 1.5, ["aimc.wMechanical", "aimc.tauElectrical"]),
    "robot": (None, "Modelica.Mechanics.MultiBody.Examples.Systems.RobotR3.FullRobot", 2.0, ["mechanics.q[1]", "mechanics.q[2]", "mechanics.q[3]"]),
    "heat losses": (None, "Modelica.Mechanics.Rotational.Examples.HeatLosses", 1.0, ["inertia1.w", "inertia5.w"]),
}  # fmt: skip


def source(file: str | None, name: str) -> tuple[str, str | None]:
    return (name, None) if file is None else (str(HERE / "models" / file), name)


def points(events: list[float], start: float, stop: float) -> np.ndarray:
    """101 moments, none of them close to an event, where every tool has its own opinion about the value."""
    t = np.linspace(start, stop, 101)
    near = np.array(events) if events else np.array([math.inf])
    gap = np.min(np.abs(t[:, None] - near[None, :]), axis=1)
    return t[gap > 1e-3 * (stop - start)]


def deviation(got: np.ndarray, right: np.ndarray) -> float:
    scale = np.maximum(np.max(right, axis=1) - np.min(right, axis=1), 1e-9 * np.max(np.abs(right), axis=1) + 1e-300)
    return float(np.max(np.max(np.abs(got - right), axis=1) / scale))


def own(
    name: str, libraries: list[str], tolerances: list[float], repeat: int
) -> tuple[dict, np.ndarray, np.ndarray, list[float]]:
    """Times and errors of this package."""
    from pdae_asymp.modelica.api import load
    from pdae_asymp.modelica.simulate import simulate

    file, model, stop, names = MODELS[name]
    where, which = source(file, model)
    best = math.inf
    for _ in range(repeat):
        begun = time.process_time()
        flat = load(where, which, library=libraries)
        best = min(best, time.process_time() - begun)
    reference = simulate(flat, stop=stop, tolerance=1e-13)
    t = points(reference.events, reference.begin[0], stop)
    right = np.array([reference(n, t) for n in names])
    rows = []
    for tolerance in tolerances:
        prepare = run = math.inf
        for _ in range(repeat):
            begun = time.process_time()
            r = simulate(flat, stop=stop, tolerance=tolerance)
            total = time.process_time() - begun
            solve = r.times["solve"] + r.times["initialise"]
            prepare, run = min(prepare, total - solve), min(run, solve)
        rows.append(
            {
                "tolerance": tolerance,
                "translate": round(best + prepare, 4),
                "run": round(run, 5),
                "error": deviation(np.array([r(n, t) for n in names]), right),
                **r.counts,
                "method": r.method,
            }
        )
    return {"runs": rows}, t, right, reference.events


# ------------------------------------------------------------------------------------------------ OpenModelica


class OpenModelica:
    """Builds models with omc and runs the programs it makes."""

    def __init__(self, home: Path) -> None:
        self.home = home
        more = [home / "bin", home / "tools/msys/ucrt64/bin", home / "tools/msys/usr/bin"]
        path = os.pathsep.join([*(str(p) for p in more if p.is_dir()), os.environ["PATH"]])
        self.env = os.environ | {"OPENMODELICAHOME": str(home), "PATH": path, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        self.omc = home / "bin" / ("omc.exe" if os.name == "nt" else "omc")

    def start(self, command: list, folder: Path, limit: float) -> subprocess.CompletedProcess | None:
        """Run a program with all that it starts; None if it does not end in time."""
        with subprocess.Popen(
            command, cwd=folder, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace"
        ) as p:
            try:
                out, err = p.communicate(timeout=limit)
            except subprocess.TimeoutExpired:
                if os.name == "nt":  # the compiler is a grandchild
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
                p.kill()
                p.communicate()
                return None
            return subprocess.CompletedProcess(command, p.returncode, out, err)

    def version(self) -> str:
        return subprocess.run([self.omc, "--version"], env=self.env, capture_output=True, text=True).stdout.strip()

    def build(self, folder: Path, file: str | None, model: str, names: list[str], limit: float) -> tuple[Path | None, float, str]:
        only = "|".join(re.sub(r"[.\[\]]", ".", n) for n in names)  # writing the other variables would cost most of the time
        text = 'loadModel(Modelica, {"4.1.0"});\n' if file is None else f'loadFile("{(HERE / "models" / file).as_posix()}");\n'
        text += f'buildModel({model}, outputFormat="csv", fileNamePrefix="m", numberOfIntervals=500, variableFilter="{only}");\ngetErrorString();\n'
        (folder / "build.mos").write_text(text)
        begun = time.perf_counter()
        done = self.start([self.omc, "-n=1", "build.mos"], folder, limit)
        if done is None:
            return None, limit, "time limit"
        program = folder / ("m.exe" if os.name == "nt" else "m")
        return (program if program.exists() else None), time.perf_counter() - begun, done.stdout[-500:]

    def run(
        self, program: Path, tolerance: float, stop: float, t: np.ndarray, names: list[str], limit: float = 120.0
    ) -> tuple[float, np.ndarray | None]:
        """The time that the program reports for the simulation, and the values at `t` (interpolated by cubics)."""
        folder = program.parent
        settings = folder / "m_init.xml"
        text = settings.read_text(encoding="utf-8")
        for key, value in (("tolerance", tolerance), ("stopTime", stop), ("stepSize", stop / 5000)):
            text = re.sub(rf'\b{key}(\s*)=(\s*)"[^"]*"', f'{key} = "{value!r}"', text, count=1)
        settings.write_text(text, encoding="utf-8")
        done = self.start([program, "-r=out.csv", "-lv=LOG_STATS"], folder, limit)
        if done is None:
            return limit, None
        found = re.search(r"([\d.eE+-]+)s\s*\[\s*[\d.]+%\]\s*total", done.stdout)
        table = folder / "out.csv"
        if "successfully" not in done.stdout or not table.exists():
            return math.nan, None
        with open(table) as handle:
            head = re.findall(r'"([^"]*)"', handle.readline())
        data = np.loadtxt(table, delimiter=",", skiprows=1)
        keep = np.concatenate([[True], np.diff(data[:, 0]) > 0])
        data = data[keep]
        return float(found.group(1)) if found else math.nan, np.array(
            [cubic(t, data[:, 0], data[:, head.index(n)]) for n in names]
        )


def cubic(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Values between the rows of a table from the four rows around, so that the table does not limit the accuracy."""
    k = np.clip(np.searchsorted(x, t) - 2, 0, len(x) - 4)
    out = np.zeros(len(t))
    for i in range(4):
        part = y[k + i].copy()
        for j in range(4):
            if j != i:
                part *= (t - x[k + j]) / (x[k + i] - x[k + j])
        out += part
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help=f"some of: {', '.join(MODELS)}")
    p.add_argument("--library", action="append", default=[], metavar="DIR")
    p.add_argument("--openmodelica", metavar="DIR", default=os.environ.get("OPENMODELICAHOME", ""))
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--output", default=str(HERE / "results" / "speed.json"))
    args = p.parse_args()
    if unknown := set(args.names) - set(MODELS):
        p.error(f"unknown: {', '.join(sorted(unknown))}")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    out = Path(args.output)
    done = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"models": {}}
    other = OpenModelica(Path(args.openmodelica)) if args.openmodelica else None
    done["machine"] = {"processor": platform.processor(), "system": platform.system(), "python": platform.python_version()}
    if other:
        done["machine"]["OpenModelica"] = other.version()
    for name in args.names or MODELS:
        file, model, stop, names = MODELS[name]
        try:
            record, t, right, _ = own(name, args.library, [1e-6, 1e-8, 1e-10, 1e-12], args.repeat)
        except Exception as exc:  # noqa: BLE001 - a failure belongs into the table
            done["models"][name] = {"model": model, "failed": f"{type(exc).__name__}: {exc}"[:300]}
            print(name, done["models"][name])
            continue
        record |= {"model": model, "stop": stop}
        if other:
            folder = Path(tempfile.mkdtemp(prefix="om"))
            try:
                program, seconds, message = other.build(folder, file, model, names, 600)
                rows = []
                if program:
                    for tolerance in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
                        runs = [other.run(program, tolerance, stop, t, names) for _ in range(args.repeat)]
                        best = min(runs, key=lambda r: r[0] if r[0] == r[0] else math.inf)
                        rows.append(
                            {
                                "tolerance": tolerance,
                                "run": best[0],
                                "error": None if best[1] is None else deviation(best[1], right),
                            }
                        )
                record["OpenModelica"] = {"translate": round(seconds, 2), "runs": rows} | ({} if program else {"failed": message})
            finally:
                shutil.rmtree(folder, ignore_errors=True)
        done["models"][name] = record
        print(name)
        for tool, rows in (("  own", record["runs"]), ("  OpenModelica", record.get("OpenModelica", {}).get("runs", []))):
            for r in rows:
                print(
                    f"{tool:15} tol {r['tolerance']:.0e}  run {r['run']:.4g} s  error {r['error'] if r['error'] is None else format(r['error'], '.1e')}"
                )
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(done, indent=1), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
