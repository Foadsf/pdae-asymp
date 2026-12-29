"""The report of a model of time only on the command line."""

from __future__ import annotations

import argparse
import csv
from fnmatch import fnmatchcase
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from . import graph as g
from .api import load, simulate
from .evaluate import TimeLimit
from .graph import NotDetermined, Var
from .kernel import compiled
from .reduce import reduce_model
from .simulate import NoSolution, Result
from .studies import Study, study

FEW = 30  # variables in the text unless all are asked for

# Options of the other engine, with their defaults; none is ignored silently.
_OTHERS = {
    "compare": None, "integral": None, "range": None, "degree": None, "basis": None, "guess": 0.0, "eigenvalues": 6, "near": 0.0,
    "order": None, "center": None, "perturb": None, "show_recurrence": False, "pade": None, "verify": False, "truncation": "auto",
    "projection": "strict", "solver": "auto", "overdetermined": "error", "inspect_step": False, "step_param": [],
    "bc_method": "auto",
    "bc_points": 8,
}  # fmt: skip


def run(args: argparse.Namespace) -> int:
    """Solve and report; the exit status."""
    for name, usual in _OTHERS.items():
        if getattr(args, name) != usual:
            raise ValueError(f"--{name.replace('_', '-')} is not available for models of time only (--engine time).")
    if args.method not in ("auto", "explicit", "implicit"):
        raise ValueError(f"--method {args.method} is not available with --engine time; choose auto, explicit or implicit.")
    if args.format not in ("text", "json"):
        raise ValueError(f"--format {args.format} is not available with --engine time; choose text or json.")
    if args.grid_points < 2:
        raise ValueError("--grid-points must be at least 2")
    changes = {}
    for item in args.param or []:
        name, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--param expects NAME=EXPR, got {item!r}")
        changes[name.strip()] = value.strip()
    asked = {"parameters": changes, "library": args.library or (), "max_time": args.max_time, "foreign": args.foreign_code}
    points = [_moment(p) for p in args.eval_points or []]
    if args.vary:
        return _study(args, points, asked)
    if args.processes != 1:
        raise ValueError("--processes shares the cases of --vary; one simulation is computed by one process.")
    if args.check:
        _write(args, _analysis(load(args.file, args.model, units=True, **asked)))
        return 0
    result = simulate(
        args.file, args.model, start=args.start, stop=args.stop, tolerance=1e-10 if args.tol is None else args.tol,
        method=args.method,
        **asked,
    )  # fmt: skip
    for t in points:
        if not result.begin[0] <= t <= result.end:
            raise ValueError(f"--eval: the time must lie between {result.begin[0]:g} and {result.end:g}")
    _write(args, _json(result, args.show, points) if args.format == "json" else _text(result, args.show, points, args.verbose))
    if args.export_csv:
        _csv(result, args.show, Path(args.export_csv).expanduser().resolve(), args.grid_points)
    if args.plot:
        _plot(result, args.show, Path(args.plot).expanduser().resolve())
    return 0


def _values(item: str) -> tuple[str, np.ndarray]:
    name, sep, text = item.partition("=")
    try:
        if text.count(":") == 2:
            first, last, number = text.split(":")
            values = np.linspace(float(first), float(last), int(number))
        else:
            values = np.array([float(x) for x in text.split(",")])
    except ValueError:
        sep = ""
        values = np.zeros(0)
    if not sep or not name.strip() or not len(values):
        raise ValueError(f"--vary expects NAME=10,20,50 or NAME=FIRST:LAST:NUMBER, got {item!r}")
    return name.strip(), values


def _study(args: argparse.Namespace, points: list[float], asked: dict[str, Any]) -> int:
    """One line for each case."""
    for name in ("check", "plot"):
        if getattr(args, name):
            raise ValueError(f"--{name} is not available with --vary.")
    if not args.show:
        raise ValueError("--vary needs the variables of the output: --show NAME")
    found = study(
        args.file, args.model, vary=dict(map(_values, args.vary)), outputs=args.show, times=points or None,
        start=args.start, stop=args.stop, tolerance=1e-10 if args.tol is None else args.tol, method=args.method,
        processes=args.processes, **asked,
    )  # fmt: skip
    _write(args, _study_json(found) if args.format == "json" else _study_text(found))
    if args.export_csv:
        path = Path(args.export_csv).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows(_study_rows(found, repr))
    return 3 if any(found.problems) else 0


def _study_rows(s: Study, form: Any) -> list[list[str]]:
    moments = [] if math.isnan(s.times[0]) else ["time"]
    rows = [[*s.parameters[0], *moments, *s.values]]
    for i, case in enumerate(s.parameters):
        for k, t in enumerate(s.times):
            rows.append(
                [form(float(x)) for x in (*case.values(), *([t] if moments else []), *(v[i, k] for v in s.values.values()))]
            )
    return rows


def _study_text(s: Study) -> str:
    rows = _study_rows(s, lambda x: f"{x:.9g}")
    width = [max(map(len, column)) for column in zip(*rows)]
    once = f"translated for each case, since {s.reason}" if s.reason else "translated once"
    if not s.reason and s.translated:
        once += f", and again for {len(s.translated)} case(s)"
    lines = [f"=== {len(s)} case(s), {once} ==="]
    lines += ["  ".join(x.rjust(w) for x, w in zip(row, width)) for row in rows]
    lines += [f"  [!] case {i + 1}: {p}" for i, p in enumerate(s.problems) if p]
    return "\n".join(lines)


def _study_json(s: Study) -> str:
    def plain(x: float) -> float | None:
        return x if math.isfinite(x) else None

    cases = [
        {"parameters": case, "problem": s.problems[i] or None, "info": s.counts[i], "seconds": round(s.seconds[i], 6),
         "values": {name: [plain(float(x)) for x in v[i]] for name, v in s.values.items()}}
        for i, case in enumerate(s.parameters)
    ]  # fmt: skip
    times = None if math.isnan(s.times[0]) else s.times.tolist()
    return json.dumps({"engine": "time", "times": times, "translated again": len(s.translated), "cases": cases}, indent=2)


def execute(args: argparse.Namespace) -> int:
    """Run, with messages instead of exceptions."""
    try:
        return run(args)
    except MemoryError as exc:
        print(f"Not solved: {str(exc) or 'There is not enough memory.'}", file=sys.stderr)
        return 3
    except (OSError, SyntaxError, ValueError) as exc:
        code = status_of(exc)
        print(f"{('Error', 'Ill-posed model', 'Not solved')[code - 1]}: {exc}", file=sys.stderr)
        return code


def status_of(exc: Exception) -> int:
    """1 invalid input, 2 contradictory or missing equations, 3 not solved"""
    return 2 if isinstance(exc, NotDetermined) else 3 if isinstance(exc, (NoSolution, TimeLimit, TimeoutError)) else 1


def _write(args: argparse.Namespace, text: str) -> None:
    if args.output:
        out = Path(args.output).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _moment(text: str) -> float:
    name, sep, value = text.rpartition("=")
    try:
        t = float(value)
    except ValueError:
        t = math.nan
    if sep and name.strip() not in ("t", "time") or math.isnan(t):
        raise ValueError(f"--eval expects time=NUMBER, got {text!r}")
    return t


# ------------------------------------------------------------------------------------------------- variables


def chosen(result: Result, patterns: list[str] | None, few: bool = False) -> list[Var]:
    """The variables that are asked for, else all that change (`few`: the states and those of the model itself)."""
    known = [v for v in result.system.flat.variables if v.type != "S"]
    if patterns:
        found = [v for v in known if any(v.name == p or fnmatchcase(v.name, p.replace("[", "[[]")) for p in patterns)]
        for p in patterns:
            if not any(v.name == p or fnmatchcase(v.name, p.replace("[", "[[]")) for v in found):
                raise ValueError(f"--show: no variable matches {p!r}")
        return found
    changing = [v for v in known if v.variability not in ("parameter", "constant") and not v.protected]
    if not few:
        return changing
    states = {x.id for x in result.system.states}
    first = [v for v in changing if "." not in v.name or v.id in states]
    return first or changing


def _plain(v: Var, x: float) -> Any:
    """A number of the kernel as a value of the variable's type."""
    if not math.isfinite(x):
        return None
    if v.type == "R":
        return x
    k = round(x)
    if v.type == "B":
        return bool(k)
    return v.enum.names[k - 1] if v.type == "E" and v.enum else k


def _shown(v: Var, x: float) -> str:
    value = _plain(v, x)
    if value is None:
        return "no value"
    if isinstance(value, bool):
        return "true" if value else "false"
    unit = f" {v.unit}" if v.type == "R" and v.unit and isinstance(v.unit, str) and v.unit != "1" else ""
    return (f"{value:.12g}" if isinstance(value, float) else str(value)) + unit


# --------------------------------------------------------------------------------------------------- reports


def _text(result: Result, patterns: list[str] | None, points: list[float], verbose: bool) -> str:
    c = result.counts
    stopped = f", then stopped: {result.stopped}" if result.stopped else ""
    lines = [
        f"=== Model: {result.system.flat.name} ===",
        f"Status        : solved from t = {result.begin[0]:g} to {result.end:g}{stopped}",
        f"Method        : {result.method}; {c['steps']} step(s), {c['events']} event(s)",
        f"Size          : {c['states']} state(s), {c['unknowns']} unknown(s) after equal variables are removed",
        f"Kernel        : {'compiled' if compiled() else 'Python (slow; the compiled one is missing)'}",
    ]  # fmt: skip
    if verbose:
        lines.append("Time          : " + ", ".join(f"{k} {v:.3g} s" for k, v in result.times.items()))
    lines += [f"  [!] {w}" for w in result.warnings]
    names = chosen(result, patterns, few=not verbose)
    shown = names if verbose or patterns else names[:FEW]
    for t in points or [result.end]:
        lines += ["", f"--- Values at t = {t:g} ---"]
        lines += [f"  {v.name} = {_shown(v, float(result(v.name, t)))}" for v in shown]
        if len(shown) < len(names):
            lines.append(f"  and {len(names) - len(shown)} more; choose with --show PATTERN, or see all with --verbose")
    return "\n".join(lines)


def _json(result: Result, patterns: list[str] | None, points: list[float]) -> str:
    names = chosen(result, patterns)
    out: dict[str, Any] = {
        "model": result.system.flat.name, "engine": "time", "method": result.method, "status": "unique",
        "kernel": "compiled" if compiled() else "python", "start": float(result.begin[0]), "stop": result.end,
        "stopped": result.stopped,
        "warnings": result.warnings, "info": result.counts, "seconds": {k: round(v, 6) for k, v in result.times.items()},
        "events": result.events[:1000],
    }  # fmt: skip
    records = [{"time": t, **{v.name: _plain(v, float(result(v.name, t))) for v in names}} for t in points or [result.end]]
    out["evaluation"] = records[0] if len(records) == 1 else records
    return json.dumps(out, indent=2, allow_nan=False)


def _csv(result: Result, patterns: list[str] | None, path: Path, points: int) -> None:
    names = chosen(result, patterns)
    t = np.linspace(result.begin[0], result.end, points)
    columns = [result(v.name, t) for v in names]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        rows = csv.writer(handle)
        rows.writerow(["time", *(v.name for v in names)])
        rows.writerows([repr(float(x)) for x in row] for row in zip(t, *columns))


def _plot(result: Result, patterns: list[str] | None, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise ValueError("--plot needs matplotlib: pip install 'pdae-asymp[plot]'") from None
    names = chosen(result, patterns, few=True)[:12]
    units = list(dict.fromkeys(v.unit if isinstance(v.unit, str) else "" for v in names))
    t = np.unique(
        np.concatenate(
            [np.linspace(result.begin[0], result.end, 2001), result.begin[:20000], np.nextafter(result.begin[1:20000], -math.inf)]
        )
    )
    fig, axs = plt.subplots(len(units), 1, figsize=(7, 2.6 * len(units) + 0.8), squeeze=False, sharex=True)
    for ax, unit in zip(axs.flat, units):
        for v in names:
            if (v.unit if isinstance(v.unit, str) else "") == unit:
                ax.plot(t, result(v.name, t), label=v.name, linewidth=1.3)
        ax.set_ylabel(unit)
        ax.legend(fontsize="small")
        ax.grid(alpha=0.3)
    axs.flat[-1].set_xlabel("time")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _analysis(flat: Any) -> str:
    """What the solver understood, without solving."""
    system = reduce_model(flat)
    unknowns, equations = flat.counts()
    lines = [
        f"=== Model: {flat.name} ===", f"Declared      : {unknowns} unknown(s), {equations} equation(s)",
        f"Reduced       : {len(system.unknowns)} unknown(s) after equal variables are removed",
        f"States        : {len(system.states)}",
    ]  # fmt: skip
    lines += [f"  {x.name if isinstance(x, Var) else g.text(x)}" for x in system.states[:FEW]]
    if len(system.states) > FEW:
        lines.append(f"  and {len(system.states) - FEW} more")
    lines.append(f"Units         : {f'{len(flat.units)} contradiction(s)' if flat.units else 'no contradiction found'}")
    lines += [f"  [!] {w}" for w in (*flat.units, *flat.warnings)]
    return "\n".join(lines)
