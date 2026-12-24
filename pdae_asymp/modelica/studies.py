"""The same model with many values of its parameters: it is translated once, and the cases are shared among processes."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import time as clock
from typing import Any

import numpy as np

from .api import load, simulate
from .graph import ModelError
from .kernel import compiled
from .simulate import Result, Simulation

_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass
class Study:
    """The cases of a study in the order in which they were given."""

    parameters: list[dict[str, float]]
    times: np.ndarray
    values: dict[str, np.ndarray]  # for each output a row per case; a case without a solution has nan
    problems: list[str]  # for each case why it has no solution, or an empty text
    counts: list[dict[str, int]]
    seconds: list[float]  # what each case took
    translated: list[int] = field(default_factory=list)  # cases for which the model was translated anew
    reason: str = ""  # why it could not be translated once for all

    def __getitem__(self, name: str) -> np.ndarray:
        return self.values[name]

    def __len__(self) -> int:
        return len(self.parameters)


class _Worker:
    """Runs cases of one study; every process has its own."""

    def __init__(
        self, source: str | Path, model: str | None, fixed: dict[str, Any], names: list[str], library: list[str],
        settings: dict[str, Any], outputs: list[str], times: np.ndarray | None,
    ) -> None:  # fmt: skip
        self.source, self.model, self.fixed, self.library = source, model, fixed, library
        self.settings, self.outputs, self.times = settings, outputs, times
        self.reason = ""
        self.sim: Simulation | None = None
        try:
            limits = {k: settings[k] for k in ("max_time", "foreign")}
            flat = load(source, model, parameters=fixed, library=library, vary=names, **limits)
            self.sim = Simulation(flat)
        except (ModelError, NotImplementedError) as e:
            self.reason = str(e)

    def _course(self, values: dict[str, float]) -> tuple[Result, bool]:
        """The result, and whether the model was translated for this case alone."""
        o = self.settings
        last = -math.inf if self.times is None else float(self.times.max(initial=-math.inf))
        if self.sim is not None:
            begin = o["start"] if o["start"] is not None else float(self.sim.flat.experiment.get("StartTime", 0.0))
            end = o["stop"] if o["stop"] is not None else float(max(last, self.sim.flat.experiment.get("StopTime", begin + 1.0)))
            try:
                self.sim.connect(values)
                method = "" if o["method"] == "auto" else o["method"]
                return self.sim.run(begin, end, o["tolerance"], budget=o["max_time"], method=method), False
            except (ModelError, ArithmeticError):
                pass  # a division by a parameter that is zero, other start values, ...: the usual way knows more
        given = {"parameters": {**self.fixed, **values}, "library": self.library}
        r = simulate(self.source, self.model, **given, **o)
        if o["stop"] is None and last > r.end and not r.stopped:
            r = simulate(self.source, self.model, **given, **{**o, "stop": last})
        return r, True

    def case(self, values: dict[str, float]) -> tuple[np.ndarray, str, dict[str, int], float, bool, str]:
        begun = clock.perf_counter()
        alone = False
        try:
            r, alone = self._course(values)
            t = np.array([r.end]) if self.times is None else self.times
            rows = np.full((len(self.outputs), len(t)), np.nan)
            there = (t >= r.begin[0]) & (t <= r.end * (1 + 1e-12) + 1e-12)  # terminate(...) may have ended it
            for i, name in enumerate(self.outputs):
                rows[i, there] = r(name, t[there])
            problem, counts = "", r.counts
        except (ModelError, NotImplementedError, TimeoutError, ArithmeticError) as e:
            rows = np.full((len(self.outputs), 1 if self.times is None else len(self.times)), np.nan)
            problem, counts, alone = str(e) or type(e).__name__, {}, True
        return rows, problem, counts, clock.perf_counter() - begun, alone, self.reason


_worker: _Worker | None = None


def _begin(*args: Any) -> None:
    global _worker
    _worker = _Worker(*args)


def _case(values: dict[str, float]) -> tuple:
    assert _worker is not None
    return _worker.case(values)


def study(
    source: str | Path, model: str | None = None, *, vary: Mapping[str, Sequence[float]] | Iterable[Mapping[str, float]],
    outputs: Iterable[str], times: Sequence[float] | np.ndarray | None = None,
    parameters: Mapping[str, Any] | None = None, library: Iterable[str | Path] = (),
    start: float | None = None, stop: float | None = None, tolerance: float = 1e-10, method: str = "auto",
    max_time: float = math.inf, processes: int = 1, foreign: bool = False,
) -> Study:  # fmt: skip
    """Simulate a model with many values of its parameters.

    `vary` gives lists of equal lengths, `{"r.R": [10, 20], "c.C": [1e-6, 2e-6]}` for two cases, or the cases themselves,
    `[{"r.R": 10}, {"r.R": 20}]`. `outputs` are the names of variables, `times` the moments at which their values are kept
    (without them the end). Without `stop` a case runs to the end that the model names, or to the last of `times` if that is
    later. Values are nan where a case has ended before, because `stop` is earlier or the model terminates itself.
    The other arguments are those of `simulate`; `max_time` holds for each case.

    A Real parameter that only changes numbers keeps its name in the translation, which then serves all cases. If it
    decides something about the structure, such as the size of an array, every case is translated for itself.
    With `processes` greater than 1 the cases are shared among processes. A script that does so must keep its own work
    below `if __name__ == "__main__":`, as always with processes in Python.
    """
    if method not in ("auto", "explicit", "implicit"):
        raise ValueError(f"The method is 'auto', 'explicit' or 'implicit', not {method!r}.")
    if not tolerance > 0:
        raise ValueError("The tolerance must be positive.")
    if processes < 1:
        raise ValueError("At least one process is needed.")
    cases = _cases(vary)
    asked = list(outputs)
    if isinstance(outputs, str) or not asked:
        raise ValueError("`outputs` must be a list of names of variables.")
    settings = {"start": start, "stop": stop, "tolerance": tolerance, "method": method, "max_time": max_time, "foreign": foreign}
    moments = None if times is None else np.atleast_1d(np.asarray(times, dtype=float))
    names = sorted(cases[0]) if cases else []
    args = (source, model, dict(parameters or {}), names, [str(p) for p in library], settings, asked, moments)
    workers = min(processes, len(cases))
    if workers <= 1:
        worker = _Worker(*args)
        found = [worker.case(c) for c in cases]
    else:
        compiled()  # an error of the kernel shows here and not in each process
        before = {k: os.environ.get(k) for k in _THREADS}
        os.environ.update(dict.fromkeys(_THREADS, "1"))  # the processes share the processor, each needs one thread only
        try:
            with ProcessPoolExecutor(workers, initializer=_begin, initargs=args) as pool:
                found = list(pool.map(_case, cases, chunksize=max(1, len(cases) // (8 * workers))))
        finally:
            for k, v in before.items():
                os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    if found and all(x[1] for x in found):
        raise ModelError(f"No case has a solution. The first one: {found[0][1]}")
    values = {name: np.array([x[0][i] for x in found]) for i, name in enumerate(asked)}
    if moments is None:
        moments = np.array([math.nan if stop is None else stop])
    return Study(
        cases, moments, values, [x[1] for x in found], [x[2] for x in found], [x[3] for x in found],
        [i for i, x in enumerate(found) if x[4]], next((x[5] for x in found if x[5]), ""),
    )  # fmt: skip


def _cases(vary: Any) -> list[dict[str, float]]:
    if isinstance(vary, Mapping):
        columns = {k: np.atleast_1d(np.asarray(v, dtype=float)) for k, v in vary.items()}
        if len({c.shape for c in columns.values()}) > 1 or any(c.ndim != 1 for c in columns.values()):
            raise ValueError("The lists of values must have the same length.")
        return [dict(zip(columns, map(float, row))) for row in zip(*columns.values())]
    cases = [{k: float(v) for k, v in c.items()} for c in vary]
    if len({frozenset(c) for c in cases}) > 1:
        raise ValueError("All cases must set the same parameters.")
    return cases


__all__ = ["Study", "study"]
