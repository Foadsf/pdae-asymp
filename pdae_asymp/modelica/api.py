"""Models of time only from Python: a file, a text or a class of a library, and its course."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
import math
from pathlib import Path
import time as clock
from typing import Any

from . import syntax as s
from .flatten import Flat, Flattener
from .grammar import parse_expression_text
from .graph import ModelError
from .library import Library, experiment, split_name
from .simulate import NoStart, Result
from .simulate import simulate as _simulate


def simulate(
    source: str | Path, model: str | None = None, *, parameters: Mapping[str, Any] | None = None,
    library: Iterable[str | Path] = (),
    start: float | None = None, stop: float | None = None, tolerance: float = 1e-10, method: str = "auto",
    max_time: float = math.inf, foreign: bool = False,
) -> Result:  # fmt: skip
    """The course of a model in time; `result("r1.v", [0, 0.5, 1])` gives the values of a variable.

    `source` is a file, the directory of a package, the text of a model, or the full name of a class in a library, such as
    `Modelica.Blocks.Examples.PID_Controller`. Libraries are looked for in the directories `library`, in those of the
    environment variable MODELICAPATH, and where OpenModelica keeps them. `parameters` changes values: `{"r1.R": 50}`;
    a text is an expression of Modelica. The times default to the `experiment` annotation of the model. The error of
    every step is kept below `tolerance` for the states, relative to their size (1e-9 at best with the implicit method).
    Between the ends of the steps the series of all other variables hold to about 1e-8 of their size, whatever the
    tolerance is. `method` is `explicit` (Taylor series), `implicit` (for stiff models) or `auto`. `max_time` limits the
    time for the computation in seconds.
    With `foreign`, external functions in C are translated with the compiler of the system and run; allow this only for
    models that you trust, since such code can do whatever you can do.
    """
    if method not in ("auto", "explicit", "implicit"):
        raise ValueError(f"The method is 'auto', 'explicit' or 'implicit', not {method!r}.")
    if not tolerance > 0:
        raise ValueError("The tolerance must be positive.")
    begun = clock.perf_counter()
    flat = load(source, model, parameters=parameters, library=library, max_time=max_time, foreign=foreign)
    translated = clock.perf_counter() - begun
    settings = {k: float(v) for k, v in (("start", start), ("stop", stop)) if v is not None}
    first = settings.get("start", flat.experiment.get("StartTime", 0.0))
    if settings.get("stop", flat.experiment.get("StopTime", first + 1.0)) < first:
        raise ValueError("The computation cannot end before it starts.")
    options: dict[str, Any] = {"tolerance": tolerance, "method": "" if method == "auto" else method, **settings}
    try:
        result = _simulate(flat, budget=max_time - translated, **options)
    except NoStart as failure:
        if not flat.homotopy:
            raise
        try:  # the way that the model proposes with homotopy(actual, simplified)
            left = max_time - (clock.perf_counter() - begun)
            flat = load(source, model, parameters=parameters, library=library, max_time=left, foreign=foreign, _path=True)
            result = _simulate(flat, budget=max_time - (clock.perf_counter() - begun), **options)
        except NoStart:
            raise failure from None
    result.times = {"translate": translated, **result.times}
    return result


def load(
    source: str | Path, model: str | None = None, *, parameters: Mapping[str, Any] | None = None,
    library: Iterable[str | Path] = (),
    max_time: float = math.inf, units: bool = False, vary: Iterable[str] = (), foreign: bool = False,
    _path: bool = False,
) -> Flat:  # fmt: skip
    """The flat model: all variables and equations without classes, see `simulate` for the arguments.

    With `units`, the units in all equations are compared; `Flat.units` lists the contradictions.
    The parameters `vary` stay without values, which `study` sets for each case.
    """
    begun = clock.monotonic()
    files = Library()
    places = [Path(p).expanduser() for p in library]
    for p in places:
        if not p.exists():
            raise ModelError(f"The library {str(p)!r} does not exist.")
        if p.is_file() or (p / "package.mo").is_file():
            files.add_file(p)
    files.paths = list(dict.fromkeys([*(p for p in places if p.is_dir() and not (p / "package.mo").is_file()), *files.paths]))
    name = _model(files, source, model)
    changes = {}
    for key, value in (parameters or {}).items():
        changes[key] = parse_expression_text(value) if isinstance(value, str) else value
    flattener = Flattener(files)
    flattener.deadline = begun + max_time
    flattener.foreign = foreign
    if flattener.absolute(tuple(split_name(name))) is None and files.find(first := split_name(name)[0]) is None:
        where = ", ".join(str(p) for p in files.paths) or "no directory"
        raise ModelError(f"No class or library {first!r} is known. Looked in: {where}.")
    return flattener.flatten(name, changes, units, vary, _path)


def _model(files: Library, source: str | Path, model: str | None) -> str:
    """Load the source; the full name of the model that is asked for."""
    text = str(source)
    if isinstance(source, str) and ("\n" in text or ";" in text):
        known = files.add_text(text)
    elif Path(text).expanduser().exists():
        known = files.add_file(Path(text).expanduser())
    elif isinstance(source, Path) or text.endswith(".mo"):
        raise FileNotFoundError(f"There is no file {text}.")
    else:
        return f"{text}.{model}" if model else text
    if not known:
        raise ModelError("The file defines no class.")
    inside = next((n for n, c in _classes(files.classes.values()) if c is known[-1]), known[-1].name)
    if model:
        names = [model, f"{inside}.{model}", ".".join([*split_name(inside)[:-1], model])]
        found = next((n for n in names if files.get(n)), None)
        if found is None:
            raise ModelError(f"The file defines no model {model!r}; it has {_listed([c.name for c in known])}.")
        return found
    whole = [c for c in known if not c.partial and c.kind in ("model", "block", "class", "record")]
    if whole:
        return next(n for n, c in _classes(files.classes.values()) if c is whole[-1])
    models = [
        (n, c)
        for n, c in _classes(files.classes.values())
        if n.startswith(inside + ".") and c.kind in ("model", "block", "class")
    ]
    runs = [n for n, c in models if experiment(c)] or [n for n, c in models if not c.partial]
    if len(runs) == 1:
        return runs[0]
    if not runs:
        raise ModelError(f"{inside!r} is a {known[-1].kind} without a model that could be simulated.")
    raise ModelError(f"{inside!r} has several models; choose one of them: {_listed(runs)}.")


def _classes(classes: Iterable[s.Class], path: str = "") -> Iterator[tuple[str, s.Class]]:
    for c in classes:
        name = f"{path}.{c.name}" if path else c.name
        yield name, c
        yield from _classes((e for e in c.elements if isinstance(e, s.Class)), name)


def _listed(names: list[str], most: int = 12) -> str:
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")
