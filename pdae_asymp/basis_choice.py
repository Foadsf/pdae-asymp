"""Solutions with the series that the user chose for the coordinates.

A choice reads `x = "fourier"` for all unknowns or `u.x = "sine"` for one. It comes from the command line, from
`TaylorConfig(basis=...)` or from `annotation(__pdae(series(x = "Fourier", u(x = "sine"))))` in the model. Nothing is
chosen by the program: coordinates that are not named keep their powers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
import time as clock

import numpy as np

from .ast_nodes import ModelSpec
from .bases import KINDS, Family
from .basis_exact import exponentials, plane_waves
from .basis_more import chain_values, eigenvalues, march
from .basis_solver import SeriesAnsatz, SeriesFit, refine
from .coordinates import in_own_coordinates, share_coordinates
from .jets import NotApplicable
from .polynomial import _inside_points, _modes, _Setup
from .problem import IllPosed, build_problem
from .results import PolynomialResult, TaylorConfig

ALIASES = {"power": "taylor", "powers": "taylor", "polynomial": "taylor", "maclaurin": "taylor", "legendre": "chebyshev"}
ALIASES |= {"exponentials": "exponential", "planewaves": "plane-waves", "plane-wave": "plane-waves"}
ALIASES |= {"sin": "sine", "sines": "sine", "cos": "cosine", "cosines": "cosine"}
TITLES = {
    "taylor": "powers",
    "chebyshev": "Chebyshev polynomials",
    "fourier": "Fourier series",
    "sine": "sines",
    "cosine": "cosines",
    "sine-cosine": "sines of quarter waves",
    "cosine-sine": "cosines of quarter waves",
    "exponential": "exponentials",
    "plane-waves": "plane waves",
}


@dataclass(frozen=True)
class Series:
    """The kind of series of one unknown in one coordinate."""

    kind: str = "taylor"
    period: float | None = None  # of a Fourier series, if it is not the length of the domain
    powers: int = 0  # how many powers are added to waves

    @classmethod
    def read(cls, text: str, where: str) -> Series:
        plain = re.sub(r"\s", "", str(text)).lower()
        head, plus, tail = plain.partition("+powers")
        found = re.fullmatch(r"([a-z-]+)(?:\(([^()]+)\))?", head)
        more = re.fullmatch(r"(?:\((\d+)\))?", tail)
        kind = ALIASES.get(found[1], found[1]) if found else ""
        if kind not in KINDS or not more:
            raise ValueError(f"Unknown series {text!r} for {where}. Choose one of {', '.join(KINDS)}, with '+powers' if needed.")
        if found[2] and kind != "fourier":
            raise ValueError(f"Only a Fourier series has a period, not {text!r} for {where}.")
        if plus and kind in ("taylor", "chebyshev", "exponential", "plane-waves"):
            raise ValueError(f"{text!r} for {where}: powers can be added to sines and cosines only.")
        try:
            period = float(found[2]) if found[2] else None
        except ValueError:
            raise ValueError(f"The period in {text!r} for {where} is not a number.") from None
        if period is not None and not 0 < period < np.inf:
            raise ValueError(f"The period in {text!r} for {where} must be positive.")
        return cls(kind, period, (int(more[1] or 6) + 1) if plus else 0)

    @property
    def title(self) -> str:
        period = f" of period {self.period:g}" if self.period else ""
        return TITLES[self.kind] + period + (f" and powers up to {self.powers - 1}" if self.powers else "")


Wanted = dict[tuple[str, str], Series]  # by unknown and coordinate


def requested(model: ModelSpec, cfg: TaylorConfig) -> Wanted:
    """What the user chose, for every unknown and coordinate; empty if it is powers everywhere.

    Options count more than the annotation of the model, and a choice for one unknown more than one for all.
    """
    out = {(f, n): Series() for f, d in model.fields.items() for n in d.domain_args}
    given: list[Mapping[str, str]] = [model.metadata.get("series", {}), cfg.basis or {}]
    for choice in given:
        for name, text in sorted(choice.items(), key=lambda e: e[0] not in model.domains):
            series = Series.read(text, name)
            if name in model.domains:
                places = [p for p in out if p[1] == name]
            else:
                places = [p for p in out if f"{p[0]}.{p[1]}" == name]
            if not places:
                known = ", ".join(model.domains)
                raise ValueError(f"A series was chosen for {name!r}, but the coordinates are {known}; for one unknown write u.x.")
            out.update(dict.fromkeys(places, series))
    return out if any(s.kind != "taylor" for s in out.values()) else {}


def _check(model: ModelSpec, problem, wanted: Wanted) -> None:
    """Refuse what these series cannot do."""
    kinds = {v.kind for v in wanted.values()}
    if model.geometries and (kinds != {"plane-waves"} or len(model.geometries) > 1):
        raise NotApplicable("On STEP parts only Taylor polynomials and plane waves (one part) are available.")
    if "plane-waves" in kinds and (len(kinds) > 1 or any(f.is_eigenvalue for f in model.fields.values())):
        raise NotApplicable("Plane waves need all coordinates at once and a given wave number; choose them for every coordinate.")
    if model.events:
        raise NotApplicable("Models with when clauses are solved with Taylor polynomials; leave out the choice of a series.")
    if problem and problem.start_rows:
        raise NotApplicable("Write start values as initial equations, u(0) = ..., if you choose a series for the time.")


def solve_in_series(model: ModelSpec, cfg: TaylorConfig, wanted: Wanted) -> PolynomialResult:
    """Solve with the chosen series; the number of their functions grows until two results agree to `tol`."""
    if shared := share_coordinates(model):
        out = _solve(shared.small, cfg, {(f, shared.new_name(n)): v for (f, n), v in wanted.items()})
        lines = []
        for line in out.info["series"]:  # name all coordinates that were solved as one
            axis, _, rest = line.partition(": ")
            lines.append(", ".join([axis, *(n for n in shared.lines if shared.new_name(n) == axis)]) + ": " + rest)
        out.info["series"] = lines
        return in_own_coordinates(out, shared)
    return _solve(model, cfg, wanted)


def _solve(model: ModelSpec, cfg: TaylorConfig, wanted: Wanted) -> PolynomialResult:
    try:
        problem = build_problem(model)
    except NotApplicable:
        problem = None  # the analysis is stricter than this method, and not needed for it
    _check(model, problem, wanted)
    s = _Setup(model)
    if not s.conditions and not s.eigen:
        raise IllPosed("The model has no boundary or initial conditions.", "underdetermined")
    s.probes = {f: _inside_points(s, 400) for f in s.fields}

    def first(axis: str) -> int:
        return 8 if any(v.kind in ("taylor", "chebyshev") for (_, n), v in wanted.items() if n == axis) else 4

    sizes = {n: first(n) for n in s.names}
    if cfg.degree:
        sizes = dict.fromkeys(s.names, max(2, cfg.degree - max(2, cfg.degree // 5)))

    def make(now: dict[str, int], here: _Setup = s) -> dict[tuple[str, str], Family]:
        out, ends = {}, {n: (float(here.lo[k]), float(here.hi[k])) for k, n in enumerate(here.names)}
        for (field, axis), v in wanted.items():
            kind = "chebyshev" if v.kind == "taylor" else v.kind  # the same polynomials, in a form that hardly rounds
            out[field, axis] = Family(kind, *ends[axis], now[axis], v.powers, v.period)
        return out

    start = clock.monotonic()
    if s.eigen:
        best = eigenvalues(s, make, sizes, cfg)
        return _modes(model, cfg, s, best, {"series": describe(best[0], wanted), "coefficients": best[0].n}, SeriesFit)
    rates = {n for (_, n), v in wanted.items() if v.kind == "exponential"}
    exact = None
    if any(v.kind == "plane-waves" for v in wanted.values()):
        exact = plane_waves(s, cfg)
        lines = [f"{', '.join(s.names)}: plane waves, {len(exact[1].ansatz.along)} directions"]
    elif rates:
        if len(rates) > 1 or not (problem and problem.time in rates) or not problem.axes:
            raise NotApplicable("Exponentials are available for the time of a problem with start values and other coordinates.")
        exact = exponentials(s, problem.time, make, sizes, cfg)
        a = exact[1].ansatz
        lines = [*describe(a.inner, wanted), f"{problem.time}: exponentials, {len(a.rates)} rates"]
    if exact:
        return _exact_result(model, problem, cfg, exact, lines)
    time = problem.time if problem and problem.axes and not cfg.degree else None
    chains = time and all(v.kind in ("taylor", "chebyshev") for (_, n), v in wanted.items() if n == time)
    (worst, fit, errors), unique = refine(s, make, sizes, cfg, start + (0.3 if chains else 1.0) * cfg.max_seconds, bool(chains))
    warnings = list(problem.warnings) if problem else []
    if chains and unique and worst > cfg.tol:
        sizes = {n: max(f.size for (_, m), f in fit.ansatz.families.items() if m == n) for n in s.names}
        found = march(s, make, problem, sizes, cfg, start + cfg.max_seconds)
        if found and found[0] < worst:
            return _chain_result(model, problem, cfg, wanted, time, found, warnings)
    status = "converged" if worst <= cfg.tol else "not_converged"
    if not unique:
        status = "underdetermined"
        warnings.append("The conditions leave part of the solution free; one possible solution is shown.")
    elif status == "not_converged":
        warnings.append(f"Requested tolerance {cfg.tol:g} not reached; the estimated relative error is {worst:.1e}.")
        warnings += _slow(fit, wanted, cfg.tol)
    info: dict[str, object] = {
        "series": describe(fit.ansatz, wanted),
        "coefficients": fit.ansatz.n,
        "boundary_error": fit.boundary,
    }
    if fit.iterations > 1:
        info["newton_iterations"] = fit.iterations
    sizes = {n: np.abs(fit.c[fit.ansatz.members(n)]) for n in s.fields}
    terms = {n: int(np.count_nonzero(v > 1e-15 * v.max(initial=0.0))) for n, v in sizes.items()}
    return PolynomialResult(
        model, problem, status, fit.evaluate, errors, info, warnings, terms=terms, to_sympy=fit.to_sympy, fit=fit
    )


def _exact_result(model: ModelSpec, problem, cfg: TaylorConfig, found: tuple, lines: list[str]) -> PolynomialResult:
    worst, fit, errors = found
    warnings = list(problem.warnings) if problem else []
    if worst > cfg.tol:
        warnings.append(f"Requested tolerance {cfg.tol:g} not reached; the estimated relative error is {worst:.1e}.")
    status = "converged" if worst <= cfg.tol else "not_converged"
    info = {"series": lines, "coefficients": fit.ansatz.n, "boundary_error": fit.boundary}
    return PolynomialResult(model, problem, status, fit.evaluate, errors, info, warnings, to_sympy=fit.to_sympy, fit=fit)


def _chain_result(model: ModelSpec, problem, cfg: TaylorConfig, wanted: Wanted, time: str, found: tuple, warnings: list):
    worst, (marks, fits), errors = found
    if worst > cfg.tol:
        warnings.append(f"Requested tolerance {cfg.tol:g} not reached; the estimated relative error is {worst:.1e}.")
    largest = max(fits, key=lambda f: f.ansatz.n)
    info = {"series": describe(largest.ansatz, wanted), "expansions": len(fits), "coefficients": sum(f.ansatz.n for f in fits)}
    info["boundary_error"] = max(f.boundary for f in fits)
    status = "converged" if worst <= cfg.tol else "not_converged"
    return PolynomialResult(model, problem, status, chain_values(time, marks, fits), errors, info, warnings, chain=fits)


def _slow(fit, wanted: Wanted, tol: float) -> list[str]:
    """Which waves do not suit the conditions, as far as the coefficients show it."""
    tails, out = fit.ansatz.tails(fit.c), []
    for axis, tail in tails.items():
        kinds = [v for (_, n), v in wanted.items() if n == axis]
        if tail > tol and any(v.kind not in ("taylor", "chebyshev") and not v.powers for v in kinds):
            out.append(
                f"The waves in {axis} become small slowly. If the unknowns or their slopes do not fit them at the ends, "
                f"add powers ({axis}=...+powers) or choose chebyshev."
            )
    return out


def describe(a: SeriesAnsatz, wanted: Wanted) -> list[str]:
    """One line per coordinate: the series and how many functions of it were used."""
    out = []
    for axis in a.s.names:
        by_title: dict[str, list[str]] = {}
        size = 0
        for (field, n), family in a.families.items():
            if n == axis:
                by_title.setdefault(wanted[field, n].title, []).append(field)
                size = f"degree {family.size}" if family.kind == "chebyshev" else f"{family.size} waves"
        titles = [t if len(by_title) == 1 else f"{t} for {', '.join(fields)}" for t, fields in by_title.items()]
        if titles:
            out.append(f"{axis}: {'; '.join(titles)}, {size}")
    return out
