"""Solutions with the series that the user chose for the coordinates.

A choice reads `x = "fourier"` for a coordinate, `u = "chebyshev"` for an unknown, `u.x = "sine"` for one unknown in
one coordinate, or just `"chebyshev"` for the whole model. It comes from the command line, from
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
from .basis_folds import find_folds
from .basis_solver import SeriesAnsatz, SeriesFit, refine, span
from .coordinates import in_own_coordinates, share_coordinates
from .jets import NotApplicable
from .polynomial import _modes, _Setup, place_probes
from .problem import IllPosed, build_problem
from .results import PolynomialResult, TaylorConfig
from .systems import refuse_cuts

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
    terms: int | None = None  # fixed number of waves, or degree of polynomials; otherwise it grows as needed
    source: str = ""  # who chose it: "in the model" or "as an option"; empty for the default

    @classmethod
    def read(cls, text: str, where: str, source: str = "") -> Series:
        plain = re.sub(r"\s", "", str(text)).lower()
        head, plus, tail = plain.partition("+powers")
        found = re.fullmatch(r"([a-z-]+)(?:\(([^()]+)\))?", head)
        more = re.fullmatch(r"(?:\((\d+)\))?", tail)
        kind = ALIASES.get(found[1], found[1]) if found else ""
        if kind not in KINDS or not more:
            raise ValueError(f"Unknown series {text!r} for {where}. Choose one of {', '.join(KINDS)}, with '+powers' if needed.")
        period, terms = cls._options(found[2] or "", text, where)
        if period is not None and kind != "fourier":
            raise ValueError(f"Only a Fourier series has a period, not {text!r} for {where}; write terms=... for their number.")
        if terms is not None and kind in ("exponential", "plane-waves"):
            raise ValueError(f"{text!r} for {where}: the number of {TITLES[kind]} follows from the problem.")
        if plus and kind in ("taylor", "chebyshev", "exponential", "plane-waves"):
            raise ValueError(f"{text!r} for {where}: powers can be added to sines and cosines only.")
        return cls(kind, period, (int(more[1] or 6) + 1) if plus else 0, terms, source)

    @staticmethod
    def _options(inside: str, text: str, where: str) -> tuple[float | None, int | None]:
        """The period and the number of terms in `fourier(2.5)`, `fourier(period=2.5, terms=12)` or `chebyshev(degree=20)`."""
        period = terms = None
        for item in filter(None, inside.split(",")):
            key, sep, value = item.rpartition("=")
            if key not in ("", "period", "terms", "degree") or sep and not key:
                raise ValueError(f"Unknown option {key!r} in {text!r} for {where}; there are period and terms (or degree).")
            try:
                number = float(value)
            except ValueError:
                raise ValueError(f"{value!r} in {text!r} for {where} is not a number.") from None
            if key in ("", "period"):
                period = number
                if not 0 < period < np.inf:
                    raise ValueError(f"The period in {text!r} for {where} must be positive.")
            else:
                if number != round(number) or not 1 <= number <= 5000:
                    raise ValueError(f"The number of terms in {text!r} for {where} must be a whole number from 1 to 5000.")
                terms = int(number)
        return period, terms

    @property
    def title(self) -> str:
        period = f" of period {self.period:g}" if self.period else ""
        return TITLES[self.kind] + period + (f" and powers up to {self.powers - 1}" if self.powers else "")


Wanted = dict[tuple[str, str], Series]  # by unknown and coordinate


def requested(model: ModelSpec, cfg: TaylorConfig) -> Wanted:
    """What the user chose, for every unknown and coordinate; empty if it is powers everywhere.

    Options count more than the annotation of the model, and a choice for less more than one for more: first the whole
    model (named ""), then an unknown, a coordinate, and one unknown in one coordinate.
    """
    out = {(f, n): Series() for f, d in model.fields.items() for n in d.domain_args}
    option = {"": cfg.basis} if isinstance(cfg.basis, str) else cfg.basis or {}
    given: list[tuple[Mapping[str, str], str]] = [(model.metadata.get("series", {}), "in the model"), (option, "as an option")]

    def places(name: str) -> tuple[int, list[tuple[str, str]]]:
        for rank, key in enumerate((lambda p: "", lambda p: p[0], lambda p: p[1], ".".join)):
            if found := [p for p in out if key(p) == name]:
                return rank, found
        known = ", ".join(model.domains)
        raise ValueError(f"A series was chosen for {name!r}, but the coordinates are {known}; for one unknown write u.x.")

    for choice, source in given:
        found = [(*places(name), Series.read(text, name or "the model", source)) for name, text in choice.items()]
        for _, where, series in sorted(found, key=lambda e: e[0]):
            out.update(dict.fromkeys(where, series))
    return out if any(s.kind != "taylor" or s.terms for s in out.values()) else {}


class Maker:
    """Gives the functions of every unknown for a number of them per coordinate."""

    def __init__(self, s: _Setup, wanted: Wanted) -> None:
        self.s, self.wanted, self.fixed = s, wanted, {}
        self.left: dict[str, list[int]] = {}  # the steps to the numbers that the user has fixed, the next one last
        for axis in s.names:
            own = [v.terms for (_, n), v in wanted.items() if n == axis]
            if own and all(own):
                self.fixed[axis] = max(own)

    def __call__(self, now: dict[str, int], here: _Setup | None = None) -> dict[tuple[str, str], Family]:
        here, out = here or self.s, {}
        ends = {n: span(here, k) for k, n in enumerate(here.names)}
        for (field, axis), v in self.wanted.items():
            kind = "chebyshev" if v.kind == "taylor" else v.kind  # the same polynomials, in a form that hardly rounds
            out[field, axis] = Family(kind, *ends[axis], min(now[axis], v.terms or now[axis]), v.powers, v.period)
        return out

    def first(self, axis: str) -> int:
        if size := self.fixed.get(axis):  # the first attempts have fewer, for the estimate; two, as odd and even ones alternate
            self.left[axis] = [size, max(1, size - max(2, size // 5))]
            return max(1, size - 2 * max(2, size // 5))
        return 8 if any(v.kind in ("taylor", "chebyshev") for (_, n), v in self.wanted.items() if n == axis) else 4

    def then(self, sizes: dict[str, int]) -> dict[str, int]:
        """The next numbers of functions, where the user has not fixed them."""
        return {n: self._step(n) if n in self.fixed else v for n, v in sizes.items()}

    def _step(self, axis: str) -> int:
        left = self.left[axis]
        return left.pop() if len(left) > 1 else left[0]

    def finished(self, sizes: dict[str, int]) -> bool:
        """Whether the numbers that the user has fixed are reached."""
        return all(sizes[n] == v for n, v in self.fixed.items())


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
        raise NotApplicable(
            "Write start values as assignments, u(0) := ... under `initial algorithm`, if you choose a series for the time."
        )
    special = kinds & {"plane-waves", "exponential"} or any(f.is_eigenvalue for f in model.fields.values())
    if special and any(eq.whole for eq in model.all_equations):
        raise NotApplicable("Conditions with `integral(...)` are not possible with plane waves, exponentials or eigenvalues.")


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
    place_probes(s)

    make = Maker(s, wanted)
    if cfg.degree:
        make.fixed = dict.fromkeys(s.names, cfg.degree) | make.fixed
    sizes = {n: make.first(n) for n in s.names}
    find_folds(s, make, sizes)
    refuse_cuts(model, s.cover)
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
    fixed = any(v.terms for v in wanted.values()) or cfg.degree
    time = problem.time if problem and problem.axes and not fixed else None
    chains = time and not s.whole and all(v.kind in ("taylor", "chebyshev") for (_, n), v in wanted.items() if n == time)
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
    out = PolynomialResult(
        model, problem, status, fit.evaluate, errors, info, warnings, terms=terms, to_sympy=fit.to_sympy, fit=fit
    )
    out.size, out.earlier = float(fit.ansatz.degree), fit.earlier(model, problem)
    return out


def _exact_result(model: ModelSpec, problem, cfg: TaylorConfig, found: tuple, lines: list[str]) -> PolynomialResult:
    worst, fit, errors = found
    warnings = list(problem.warnings) if problem else []
    if worst > cfg.tol:
        warnings.append(f"Requested tolerance {cfg.tol:g} not reached; the estimated relative error is {worst:.1e}.")
    status = "converged" if worst <= cfg.tol else "not_converged"
    info = {"series": lines, "coefficients": fit.ansatz.n, "boundary_error": fit.boundary}
    out = PolynomialResult(model, problem, status, fit.evaluate, errors, info, warnings, to_sympy=fit.to_sympy, fit=fit)
    out.size, out.earlier = float(fit.ansatz.degree), fit.earlier(model, problem)
    return out


def _chain_result(model: ModelSpec, problem, cfg: TaylorConfig, wanted: Wanted, time: str, found: tuple, warnings: list):
    worst, (marks, fits, coarse), errors = found
    if worst > cfg.tol:
        warnings.append(f"Requested tolerance {cfg.tol:g} not reached; the estimated relative error is {worst:.1e}.")
    largest = max(fits, key=lambda f: f.ansatz.n)
    info = {"series": describe(largest.ansatz, wanted), "expansions": len(fits), "coefficients": sum(f.ansatz.n for f in fits)}
    info["boundary_error"] = max(f.boundary for f in fits)
    status = "converged" if worst <= cfg.tol else "not_converged"
    out = PolynomialResult(model, problem, status, chain_values(time, marks, fits), errors, info, warnings, chain=fits)
    out.size = float(largest.ansatz.degree)
    out.earlier = [PolynomialResult(model, problem, "", chain_values(time, marks, coarse), {}, chain=coarse)]
    out.earlier[0].size = 0.5 * out.size  # the difference itself is the estimate, as for the unknowns
    return out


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
        for (field, n), family in a.families.items():
            if n == axis:
                size = f"degree {family.size}" if family.kind == "chebyshev" else f"{family.size} waves"
                by_title.setdefault(f"{wanted[field, n].title}, {size}{_who(wanted[field, n])}", []).append(field)
        titles = [t if len(by_title) == 1 else f"{', '.join(fields)} in {t}" for t, fields in by_title.items()]
        if titles:
            out.append(f"{axis}: {'; '.join(titles)}")
    return out


def _who(v: Series) -> str:
    return f" (chosen {v.source})" if v.source else " (default)"


def planned(model: ModelSpec, cfg: TaylorConfig) -> list[str]:
    """The series of every coordinate before anything is solved, for `--check`; empty without a choice."""
    out: dict[str, dict[str, list[str]]] = {}
    for (field, axis), v in requested(model, cfg).items():
        fixed = f", {v.terms} terms" if v.terms else ""
        out.setdefault(axis, {}).setdefault(f"{v.title}{fixed}{_who(v)}", []).append(field)
    return [f"{a}: " + "; ".join(t if len(e) == 1 else f"{', '.join(f)} in {t}" for t, f in e.items()) for a, e in out.items()]
