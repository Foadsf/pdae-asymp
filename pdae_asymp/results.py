"""Options and result type shared by the polynomial solvers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import sympy as sp

from .ast_nodes import ModelSpec
from .problem import Problem

if TYPE_CHECKING:
    from .watch import Progress


class SolveFailure(RuntimeError):
    """No usable solution was found; `at` is the place where an expansion broke down, if known."""

    def __init__(self, message: str, at: float | None = None) -> None:
        super().__init__(message)
        self.at = at


@dataclass
class TaylorConfig:
    """Options for `solve_polynomial`."""

    tol: float = 1e-6
    degree: int | None = None  # fixed degree instead of automatic increase
    guess: float = 0.0
    n_eigenvalues: int = 6
    eigen_target: float = 0.0
    max_seconds: float = 300.0
    max_pieces: int = 20_000
    # Called with a `Progress` every now and then; the run ends with the best result so far if it returns False.
    progress: Callable[[Progress], object] | None = None
    basis: dict[str, str] | str | None = None  # series other than powers, e.g. {"x": "fourier"}, or one for the whole model


@dataclass
class PolynomialResult:
    """Taylor polynomials covering the domain, evaluated or converted to SymPy on demand."""

    model: ModelSpec
    problem: Problem | None
    status: str
    evaluate: Callable[[Mapping[str, np.ndarray]], dict[str, np.ndarray]]
    errors: dict[str, float]
    info: dict[str, object] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    eigenvalues: list[complex] = field(default_factory=list)
    eigen_errors: list[float] = field(default_factory=list)
    eigenvalue: str = ""
    # Number of non-zero terms, and the expression itself, per unknown (one polynomial only).
    terms: dict[str, int] = field(default_factory=dict)
    to_sympy: Callable[[], dict[str, sp.Expr]] | None = None
    fit: object = None  # coefficients, for integrals and derivatives of the solution
    chain: list = field(default_factory=list)  # the same for every stretch, if the solution is a chain of polynomials
    shared: object = None  # how the coordinates of `fit` follow from those of the model, if they differ
    # For ODEs and DAEs: start, length and the coefficients of every unknown, for each expansion.
    pieces: list[tuple[float, float, dict[str, np.ndarray]]] = field(default_factory=list)
    size: float = 1.0  # the degree, or whatever else tells how fine this result is
    # Results of lower degree, the last one first. A quantity taken from all of them shows its own error (`error_of`).
    earlier: list[PolynomialResult] = field(default_factory=list)

    def __post_init__(self) -> None:
        """An error above 1 only says that the result is useless; how far above depends on what blew up, so it ends at 100."""
        self.errors = {k: min(float(v), 100.0) for k, v in self.errors.items()}

    @property
    def estimated_error(self) -> float:
        """Largest estimated error over all unknowns, relative to each unknown's size."""
        return max(self.errors.values(), default=0.0)


SCATTER = 2 / 3  # a rate measured from two changes may be this much too high
ROUNDING = 1e-3  # changes above this share of the solution are too large to be rounding errors


def projected(degrees: list[int], changes: list[dict[str, float]], least: float = 0.0) -> dict[str, float]:
    """The error of the last of several results, from how much each of them differs from the one before.

    `degrees` has one entry more than `changes`. Where the solution is not smooth its error falls like a power p of the
    degree, C / n^p. The changes then tell p, and with it what all following degrees would still add. If the error falls
    faster than any power, as for smooth solutions, p comes out large and the last change is more than the error. The
    slowest of the rates from any earlier change to the last one counts, since a single change may be small by chance. Rates
    of singular solutions differ by about a third from one degree to the next, so that p is taken that much smaller. After two
    results the rate is unknown, and p = 1/2 is assumed, that of the strongest singularity in plane problems with common
    conditions: a slit with a given value on one side and a given flux on the other, where the solution is like r^(1/4).
    A `least` rate is one that is known from elsewhere.
    """
    return {k: _projected(degrees, [c[k] for c in changes], least) for k in changes[-1]}


def rate(degrees: list[int], changes: list[float]) -> float | None:
    """The power p of the degree with which the changes fall, as `projected` takes it; None if they do not tell."""
    grown, rates = degrees[-1] / degrees[-2], []
    if grown <= 1 or not 0 < changes[-1] < np.inf:
        return None
    for back in range(1, len(changes)):
        before, after = degrees[-2 - back] / degrees[-1], degrees[-1 - back] / degrees[-1]

        def fall(p: float, before=before, after=after) -> float:
            """How much smaller the last change is than the one before for an error like 1 / n^p."""
            return (before**-p - after**-p) / (grown**p - 1)

        wanted, low, high = changes[-1 - back] / changes[-1], 0.01, 20.0
        if wanted > fall(low):
            for _ in range(40):
                middle = 0.5 * (low + high)
                low, high = (middle, high) if fall(middle) < wanted else (low, middle)
        rates.append(SCATTER * low)
    return min(rates, default=None)


def _projected(degrees: list[int], changes: list[float], least: float = 0.0) -> float:
    last = changes[-1]
    if not np.isfinite(last) or last < 1e-12:
        return last
    if len(changes) > 1 and changes[-2] <= last < ROUNDING:  # no trend at all: rounding errors go up and down like this
        return 2.0 * last
    grown, power = degrees[-1] / degrees[-2], rate(degrees, changes)
    rest = 1 / (grown ** max(0.5 if power is None else power, least) - 1) if grown > 1 else 20.0
    return last * min(max(rest, 1.0), 20.0)


def drift_of(value: complex, degrees: list[int], before: list[np.ndarray]) -> tuple[float, float]:
    """How much an eigenvalue differs from the closest one of the last degree, and its projected error.

    `before` holds the eigenvalues of all lower degrees, and `degrees` those degrees and the present one.
    """
    changes, now, size = [], value, max(abs(value), 1e-3)
    for values in before[:-4:-1]:
        near = values[np.argmin(np.abs(values - now))]
        changes.insert(0, float(abs(near - now) / size))
        now = near
    return changes[-1], _projected(degrees[-1 - len(changes) :], changes)


def sizes_of(values: dict[str, np.ndarray], same: dict[str, set[str]] | None = None) -> dict[str, float]:
    """The largest value of every unknown, or of all of them if it is zero. For `same` see `relative_change`."""
    same, own = same or {}, {n: float(np.max(np.abs(v), initial=0.0)) for n, v in values.items()}
    largest = max(own.values(), default=0.0)
    out = {n: max(own[m] for m in same.get(n, {n}) | {n} if m in own) for n in own}
    return {n: v if v > 1e-12 * largest else largest for n, v in out.items()}


def relative_change(
    a: dict[str, np.ndarray], b: dict[str, np.ndarray], same: dict[str, set[str]] | None = None
) -> dict[str, float]:
    """Largest difference per unknown, relative to its size (or to the others if it is zero).

    `same` names the unknowns that are one quantity in several parts, such as a temperature; they share one size.
    """
    out, sizes = {}, sizes_of(b, same)
    for name, fine in b.items():
        gap, size = np.max(np.abs(fine - a[name]), initial=0.0), sizes[name]
        out[name] = float(gap / size) if size > 1e-300 else float(gap)
        if not np.isfinite(out[name]):
            out[name] = float("inf")
    return out


def reconsidered(best: tuple, values: dict[str, np.ndarray], same: dict[str, set[str]] | None = None) -> tuple:
    """The best result so far with its error raised to its distance from a later result, unless that may be rounding.

    Of many estimates the smallest is easily one that is small by chance. A later degree tells, but if it differs by more
    than the whole result, it may be the one that went wrong; the result then counts as unknown and not as worse than that.
    """
    there = best[1].at_probes()
    gap = relative_change(values, there, same)
    errors = {k: max(v, min(gap[k], 1.0)) if gap[k] > ROUNDING else v for k, v in best[2].items()}
    return max(errors.values()), best[1], errors
