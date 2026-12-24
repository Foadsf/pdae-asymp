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

    @property
    def estimated_error(self) -> float:
        """Largest estimated error over all unknowns, relative to each unknown's size."""
        return max(self.errors.values(), default=0.0)


def relative_change(
    a: dict[str, np.ndarray], b: dict[str, np.ndarray], same: dict[str, set[str]] | None = None
) -> dict[str, float]:
    """Largest difference per unknown, relative to its size (or to the others if it is zero).

    `same` names the unknowns that are one quantity in several parts, such as a temperature; they share one size.
    """
    out, same = {}, same or {}
    largest = max((np.max(np.abs(v), initial=0.0) for v in b.values()), default=0.0)
    for name, fine in b.items():
        size = max(float(np.max(np.abs(b[n]), initial=0.0)) for n in same.get(name, {name}) | {name} if n in b)
        gap = np.max(np.abs(fine - a[name]), initial=0.0)
        if size <= 1e-12 * largest:
            size = largest
        out[name] = float(gap / size) if size > 1e-300 else float(gap)
        if not np.isfinite(out[name]):
            out[name] = float("inf")
    return out
