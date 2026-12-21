"""Structural analysis of DAE systems (Pryce's Sigma-method)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


class StructuralError(ValueError):
    """The system has no one-to-one pairing of equations and unknowns."""


@dataclass
class DaeStructure:
    """Differentiation counts: equation i is needed `eq[i]` times, variable j up to `var[j]`."""

    eq: list[int]
    var: list[int]

    @property
    def index(self) -> int:
        """Structural differentiation index (0 for an explicit ODE)."""
        return max(self.eq, default=0) + (1 if any(d == 0 for d in self.var) else 0)

    @property
    def degrees_of_freedom(self) -> int:
        """Number of independent initial conditions."""
        return sum(self.var) - sum(self.eq)


def analyse(sigma: list[list[int | None]]) -> DaeStructure:
    """`sigma[i][j]` is the highest derivative of unknown j in equation i, None if absent."""
    n = len(sigma)
    if n == 0:
        return DaeStructure([], [])
    if any(len(row) != n for row in sigma):
        raise StructuralError(f"{n} equation(s) for {len(sigma[0])} unknown(s).")
    missing = 1e6
    s = np.array([[-missing if v is None else float(v) for v in row] for row in sigma])
    rows, cols = linear_sum_assignment(-s)
    if any(s[i, j] <= -missing for i, j in zip(rows, cols)):
        raise StructuralError("the equations cannot be matched one-to-one with the unknowns.")
    match = dict(zip(rows.tolist(), cols.tolist()))

    c = np.zeros(n)
    for _ in range(n * (int(s.max()) + 2) + 2):
        d = (s + c[:, None]).max(axis=0)
        new_c = np.array([d[match[i]] - s[i, match[i]] for i in range(n)])
        if np.array_equal(new_c, c):
            break
        c = new_c
    return DaeStructure([int(v) for v in c], [int(max(v, 0)) for v in d])
