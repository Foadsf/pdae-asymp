"""Long steps for stiff models: the coefficients of a step follow from equations for all of them at once.

The series of the explicit method is limited by the fastest motion of a model even after it has died out. Here the
polynomial of a step with the degree s must begin at the known value, and the power series of the residual
x' - f(t, x) may only contain a multiple of L(s) - L(s-1) in Legendre polynomials (Lanczos' tau method). For linear
equations this gives the stability of the Radau IIA formulas: fast motions are damped however long the step is. The
right side is a power series as well, computed by the same operations as in the explicit method; it is not evaluated at
points inside the step.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.polynomial import legendre as leg
from scipy.linalg import qr

from .kernel import ints, reals

if TYPE_CHECKING:
    from .simulate import Simulation


@lru_cache(maxsize=16)
def formula(s: int, top: int) -> tuple[np.ndarray, ...]:
    """Matrices for polynomials of degree s in [-1, 1] and a right side of degree `top`, in powers of the variable."""
    to_legendre = np.zeros((top + 1, top + 1))
    for k in range(top + 1):
        power = np.zeros(k + 1)
        power[k] = 1.0
        c = leg.poly2leg(power)
        to_legendre[: len(c), k] = c
    conditions = np.zeros((s, top + 1))
    conditions[: s - 1] = to_legendre[: s - 1]
    conditions[s - 1] = to_legendre[s - 1] + to_legendre[s]
    slope = np.zeros((top + 1, s))  # from the coefficients 1..s to those of the derivative
    for k in range(1, s + 1):
        slope[k - 1, k - 1] = k
    e = conditions @ slope
    full = np.zeros((top + 1, s))
    for k in range(1, s + 1):
        full[k, k - 1] = 1.0
        full[0, k - 1] = -((-1.0) ** k)  # the value at -1 is fixed
    b = conditions @ full
    inverse = np.linalg.inv(e)
    values, vectors = np.linalg.eig(inverse @ b)
    back = np.linalg.inv(vectors)
    return inverse @ conditions, slope, values, vectors, back, to_legendre[s], full


class Stiff:
    """Steps with the formula above, for a simulation that has begun."""

    def __init__(self, sim: Simulation, degree: int = 7) -> None:
        self.sim, self.kernel = sim, sim.kernel
        self.degree = degree
        self.top = min(sim.kernel.top, degree + 4)
        p, s = sim.program, sim.system
        states = s.states
        following = {c[k].id: c[k + 1] for c in s.chains for k in range(len(c) - 1)}
        self.slots = np.array([p.slots[v.id] for v in states], dtype=np.int32)
        self.slopes = np.array([p.slots[following[v.id].id] for v in states], dtype=np.int32)
        self.abs = np.array([sim._scale(v) for v in states])
        self.choice: np.ndarray | None = None
        self.plan = -1
        self.handle: Any = None
        self.h = 1e-6
        self.select()

    # ------------------------------------------------------------------------------------- independent states

    def select(self) -> None:
        """Choose the states that move freely; the constraints determine the others."""
        n = len(self.slots)
        cs = self.sim.program.constraints
        dependent: list[int] = []
        blocks = []
        place = {int(slot): i for i, slot in enumerate(self.slots)}
        k = self.kernel
        k.project()
        for number, c in enumerate(cs):
            j = k.constraint_jacobian(number)
            _, _, order = qr(j * np.array(c.weight), pivoting=True, mode="economic")
            chosen = sorted(order[: len(c.residual)].tolist())
            dependent += [place[c.state[i]] for i in chosen]
            blocks.append((number, chosen))
        choice = np.setdiff1d(np.arange(n), dependent)
        if self.choice is None or not np.array_equal(choice, self.choice):
            self.choice = choice
            self.plan = k.constrained_plan(self.sim.run_plan, blocks)
            self._prepare()

    # ----------------------------------------------------------------------------------------------- the steps

    def _prepare(self) -> None:
        project, _, values, vectors, back, last, full = formula(self.degree, self.top)
        kind = []
        for i, v in enumerate(values):
            twin = i > 0 and kind[-1] == 1 and abs(np.conj(v) - values[i - 1]) < 1e-9
            kind.append(2 if twin else 0 if abs(v.imag) < 1e-12 else 1)

        def pairs(z: np.ndarray) -> np.ndarray:
            return np.stack([z.real, z.imag], axis=-1).reshape(-1)

        self.close()
        self.handle = self.kernel.lib.pm_stiff_new(
            self.degree, self.top, len(self.choice), ints(self.slots[self.choice]), ints(self.slopes[self.choice]),
            len(self.slots),
            ints(self.slots), reals(self.abs[self.choice]), reals(project), reals(full), reals(last), ints(kind),
            reals(pairs(values)), reals(pairs(vectors)), reals(pairs(back)),
        )  # fmt: skip

    def forget(self) -> None:
        """The model has changed: no use is made of earlier steps."""
        self.kernel.lib.pm_stiff_forget(self.handle)

    def run(
        self, stop: float, tol: float, most: int, keep: np.ndarray, begin: np.ndarray, length: np.ndarray, whole: np.ndarray,
        store: np.ndarray, when: np.ndarray, following: np.ndarray,
    ) -> tuple[int, int]:  # fmt: skip
        """Steps as `Kernel.run` makes them; `self.h` is the length of the next one."""
        h, why = np.array([self.h]), np.zeros(1, dtype=np.int32)
        done = self.kernel.lib.pm_stiff_run(
            self.kernel.handle, self.handle, self.plan, self.sim.program.clock, stop, tol, reals(h), most, len(keep), ints(keep),
            reals(begin), reals(length), reals(whole), reals(store), reals(when), reals(following), ints(why),
        )  # fmt: skip
        self.kernel.check()
        self.h = float(h[0])
        return done, int(why[0])

    def counts(self) -> list[int]:
        """Steps tried and taken, rounds of Newton's method, and Jacobians."""
        out = np.zeros(4)
        self.kernel.lib.pm_stiff_counts(self.handle, reals(out))
        return [int(x) for x in out]

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.kernel.lib.pm_stiff_free(self.handle)
            self.handle = None

    __del__ = close
