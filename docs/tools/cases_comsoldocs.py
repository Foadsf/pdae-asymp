"""More examples of the COMSOL document collection, next to those of `comsol_cases.py`.

These are mostly the numbers of the master's thesis of K.F.A. van Balkom (TU Eindhoven), and examples of the manual and
the handbook that need the newer abilities of the program. References are exact solutions or separate calculations.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from scipy import special
from scipy.integrate import solve_ivp
from scipy.linalg import eigh, expm
from scipy.optimize import brentq

from comsol_cases import bed, gauss, grid, scattered
from replicate import Case, Open, Want

THESIS, MANUAL, BOOK, BLOG = "Thesis", "Manual", "Handbook", "Blog"
EXACT = "exact solution"


def largest_gap(name: str, exact, **axes):
    """Largest difference from the exact solution on a grid of points."""

    def value(solution) -> float:
        p = grid(solution, **axes)
        return float(np.abs(solution(**p)[name] - exact(*p.values())).max())

    return value


def average(expression: str):
    return lambda s: s.integral(expression)


# ------------------------------------------------------------------ exact solutions


def dispersion(z: np.ndarray, n: np.ndarray, pe: float = 4 * 8.33333333333e-8 / (np.pi * 0.01**2) * 0.01 / 1.25e-6) -> np.ndarray:
    """Axial dispersion with a reaction, with the conditions of Danckwerts at both ends."""
    root = np.sqrt(pe**2 / 4 + pe * n)
    a, b = pe / 2 + root, pe / 2 - root
    # c = p exp(a (z - 1)) + q exp(b z)
    fade = np.exp(-a)
    p_by_q = -b * np.exp(b) / a
    q = 1 / (p_by_q * fade * (1 - a / pe) + 1 - b / pe)
    return q * (p_by_q * np.exp(a * (z - 1)) + np.exp(b * z))


def network(solution) -> float:
    """The liquid along a bed with four substances; the spheres are replaced by their exact uptake."""
    q = {k: float(v.value) for k, v in solution.model.parameters.items()}
    rate = q["kv"] * np.array([[1.5, 0, 0, 0], [-1, 0.1, -0.05, 0], [0, -0.1, 0.05, 0], [-0.5, 0, 0, 0]])
    values, vectors = np.linalg.eig(rate * q["Rp"] ** 2 / q["D"])
    f = np.sqrt(np.maximum(values.real, 0))
    uptake = np.array([v / np.tanh(v) - 1 if v > 1e-9 else 0.0 for v in f])
    slope = ((vectors * uptake) @ np.linalg.inv(vectors)).real
    gas = np.diag([q["g"], 0, 0, 0])
    decay = gas + q["q"] * slope @ np.linalg.inv(np.eye(4) + q["D"] / (q["Rp"] * q["kls"]) * slope)
    whole = np.zeros((5, 5))
    whole[:4, :4], whole[:4, 4] = -decay, gas[:, 0]
    x = np.linspace(0, 1, 51)
    exact = np.array([(expm(whole * v) @ [0, 0, 0, 0, 1])[:4] for v in x])
    found = solution(x=x, r=np.ones_like(x))
    return float(np.abs(np.column_stack([found[n] for n in ("la", "lb", "lc", "ld")]) - exact).max())


def levelling(solution) -> float:
    """The same for a rate that levels off: the uptake of a sphere follows from the value in its centre."""
    q = {k: float(v.value) for k, v in solution.model.parameters.items()}
    size = q["k1"] * q["Rp"] ** 2 / q["D"]

    def sphere(centre: float) -> tuple[float, float]:
        """Concentration in the liquid around a sphere, and the slope at its surface."""
        rates = lambda r, y: [y[1], size * y[0] / (1 + q["K"] * y[0]) - 2 * y[1] / r]  # noqa: E731
        r0, bend = 1e-4, size * centre / (1 + q["K"] * centre)
        end = solve_ivp(rates, (r0, 1), [centre + bend * r0**2 / 6, bend * r0 / 3], method="DOP853", rtol=1e-11, atol=1e-14).y[:, -1]
        return end[0] + q["D"] / (q["Rp"] * q["kls"]) * end[1], end[1]

    def slope(liquid: float) -> float:
        return sphere(brentq(lambda c: sphere(c)[0] - liquid, 0, max(liquid, 1e-12), xtol=1e-14))[1] if liquid > 0 else 0.0

    x = np.array([0.002, 0.01, 0.03, 0.1, 0.5, 1.0])
    exact = solve_ivp(lambda _, y: [q["g"] * (1 - y[0]) - q["q"] * slope(y[0])], (0, 1), [0.0], method="LSODA", rtol=1e-8, atol=1e-10, t_eval=x).y[0]
    return float(np.abs(solution(x=x, r=np.ones_like(x))["l"] - exact).max())


@cache
def _graetz(count: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decay rates and shapes of the concentration between two walls, with polynomials (1 - x^2) P_2k(x)."""
    from numpy.polynomial import legendre

    x, w = gauss(-1, 1, 200)
    shapes = np.array([legendre.legmul(legendre.poly2leg([1, 0, -1]), np.eye(2 * k + 1)[2 * k]).tolist() + [0.0] * (2 * (count - k)) for k in range(count)])
    value = np.array([legendre.legval(x, c) for c in shapes])
    slope = np.array([legendre.legval(x, legendre.legder(c)) for c in shapes])
    weight = 1.5 * (1 - x**2) * w
    rates, modes = eigh((slope * w) @ slope.T, (value * weight) @ value.T)
    return rates, modes * (modes.T @ (value @ weight)), shapes


def channel(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    from numpy.polynomial import legendre

    rates, modes, shapes = _graetz()
    grow = np.exp(-rates[:, None] * 1e-9 * 0.79 / 2e-4**2 * t.ravel())
    value = np.array([legendre.legval(x.ravel(), c) for c in shapes])
    return 0.36 * (value * (modes @ grow)).sum(axis=0).reshape(x.shape)


def across_the_square(x: float, y: float, e: float = 0.01, count: int = 4000) -> float:
    """Transport with diffusion in a square: u = p + exp(b.x / 2e) v, with a sine series for every side."""
    bx, by = 0.5 / (2 * e), np.sqrt(0.75) / (2 * e)
    slope = 1 / (0.5 + np.sqrt(0.75))  # p = slope (x + y) satisfies the equation
    n = np.arange(1, count + 1) * np.pi
    k = np.sqrt(n**2 + bx**2 + by**2)

    def side(distance: float, along: float, b: float, g0: float, g1: float) -> np.ndarray:
        """v = (g0 + g1 s) exp(-b s) on one side, zero on the others."""
        c = -b + 1j * n
        end = np.exp(c)
        first, second = (end - 1) / c, (end * (c - 1) + 1) / c**2
        fade = (np.exp(-k * distance) - np.exp(-k * (2 - distance))) / (1 - np.exp(-2 * k))
        return 2 * (g0 * first + g1 * second).imag * np.sin(n * along) * fade

    v = side(x, y, by, 1, -slope) + side(y, x, bx, 1, -slope)
    v = v + np.exp(-bx) * side(1 - x, y, by, -slope, -slope) + np.exp(-by) * side(1 - y, x, bx, -slope, -slope)
    return float(slope * (x + y) + np.exp(bx * x + by * y) * v.sum())


def poisson_lines(y: float, count: int = 400) -> float:
    """Integral of the squared solution of the Poisson equation along a horizontal line."""
    m = np.arange(1, 2 * count, 2)
    across = 16 / (np.pi**4 * m[:, None] * m * (m[:, None] ** 2 + m**2)) @ np.sin(m * np.pi * y)
    return float((across**2).sum() / 2)


def ring_currents(r: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Axial field of two rings at z = -1/2 and 1/2, with elliptic integrals."""

    def ring(z: np.ndarray) -> np.ndarray:
        near, far = (1 - r) ** 2 + z**2, (1 + r) ** 2 + z**2
        m = 4 * r / far
        return (special.ellipk(m) + (1 - r**2 - z**2) / near * special.ellipe(m)) / (2 * np.pi * np.sqrt(far))

    return ring(z - 0.5) + ring(z + 0.5)


def sphere(ka: float):
    def deviation(solution) -> float:
        p = grid(solution, s=np.linspace(0.05, 1, 60), m=np.linspace(-1, 1, 121))
        found, exact = solution(**p), scattered(ka, p["s"], p["m"])
        return float(np.abs(found["a"] + 1j * found["b"] - exact).max() / np.abs(exact).max())

    return deviation


# ------------------------------------------------------------------ the cases

STUDY = {"u": (0.00635, 0.0127, 0.0254), "kgl": (0.0005685, 0.005685, 0.05685, 0.5685), "kls": (5e-5, 1e-4, 1e-3, 0.1), "kv": (0.1, 1.0, 10.0, 100.0)}
SAID = {"u": "liquid velocity {} m/s", "kgl": "gas to liquid {} m/s", "kls": "liquid to solid {} m/s", "kv": "reaction rate {} 1/s"}
USUAL = {"u": 0.0127, "kgl": 0.05685, "kls": 1e-4, "kv": 1.0}
M_PER_S = 343.0

CASES = [
    *(Case(f"bed_{k}_{n}", THESIS, f"Packed bed, {SAID[k].format(v)}", "comsol/packed_bed.pmo",
           [Want("largest deviation", 0.0, EXACT, bed(0.0), ".0e")], {"tol": 1e-5}, {k: v})
      for k, values in STUDY.items() for n, v in enumerate(values) if v != USUAL[k]),
    Case("network", THESIS, "Reaction network in the packed bed", "comsoldocs/network_bed.pmo",
         [Want("largest deviation in the liquid", 0.0, EXACT, network, ".0e")], {"tol": 1e-5}),
    Case("langmuir", THESIS, "Langmuir-Hinshelwood kinetics in the packed bed", "comsoldocs/langmuir_bed.pmo",
         [Want("largest deviation in the liquid", 0.0, "separate integration", levelling, ".0e")], {"tol": 1e-5},
         remark="With the constants of the thesis, which gives no value for this case."),
    Case("plane", THESIS, "Packed bed, axisymmetric", "comsoldocs/bed_plane.pmo",
         [Want("largest difference from the 1D bed", 0.0, "exact", lambda s: bed(0.0)(_Slice(s)), ".0e")], {"tol": 1e-5}),
    Case("channel", THESIS, "Channel of a monolith with copper walls", "comsoldocs/channel.pmo",
         [Want("concentration in the middle of the outlet (mM)", float(channel(np.array(0.0), np.array(1.0))), "exact series; the thesis finds 0.1290 or 0.1504, and expects 0.36", lambda s: float(s(x=0, t=1)["c"]), ".6f"),
          Want("largest deviation behind a fifth of the length", 0.0, "exact series", largest_gap("c", channel, x=np.linspace(-1, 1, 41), t=np.linspace(0.2, 1, 9)), ".0e")],
         {"tol": 1e-6}, remark="Flow between flat walls. The concentration jumps where the walls begin."),
    Case("reactor", THESIS, "Reactor with axial dispersion and transfer to the packing", "comsoldocs/dispersion_reactor.pmo",
         [Want("largest deviation", 0.0, EXACT, largest_gap("c", dispersion, z=np.linspace(0, 1, 41), N=np.linspace(0, 10, 41)), ".0e")], {"tol": 1e-8},
         remark="Flow and dispersion of the monolith at 5 mL/min. The transfer coefficient is a coordinate, so that it can be read from the outlet concentration."),
    Case("washcoat", THESIS, "Washcoat of 60 um", "comsoldocs/washcoat.pmo",
         [Want("catalyst effectiveness", 0.9999996, "thesis", average("c"), ".7f")], {"tol": 1e-10}),
    Case("sphere500", BLOG, "Spherical scatterer at 500 Hz", "comsol/sphere_scatter.pmo",
         [Want("largest deviation", 0.0, EXACT, sphere(2 * np.pi * 500 / M_PER_S), ".0e")], {"tol": 1e-5}, {"ka": 2 * np.pi * 500 / M_PER_S},
         remark="The blog does not give the radius; 1 m is assumed."),
    Case("sphere1400", BLOG, "Spherical scatterer at 1400 Hz", "comsol/sphere_scatter.pmo",
         [Want("largest deviation", 0.0, EXACT, sphere(2 * np.pi * 1400 / M_PER_S), ".0e")], {"tol": 1e-5, "basis": "chebyshev"}, {"ka": 2 * np.pi * 1400 / M_PER_S},
         remark="Chebyshev polynomials; with powers the error stays at 3e-2."),
    Case("transport", MANUAL, "Transport with little diffusion (stabilization)", "comsoldocs/stabilization.pmo",
         [Want(f"value at x = {x}, y = {y}", across_the_square(x, y), EXACT, lambda s, x=x, y=y: float(s(x=x, y=y)["u"]), ".6f") for x, y in ((0.5, 0.5), (0.3, 0.8), (0.9, 0.8))],
         {"tol": 1e-3}, remark="With 100 times the diffusion of the manual. The boundary values jump in two corners."),
    Case("projection", MANUAL, "Projection coupling: squared solution integrated along lines", "comsoldocs/projection.pmo",
         [Want(f"integral at y = {y}", poisson_lines(y), "exact series", lambda s, y=y: float(s(x=0, y=y)["p"]), ".8f") for y in (0.5, 0.25)], {"tol": 1e-4}),
    Case("helmholtz", BOOK, "Helmholtz coil", "comsoldocs/helmholtz.pmo",
         [Want("largest deviation / field in the centre", 0.0, "exact, elliptic integrals",
               lambda s: largest_gap("B", ring_currents, r=np.linspace(0, 0.4, 21), z=np.linspace(-0.4, 0.4, 41))(s) / 0.8**1.5, ".0e")],
         method="taylor", order=12, remark="The space between the rings, with formulas in `z`: `--method taylor --order 12`. Thin rings instead of windings."),
]  # fmt: skip


class _Slice:
    """The axisymmetric bed at half of its radius, seen as the bed with one dimension."""

    def __init__(self, solution) -> None:
        self.solution, self.model = solution, solution.model

    def __call__(self, x, r):
        return self.solution(x=x, r=r, R=np.full_like(x, 0.5))


OPEN = [
    Open(MANUAL, "Transport with little diffusion, 1e-4 as in the manual", "Tried down to 0.002: not converged there (error 0.14). At 1e-4 the layers at the walls are 10,000 times thinner than the square."),
    Open(MANUAL, "Extrusion couplings", "No model needed: a solution can be evaluated at any place, and an unknown of one coordinate can stand in an equation with two, as in the packed beds.", "covered"),
    Open(BLOG, "Which of the two thin layers is heated", "The blog heats Layer 2, the lower side. Both blocks and both layers are alike in our model, so the other choice gives the mirror image.", "covered"),
    Open("Introduction", "Wrench", "Computed with a parametric shape in the collection of ElmerStudio, tolerance not reached, see the table there.", "elsewhere"),
    Open("Introduction", "Busbar with titanium bolts", "Computed in the collection of ElmerStudio, tolerance not reached, see the table there. The variant with air flowing around it is open: 3D flow around corners.", "elsewhere"),
]
