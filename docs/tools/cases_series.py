"""The examples of a collection on power series, asymptotic expansions and spectral methods.

The sources give general solutions; here the free constants are fixed by simple start values. References are the exact
solutions, or for equations without one a Runge-Kutta solution with a tolerance of 1e-13 ("Runge-Kutta").
"""

from __future__ import annotations

import numpy as np
from scipy import special
from scipy.integrate import solve_bvp, solve_ivp

from replicate import Case, Open, Want

SYMPY = "SymPy manual, ordinary differential equations"
STACK = "Mathematica Stack Exchange"


def largest_gap(name: str, exact, lo: float, hi: float):
    """Largest difference from the exact solution at 200 places, relative to its size."""

    def value(solution) -> float:
        x = np.linspace(lo, hi, 200)
        given = np.asarray(exact(x), dtype=float) * np.ones(len(x))
        return float(np.abs(solution(x=x)[name] - given).max() / np.abs(given).max())

    return value


def stepped(rates, start: list[float], x0: float, k: int = 0):
    def exact(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        return solve_ivp(rates, (x0, float(x.max())), start, method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True).sol(x)[k]

    return exact


def fifth(x: np.ndarray) -> np.ndarray:
    roots = np.roots([1, 0, 0, 0, 10, -2])
    c = np.linalg.solve(np.vander(roots, 5, increasing=True).T, [1, 0, 0, 0, 0])
    return np.real(np.exp(np.outer(x, roots)) @ c)


def matrix(a: list[list[float]], b: list[float], start: list[float], k: int):
    """Solution of u' = a u + b with constant coefficients."""

    def exact(x: np.ndarray) -> np.ndarray:
        from scipy.linalg import expm

        whole = np.zeros((3, 3))
        whole[:2, :2], whole[:2, 2] = a, b
        return np.array([(expm(whole * v) @ [*start, 1.0])[k] for v in x])

    return exact


def log_potential(x: np.ndarray) -> np.ndarray:
    grid = np.linspace(0.2, 5, 400)
    rates = lambda r, u: np.array([u[1], -u[1] / r + (np.log(r) + 1) * u[0]])  # noqa: E731
    found = solve_bvp(rates, lambda a, b: np.array([a[0] - 1, b[0]]), grid, np.array([np.exp(-grid), -np.exp(-grid)]), tol=1e-11, max_nodes=200000)
    return found.sol(x)[0]


def airy_layer(x: np.ndarray) -> np.ndarray:
    """Variation of parameters with Airy functions; the Wronskian of Ai and Bi is 1 / pi."""
    s = 100 ** (1 / 3)
    nodes, weights = np.polynomial.legendre.leggauss(4000)
    out = []
    ends = {}
    for v in (*np.atleast_1d(x), -5.0, 5.0):
        half, middle = 0.5 * (v + 5), 0.5 * (v - 5)
        a = special.airy(s * (middle + half * nodes))
        b = special.airy(s * (0.5 * (v + 5) + 0.5 * (5 - v) * nodes))
        here = special.airye(s * v), special.airy(s * v)
        low = np.sum(half * weights * a[2] * here[1][0]) if v > -5 else 0.0
        high = np.sum(0.5 * (5 - v) * weights * b[0] * here[1][2]) if v < 5 else 0.0
        ends[v] = -100 * np.pi / s * (low + high)
        out.append(ends[v])
    a, b = special.airy(-5 * s), special.airy(5 * s)
    c = np.linalg.solve([[a[0], a[2] / b[2]], [b[0], 1.0]], [-ends[-5.0], -ends[5.0]])
    v = special.airy(s * np.atleast_1d(x))
    return np.array(out[:-2]) + c[0] * v[0] + c[1] * v[2] / b[2]


def groove(x: np.ndarray) -> np.ndarray:
    factors = [0, 1 / 2, -1 / 3, -1 / 54, -1 / 81, -11 / 1215, -77 / 10935, -187 / 32805, -187 / 39366]
    f = np.polynomial.Polynomial(factors)
    rates = lambda s, u: [u[1], (-2 * u[1] ** 2 + (1 - s) * u[1] - u[0]) / u[0]]  # noqa: E731
    run = solve_ivp(rates, (0.01, 0.8), [f(0.01), f.deriv()(0.01)], method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True)
    return np.where(1 - x < 0.01, f(1 - x), run.sol(np.maximum(1 - x, 0.01))[0])


def ode(key: str, where: str, title: str, lo: float, hi: float, exact, origin: str = "exact", options: dict | None = None, remark: str = "", second=None):
    wanted = [Want("largest error of f", 0.0, origin, largest_gap("f", exact, lo, hi), ".0e")]
    if second:
        wanted.append(Want("largest error of g", 0.0, origin, largest_gap("g", second, lo, hi), ".0e"))
    return Case(key, where, title, f"series/{key}.pmo", wanted, {"tol": 1e-10, **(options or {})}, remark=remark)


def implicit(key: str, title: str, lo: float, hi: float, relation):
    """The exact solution is a relation between x and f."""

    def value(solution) -> float:
        x = np.linspace(lo, hi, 200)
        return float(np.abs(relation(x, solution(x=x)["f"])).max())

    return Case(key, SYMPY, title, f"series/{key}.pmo", [Want("largest error in the exact relation", 0.0, "exact", value, ".0e")], {"tol": 1e-10})


E = np.e
CASES = [
    implicit("exact", "cos f - (x sin f - f²) f' = 0", 0, 0.3, lambda x, f: x * np.cos(f) + f**3 / 3 - 1 / 3),
    implicit("homogeneous", "2 x f + (x² + f²) f' = 0", 0, 2, lambda x, f: x**2 * f + f**3 / 3 - 1 / 3),
    ode("linear", SYMPY, "x f' - f = x² sin x", 1, 4, lambda x: x * (2 - np.cos(x))),
    ode("riccati", SYMPY, "Riccati equation", 1, 2, lambda x: (8 - 5 * x**9) / (x**2 * (2 + x**9))),
    ode("airy", SYMPY + "; Dedalus", "Airy's equation", -8, 3, lambda x: special.airy(x)[0]),
    ode("bessel", SYMPY + "; Dedalus", "Bessel's equation", 1, 20, lambda x: special.jv(2, x)),
    ode("bernoulli", SYMPY, "Bernoulli equation", 1, 5, lambda x: 1 / (x + np.log(x) + 1)),
    ode("liouville", SYMPY, "Liouville equation", 1, 5, lambda x: np.sqrt(1 + np.log(x))),
    ode("fifth", SYMPY, "Fifth order, constant coefficients", 0, 1, fifth),
    ode("fourth", SYMPY, "Fourth order, constant coefficients", 0, 2, lambda x: x * np.exp(x) + np.exp(-2 * x) * np.cos(x)),
    ode("undetermined", SYMPY, "f'' + 2 f' + f = 4 x² exp(-x) - cos 2x", 0, 6,
        lambda x: x**4 * np.exp(-x) / 3 - 4 * np.sin(2 * x) / 25 + 3 * np.cos(2 * x) / 25),
    ode("variation", SYMPY, "Third order with exp(x) log x", 1, 3, lambda x: np.exp(x) * x**3 * (6 * np.log(x) - 11) / 36),
    ode("euler", SYMPY, "4 x² f'' + f = 0", 1, 5, lambda x: np.sqrt(x) * (1 + np.log(x))),
    ode("euler2", SYMPY, "x² f'' - 4 x f' + 6 f = 0", 1, 5, lambda x: x**2 * (1 + 2 * x)),
    ode("euler3", SYMPY, "x² f'' - 2 x f' + 2 f = x⁴", 1, 3, lambda x: x + x**2 + x**4 / 6),
    ode("euler4", SYMPY, "x² f'' - 2 x f' + 2 f = log x", 1, 5, lambda x: x + x**2 + np.log(x) / 2 + 3 / 4),
    ode("algebraic", SYMPY, "f (f'² - 1) = 0", 0, 2, lambda x: 1 + x, options={"guess": 1.0}, remark="One of several solutions; the start values choose it."),
    ode("reducible", SYMPY, "f'' + x f'² = 0", 0, 3, lambda x: 2 * np.arctan(x)),
    ode("separable", SYMPY, "f f' + x = 3 x f²", 0, 1, lambda x: np.sqrt((1 + 2 * np.exp(3 * x**2)) / 3)),
    ode("almost", SYMPY, "x f' + x f + 1 = 0", 1, 3, lambda x: (special.expi(1) - special.expi(x)) * np.exp(-x)),
    ode("coefficients", SYMPY, "(x + f + 1) f' + f - 6 x + 1 = 0", 0, 3, lambda x: -x - 1 + np.sqrt(4 + 7 * x**2)),
    ode("reduced", SYMPY, "(x - x² f) f' - f = 0", 1, 4, lambda x: (1 - np.sqrt(1 + x**2)) / x),
    ode("lie", SYMPY, "f' + 2 x f = x exp(-x²)", 0, 3, lambda x: (1 + x**2 / 2) * np.exp(-(x**2))),
    ode("hypergeometric", SYMPY, "Hypergeometric equation", -0.9, 0.5, lambda x: (1 + x) / (1 - x) ** 3,
        remark="The singular point x = 0 lies inside; the polynomial passes through it."),
    ode("first_series", SYMPY, "exp(x) f' = f", 0, 3, lambda x: np.exp(1 - np.exp(-x))),
    ode("second_series", SYMPY, "f'' + f = 0", 0, 10, np.cos),
    ode("regular_point", SYMPY, "x f'' + 2 f' + x f = 0", 0, 10, lambda x: np.sinc(x / np.pi)),
    ode("sine_product", "Blog on power series in SymPy", "f' = sin(x f) about x = 2", 2, 6, stepped(lambda x, u: np.sin(x * u), [2.0], 2.0), "Runge-Kutta"),
    ode("pair", SYMPY, "f' = g, g' = f", 0, 2, np.cosh, second=np.sinh),
    ode("pair_constant", SYMPY, "x' = x + y + 1, y' = x - y", 0, 2, matrix([[1, 1], [1, -1]], [1, 0], [1, 0], 0), second=matrix([[1, 1], [1, -1]], [1, 0], [1, 0], 1)),
    ode("pair_fast", SYMPY, "f' = 7 f + 12 g, g' = 20 f - g", 0, 0.5, matrix([[7, 12], [20, -1]], [0, 0], [1, 0], 0), second=matrix([[7, 12], [20, -1]], [0, 0], [1, 0], 1)),
    ode("pair_turning", SYMPY, "f' = f + x g, g' = -x f + g", 0, 4, lambda x: np.exp(x) * np.cos(x**2 / 2), second=lambda x: -np.exp(x) * np.sin(x**2 / 2)),
    ode("pair_apart", SYMPY, "f' = f + x g, g' = x f - g", 0, 3, stepped(lambda x, u: [u[0] + x * u[1], x * u[0] - u[1]], [1.0, 0.0], 0.0), "Runge-Kutta",
        remark="SymPy refuses this one because the coefficients do not commute."),
    ode("pair_squares", SYMPY, "f'² = g², g' = g", 0, 2, np.exp, second=np.exp, options={"guess": 1.0}, remark="The other solution is f = 2 - exp(x)."),
    ode("pair_roots", SYMPY, "f'² - 2 f' + 1 = 4, g' = f / 2", 0, 2, lambda x: 1 + 3 * x, second=lambda x: x / 2 + 3 * x**2 / 4,
        remark="The other solution has f' = -1; the start value chooses."),
    ode("pair_mixed", SYMPY, "x'' = x' + x, y' = y + x", 0, 2, stepped(lambda x, u: [u[1], u[1] + u[0], u[2] + u[0]], [1.0, 0.0, 0.0], 0.0), "Runge-Kutta",
        second=stepped(lambda x, u: [u[1], u[1] + u[0], u[2] + u[0]], [1.0, 0.0, 0.0], 0.0, 2)),
    ode("pair_nonlinear", SYMPY, "x' = x + y, y' = y² + x", 0, 0.6, stepped(lambda x, u: [u[0] + u[1], u[1] ** 2 + u[0]], [1.0, 0.0], 0.0), "Runge-Kutta",
        second=stepped(lambda x, u: [u[0] + u[1], u[1] ** 2 + u[0]], [1.0, 0.0], 0.0, 1)),
    ode("series15", STACK, "x'' - t x' + sin t = 0", 0, 2, stepped(lambda x, u: [u[1], x * u[1] - np.sin(x)], [0.0, 1.0], 0.0), "Runge-Kutta"),
    ode("catenary", STACK, "x x'' - 1 - x'² = 0", 0, 3, np.cosh),
    ode("arccosine", STACK, "Equation of an arc cosine", 0.2, 0.8, np.arccos, remark="The equation is singular at 0, so the start values are given at 0.2."),
    ode("log_potential", STACK, "-f'' - f'/r + (log r + a) f = 0", 0.2, 5, log_potential, "collocation, tolerance 1e-11", {"tol": 1e-9}, "With a = 1 on a finite interval."),
    ode("frobenius", "Wikipedia, method of Frobenius", "z² f'' - z f' + (1 - z) f = 0", 0, 4, lambda x: x * special.i0(2 * np.sqrt(x))),
    ode("kummer", "Wikipedia, method of Frobenius", "Kummer's equation", 0, 3, lambda x: np.where(x > 0, np.expm1(x) / np.where(x > 0, x, 1), 1)),
    ode("hermite", "Wikipedia, power series solution", "Hermite's equation", 0, 2, lambda x: special.hyp1f1(-0.25, 0.5, x**2)),
    ode("groove", "Wikipedia, power series solution", "Capillary flow in a groove", 0.2, 1, groove, "Runge-Kutta from a series at 1", {"tol": 1e-9},
        "The factor of the highest derivative vanishes at 1, and the solution ends with a vertical slope at 0."),
    ode("airy_layer", "Chebfun guide", "0.01 u'' - x u = 1", -5, 5, airy_layer, "exact, Airy functions", {"tol": 1e-9}),
    Case("wave_powers", "Question on algorithms for power series", "Wave equation with polynomial data", "series/wave_powers.pmo",
         [Want("largest error", 0.0, "exact", lambda s: float(max(abs(s(x=x, t=t)["u"] - (x + t) ** 2 - x - t) for x in (-1, 0.3, 1) for t in (0, 0.4, 1))), ".0e")]),
]  # fmt: skip

HERE, NOT, NONE = "solved on another page", "open", "nothing to solve"
OPEN = [
    Open("Dedalus manual", "Rayleigh-Bénard convection", "xref:elmer.adoc[Elmer, GUI 26] and xref:tutorials/onset.adoc[] have the onset and steady cells. The turbulent run of the manual is out of reach.", HERE),
    Open("Dedalus manual", "Korteweg-de Vries and Burgers equation", "Not tried yet. xref:tutorials/solitons.adoc[] solves the equation without viscosity.", NOT),
    Open("Dedalus manual", "Kelvin-Helmholtz instability", "Many small vortices; one polynomial, or a chain in time, needs more coefficients than memory allows.", NOT),
    Open("Dedalus manual", "Taylor-Couette flow", "Not tried yet.", NOT),
    Open("Dedalus slides", "Wave equation", "Not tried yet; the slides give no start values.", NOT),
    Open("Dedalus slides", "Flow in a ball; vortices behind a cylinder; stellar convection", "Turbulent or unsteady flow with many scales.", NOT),
    Open("Spectral method, Wikipedia", "Poisson equation with periodic sides", "Not tried yet.", NOT),
    Open("Spectral method, Wikipedia", "Burgers equation with periodic ends", "Not tried yet.", NOT),
    Open("WKB approximation, Wikipedia", "ε² y'' = Q(x) y, and the Schrödinger equation", "xref:tutorials/tunnelling.adoc[]", HERE),
    Open("Paper on nonlinear equations with Laurent series in several variables", "The worked example", "Not tried yet. The solution has negative and fractional powers of the coordinates.", NOT),
    Open("Question on PDEs with Taylor series", "General system", "No equations are given.", NONE),
    Open("Cauchy-Kovalevskaya theorem, Wikipedia", "Heat equation with the start value 1/(1+x²)", "Not tried yet. The series in time has no radius of convergence.", NOT),
    Open("Chebyshev polynomials, Runge's phenomenon, formal power series, Broyden's method, Cauchy-Hadamard", "Formulas and algorithms", "These sources contain no differential equation.", NONE),
    Open("LibPoly, Polynomial class, SymPy and FriCAS notes", "Algebra with polynomials", "These sources are about software.", NONE),
]
