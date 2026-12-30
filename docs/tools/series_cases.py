"""Compare the series that can be chosen for a coordinate: true error, number of coefficients and time.

    python docs/tools/series_cases.py [case ...]

Every case has an exact or a published solution. The results go to `series_results.json`; cases that are named replace
only their own rows. "powers" is the default of the program, Taylor polynomials.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import checkout  # noqa: F401
import numpy as np
from scipy import integrate, optimize, special

from pdae_asymp.api import solve
from pdae_asymp.parser import parse_modelica_source
from pdae_asymp.results import TaylorConfig

RESULTS = Path(__file__).with_name("series_results.json")
LIMIT = 60.0  # seconds for one run


def wall(x, t):
    k = np.sqrt(2j * np.pi / 0.05)
    return np.real(np.exp(2j * np.pi * t) * np.cosh(k * (1 - x)) / np.cosh(k))


def string(x, t):
    return np.sin(np.pi * x) * np.cos(np.pi * t) + 0.3 * np.sin(3 * np.pi * x) * np.cos(3 * np.pi * t)


def burgers(x, t, nu=0.1):
    """Cole and Hopf: the exact solution for u(x, 0) = sin(x) as a quotient of two integrals over a period."""
    y = np.linspace(-np.pi, np.pi, 4001)[:-1]
    out = np.empty(len(x))
    for k, (a, s) in enumerate(zip(x, t)):
        # Heat kernel on the circle, applied to exp(-(1 - cos y) / (2 nu)).
        n = np.arange(1, 60)
        phi = np.exp(-(1 - np.cos(y)) / (2 * nu))
        c = 2 * np.array([np.mean(phi * np.cos(m * y)) for m in n])
        decay = np.exp(-nu * n**2 * s)
        value, slope = np.mean(phi) + np.sum(c * decay * np.cos(n * a)), -np.sum(n * c * decay * np.sin(n * a))
        out[k] = -2 * nu * slope / value
    return out


AMPLITUDE = 2.0


def _duffing() -> tuple[float, float, float]:
    """u'' + u + u^3 = 0 with u = A cn(w t | m): w^2 = 1 + A^2, m = A^2 / (2 w^2)."""
    w = np.sqrt(1 + AMPLITUDE**2)
    m = AMPLITUDE**2 / (2 * w**2)
    return w, m, 4 * special.ellipk(m) / w


def duffing(s):
    w, m, period = _duffing()
    return AMPLITUDE * special.ellipj(w * period * s, m)[1]


def layer(x, eps=1e-4):
    return x - (np.exp((x - 1) / eps) - np.exp(-1 / eps)) / (1 - np.exp(-1 / eps))


def helmholtz(k: float) -> dict:
    a, b = 0.6 * k, 0.8 * k
    return {
        "title": f"Helmholtz equation, wave number {k:g}",
        "model": f"""model Waves domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real u(x, y);
          equation pder(u, x, 2) + pder(u, y, 2) + {k}^2*u = 0;
          boundary algorithm u(0, y) := cos({b}*y); u(1, y) := cos({a} + {b}*y);
          u(x, 0) := cos({a}*x); u(x, 1) := cos({a}*x + {b}); end Waves;""",
        "exact": lambda x, y: np.cos(a * x + b * y),
        "choices": [None, {"x": "chebyshev", "y": "chebyshev"}, {"x": "plane-waves", "y": "plane-waves"}],
    }


def vibrating(end: float) -> dict:
    return {
        "title": f"String over {end / 2:g} periods",
        "model": f"""model String domain Real x(start=0, end=1); domain Real t(start=0, end={end}); field Real u(x, t);
          equation pder(u, t, 2) = pder(u, x, 2);
          boundary algorithm u(0, t) := 0; u(1, t) := 0;
          u(x, 0) := sin(pi*x) + 0.3*sin(3*pi*x); pder(u, t)(x, 0) := 0; end String;""",
        "exact": string,
        "choices": [None, {"x": "sine"}, {"x": "sine", "t": "exponential"}],
    }


CASES: dict[str, dict] = {
    "wall": {
        "title": "Daily temperature wave in a wall",
        "model": """model Wall domain Real x(start=0, end=1); domain Real t(start=0, end=1); field Real u(x, t);
          equation pder(u, t) = 0.05*pder(u, x, 2);
          boundary algorithm u(0, t) := cos(2*pi*t); pder(u, x)(1, t) := 0; boundary equation u(x, 0) = u(x, 1); end Wall;""",
        "exact": wall,
        "choices": [None, {"t": "fourier"}],
    },
    "string3": vibrating(6),
    "string20": vibrating(40),
    "string100": vibrating(200),
    "helmholtz30": helmholtz(30.3),
    "helmholtz120": helmholtz(120.3),
    "mathieu": {
        "title": "Mathieu's equation, q = 25, six lowest values",
        "model": """model Mathieu domain Real x(start=0, end=2*pi); eigenvalue Real a; field Real u(x);
          equation -pder(u, x, 2) + 50*cos(2*x)*u = a*u;
          boundary equation u(0) = u(2*pi); pder(u, x)(0) = pder(u, x)(2*pi); end Mathieu;""",
        "values": lambda: sorted(
            [special.mathieu_a(k, 25) for k in range(6)] + [special.mathieu_b(k, 25) for k in range(1, 6)]
        )[:6],
        "near": -40.0,
        "choices": [None, {"x": "chebyshev"}, {"x": "fourier"}],
    },
    "polar": {
        "title": "Laplace equation in a ring, polar coordinates",
        "model": """model Ring domain Real r(start=0.5, end=1); domain Real p(start=0, end=2*pi); field Real u(r, p);
          equation r^2*pder(u, r, 2) + r*pder(u, r) + pder(u, p, 2) = 0;
          boundary algorithm u(1, p) := exp(cos(p))*cos(sin(p)); u(0.5, p) := exp(0.5*cos(p))*cos(0.5*sin(p));
          boundary equation u(r, 0) = u(r, 2*pi); pder(u, p)(r, 0) = pder(u, p)(r, 2*pi); end Ring;""",
        "exact": lambda r, p: np.exp(r * np.cos(p)) * np.cos(r * np.sin(p)),
        "choices": [None, {"p": "fourier"}],
    },
    "duffing": {
        "title": "Duffing oscillator, unknown period",
        "model": f"""model Duffing domain Real s(start=0, end=1); field Real u(s, start={AMPLITUDE}*cos(2*pi*s)); Real T(start=3);
          equation pder(u, s, 2) + T^2*(u + u^3) = 0;
          boundary algorithm u(0) := {AMPLITUDE}; pder(u, s)(0) := 0; u(1) := {AMPLITUDE}; end Duffing;""",
        "exact": duffing,
        "choices": [None, {"s": "fourier"}],
    },
    "burgers": {
        "title": "Burgers' equation, periodic",
        "model": """model Burgers domain Real x(start=0, end=2*pi); domain Real t(start=0, end=2); field Real u(x, t);
          equation pder(u, t) + u*pder(u, x) = 0.1*pder(u, x, 2);
          initial algorithm u(x, 0) := sin(x); boundary equation u(0, t) = u(2*pi, t); pder(u, x)(0, t) = pder(u, x)(2*pi, t); end Burgers;""",
        "exact": burgers,
        "tol": 1e-6,
        "seconds": 150.0,
        "choices": [None, {"x": "fourier"}],
    },
    "front": {
        "title": "Steep front tanh(30 x) in a plane",
        "model": """model Front domain Real x(start=-1, end=1); domain Real y(start=0, end=1); field Real u(x, y);
          equation pder(u, x, 2) + pder(u, y, 2) = -1800*tanh(30*x)*(1 - tanh(30*x)^2)*(1 + y);
          boundary algorithm u(-1, y) := -tanh(30)*(1 + y); u(1, y) := tanh(30)*(1 + y);
          u(x, 0) := tanh(30*x); u(x, 1) := 2*tanh(30*x); end Front;""",
        "exact": lambda x, y: np.tanh(30 * x) * (1 + y),
        "choices": [None, {"x": "chebyshev"}, {"x": "fourier+powers"}],
    },
    "layer": {
        "title": "Boundary layer of thickness 1e-4",
        "model": """model Layer domain Real x(start=0, end=1); field Real u(x);
          equation -1e-4*pder(u, x, 2) + pder(u, x) = 1; boundary algorithm u(0) := 0; u(1) := 0; end Layer;""",
        "exact": layer,
        "choices": [None, {"x": "chebyshev"}],
    },
    "plain": {
        "title": "Smooth, not periodic: u'' + 9 u = exp(x)",
        "model": """model Plain domain Real x(start=0, end=1); field Real u(x);
          equation pder(u, x, 2) + 9*u = exp(x); boundary algorithm u(0) := 0; u(1) := 1; end Plain;""",
        "exact": lambda x: np.exp(x) / 10 - 0.1 * np.cos(3 * x) + (1 - np.e / 10 + 0.1 * np.cos(3)) / np.sin(3) * np.sin(3 * x),
        "choices": [None, {"x": "chebyshev"}, {"x": "fourier"}, {"x": "fourier+powers"}],
    },
}


def label(choice: dict | None) -> str:
    return ", ".join(f"{k} = {v}" for k, v in choice.items()) if choice else "powers"


def run(case: dict, choice: dict | None) -> dict:
    model = parse_modelica_source(case["model"])
    options = TaylorConfig(basis=choice, tol=case.get("tol", 1e-8), max_seconds=case.get("seconds", LIMIT), eigen_target=case.get("near", 0.0))
    row: dict = {"series": label(choice)}
    start = time.perf_counter()
    try:
        s = solve(model, "polynomial", taylor=options)
    except (ValueError, RuntimeError) as exc:
        return row | {"status": "no result", "why": str(exc), "seconds": round(time.perf_counter() - start, 1)}
    row |= {"status": s.status, "seconds": round(time.perf_counter() - start, 1)}
    row |= {"coefficients": s.raw.info["coefficients"], "expansions": s.raw.info.get("expansions", 1)}
    row["estimate"] = float(f"{s.estimated_error:.1e}")
    if "values" in case:
        exact = np.array(case["values"]())
        found = np.sort(np.real(s.eigenvalues))
        row["found"] = len(found)
        gaps = [np.min(np.abs(exact - v)) for v in found]
        row["error"] = float(f"{np.max(gaps) / np.abs(exact).max():.1e}")
        return row
    rng = np.random.default_rng(12)
    points = {n: d.start + (d.end - d.start) * rng.random(1500) for n, d in model.domains.items()}
    exact = case["exact"](*points.values())
    row["error"] = float(f"{np.max(np.abs(s(**points)['u'] - exact)) / np.max(np.abs(exact)):.1e}")
    return row


def self_check() -> None:
    """The reference solutions themselves, against another way to compute them."""
    w, m, period = _duffing()
    found = integrate.solve_ivp(lambda _, y: [y[1], -y[0] - y[0] ** 3], (0, 0.3 * period), [AMPLITUDE, 0], rtol=1e-11, atol=1e-12)
    assert abs(found.y[0, -1] - duffing(0.3)) < 1e-8
    # Before the front forms, viscosity matters little and u = sin(x - u t).
    slope = optimize.brentq(lambda u: u - np.sin(1.0 - u * 0.2), -1, 1)
    assert abs(burgers(np.array([1.0]), np.array([0.2]), nu=0.01)[0] - slope) < 0.01


def main(names: list[str]) -> None:
    self_check()
    results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    for name in names or list(CASES):
        case = CASES[name]
        rows = []
        for choice in case["choices"]:
            row = run(case, choice)
            rows.append(row)
            print(f"{name:<13} {row['series']:<34} {row['status']:<14}", end="")
            print(f" error {row.get('error', '-')!s:<8} estimate {row.get('estimate', '-')!s:<8}", end="")
            print(f" {row.get('coefficients', '-')!s:>6} coefficients {row['seconds']:>6} s", flush=True)
        results[name] = {"title": case["title"], "rows": rows}
        # Other runs may have added cases in the meantime.
        results = (json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}) | {name: results[name]}
        ordered = {k: results[k] for k in CASES if k in results}
        RESULTS.write_text(json.dumps(ordered, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1:])
