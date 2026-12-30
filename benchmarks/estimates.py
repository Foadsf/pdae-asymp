"""How the reported error compares with the true one, on problems whose exact solution is known.

    python benchmarks/estimates.py                       # every problem, two at a time
    python benchmarks/estimates.py --jobs 4 plane:       # those whose name begins like this
    python benchmarks/estimates.py --out other.json      # keep the results somewhere else
    python benchmarks/estimates.py --table               # only print the stored results

The true error is measured in the norm that the program claims to estimate: the largest difference over the domain and
its edges, divided by the largest value of the result. The components of one vector share that value. The points at
which it is taken are other ones than those of the program, and half of them lie on the edges. Points and exact
solutions serve for this check only; the solver never sees them.

Every problem is solved with several tolerances, so that the run stops at a low, a middle and a high degree, and with
fixed degrees. Where the equations have an energy, that method is also run alone. A ratio (reported / true) below 1
means that the program promised too much.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np
from scipy import special

ROOT = Path(__file__).parents[1]
TREE = Path(os.environ.get("PDAE_ASYMP_TREE", ROOT))  # another checkout, to compare two versions
sys.path[:0] = [str(TREE), str(TREE / "docs/tools")]
RESULTS = Path(__file__).parent / "results" / "estimates.json"
PI = np.pi
NOISE = 3e-12  # below this share of the size both numbers are rounding, and their ratio says nothing
PAGE = Path(__file__).resolve().parents[1] / "docs/modules/ROOT/partials/error-estimates.adoc"
LIMIT = 60.0  # seconds for one run

X, Y = "domain Real x(start=0, end=1); ", "domain Real y(start=0, end=1); "
Z = "domain Real z(start=0, end=1); "
FLAT = "pder(u, x, 2) + pder(u, y, 2)"
BOX = "u(0, y) = {0}; u(1, y) = {1}; u(x, 0) = {2}; u(x, 1) = {3};"


@dataclass
class Problem:
    """A model, its exact solution, and the runs that are made with it."""

    text: str
    exact: dict  # unknown -> function of the coordinates by name; or the eigenvalues, under "values"
    tags: str
    part: str | None = None  # the STEP file, by name in `parts`
    tols: tuple = (1e-2, 1e-4, 1e-7)
    degrees: tuple = ()
    energy: bool = False
    options: dict = field(default_factory=dict)
    together: tuple = ()  # components of one vector
    space: bool = False  # the exact solution is given in x, y, z although the model has other coordinates
    derived: dict = field(default_factory=dict)  # name -> (function of a solution, the exact value or values)
    late: float = 0.0  # times before this share of the interval are left out: the solution jumps at the start


def model(decl: str, equation: str, conditions: str) -> str:
    return f"model M {decl} equation {equation} boundary equation {conditions} end M;"


DECAY = np.sqrt(1e4 + np.pi**2)  # how fast a layer decays below waves sin(pi x)


def on_part(equation: str, conditions: str, fields: str = "field Real u(P);", more: str = "") -> str:
    return model(f'geometry P = transclude("part.step", coords=(x, y)); {more} {fields}', equation, conditions)


def loaded_square(x, y):
    """Laplace(u) = -1 in the unit square, zero on its edges, from the series in whichever direction decays faster."""
    n = np.arange(1, 9000, 2)[:, None]
    out = np.empty(len(x))
    for at in np.array_split(np.arange(len(x)), max(1, len(x) // 250)):
        a, b = x[at], y[at]
        swap = np.minimum(a, 1 - a) > np.minimum(b, 1 - b)
        a, b = np.where(swap, b, a), np.where(swap, a, b)  # the series runs along a, the shorter way to an edge
        c = np.abs(b - 0.5)
        fall = (np.exp(n * PI * (c - 0.5)) + np.exp(-n * PI * (c + 0.5))) / (1 + np.exp(-n * PI))
        out[at] = a * (1 - a) / 2 - np.sum(4 / (PI * n) ** 3 * fall * np.sin(n * PI * a), axis=0)
    return out


def _images(x, t, f):
    """Sum over the mirror images of both ends of the unit interval, for a wall that stays at zero."""
    s = 2 * np.sqrt(np.maximum(t, 1e-300))
    return sum((-1.0) ** k * (f((x + k) / s) + f((1 - x + k) / s)) for k in range(12))


def cooled(x, t):
    """u_t = u_xx from u = 1, with both ends kept at 0."""
    return 1 - _images(x, t, special.erfc)


def warmed(x, t):
    """u_t = u_xx + 1 from u = 0, with both ends kept at 0: the integral of the last one over time."""
    twice = lambda z: (1 + 2 * z**2) * special.erfc(z) - 2 / np.sqrt(PI) * z * np.exp(-(z**2))  # noqa: E731
    return t * (1 - _images(x, t, twice))

def slender(length: float, nu: float = 0.3) -> tuple[str, dict]:
    """Plane stress in a beam of height 1 that bends like 1 - cos(pi x / (2 L)): the load inside and all tractions follow."""
    import sympy as sp

    x, y = sp.symbols("x y")
    v = 1 - sp.cos(sp.pi * x / (2 * length)) + nu * y**2 / 2 * (sp.pi / (2 * length)) ** 2 * sp.cos(sp.pi * x / (2 * length))
    u = -y * sp.diff(1 - sp.cos(sp.pi * x / (2 * length)), x)
    k, g = 1 / (1 - nu**2), 0.5 / (1 + nu)
    ex, ey, both = sp.diff(u, x), sp.diff(v, y), sp.diff(u, y) + sp.diff(v, x)
    sx, sy, shear = k * (ex + nu * ey), k * (ey + nu * ex), g * both
    write = lambda e: str(sp.N(sp.expand(e), 17)).replace("**", "^")  # noqa: E731
    ends = {"x": (0, length), "y": (-0.5, 0.5)}
    stress = {
        "sx": f"{k!r}*(pder(u, x) + {nu}*pder(v, y))",
        "sy": f"{k!r}*(pder(v, y) + {nu}*pder(u, x))",
        "shear": f"{g!r}*(pder(u, y) + pder(v, x))",
    }
    rows = ["at(x=0): u = 0;", "at(x=0): v = " + write(v.subs(x, 0)) + ";"]
    rows += [f"at(x={length}): {stress['sx']} = {write(sx.subs(x, length))};", f"at(x={length}): {stress['shear']} = {write(shear.subs(x, length))};"]
    for end in ends["y"]:
        rows += [f"at(y={end}): {stress['sy']} = {write(sy.subs(y, end))};", f"at(y={end}): {stress['shear']} = {write(shear.subs(y, end))};"]
    mixed = k * nu + g
    inner = [
        f"{k!r}*pder(u, x, 2) + {g!r}*pder(u, y, 2) + {mixed!r}*pder(v, x, y) = {write(sp.diff(sx, x) + sp.diff(shear, y))};",
        f"{k!r}*pder(v, y, 2) + {g!r}*pder(v, x, 2) + {mixed!r}*pder(u, x, y) = {write(sp.diff(sy, y) + sp.diff(shear, x))};",
    ]
    decl = f"domain Real x(start=0, end={length}); domain Real y(start=-0.5, end=0.5); field Real u(x, y); field Real v(x, y);"
    exact = {n: sp.lambdify((x, y), e, "numpy") for n, e in (("u", u), ("v", v))}
    return model(decl, " ".join(inner), " ".join(rows)), exact


OPENING, SHARE = 0.544483736782464, 0.543075578836737  # Szabo and Babuska: an inward corner of 90 degrees that is pulled open


def torn(x, y):
    """Displacements of plane strain about the corner of the part `corner`, whose bisector points to (-1, 1), for G = 1."""
    kappa, r = 1.8, np.hypot(x, y)  # Poisson's ratio 0.3
    a = np.mod(np.arctan2(y, x), 2 * PI) - 0.75 * PI
    lam, q = OPENING, SHARE
    along = 0.5 * r**lam * ((kappa - q * (lam + 1)) * np.cos(lam * a) - lam * np.cos((lam - 2) * a))
    across = 0.5 * r**lam * ((kappa + q * (lam + 1)) * np.sin(lam * a) + lam * np.sin((lam - 2) * a))
    c, s = np.cos(0.75 * PI), np.sin(0.75 * PI)
    return c * along - s * across, s * along + c * across


def torn_part() -> str:
    """Free edges next to the corner, and the exact displacements on the arc."""
    angle = "(if y >= 0 then acos(x) else 2*pi - acos(x)) - 0.75*pi"
    lam, q, kappa = OPENING, SHARE, 1.8
    along = f"0.5*({kappa - q * (lam + 1)!r}*cos({lam}*({angle})) - {lam}*cos({lam - 2!r}*({angle})))"
    across = f"0.5*({kappa + q * (lam + 1)!r}*sin({lam}*({angle})) + {lam}*sin({lam - 2!r}*({angle})))"
    h = repr(float(np.sqrt(0.5)))
    return on_part(
        "2.5*(pder(u, x, 2) + pder(v, x, y)) + pder(u, x, 2) + pder(u, y, 2) - 0*u = 0;".replace(" - 0*u", "")
        + "2.5*(pder(u, x, y) + pder(v, y, 2)) + pder(v, x, 2) + pder(v, y, 2) = 0;",
        "on(P.low): pder(u, y) + pder(v, x) = 0; on(P.low): 1.5*(pder(u, x) + pder(v, y)) + 2*pder(v, y) = 0;"
        "on(P.left): pder(u, y) + pder(v, x) = 0; on(P.left): 1.5*(pder(u, x) + pder(v, y)) + 2*pder(u, x) = 0;"
        f"on(P.rim): u = -{h}*({along}) - {h}*({across}); on(P.rim): v = {h}*({along}) - {h}*({across});",
        "field Real u(P); field Real v(P);",
    )

def pole(x, y, a=1.15, b=0.4):
    """Harmonic, with a pole just outside the unit square."""
    return (x - a) / ((x - a) ** 2 + (y - b) ** 2)


def box_of(f: str) -> str:
    """Values of an expression in x and y on the four edges of the unit square."""
    import re

    at = lambda n, v: re.sub(rf"\b{n}\b", f"({v})", f)  # noqa: E731
    return BOX.format(at("x", 0), at("x", 1), at("y", 0), at("y", 1))


def modes_of_square() -> list[float]:
    return sorted(PI**2 * (m**2 + n**2) for m in range(1, 8) for n in range(1, 8))


def modes_of_disk() -> list[float]:
    return sorted(z**2 for m in range(12) for z in special.jn_zeros(m, 4) for _ in range(2 if m else 1))


def modes_of_sector() -> list[float]:
    """Three quarters of a disk with free straight edges: zeros of the Bessel functions of order 2 m / 3."""
    from scipy.optimize import brentq

    out, grid = [], np.linspace(0.5, 20, 800)
    for m in range(16):
        v = special.jv(2 * m / 3, grid)
        out += [brentq(lambda z, m=m: special.jv(2 * m / 3, z), a, b) ** 2 for a, b, p, q in zip(grid, grid[1:], v, v[1:]) if p * q < 0]
    return sorted(out)


def corner(x, y):
    return np.hypot(x, y) ** (2 / 3) * np.sin(2 / 3 * np.mod(np.arctan2(y, x), 2 * PI))


def in_time(solution: str, left: str, right: str = "0", end: float = 1.0, box: tuple = (0, 1), order: int = 1, sides: int = 2) -> tuple[str, dict]:
    """A problem in x and t with this solution: `left` = `right` + source, and the values of the solution on all sides.

    An equation with two derivatives in time (`order`) also gets the velocity at the start, and transport has only one side.
    """
    import sympy as sp

    x, t = sp.symbols("x t")
    names = {"x": x, "t": t}
    u = sp.sympify(solution, locals=names)

    def of(text: str) -> sp.Expr:
        return sp.sympify(text, locals=names | {"u": u, "d": sp.diff}).doit()

    plain = lambda e: str(e).replace("**", "^")  # noqa: E731
    source = sp.simplify(of(left) - of(right))
    said = lambda text: re.sub(r"d\(u, (.*?)\)", r"pder(u, \1)", text)  # noqa: E731
    given = [f"u({v}, t) = {plain(u.subs(x, v))};" for v in box[:sides]] + [f"u(x, 0) = {plain(u.subs(t, 0))};"]
    if order == 2:
        given.append(f"pder(u, t)(x, 0) = {plain(sp.diff(u, t).subs(t, 0))};")
    fields = f"domain Real x(start={box[0]}, end={box[1]}); domain Real t(start=0, end={end}); field Real u(x, t);"
    return model(fields, f"{said(left)} = {said(right)} + {plain(source)};", " ".join(given)), {"u": sp.lambdify((x, t), u, "numpy")}


def bent(solution: str, kinds: str) -> tuple[str, dict]:
    """A plate over the unit square with this deflection. The letters say how x = 0, x = 1, y = 0 and y = 1 are held:
    clamped, supported or free."""
    import sympy as sp

    x, y = sp.symbols("x y")
    w, nu = sp.sympify(solution.replace("^", "**"), locals={"x": x, "y": y}), sp.Rational(3, 10)
    plain, given = lambda e: str(e).replace("**", "^"), ""
    for (a, b, at), kind in zip(((x, y, 0), (x, y, 1), (y, x, 0), (y, x, 1)), kinds):
        value, slope = ("w", w), (f"pder(w, {a})", w.diff(a))
        moment = (f"pder(w, {a}, 2) + {nu}*pder(w, {b}, 2)", w.diff(a, 2) + nu * w.diff(b, 2))
        shear = (f"pder(w, {a}, 3) + ({2 - nu})*pder(w, {a}, 1, {b}, 2)", w.diff(a, 3) + (2 - nu) * w.diff(a, b, 2))
        for text, e in {"c": (value, slope), "s": (value, moment), "f": (moment, shear)}[kind]:
            given += f"at({a}={at}): {text} = {plain(e.subs(a, at))}; "
    load = plain(w.diff(x, 4) + 2 * w.diff(x, 2, y, 2) + w.diff(y, 4))
    equation = f"pder(w, x, 4) + 2*pder(w, x, 2, y, 2) + pder(w, y, 4) = {load};"
    return model(X + Y + "field Real w(x, y);", equation, given), {"w": sp.lambdify((x, y), w, "numpy")}


def uneven() -> dict[str, Problem]:
    """Unknowns whose sizes differ a lot; the large one must not hide what is wrong with the small one."""
    decl = "domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real T(x, y); field Real p(x, y);"
    text = model(decl, f"{FLAT.replace('u', 'T')} = 0; {FLAT.replace('u', 'p')} = 0;",
                 "T(0, y) = 1e4*y; T(1, y) = 1e4*(1 + y); T(x, 0) = 1e4*x; T(x, 1) = 1e4*(1 + x); "
                 "p(0, y) = 1; p(1, y) = 1 + 0.1*sin(60)*sinh(60*(1 - y))/sinh(60); p(x, 0) = 1 + 0.1*sin(60*x); p(x, 1) = 1;")  # fmt: skip
    exact = {"T": lambda x, y: 1e4 * (x + y), "p": lambda x, y: 1 + 0.1 * np.sin(60 * x) * np.sinh(60 * (1 - y)) / np.sinh(60)}
    start = "domain Real t(start=0, end=1); field Real a(t); field Real b(t); equation der(a) = -50*a; b^2 = 2e-10*exp(-2*t);"
    return {
        "plane:large and small": Problem(text, exact, "2D steady linear smooth", tols=(1e-1, 3e-2, 1e-2)),
        "series:chebyshev large and small": Problem(text, exact, "2D Chebyshev smooth", options={"basis": "chebyshev"}, tols=(1e-1, 3e-2, 1e-2)),
        "time:large and small": Problem(
            f"model M {start} initial equation a(0) = 1e6; end M;",
            {"a": lambda t: 1e6 * np.exp(-50 * t), "b": lambda t: np.sqrt(2e-10) * np.exp(-t)}, "DAE nonlinear", tols=(1e-2, 1e-6, 1e-10)),
    }  # fmt: skip


def chains() -> dict[str, Problem]:
    """Problems over long times for powers, most of them too hard for one polynomial and some for any number of them."""
    heat, wave = "d(u, t) - 0.1*d(u, x, 2)", "d(u, t, 2) - d(u, x, 2)"
    linear, nonlinear, tols = "1D transient linear chain", "1D transient nonlinear chain", (1e-2, 1e-4, 1e-6)
    given = {
        "moving pulse": (in_time("exp(-40*(x - 1/5 - t/2)^2)", heat), linear),
        "narrow pulse": (in_time("exp(-150*(x - 1/5 - t/2)^2)", heat), linear),
        "swinging pulse": (in_time("exp(-12*(x - 1/2 - 3*sin(2*t)/10)^2)", heat, end=4), linear),
        "pulse in transport": (in_time("exp(-15*(x + 1/2 - t)^2)", "d(u, t) + d(u, x)", end=2, sides=1), linear),
        "moving pole": (in_time("1/(1 + 20*(x - 1/4 - t/2)^2)", heat), linear),
        "source with a pole": (in_time("sin(3*t)*x/(x + 1/10)", heat, end=2), linear),
        "root": (in_time("sqrt(x + t + 1/50)", "d(u, t) - d(u, x, 2)", end=2), linear),
        "pole nearby": (in_time("1/(6/5 + x*cos(t))", heat, end=3), linear),
        "growth": (in_time("exp(3*t)*sin(3*x)", "d(u, t)", "d(u, x, 2)/10 + 39*u/10", end=3), linear),
        "growing pulse": (in_time("exp(2*t)*exp(-8*(x - 1/5 - t/4)^2)", heat, end=2), linear),
        "small start": (in_time("(1 - cos(t))*exp(-10*(x - 1/2)^2)*cos(6*t)", heat, end=5), linear),
        "decay": (in_time("exp(-pi^2*t)*sin(pi*x) + exp(-4*pi^2*t)*sin(2*pi*x)", "d(u, t)", "d(u, x, 2)", end=2), linear),
        "decay to a wave": (in_time("exp(-10*t)*cos(3*x) + sin(8*t)*x/5", heat, end=4), linear),
        "running wave": (in_time("exp(-20*(x + 1/2 - t)^2)", wave, end=2, order=2), linear),
        "forced string": (in_time("sin(pi*x)*sin(9*t) + x*cos(5*t)", wave, end=5, order=2), linear),
        "kink": (in_time("tanh((x - t/2)*sqrt(2/3))", "d(u, t, 2)", "d(u, x, 2) + u - u^3", end=4, box=(-2, 2), order=2), nonlinear),
        "burgers pulse": (in_time("exp(-20*(x - 1/4 - t/4)^2)", "d(u, t) + u*d(u, x) - 0.05*d(u, x, 2)", end=2), nonlinear),
        "travelling front": (in_time("1/(1 + exp((x - 5*t/sqrt(6))/sqrt(6)))^2", "d(u, t)", "d(u, x, 2) + u*(1 - u)", end=3, box=(-3, 3)), nonlinear),
        "exponential reaction": (in_time("log(2 + sin(4*t)*x)", "d(u, t) - d(u, x, 2)/10 - exp(-u)", end=4), nonlinear),
        "logistic growth": (in_time("1/(1 + (3 + x)*exp(-4*t))", "d(u, t)", "u*(1 - u)*4 + d(u, x, 2)/20", end=3), nonlinear),
    }
    return {f"chain:{name}": Problem(*made, tags, tols=tols) for name, (made, tags) in given.items()}


CUBES = {"a": (0, 0, 0), "b": (0, 1, 0), "c": (1, 0, 0)}  # the parts angle_a, angle_b and angle_c of the site
MATERIAL = 10.0  # conductivity of the cube a, compared with that of b and c


def beside_edge(names: str, exact: str, given: dict[str, str], source: str = "0", factor: float = 1.0) -> tuple[str, dict]:
    """Cubes that meet in an edge. `given` holds conditions on some faces; on all others the exact values are given.

    `exact` may contain X{name}, which stands for a different expression in every cube.
    """
    text, inner, rows, known = "", "", "", ""
    own = {n: exact if isinstance(exact, str) else exact[n] for n in names}
    for n in names:
        text += f'geometry {n.upper()} = transclude("{n}.step", coords=(x, y, z)); field Real {n}({n.upper()}); '
        inner += f"pder({n}, x, 2) + pder({n}, y, 2) + pder({n}, z, 2) = {source};"
        for k, axis in enumerate("xyz"):
            for end in (0, 1):
                face, there = f"{n.upper()}.{axis}{end}", tuple(v + (2 * end - 1) * (i == k) for i, v in enumerate(CUBES[n]))
                other = next((m for m in names if CUBES[m] == there), None)
                if other and end:
                    size = {"a": factor}
                    rows += f"on({face}): {n} = {other}; on({face}): {size.get(n, 1.0)}*pder({n}, n) = {size.get(other, 1.0)}*pder({other}, n);"
                elif not other:
                    known += f"on({face}): " + given.get(face, f"{n} := {own[n]}") + ";"
    space = {"sqrt": np.sqrt, "atan2": np.arctan2, "exp": np.exp, "sin": np.sin, "cos": np.cos, "sinh": np.sinh}
    f = {n: eval("lambda x, y, z: " + e.replace("^", "**"), space) for n, e in own.items()}  # noqa: S307
    return model(text, inner, f"{rows} boundary algorithm {known}"), f


def bessel(p: float, square: float, rr: str) -> str:
    """Gamma(p + 1) (2 / k)^p r^-p I_p(k r) for k^2 = `square` as a polynomial in r^2; J_p if `square` is negative."""
    out = "1"
    for j in range(14, 0, -1):
        out = f"(1 + ({square / 4 / (j * (p + j))!r})*({rr})*{out})"
    return out


def along_edges() -> dict[str, Problem]:
    """Infinite slopes along a straight edge, where sizes vary along it."""
    from scipy.optimize import brentq

    flat, inner = "((y - 1)^2 + z^2 + 1e-300)", "((x - 1)^2 + (y - 1)^2 + 1e-300)"
    turn = "atan2((x - y)/sqrt(2), (2 - x - y)/sqrt(2))"  # from the bisector of the cube a
    half = f"sin(0.5*atan2(z, 1 - y))*sinh(2*sqrt{flat})/{flat}^0.25*cos(2*x)"
    pole = "1/sqrt((x + 0.4)^2 + (y - 0.7)^2 + (z + 0.5)^2)"
    slope = "-(z + 0.5)/((x + 0.4)^2 + (y - 0.7)^2 + (z + 0.5)^2)^1.5"
    third = f"{inner}^{1 / 6!r}*sin({turn}/3 + pi/4)*exp(1.5*z)*{bessel(1 / 3, -2.25, inner)}".replace("pi", repr(PI))
    lead = f"{inner}^{1 / 3!r}*sin(2/3*{turn})"
    loaded = f"{lead}*cos(3*z)*{bessel(2 / 3, 9.0, inner)} - ((x - 1)^2 + (y - 1)^2)/4"
    p = brentq(lambda p: np.tan(p * PI / 4) * np.tan(p * PI / 2) - MATERIAL, 0.1, 0.999)
    c = float(np.sin(p * PI / 4) / np.cos(p * PI / 2))
    size = f"{inner}^{p / 2!r}*cos(2*z)*{bessel(p, 4.0, inner)}"
    two = {"a": f"sin({p!r}*{turn})*{size}", "c": f"{c!r}*cos({p!r}*({0.75 * PI!r} - {turn}))*{size}", "b": f"-{c!r}*cos({p!r}*({0.75 * PI!r} + {turn}))*{size}"}
    zero = lambda *faces: {f: f"pder({f[0].lower()}, n) := 0" for f in faces}  # noqa: E731
    tags, tols = "3D STEP joined parts edges", (1e-2, 1e-4, 1e-7)
    return {f"edge:{name}": Problem(*beside_edge(*args), tags, "cubes", tols=tols, degrees=(5, 9), together=tuple(args[0])) for name, args in {
        "value beside slope": ("ab", half, {"A.z0": "a := 0", **zero("B.z0")}),
        "value beside slope, pole": ("ab", f"{half} + {pole}", {"A.z0": f"a := {pole.replace('z', '0')}", "B.z0": f"pder(b, n) := -({slope.replace('z', '0')})"}),
        "inward, value and slope": ("abc", third, {"B.x1": "b := 0", **zero("C.y1")}),
        "inward, source": ("abc", loaded, zero("B.x1", "C.y1"), "-1"),
        "two materials": ("abc", two, zero("B.x1", "C.y1"), "0", MATERIAL),
    }.items()}  # fmt: skip


def problems() -> dict[str, Problem]:
    from coordinate_cases import PIPE_FLAT, PIPE_RADIAL, lame
    from series_cases import CASES as SERIES

    given = {k: SERIES[k] for k in ("wall", "helmholtz30", "polar", "duffing", "burgers", "front", "layer", "plain")}
    lam = 20 - np.sqrt(400 + 4 * PI**2)
    bratu = 1.5171645990507543
    out = {
        # ---- one coordinate
        "line:smooth": Problem(given["plain"]["model"], {"u": given["plain"]["exact"]}, "1D steady linear smooth", degrees=(4, 8, 16), energy=True),
        "line:layer 0.05": Problem(
            model(X + "field Real u(x);", "0.05*pder(u, x, 2) + pder(u, x) = 0;", "u(0) = 0; u(1) = 1;"),
            {"u": lambda x: np.expm1(-20 * x) / np.expm1(-20)}, "1D steady linear layer", degrees=(6, 12, 24)),
        "line:layer 0.002": Problem(
            model(X + "field Real u(x);", "0.002*pder(u, x, 2) + pder(u, x) = 0;", "u(0) = 0; u(1) = 1;"),
            {"u": lambda x: np.expm1(-500 * x) / np.expm1(-500)}, "1D steady linear layer", degrees=(20, 64)),
        "line:layer 1e-5": Problem(
            model(X + "field Real u(x);", "0.00001*pder(u, x, 2) + pder(u, x) = 0;", "u(0) = 0; u(1) = 1;"),
            {"u": lambda x: np.expm1(-1e5 * x) / np.expm1(-1e5)}, "1D steady linear layer out-of-reach", tols=(1e-4,)),
        "line:screened": Problem(
            model(X + "field Real u(x);", "0.0004*pder(u, x, 2) - u = -1;", "u(0) = 0; u(1) = 0;"),
            {"u": lambda x: 1 - np.cosh((x - 0.5) / 0.02) / np.cosh(25)}, "1D steady linear layer", energy=True, degrees=(10, 20)),
        "line:runge": Problem(
            model("domain Real x(start=-1, end=1); field Real u(x);", "pder(u, x, 2) = (3750*x^2 - 50)/(1 + 25*x^2)^3;", "u(-1) = 1/26; u(1) = 1/26;"),
            {"u": lambda x: 1 / (1 + 25 * x**2)}, "1D steady linear pole nearby", energy=True, degrees=(8, 20)),
        "line:bratu": Problem(
            model(X + "field Real u(x);", "pder(u, x, 2) + exp(u) = 0;", "u(0) = 0; u(1) = 0;"),
            {"u": lambda x: -2 * np.log(np.cosh((x - 0.5) * bratu / 2) / np.cosh(bratu / 4))}, "1D steady nonlinear smooth", degrees=(4, 8)),
        "line:front": Problem(
            model("domain Real x(start=-1, end=1); field Real u(x, start=x);", "0.05*pder(u, x, 2) = u*pder(u, x);",
                  "u(-1) = tanh(10)*1; u(1) = -tanh(10)*1;"),
            {"u": lambda x: -np.tanh(10 * x)}, "1D steady nonlinear layer", degrees=(20,)),
        "line:plate strip": Problem(
            model(X + "field Real w(x);", "pder(w, x, 4) = pi^4*sin(pi*x);", "w(0) = 0; w(1) = 0; pder(w, x, 2)(0) = 0; pder(w, x, 2)(1) = 0;"),
            {"w": lambda x: np.sin(PI * x)}, "1D steady linear smooth", degrees=(4, 7)),
        "line:modes": Problem(
            model("eigenvalue Real k; " + X + "field Real u(x);", "pder(u, x, 2) + k*u = 0;", "u(0) = 0; u(1) = 0;"),
            {"values": lambda: [(PI * n) ** 2 for n in range(1, 30)]}, "1D eigenvalues", degrees=(12, 16)),
        "line:beam modes": Problem(
            model("eigenvalue Real k; " + X + "field Real w(x);", "pder(w, x, 4) = k*w;", "w(0) = 0; pder(w, x)(0) = 0; pder(w, x, 2)(1) = 0; pder(w, x, 3)(1) = 0;"),
            {"values": lambda: [r**4 for r in (1.875104068711961, 4.694091132974175, 7.854757438237613, 10.995540734875467, 14.13716839104647, 17.27875953208824)]},
            "1D eigenvalues", options={"n_eigenvalues": 5}, degrees=(14,)),
        # ---- time only
        "time:decay": Problem(
            "model M domain Real t(start=0, end=10); field Real y(t); equation der(y) = -y; initial equation y(0) = 1; end M;",
            {"y": lambda t: np.exp(-t)}, "ODE linear", tols=(1e-2, 1e-6, 1e-10), degrees=(8,)),
        "time:logistic": Problem(
            "model M domain Real t(start=0, end=20); field Real y(t); equation der(y) = y*(1 - y); initial equation y(0) = 0.01; end M;",
            {"y": lambda t: 1 / (1 + 99 * np.exp(-t))}, "ODE nonlinear", tols=(1e-2, 1e-6, 1e-10), degrees=(8,)),
        "time:long oscillation": Problem(
            "model M domain Real t(start=0, end=200); field Real y(t); equation pder(y, t, 2) = -y; initial equation y(0) = 0; pder(y, t)(0) = 1; end M;",
            {"y": np.sin}, "ODE linear", tols=(1e-2, 1e-6, 1e-10)),
        "time:unstable": Problem(
            "model M domain Real t(start=0, end=20); field Real y(t); equation der(y) = y - 2*exp(-t); initial equation y(0) = 1; end M;",
            {"y": lambda t: np.exp(-t)}, "ODE unstable", tols=(1e-1, 1e-3, 1e-6)),
        "time:index 3": Problem(
            "model M domain Real t(start=0, end=5); field Real x(t); field Real v(t); field Real f(t);"
            "equation der(x) = v; der(v) = f; x = sin(t); end M;",
            {"x": np.sin, "v": np.cos, "f": lambda t: -np.sin(t)}, "DAE index 3", tols=(1e-2, 1e-6, 1e-10)),
        # ---- fields in time
        "field:heat": Problem(
            model(X + "domain Real t(start=0, end=0.2); field Real u(x, t);", "pder(u, t) = pder(u, x, 2);", "u(0, t) = 0; u(1, t) = 0; u(x, 0) = sin(pi*x);"),
            {"u": lambda x, t: np.sin(PI * x) * np.exp(-(PI**2) * t)}, "1D transient linear smooth", degrees=(4, 8)),
        "field:cooling": Problem(
            model(X + "domain Real t(start=0, end=0.2); field Real u(x, t);", "pder(u, t) = pder(u, x, 2);", "u(0, t) = 0; u(1, t) = 0; u(x, 0) = 1;"),
            {"u": cooled}, "1D transient linear jump", late=0.005),
        "field:mild start": Problem(
            model(X + "domain Real t(start=0, end=0.5); field Real u(x, t);", "pder(u, t) = pder(u, x, 2) + 1;", "u(0, t) = 0; u(1, t) = 0; u(x, 0) = 0;"),
            {"u": warmed},
            "1D transient linear corner", tols=(1e-2, 1e-4)),
        "field:wave": Problem(
            model(X + "domain Real t(start=0, end=1.3); field Real u(x, t);", "pder(u, t, 2) = pder(u, x, 2);",
                  "u(0, t) = 0; u(1, t) = 0; u(x, 0) = sin(2*pi*x); pder(u, t)(x, 0) = 0;"),
            {"u": lambda x, t: np.sin(2 * PI * x) * np.cos(2 * PI * t)}, "1D transient linear smooth", degrees=(10, 16)),
        "field:wave, chain": Problem(
            model(X + "domain Real t(start=0, end=8); field Real u(x, t);", "pder(u, t, 2) = pder(u, x, 2);",
                  "u(0, t) = 0; u(1, t) = 0; u(x, 0) = sin(2*pi*x); pder(u, t)(x, 0) = 0;"),
            {"u": lambda x, t: np.sin(2 * PI * x) * np.cos(2 * PI * t)}, "1D transient linear chain"),
        "field:burgers front": Problem(
            model("domain Real x(start=-1, end=1); domain Real t(start=0, end=0.5); field Real u(x, t);", "pder(u, t) + u*pder(u, x) = 0.1*pder(u, x, 2);",
                  "u(-1, t) = 1 - tanh((-1 - t)*5); u(1, t) = 1 - tanh((1 - t)*5); u(x, 0) = 1 - tanh(5*x);"),
            {"u": lambda x, t: 1 - np.tanh((x - t) * 5)}, "1D transient nonlinear layer"),
        "field:heat in a square": Problem(
            model(X + Y + "domain Real t(start=0, end=0.1); field Real u(x, y, t);", f"pder(u, t) = {FLAT};",
                  "at(x=0): u = 0; at(x=1): u = 0; at(y=0): u = 0; at(y=1): u = 0; at(t=0): u = sin(pi*x)*sin(pi*y);"),
            {"u": lambda x, y, t: np.sin(PI * x) * np.sin(PI * y) * np.exp(-2 * PI**2 * t)}, "2D transient linear smooth", tols=(1e-2, 1e-4)),
        # ---- a rectangle
        "plane:smooth": Problem(
            model(X + Y + "field Real u(x, y);", f"{FLAT} = -2*pi^2*sin(pi*x)*sin(pi*y);", BOX.format(0, 0, 0, 0)),
            {"u": lambda x, y: np.sin(PI * x) * np.sin(PI * y)}, "2D steady linear smooth", energy=True, degrees=(4, 7, 12)),
        "plane:pole": Problem(
            model(X + Y + "field Real u(x, y);", f"{FLAT} = 0;", box_of("(x - 1.15)/((x - 1.15)^2 + (y - 0.4)^2)")),
            {"u": pole}, "2D steady linear pole nearby", energy=True, degrees=(6, 14), tols=(1e-1, 1e-2, 1e-4, 1e-7)),
        "plane:loaded": Problem(
            model(X + Y + "field Real u(x, y);", f"{FLAT} = -1;", BOX.format(0, 0, 0, 0)),
            {"u": loaded_square}, "2D steady linear corners", energy=True, tols=(1e-2, 1e-4, 1e-6), degrees=(6, 14)),
        "plane:fluxes": Problem(
            model(X + Y + "field Real u(x, y);", f"{FLAT} = 0;",
                  "pder(u, x)(0, y) = 3*cos(3*y); u(1, y) = exp(3)*cos(3*y); pder(u, y)(x, 0) = 0; pder(u, y)(x, 1) = -3*sin(3)*exp(3*x);"),
            {"u": lambda x, y: np.exp(3 * x) * np.cos(3 * y)}, "2D steady linear smooth", energy=True, degrees=(5, 9), tols=(1e-1, 1e-2, 1e-4, 1e-7)),
        "plane:mixed edge": Problem(
            model("domain Real x(start=-1, end=1); " + Y + "field Real u(x, y);", f"{FLAT} = 0;",
                  "u(-1, y) = sqrt((sqrt(1 + y^2) + 1)/2); u(1, y) = sqrt((sqrt(1 + y^2) - 1)/2)*1;"
                  "u(x, 1) = sqrt((sqrt(x^2 + 1) - x)/2); u(x, 0) = if x < 0 then sqrt(-x) else 0;"),
            {"u": lambda x, y: np.sqrt((np.hypot(x, y) - x) / 2)}, "2D steady linear singular", tols=(1e-2, 1e-4)),
        "plane:kovasznay": Problem(
            (ROOT / "examples/kovasznay.pmo").read_text(encoding="utf-8"),
            {"u": lambda x, y: 1 - np.exp(lam * x) * np.cos(2 * PI * y), "v": lambda x, y: lam / (2 * PI) * np.exp(lam * x) * np.sin(2 * PI * y),
             "p": lambda x, y: 0.5 * (1 - np.exp(2 * lam * x))}, "2D steady nonlinear smooth", degrees=(7, 11), tols=(1e-1, 1e-2, 1e-4)),
        "plane:cubic law": Problem(
            model(X + Y + "field Real u(x, y);", f"{FLAT} - u^3 = -5*sin(x + 2*y) - sin(x + 2*y)^3;", box_of("sin(x + 2*y)")),
            {"u": lambda x, y: np.sin(x + 2 * y)}, "2D steady nonlinear smooth", degrees=(4,)),
        "plane:front": Problem(given["front"]["model"], {"u": given["front"]["exact"]}, "2D steady linear layer", tols=(1e-2, 1e-4), energy=True),
        "plane:helmholtz": Problem(given["helmholtz30"]["model"], {"u": given["helmholtz30"]["exact"]}, "2D steady linear wave", energy=True),
        "plane:screened": Problem(
            model(X + Y + "field Real u(x, y);", f"0.01*({FLAT}) - u = 0;", box_of("exp(-6*x - 8*y)")),
            {"u": lambda x, y: np.exp(-6 * x - 8 * y)}, "2D steady linear layer", energy=True, degrees=(6,), tols=(1e-1, 1e-2, 1e-4, 1e-7)),
        "plane:beam": Problem(*slender(4), "2D steady linear elastic", together=("u", "v"), energy=True, degrees=(4, 7), tols=(1e-1, 1e-2, 1e-4)),
        "plane:slender beam": Problem(*slender(20), "2D steady linear elastic", together=("u", "v"), energy=True, tols=(1e-1, 1e-2, 1e-4)),
        "plane:plate": Problem(
            *bent("1/(1 + 3*(x - 3/10)^2 + 2*y^2)", "scsc"), "2D steady linear plate pole nearby", energy=True, tols=(1e-1, 1e-2, 1e-4)),
        "plane:clamped plate": Problem(
            *bent("1/(1 + 5*(x - 3/10)^2 + 10*y^2/3)", "cccc"), "2D steady linear plate pole nearby", energy=True, tols=(1e-1, 1e-2, 1e-4)),
        "plane:plate with a free edge": Problem(
            *bent("exp(x*y)*cos(2*x - y)", "cfss"), "2D steady linear plate smooth", energy=True, tols=(1e-2, 1e-4, 1e-6)),
        "plane:modes": Problem(
            model("eigenvalue Real k; " + X + Y + "field Real u(x, y);", f"{FLAT} + k*u = 0;", BOX.format(0, 0, 0, 0)),
            {"values": modes_of_square}, "2D eigenvalues", degrees=(9, 12)),
        # ---- parts from STEP files
        "part:disk": Problem(on_part(f"{FLAT} = 0;", "on(P.rim): u = exp(4*x)*cos(4*y);"),
                             {"u": lambda x, y: np.exp(4 * x) * np.cos(4 * y)}, "2D STEP linear smooth", "disk", energy=True, degrees=(6, 12), tols=(1e-1, 1e-2, 1e-4, 1e-7)),
        "part:disk, hot spot": Problem(
            on_part(f"{FLAT} = (1600*((x - 0.4)^2 + y^2) - 80)*exp(-20*((x - 0.4)^2 + y^2));", "on(P.rim): u = exp(-20*((x - 0.4)^2 + y^2));"),
            {"u": lambda x, y: np.exp(-20 * ((x - 0.4) ** 2 + y**2))}, "2D STEP linear layer", "disk", energy=True, tols=(1e-1, 1e-2, 1e-4)),
        "part:disk, cubic law": Problem(
            on_part(f"{FLAT} - u^3 = -sin(x) - sin(x)^3;", "on(P.rim): pder(u, n) + u = cos(x)*x + sin(x);"),
            {"u": lambda x, y: np.sin(x)}, "2D STEP nonlinear smooth", "disk", tols=(1e-2, 1e-4), degrees=(4,)),
        "part:ring": Problem(on_part(f"{FLAT} = 0;", "on(P.outer): u = ln(2) + x/4; on(P.inner): u = x;"),
                             {"u": lambda x, y: np.log(np.hypot(x, y)) + x / (x**2 + y**2)}, "2D STEP linear hole", "ring"),
        "part:quarter ring": Problem(on_part(f"{FLAT} = 0;", "on(P.outer): u = 1; on(P.inner): u = 0; on(P.low): pder(u, n) = 0; on(P.left): pder(u, n) = 0;"),
                                     {"u": lambda x, y: np.log(np.hypot(x, y)) / np.log(2)}, "2D STEP linear smooth", "quarter", energy=True, tols=(1e-1, 1e-2, 1e-4, 1e-7)),
        "part:inward corner": Problem(
            on_part(f"{FLAT} = 0;", "on(P.low): u = 0; on(P.left): u = 0; on(P.rim): u = sin(2/3*(if y >= 0 then acos(x) else 2*pi - acos(x)));"),
            {"u": corner}, "2D STEP linear singular", "corner"),
        "part:inward corner, fluxes": Problem(
            on_part(f"{FLAT} = 0;", "on(P.low): pder(u, n) = 0; on(P.left): pder(u, n) = 0; on(P.rim): u = cos(2/3*(if y >= 0 then acos(x) else 2*pi - acos(x)));"),
            {"u": lambda x, y: np.hypot(x, y) ** (2 / 3) * np.cos(2 / 3 * np.mod(np.arctan2(y, x), 2 * PI))}, "2D STEP linear singular", "corner", energy=True,
            tols=(1e-1, 1e-2, 1e-4)),
        "part:pipe": Problem(PIPE_FLAT.replace("field Real v[2](P)", "field Real a(P); field Real b(P)").replace("v[1]", "a").replace("v[2]", "b")
                             .replace("div(v)", "(pder(a, x) + pder(b, y))").replace(
                                 "mu*laplacian(v) + (la + mu)*grad((pder(a, x) + pder(b, y))) = {0, 0};",
                                 "mu*(pder(a, x, 2) + pder(a, y, 2)) + (la + mu)*(pder(a, x, 2) + pder(b, x, y)) = 0;"
                                 "mu*(pder(b, x, 2) + pder(b, y, 2)) + (la + mu)*(pder(a, x, y) + pder(b, y, 2)) = 0;"),
                             {"a": lambda x, y: lame(np.hypot(x, y)) * x / np.hypot(x, y), "b": lambda x, y: lame(np.hypot(x, y)) * y / np.hypot(x, y)},
                             "2D STEP linear elastic", "quarter", energy=True, together=("a", "b"), tols=(1e-1, 1e-2, 1e-4)),
        "part:torn corner": Problem(torn_part(), {"u": lambda x, y: torn(x, y)[0], "v": lambda x, y: torn(x, y)[1]},
                                    "2D STEP linear elastic singular", "corner", energy=True, together=("u", "v"), tols=(1e-1, 1e-2, 1e-4)),
        "part:drum": Problem(on_part(f"{FLAT} + k*u = 0;", "on(P.rim): u = 0;", "eigenvalue Real k; field Real u(P);"),
                             {"values": modes_of_disk}, "2D STEP eigenvalues", "disk", options={"n_eigenvalues": 8}, degrees=(9,)),
        "part:corner modes": Problem(
            on_part(f"{FLAT} + k*u = 0;", "on(P.rim): u = 0; on(P.low): pder(u, n) = 0; on(P.left): pder(u, n) = 0;", "eigenvalue Real k; field Real u(P);"),
            {"values": modes_of_sector}, "2D STEP eigenvalues singular", "corner", options={"n_eigenvalues": 3}, tols=(1e-1, 1e-2, 1e-3)),
        "part:cooling disk": Problem(
            on_part(f"pder(u, t) = {FLAT};", "on(P.rim): u = exp(-2*t)*cos(x)*cos(y); at(t=0): u = cos(x)*cos(y);",
                    "field Real u(P, t);", "domain Real t(start=0, end=1);"),
            {"u": lambda x, y, t: np.exp(-2 * t) * np.cos(x) * np.cos(y)}, "2D STEP transient smooth", "disk", tols=(1e-2, 1e-4)),
        "part:two materials": Problem(
            'model M geometry A = transclude("part.step", coords=(x, y)); geometry B = transclude("outer.step", coords=(x, y));'
            "field Real a(A); field Real b(B); equation pder(a, x, 2) + pder(a, y, 2) = 0; pder(b, x, 2) + pder(b, y, 2) = 0;"
            "boundary equation on(A.inner): a = 0; on(B.outer): b = 1; on(A.outer): a = b; on(A.outer): pder(a, n) = 5*pder(b, n);"
            "on(A.low): pder(a, n) = 0; on(A.left): pder(a, n) = 0; on(B.low): pder(b, n) = 0; on(B.left): pder(b, n) = 0; end M;",
            {"a": lambda x, y: np.log(np.hypot(x, y)) / (1.2 * np.log(2)), "b": lambda x, y: (np.log(2) + 0.2 * np.log(np.hypot(x, y) / 2)) / (1.2 * np.log(2))},
            "2D STEP joined parts", "quarter", energy=True, tols=(1e-1, 1e-2, 1e-4), together=("a", "b")),
        # ---- three dimensions
        "space:smooth": Problem(
            model(X + Y + Z + "field Real u(x, y, z);", f"{FLAT} + pder(u, z, 2) = 3*exp(x + y + z);",
                  " ".join(f"at({a}={v}): u = exp(x + y + z);" for a in "xyz" for v in (0, 1))),
            {"u": lambda x, y, z: np.exp(x + y + z)}, "3D steady linear smooth", tols=(1e-2, 1e-4, 1e-6), degrees=(3, 5), energy=True),
        "space:pole": Problem(
            model(X + Y + Z + "field Real u(x, y, z);", f"{FLAT} + pder(u, z, 2) = 0;",
                  " ".join(f"at({a}={v}): u = 1/sqrt((x - 1.3)^2 + (y - 0.4)^2 + (z - 0.6)^2);" for a in "xyz" for v in (0, 1))),
            {"u": lambda x, y, z: 1 / np.sqrt((x - 1.3) ** 2 + (y - 0.4) ** 2 + (z - 0.6) ** 2)}, "3D steady linear pole nearby", tols=(1e-1, 1e-2, 1e-3), energy=True),
        "space:fluxes": Problem(
            model(X + Y + Z + "field Real u(x, y, z);", f"{FLAT} + pder(u, z, 2) = 0;",
                  "at(x=0): u = cos(y)*cos(2*z); at(x=1): u = exp(sqrt(5))*cos(y)*cos(2*z); at(y=0): pder(u, y) = 0; at(y=1): pder(u, y) = -exp(sqrt(5)*x)*sin(1)*cos(2*z);"
                  "at(z=0): pder(u, z) = 0; at(z=1): pder(u, z) = -2*exp(sqrt(5)*x)*cos(y)*sin(2);"),
            {"u": lambda x, y, z: np.exp(np.sqrt(5) * x) * np.cos(y) * np.cos(2 * z)}, "3D steady linear smooth", tols=(1e-1, 1e-2, 1e-4), energy=True, degrees=(4,)),
        "space:ball": Problem(
            model('geometry P = transclude("part.step"); field Real u(P);', f"{FLAT} + pder(u, z, 2) = 0;", "on(P.rim): u = 1/sqrt((x - 1.2)^2 + (y - 0.9)^2 + z^2);"),
            {"u": lambda x, y, z: 1 / np.sqrt((x - 1.2) ** 2 + (y - 0.9) ** 2 + z**2)}, "3D STEP linear smooth", "ball", tols=(1e-1, 1e-2, 1e-4), energy=True),
        "space:modes": Problem(
            model("eigenvalue Real k; " + X + Y + Z + "field Real u(x, y, z);", f"{FLAT} + pder(u, z, 2) + k*u = 0;",
                  " ".join(f"at({a}={v}): u = 0;" for a in "xyz" for v in (0, 1))),
            {"values": lambda: sorted(PI**2 * (a * a + b * b + c * c) for a in range(1, 6) for b in range(1, 6) for c in range(1, 6))},
            "3D eigenvalues", tols=(1e-2, 1e-4), options={"n_eigenvalues": 4}),
        # ---- other coordinates
        "round:ring": Problem(on_part("laplacian(u) = 0;", "on(P.outer): u = ln(2) + x/4; on(P.inner): u = x;", more="coordinates (x, y) = polar(r, phi);"),
                              {"u": lambda x, y: np.log(np.hypot(x, y)) + x / (x**2 + y**2)}, "2D polar powers", "ring", space=True),
        "round:hot spot": Problem(  # rounding errors of 4e-6 that all results share
            on_part("laplacian(u) = (1600*((x - 0.4)^2 + y^2) - 80)*exp(-20*((x - 0.4)^2 + y^2));", "on(P.rim): u = exp(-20*((x - 0.4)^2 + y^2));",
                    more="coordinates (x, y) = polar(r, phi);"),
            {"u": lambda x, y: np.exp(-20 * ((x - 0.4) ** 2 + y**2))}, "2D polar Fourier layer", "disk", space=True, options={"basis": {"phi": "fourier"}}),
        "round:pipe": Problem(PIPE_RADIAL, {"u": lambda r: lame(r)}, "1D polar elastic", tols=(1e-2, 1e-4, 1e-8), degrees=(3, 6)),
        "round:ball in a bath": Problem(
            "model M domain Real r(start=1, end=4); coordinates (x, y, z) = spherical(r, th, phi); field Real u(r);"
            "equation laplacian(u) - u = 0; boundary equation at(r=1): u = 1; at(r=4): u = exp(-3)/4; end M;",
            {"u": lambda r: np.exp(1 - r) / r}, "1D spherical", degrees=(4, 8)),
        "round:ring, waves": Problem(on_part("laplacian(u) = 0;", "on(P.outer): u = ln(2) + x/4; on(P.inner): u = x;", more="coordinates (x, y) = polar(r, phi);"),
                                     {"u": lambda x, y: np.log(np.hypot(x, y)) + x / (x**2 + y**2)}, "2D polar Fourier", "ring", space=True,
                                     options={"basis": {"phi": "fourier"}}, degrees=(6,)),
        # ---- series other than powers
        "series:chebyshev layer": Problem(given["layer"]["model"], {"u": given["layer"]["exact"]}, "1D Chebyshev layer", options={"basis": "chebyshev"}, tols=(1e-1, 1e-3, 1e-6), degrees=(100,)),
        "series:chebyshev runge": Problem(
            model("domain Real x(start=-1, end=1); field Real u(x);", "pder(u, x, 2) = (3750*x^2 - 50)/(1 + 25*x^2)^3;", "u(-1) = 1/26; u(1) = 1/26;"),
            {"u": lambda x: 1 / (1 + 25 * x**2)}, "1D Chebyshev pole nearby", options={"basis": "chebyshev"}, tols=(1e-1, 1e-3, 1e-6), degrees=(10, 21)),
        "series:chebyshev front": Problem(given["front"]["model"], {"u": given["front"]["exact"]}, "2D Chebyshev layer", options={"basis": "chebyshev"}, tols=(1e-1, 1e-3, 1e-6)),
        "series:chebyshev loaded": Problem(
            model(X + Y + "field Real u(x, y);", f"{FLAT} = -1;", BOX.format(0, 0, 0, 0)),
            {"u": loaded_square}, "2D Chebyshev corners", options={"basis": "chebyshev"}, tols=(1e-2, 1e-4, 1e-6)),
        "series:sine loaded": Problem(
            model(X + Y + "field Real u(x, y);", f"{FLAT} = -1;", BOX.format(0, 0, 0, 0)),
            {"u": loaded_square}, "2D sine corners", options={"basis": {"x": "sine", "y": "sine"}}, tols=(1e-2, 1e-3)),
        "series:sine load": Problem(
            model(X + "field Real u(x);", "pder(u, x, 2) = -1;", "u(0) = 0; u(1) = 0;"),
            {"u": lambda x: x * (1 - x) / 2}, "1D sine slow", options={"basis": {"x": "sine"}}, tols=(1e-2, 1e-4, 1e-6)),
        "series:fourier wall": Problem(given["wall"]["model"], {"u": given["wall"]["exact"]}, "1D Fourier periodic", options={"basis": {"t": "fourier"}}),
        "series:fourier duffing": Problem(given["duffing"]["model"], {"u": given["duffing"]["exact"]}, "1D Fourier nonlinear", options={"basis": {"s": "fourier"}}, tols=(1e-1, 1e-3, 1e-7)),
        "series:fourier burgers": Problem(given["burgers"]["model"], {"u": given["burgers"]["exact"]}, "1D Fourier nonlinear transient", options={"basis": {"x": "fourier"}}, tols=(1e-2, 1e-4)),
        "series:fourier sawtooth": Problem(
            model("domain Real x(start=0, end=2*pi); field Real u(x);", "pder(u, x, 2) - u = -x;", "u(0) = u(2*pi); pder(u, x)(0) = pder(u, x)(2*pi);"),
            {"u": lambda x: x + PI * (np.exp(-x) / (1 - np.exp(-2 * PI)) - np.exp(x) / (np.exp(2 * PI) - 1))}, "1D Fourier slow",
            options={"basis": {"x": "fourier"}}, tols=(1e-1, 1e-2, 1e-3)),
        "series:sine wave": Problem(
            model(X + "domain Real t(start=0, end=6); field Real u(x, t);", "pder(u, t, 2) = pder(u, x, 2);",
                  "u(0, t) = 0; u(1, t) = 0; u(x, 0) = sin(pi*x) + 0.3*sin(3*pi*x); pder(u, t)(x, 0) = 0;"),
            {"u": SERIES["string3"]["exact"]}, "1D sine transient", options={"basis": {"x": "sine"}}),
        "series:exponentials": Problem(
            model(X + "domain Real t(start=0, end=0.5); field Real u(x, t);", "pder(u, t) = pder(u, x, 2);", "u(0, t) = 0; u(1, t) = 0; u(x, 0) = x*(1 - x);"),
            {"u": lambda x, t: sum(8 / (PI * n) ** 3 * np.sin(n * PI * x) * np.exp(-((n * PI) ** 2) * t) for n in range(1, 4000, 2))},
            "1D exponentials transient", options={"basis": {"x": "sine", "t": "exponential"}}, tols=(1e-2, 1e-4)),
        # series in two coordinates that need very different numbers of functions
        "series:charge near a disk": Problem(
            on_part("laplacian(u) = 0;", "on(P.rim): u = ln((x - 1.15)^2 + y^2)/2;", more="coordinates (x, y) = polar(r, phi);"),
            {"u": lambda x, y: 0.5 * np.log((x - 1.15) ** 2 + y**2)}, "2D polar Fourier smooth", "disk", space=True, options={"basis": {"phi": "fourier"}}),
        "series:twelve lobes": Problem(
            on_part("laplacian(u) = 0;", "on(P.rim): u = x + cos(12*phi);", more="coordinates (x, y) = polar(r, phi);"),
            {"u": lambda x, y: x + np.real((x + 1j * y) ** 12)}, "2D polar Fourier smooth", "disk", space=True, options={"basis": {"phi": "fourier"}}),
        "series:layer beside waves": Problem(
            model("domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real u(x, y);",
                  "1e-4*(pder(u, x, 2) + pder(u, y, 2)) - u = 0;", "at(x=0): u = 0; at(x=1): u = 0; at(y=0): u = sin(pi*x); at(y=1): u = 0;"),
            {"u": lambda x, y: np.sin(np.pi * x) * (np.exp(-DECAY * y) - np.exp(-DECAY * (2 - y)))}, "2D sine Chebyshev layer",
            options={"basis": {"x": "sine", "y": "chebyshev"}}),
        "series:many waves in x": Problem(
            model("domain Real x(start=0, end=1); domain Real t(start=0, end=1); field Real u(x, t);",
                  "pder(u, t) = pder(u, x, 2)/900 + (pi^2*625/900 - 1)*exp(-t)*sin(25*pi*x);", "u(0, t) = 0; u(1, t) = 0; u(x, 0) = sin(25*pi*x);"),
            {"u": lambda x, t: np.exp(-t) * np.sin(25 * np.pi * x)}, "2D sine transient", options={"basis": {"x": "sine"}}),
        "series:fast drive": Problem(
            model("domain Real x(start=0, end=1); domain Real t(start=0, end=2*pi); field Real u(x, t);",
                  "pder(u, t) = pder(u, x, 2) - x*sin(20*t)*20;", "u(0, t) = 0; u(1, t) = cos(20*t); u(x, 0) = u(x, 2*pi);"),
            {"u": lambda x, t: x * np.cos(20 * t)}, "2D Fourier in time", options={"basis": {"t": "fourier"}}),
        "series:plane waves": Problem(given["helmholtz30"]["model"], {"u": given["helmholtz30"]["exact"]}, "2D plane waves", options={"basis": {"x": "plane-waves", "y": "plane-waves"}}),
        "series:chebyshev modes": Problem(
            model("eigenvalue Real k; " + X + "field Real u(x);", "pder(u, x, 2) + k*u = 0;", "u(0) = 0; u(1) = 0;"),
            {"values": lambda: [(PI * n) ** 2 for n in range(1, 30)]}, "1D Chebyshev eigenvalues", options={"basis": "chebyshev"}, degrees=(12,)),
    }  # fmt: skip
    return out | uneven() | chains() | along_edges()


def parts() -> dict[str, dict[str, str]]:
    from coordinate_cases import BALL, CORNER, DISK, QUARTER, RING, flat_part

    outer = flat_part(
        {"a": (2, 0), "b": (4, 0), "c": (0, 4), "d": (0, 2)},
        [("low", "a", "b"), ("outer", "b", "c", 4.0), ("left", "d", "c"), ("inner", "a", "d", 2.0)],
    )
    one = {"disk": DISK, "ring": RING, "corner": CORNER, "ball": BALL}
    site = ROOT / "docs/modules/ROOT/attachments/elmer"
    cubes = {f"{n}.step": (site / f"angle_{n}.step").read_text() for n in CUBES}
    return {k: {"part.step": v} for k, v in one.items()} | {"cubes": cubes, "quarter": {"part.step": QUARTER, "outer.step": outer}}


def places(m, names: tuple[str, ...], late: float, only: str | None = None) -> dict[str, np.ndarray]:
    """Points of the domain of one unknown, half of them on its edges."""
    from pdae_asymp.polynomial import _patch_quadrature

    rng = np.random.default_rng(2026)
    time = next((n for n in m.domains if n in ("t", "time")), None)
    ends = {n: (d.start + (late * (d.end - d.start) if n == time else 0.0), d.end) for n, d in m.domains.items()}
    solids = [g for k, g in m.geometries.items() if only in (None, k)]
    if "part" in m.metadata:
        solids = [m.metadata["part"]]
    if not solids:
        x = {n: rng.uniform(*ends[n], 4000) for n in names}
        for n in names:  # half of all points crowd towards the ends, where polynomials are worst
            x[n][1::2] = ends[n][0] + (ends[n][1] - ends[n][0]) * np.sin(0.5 * PI * rng.random(2000)) ** 2
        for k, n in enumerate(names):  # the second half lies on the faces, one coordinate after another
            here = slice(2000 + k * (2000 // len(names)), 2000 + (k + 1) * (2000 // len(names)))
            x[n][here] = rng.choice(ends[n], 2000 // len(names))
        corners = np.array(np.meshgrid(*(ends[n] for n in names))).reshape(len(names), -1)
        return {n: np.concatenate([v, c]) for (n, v), c in zip(x.items(), corners)}
    g = solids[0]
    coords = list(g.coord_names)
    box = [g.geometry.bbox[n] for n in coords]
    inner = {n: rng.uniform(*e, 8000) for n, e in zip(coords, box)}
    inside = np.flatnonzero(g.geometry.contains(inner))[:2000]
    x = np.column_stack([inner[n][inside] for n in coords])
    rim = np.vstack([_patch_quadrature(g.geometry, p, 24)[0] for p in g.geometry.patches])
    curves = [p for p in g.geometry.patches if len(p.param_ranges) == 1]
    for p in curves:  # up to the corners
        lo, hi = p.param_ranges[0]
        rim = np.vstack([rim, p.evaluate((lo + (hi - lo) * np.sin(0.5 * PI * np.linspace(0, 1, 200)) ** 2)[:, None])[0]])
    x = np.vstack([x, rim if len(rim) < 3000 else rim[rng.permutation(len(rim))[:3000]]])
    out = {n: x[:, k] for k, n in enumerate(coords)}
    if "part" in m.metadata:  # the model has other coordinates, and the exact solution belongs to x, y and z
        return out
    return out | {n: rng.uniform(*ends[n], len(x)) for n in names if n not in out}


def compared(p: Problem, m, evaluate) -> dict[str, float]:
    """The largest difference of every unknown from the exact solution, relative to its size."""
    import inspect

    gaps, sizes = {}, {}
    for name, f in p.exact.items():
        args = m.fields[name].domain_args
        x = places(m, tuple(args), p.late, m.fields[name].geometry)
        try:
            wanted = [n for n in inspect.signature(f).parameters if n in x]
        except ValueError:  # a function of NumPy
            wanted = []
        exact = f(*(x[n] for n in (wanted or args)))
        found = evaluate(name, x)
        gaps[name], sizes[name] = float(np.nanmax(np.abs(found - exact))), float(np.nanmax(np.abs(found)))
    whole = max((sizes[n] for n in p.together), default=0.0)
    return {n: g / (whole if n in p.together else sizes[n]) for n, g in gaps.items()}


def _quad(f) -> float:
    x, w = np.polynomial.legendre.leggauss(60)
    return 0.5 * float(w @ f(0.5 * (x + 1)))


def derived() -> dict[str, dict]:
    """Quantities that contain derivatives, integrals or both, with their exact values."""
    from coordinate_cases import LA, MU, lame

    line, middle = np.linspace(0, 1, 41), np.linspace(0.05, 0.95, 19)
    end = np.linspace(-0.5, 0.5, 21)
    bent = -end * (PI / 40) ** 2 * np.cos(PI / 8)
    side = np.arange(1, 200, 2)
    around = np.linspace(0, 0.5 * PI, 15)

    def hoop(s):
        """Stress along the inner edge of the pipe, over the angle."""
        x, y = np.cos(around), np.sin(around)
        c, k = np.cos(around), np.sin(around)
        e = {n: s.evaluate(f"pder({n[0]}, {n[1]})", x=x, y=y) for n in ("ax", "ay", "bx", "by")}
        return LA * (e["ax"] + e["by"]) + 2 * MU * (k * k * e["ax"] - k * c * (e["ay"] + e["bx"]) + c * c * e["by"])

    radius = np.linspace(1, 2, 21)
    slope = 1 / (6 * (LA + MU)) - 4 / (6 * MU * radius**2)
    return {
        "line:screened": {"slope at the wall": (lambda s: s.evaluate("pder(u, x)", x=0.0), np.tanh(25) / 0.02),
                          "integral": (lambda s: s.integral("u"), 1 - 0.04 * np.tanh(25))},
        "line:layer 0.05": {"slope": (lambda s: s.evaluate("pder(u, x)", x=line), 20 * np.exp(-20 * line) / -np.expm1(-20))},
        "time:logistic": {"second derivative": (lambda s: s.evaluate("pder(y, t, 2)", t=20 * line),
                                                (lambda y: y * (1 - y) * (1 - 2 * y))(1 / (1 + 99 * np.exp(-20 * line)))),
                          "integral": (lambda s: s.integral("y"), np.log((np.exp(20) + 99) / 100))},
        "field:wave, chain": {"slope": (lambda s: s.evaluate("pder(u, x)", x=line, t=7.3), 2 * PI * np.cos(2 * PI * line) * np.cos(2 * PI * 7.3))},
        "field:heat": {"flux at the wall": (lambda s: s.evaluate("pder(u, x)", x=0.0, t=0.2 * line), PI * np.exp(-(PI**2) * 0.2 * line))},
        "plane:fluxes": {"flux through a side": (lambda s: s.integral("at(x = 1): pder(u, x)"), np.exp(3) * np.sin(3)),
                         "flux": (lambda s: s.evaluate("pder(u, x)", x=1.0, y=line), 3 * np.exp(3) * np.cos(3 * line))},
        "plane:loaded": {"slope at a side": (lambda s: s.evaluate("pder(u, x)", x=0.0, y=0.5), 0.5 - np.sum(4 / (PI * side) ** 2 / np.cosh(0.5 * PI * side))),
                         "flux through a side": (lambda s: s.integral("at(x = 0): pder(u, x)"), 0.25)},
        "plane:pole": {"flux": (lambda s: s.evaluate("pder(u, x)", x=1.0, y=middle), ((middle - 0.4) ** 2 - 0.15**2) / (0.15**2 + (middle - 0.4) ** 2) ** 2)},
        "plane:slender beam": {"strain": (lambda s: s.evaluate("pder(u, x)", x=5.0, y=end), bent)},
        "part:quarter ring": {"flux": (lambda s: s.integral("on(P.outer): pder(u, n)"), 0.5 * PI / np.log(2))},
        "part:pipe": {"stress on the edge": (hoop, LA * (slope[0] + lame(1.0)) + 2 * MU * lame(1.0))},
        "part:inward corner, fluxes": {"integral of the square": (lambda s: s.integral("u^2"), 0.3 * 0.75 * PI)},
        "part:disk": {"flux": (lambda s: s.evaluate("pder(u, x)", x=np.cos(4 * around), y=np.sin(4 * around)),
                               4 * np.exp(4 * np.cos(4 * around)) * np.cos(4 * np.sin(4 * around)))},
        "series:chebyshev runge": {"slope": (lambda s: s.evaluate("pder(u, x)", x=2 * line - 1), -50 * (2 * line - 1) / (1 + 25 * (2 * line - 1) ** 2) ** 2)},
        "series:sine load": {"slope": (lambda s: s.evaluate("pder(u, x)", x=line), 0.5 - line)},
        "edge:value beside slope": {"flux next to the edge": (lambda s: s.integral("on(A.z0): pder(a, n)"), -0.25 * np.sin(2) * _quad(
            lambda v: np.sinh(2 * v**4) * v**-6 * 4 * v**3))},
        "space:fluxes": {"flux through a side": (lambda s: s.integral("at(x = 1): pder(u, x)"), np.sqrt(5) * np.exp(np.sqrt(5)) * np.sin(1) * np.sin(2) / 2)},
    }  # fmt: skip


def runs(p: Problem) -> list[tuple[str, dict]]:
    out = [(f"tol {t:.0e}", {"tol": t}) for t in p.tols]
    out += [(f"degree {d}", {"degree": d}) for d in p.degrees]
    return out + ([("energy", {})] if p.energy else [])


def of_energy(p: Problem, m, note) -> None:
    """Every result that the energy method would report if it stopped at that degree."""
    from pdae_asymp import polynomial
    from pdae_asymp.results import TaylorConfig

    s = polynomial._Regions(m) if len(m.geometries) > 1 else polynomial._Setup(m)
    if hasattr(polynomial, "place_probes"):
        polynomial.place_probes(s)
    else:
        s.probes = {f: x for q in s.parts or [s] for x in [polynomial._inside_points(q, 400)] for f in q.fields}
    seen = set()
    for tol in (0.3, 1e-1, 3e-2, 1e-2, 1e-3, 1e-4, 1e-6):
        start = time.perf_counter()
        found = polynomial._by_energy(s, TaylorConfig(tol=tol, max_seconds=LIMIT), time.monotonic() + LIMIT)
        if found is None:
            return
        worst, fit, errors = found
        if fit.ansatz.degree in seen:
            continue
        seen.add(fit.ansatz.degree)

        def evaluate(name: str, x: dict, fit=fit) -> np.ndarray:
            n = len(next(iter(x.values())))
            return fit.values(name, np.column_stack([x.get(k, np.zeros(n)) for k in s.names]))

        true = compared(p, m, evaluate)
        note(f"energy, degree {fit.ansatz.degree}", errors, true, status="energy", degree=fit.ansatz.degree, seconds=time.perf_counter() - start)
        if worst > tol:  # it ends at the same place for every smaller tolerance
            return


def run(name: str) -> list[dict]:
    from pdae_asymp.api import solve
    from pdae_asymp.parser import parse_modelica_source
    from pdae_asymp.results import TaylorConfig

    p, rows = problems()[name], []
    p.derived = derived().get(name, {})

    def note(label: str, reported: dict, true: dict, **more) -> None:
        noise = 3 * NOISE if "kind" in more else NOISE  # an integral has rounding errors of its own
        ratios = {k: float(f"{max(reported[k], noise) / max(true[k], noise):.3g}") for k in true}
        rows.append({"problem": name, "tags": p.tags, "run": label, "reported": {k: float(f"{reported[k]:.3g}") for k in true},
                     "true": {k: float(f"{v:.3g}") for k, v in true.items()}, "ratio": ratios} | more)  # fmt: skip

    with tempfile.TemporaryDirectory() as folder:
        for file, text in parts()[p.part].items() if p.part else ():
            (Path(folder) / file).write_text(text)
        for label, chosen in runs(p):
            try:
                m = parse_modelica_source(p.text, base_dir=Path(folder))
                if label == "energy":
                    of_energy(p, m, note)
                    continue
                start = time.perf_counter()
                s = solve(m, "polynomial", taylor=TaylorConfig(**{"max_seconds": LIMIT, **p.options, **chosen}))
            except (ValueError, RuntimeError, NotImplementedError, ArithmeticError) as exc:
                rows.append({"problem": name, "tags": p.tags, "run": label, "failed": f"{type(exc).__name__}: {exc}"[:200]})
                continue
            info = {"status": s.status, "seconds": round(time.perf_counter() - start, 1), "degree": s.raw.info.get("degree")}
            info["principle"] = s.raw.info.get("principle", "")
            if "values" in p.exact:
                exact, found = np.array(p.exact["values"]()), np.real(s.eigenvalues)
                near = [float(np.min(np.abs(exact - v))) / v for v in found]
                note(label, {f"#{k + 1}": e for k, e in enumerate(s.raw.eigen_errors)}, {f"#{k + 1}": e for k, e in enumerate(near)}, **info)
                continue

            def evaluate(field_: str, x: dict, s=s, m=m) -> np.ndarray:
                args = list(m.domains) if not p.space else list(x)
                n = len(next(iter(x.values())))
                return s(**{a: x.get(a, np.full(n, m.domains[a].start if a in m.domains else 0.0)) for a in args})[field_]

            note(label, s.raw.errors, compared(p, m, evaluate), **info)
            for what, (quantity, exact) in p.derived.items():
                value = np.asarray(quantity(s), dtype=float)
                size, true = float(np.max(np.abs(value))) or 1.0, float(np.max(np.abs(value - exact)))
                # Before `error_of` existed, the error of the unknowns was all that a user could go by.
                told = s.error_of(quantity) if hasattr(s, "error_of") else s.estimated_error * size
                note(label, {what: np.inf if told is None else told / size}, {what: true / size}, **info | {"seconds": 0.0, "kind": "derived"})
    return rows


def show(rows: list[dict]) -> None:
    for r in rows:
        head = f"{r['problem']:<28} {r['run']:<18}"
        if "failed" in r:
            print(f"{head} {r['failed']}", flush=True)
            continue
        worst = min(r["ratio"], key=r["ratio"].get)
        mark = " <--" if r["ratio"][worst] < 1 else ""
        print(f"{head} {r['status']:<14} degree {r['degree']!s:<4} {worst:<3} reported {r['reported'][worst]:<9.2g} true {r['true'][worst]:<9.2g}"
              f" ratio {r['ratio'][worst]:<9.3g}{r['seconds']:>5.0f} s {r.get('principle', '')}{mark}", flush=True)  # fmt: skip


def summary(rows: list[dict]) -> None:
    kinds: dict[str, list[tuple[float, str]]] = {}
    for r in rows:
        if "ratio" in r:
            low = min(r["ratio"].values())
            kinds.setdefault("energy" if r["run"].startswith("energy") else r.get("kind") or r["status"], []).append((low, f"{r['problem']}, {r['run']}"))
    for kind, found in kinds.items():
        v = np.array([a for a, _ in found])
        print(f"{kind:<15} {len(v):>4} runs, below 1: {np.sum(v < 1):>3}, smallest {v.min():.2g} ({min(found)[1]}), median {np.median(v):.3g}, largest {v.max():.3g}")


GROUPS = {"line": "One coordinate", "plane": "Two coordinates, boxes", "part": "STEP parts", "space": "Three coordinates", "edge": "Edges in 3D", "round": "Other coordinate systems",
          "time": "ODEs and DAEs", "field": "PDEs in time", "chain": "Long times, chains of powers", "series": "Fourier, Chebyshev and other series"}  # fmt: skip


def page(rows: list[dict]) -> None:
    """The table of the reference pages: how much larger than the true error the reported one is."""
    kinds: dict[str, list[float]] = {}
    for r in rows:
        if "ratio" not in r:
            continue
        name = "Eigenvalues" if "eigen" in r["tags"] else GROUPS[r["problem"].split(":")[0]]
        name = "Energy method at every degree" if r["run"].startswith("energy") else "Fluxes, stresses, integrals" if r.get("kind") == "derived" else name
        kinds.setdefault(name, []).append(min(r["ratio"].values()))
    lines = ['[cols="3,1,1,1,1,1",options="header"]', "|===", "|Problems |Runs |Smallest |Median |Largest |Below 1", ""]
    last = ("Eigenvalues", "Energy method at every degree", "Fluxes, stresses, integrals")
    for name in [*(g for g in GROUPS.values() if g in kinds), *(k for k in last if k in kinds)]:
        v = np.array(kinds[name])
        middle, most = float(f"{np.median(v):.2g}"), float(f"{v.max():.1g}")
        lines.append(f"|{name} |{len(v)} |{v.min():.2g} |{middle:,.10g} |{most:,.10g} |{np.sum(v < 1)}")
    lines += ["|===", ""]
    PAGE.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="beginnings of names")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    known = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    everything = list(problems())
    wanted = [n for n in everything if not args.names or n.startswith(tuple(args.names))]
    if not args.table:
        with ProcessPoolExecutor(args.jobs) as pool:
            for job in as_completed([pool.submit(run, n) for n in wanted]):
                rows = job.result()
                show(rows)
                known[rows[0]["problem"]] = rows
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps({k: known[k] for k in everything if k in known}, indent=1) + "\n", encoding="utf-8", newline="\n")
    else:
        for n in wanted:
            show(known.get(n, []))
    rows = [r for n in wanted for r in known.get(n, [])]
    summary(rows)
    if args.out == RESULTS and not args.names:
        page(rows)


if __name__ == "__main__":
    main()
