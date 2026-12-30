"""The same problem in Cartesian and in other coordinates: true error, number of coefficients and time.

    python docs/tools/coordinate_cases.py [NAME ...]

Every case has an exact solution. The results go to `coordinate_results.json`; cases that are named replace only their
own rows. The Cartesian version works on a STEP part, which this script writes.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time

import checkout  # noqa: F401
import numpy as np
from scipy import integrate, linalg, special

from pdae_asymp.api import solve
from pdae_asymp.parser import parse_modelica_source
from pdae_asymp.results import TaylorConfig

RESULTS = Path(__file__).with_name("coordinate_results.json")
LIMIT = 60.0
PI = np.pi


def flat_part(points: dict[str, tuple[float, float]], edges: list[tuple]) -> str:
    """A flat STEP part. An edge is (name, from, to), with (radius,) for an arc or (a, b) for a piece of an ellipse."""
    lines, number = ["#1=CARTESIAN_POINT('',(0.,0.,0.));", "#2=AXIS2_PLACEMENT_3D('',#1,$,$);"], {}
    for k, (label, (x, y)) in enumerate(points.items(), start=10):
        number[label] = k
        lines += [f"#{k}=CARTESIAN_POINT('',({x:.17g},{y:.17g},0.));", f"#{100 + k}=VERTEX_POINT('',#{k});"]
    for k, (name, a, b, *size) in enumerate(edges):
        n = 300 + 10 * k
        if len(size) == 1:
            lines.append(f"#{n + 3}=CIRCLE('',#2,{size[0]:.17g});")
        elif size:
            lines.append(f"#{n + 3}=ELLIPSE('',#2,{size[0]:.17g},{size[1]:.17g});")
        else:
            d = np.subtract(points[b], points[a])
            d = d / np.linalg.norm(d)
            lines += [f"#{n + 1}=DIRECTION('',({d[0]:.17g},{d[1]:.17g},0.));", f"#{n + 2}=VECTOR('',#{n + 1},1.);"]
            lines.append(f"#{n + 3}=LINE('',#{number[a]},#{n + 2});")
        lines.append(f"#{n}=EDGE_CURVE('{name}',#{100 + number[a]},#{100 + number[b]},#{n + 3},.T.);")
    return "ISO-10303-21;DATA;" + "\n".join(lines) + "ENDSEC;END-ISO-10303-21;"


BALL = """ISO-10303-21;DATA;#1=CARTESIAN_POINT('',(0.,0.,0.));#2=AXIS2_PLACEMENT_3D('',#1,$,$);
#3=SPHERICAL_SURFACE('',#2,1.);#4=ADVANCED_FACE('rim',(),#3,.T.);#5=CLOSED_SHELL('',(#4));#6=MANIFOLD_SOLID_BREP('',#5);
ENDSEC;END-ISO-10303-21;"""
DISK = flat_part({"a": (1, 0), "b": (-1, 0)}, [("rim", "a", "b", 1.0), ("rim", "b", "a", 1.0)])
RING = flat_part(
    {"a": (2, 0), "b": (-2, 0), "c": (1, 0), "d": (-1, 0)},
    [("outer", "a", "b", 2.0), ("outer", "b", "a", 2.0), ("inner", "c", "d", 1.0), ("inner", "d", "c", 1.0)],
)
QUARTER = flat_part(
    {"a": (1, 0), "b": (2, 0), "c": (0, 2), "d": (0, 1)},
    [("low", "a", "b"), ("outer", "b", "c", 2.0), ("left", "d", "c"), ("inner", "a", "d", 1.0)],
)
CORNER = flat_part({"o": (0, 0), "a": (1, 0), "b": (0, -1)}, [("low", "o", "a"), ("rim", "a", "b", 1.0), ("left", "b", "o")])
ELLIPSE = flat_part(
    {"a": (1.5 * np.cosh(1), 0), "b": (-1.5 * np.cosh(1), 0)},
    [("rim", "a", "b", 1.5 * np.cosh(1), 1.5 * np.sinh(1)), ("rim", "b", "a", 1.5 * np.cosh(1), 1.5 * np.sinh(1))],
)

POLAR = "coordinates (x, y) = polar(r, phi);"
FLAT = """model Flat geometry P = transclude("part.step", coords=(x, y)); {more} {fields} equation {equation}
  boundary algorithm {conditions} end Flat;"""


def flat(equation: str, conditions: str, fields: str = "field Real u(P);"):
    return lambda more: FLAT.format(more=more, fields=fields, equation=equation, conditions=conditions)


def elliptic_modes(count: int) -> list[float]:
    """Eigenvalues of the elliptic membrane from Mathieu's equations: both series of sines and cosines in nu.

    With k = q-parameter c^2 K / 4, u = R(mu) S(nu); R is integrated from mu = 0 and must vanish at mu = 1.
    """
    c, found = 1.5, []

    def end(k: float, m: int, even: bool) -> float:
        q = 0.25 * c**2 * k
        n = np.arange(60)
        degree = 2 * n + m % 2 + (0 if even or m % 2 else 2)
        a = np.diag(degree.astype(float) ** 2) + q * (np.eye(60, k=1) + np.eye(60, k=-1))
        if even and m % 2 == 0:
            a[0, 1] = a[1, 0] = np.sqrt(2) * q
        if m % 2:
            a[0, 0] += q if even else -q
        value = linalg.eigvalsh(a)[(m - (0 if even or m % 2 else 2)) // 2]
        slope = lambda t, y: [y[1], (value - 2 * q * np.cosh(2 * t)) * y[0]]  # noqa: E731
        return integrate.solve_ivp(slope, (0, 1), [1.0, 0.0] if even else [0.0, 1.0], rtol=1e-12, atol=1e-13).y[0, -1]

    from scipy.optimize import brentq

    grid = np.linspace(0.2, 14, 140)
    for even in (True, False):
        for m in range(0 if even else 1, 7):
            values = [end(k, m, even) for k in grid]
            found += [
                brentq(end, a, b, args=(m, even), xtol=1e-13) for a, b, p, q in zip(grid, grid[1:], values, values[1:]) if p * q < 0
            ]
    return sorted(found)[:count]


def point_source(x, y, z):
    return 1 / np.sqrt((x - 1.2) ** 2 + (y - 0.9) ** 2 + z**2)


AROUND = {"phi": "fourier"}
CASES: dict[str, dict] = {
    "ring": {
        "title": "Laplace equation in a ring, u = ln r + cos(phi)/r",
        "part": RING,
        "model": flat("laplacian(u) = 0;", "on(P.outer): u := ln(2) + x/4; on(P.inner): u := x;"),
        "exact": lambda x, y: np.log(np.hypot(x, y)) + x / (x**2 + y**2),
        "choices": [("", None), (POLAR, None), (POLAR, AROUND)],
    },
    "flow": {
        "title": "Flow around a cylinder between r = 1 and 2, stream function (r - 1/r) sin(phi)",
        "part": RING,
        "model": flat("laplacian(u) = 0;", "on(P.outer): u := 0.75*y; on(P.inner): u := 0;"),
        "exact": lambda x, y: y - y / (x**2 + y**2),
        "choices": [("", None), (POLAR, None), (POLAR, AROUND)],
    },
    "drum": {
        "title": "Ten lowest modes of a round membrane",
        "part": DISK,
        "model": flat("laplacian(u) + k*u = 0;", "on(P.rim): u := 0;", "eigenvalue Real k; field Real u(P);"),
        "values": lambda: sorted(z**2 for m in range(12) for z in special.jn_zeros(m, 4) for _ in range(2 if m else 1)),
        "count": 10,
        "choices": [("", None), (POLAR, None), (POLAR, AROUND)],
    },
    "ellipse": {
        "title": "Six lowest modes of an elliptic membrane",
        "part": ELLIPSE,
        "model": flat("laplacian(u) + k*u = 0;", "on(P.rim): u := 0;", "eigenvalue Real k; field Real u(P);"),
        "values": lambda: elliptic_modes(12),
        "count": 6,
        "choices": [
            ("", None),
            ("domain Real mu(end=1.1); domain Real nu(end=2*pi); coordinates (x, y) = elliptic(mu, nu, 1.5);", {"nu": "fourier"}),
        ],
    },
    "ball": {
        "title": "Potential in a ball, source outside at distance 1.5",
        "part": BALL,
        "model": lambda more: f"""model Ball geometry P = transclude("part.step"); {more} field Real u(P); equation laplacian(u) = 0;
          boundary algorithm on(P.rim): u := 1/sqrt((x - 1.2)^2 + (y - 0.9)^2 + z^2); end Ball;""",
        "exact": point_source,
        "tol": 1e-5,
        "limit": 120,
        "choices": [("", None), ("coordinates (x, y, z) = spherical(r, th, phi);", {"th": "fourier", "phi": "fourier"})],
    },
    "corner": {
        "title": "Re-entrant corner, u = r^(2/3) sin(2 phi/3)",
        "part": CORNER,
        "model": flat("laplacian(u) = 0;", "on(P.low): u := 0; on(P.left): u := 0; on(P.rim): u := {rim};"),
        "exact": lambda x, y: np.hypot(x, y) ** (2 / 3) * np.sin(2 / 3 * np.mod(np.arctan2(y, x), 2 * PI)),
        "rim": {"": "sin(2/3*(if y >= 0 then acos(x) else 2*pi - acos(x)))"},
        "choices": [
            ("", None),
            (POLAR, None),
            ("domain Real s(end=1.1); domain Real phi(end=2*pi); coordinates (x, y) = (s^3*cos(phi), s^3*sin(phi));", None),
        ],
    },
    "pipe": {
        "title": "Displacement of a thick pipe under pressure (Lame)",
        "part": QUARTER,
        "model": lambda more: PIPE_RADIAL if more else PIPE_FLAT,
        "exact": lambda x, y: lame(np.hypot(x, y)),
        "size": ("v[1]", "v[2]"),
        "choices": [("", None), ("only r", None)],
    },
    "uneven": {
        "title": "Smooth and without any symmetry in a disk, u = exp(4 x) cos(4 y)",
        "part": DISK,
        "model": flat("laplacian(u) = 0;", "on(P.rim): u := exp(4*x)*cos(4*y);"),
        "exact": lambda x, y: np.exp(4 * x) * np.cos(4 * y),
        "choices": [("", None), (POLAR, None), (POLAR, AROUND)],
    },
    "off_centre": {
        "title": "Heat source beside the centre of a disk, u = exp(-20 ((x - 0.4)^2 + y^2))",
        "part": DISK,
        "model": flat(
            "laplacian(u) = (1600*((x - 0.4)^2 + y^2) - 80)*exp(-20*((x - 0.4)^2 + y^2));",
            "on(P.rim): u := exp(-20*((x - 0.4)^2 + y^2));",
        ),
        "exact": lambda x, y: np.exp(-20 * ((x - 0.4) ** 2 + y**2)),
        "choices": [("", None), (POLAR, None), (POLAR, AROUND)],
    },
}

LA, MU = 1.5, 1.0
STRESS = f"""parameter Real la = {LA}; parameter Real mu = {MU};"""
PIPE_FLAT = f"""model Pipe geometry P = transclude("part.step", coords=(x, y)); {STRESS} field Real v[2](P);
  equation mu*laplacian(v) + (la + mu)*grad(div(v)) = {{0, 0}};
  boundary algorithm on(P.low): v[2] := 0; on(P.low): pder(v[1], y) := 0; on(P.left): v[1] := 0; on(P.left): pder(v[2], x) := 0;
  boundary equation
  on(P.outer): la*div(v)*x/2 + mu*(2*x/2*pder(v[1], x) + y/2*(pder(v[1], y) + pder(v[2], x))) = 0;
  on(P.outer): la*div(v)*y/2 + mu*(2*y/2*pder(v[2], y) + x/2*(pder(v[1], y) + pder(v[2], x))) = 0;
  on(P.inner): la*div(v)*x + mu*(2*x*pder(v[1], x) + y*(pder(v[1], y) + pder(v[2], x))) = -x;
  on(P.inner): la*div(v)*y + mu*(2*y*pder(v[2], y) + x*(pder(v[1], y) + pder(v[2], x))) = -y; end Pipe;"""
PIPE_RADIAL = f"""model Pipe domain Real r(start=1, end=2); coordinates (x, y) = polar(r, phi); {STRESS} field Real u(r);
  equation mu*laplacian({{u, 0}}) + (la + mu)*grad(div({{u, 0}})) = {{0, 0}}; boundary equation
  at(r=1): la*div({{u, 0}}) + 2*mu*pder(u, r) = -1; at(r=2): la*div({{u, 0}}) + 2*mu*pder(u, r) = 0; end Pipe;"""


def lame(r):
    """Radial displacement for pressure 1 inside r = 1 and none at r = 2: stresses 1/3 - 4/(3 r^2) and 1/3 + 4/(3 r^2)."""
    return r / (6 * (LA + MU)) + 4 / (6 * MU * r)


def places(part: str, model) -> dict[str, np.ndarray]:
    """Points inside the part, from the model without other coordinates."""
    rng = np.random.default_rng(12)
    g = model.metadata.get("part") or next(iter(model.geometries.values()), None)
    if g is None:
        r, a = np.sqrt(rng.uniform(1, 4, 800)), rng.uniform(0, 0.5 * PI, 800)
        return {"x": r * np.cos(a), "y": r * np.sin(a)}
    ends = [g.geometry.bbox[n] for n in g.coord_names]
    points = {n: rng.uniform(*e, 6000) for n, e in zip(g.coord_names, ends)}
    inside = np.flatnonzero(g.geometry.contains(points))[:800]
    return {n: v[inside] for n, v in points.items()}


def label(case: dict, more: str, basis: dict | None) -> str:
    if not more:
        return ("x, y, z" if case["part"] is BALL else "x, y") if basis is None else str(basis)
    kind = "own map s^3" if "s^3" in more else "radius only" if more == "only r" else more.split("= ")[-1].split("(")[0]
    return kind + (", Fourier in " + " and ".join(basis) if basis else ", powers")


def run(case: dict, more: str, basis: dict | None) -> dict:
    row: dict = {"coordinates": label(case, more, basis)}
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "part.step").write_text(case["part"])
        text = case["model"](more)
        if "rim" in case:
            text = text.replace("{rim}", case["rim"].get(more, "sin(2/3*phi)"))
        start = time.perf_counter()
        try:
            model = parse_modelica_source(text, base_dir=Path(folder))
            options = TaylorConfig(
                basis=basis, tol=case.get("tol", 1e-8), max_seconds=case.get("limit", LIMIT), n_eigenvalues=case.get("count", 6)
            )
            s = solve(model, "polynomial", taylor=options)
        except (ValueError, RuntimeError) as exc:
            return row | {"status": "no result", "why": str(exc), "seconds": round(time.perf_counter() - start, 1)}
    row |= {"status": s.status, "seconds": round(time.perf_counter() - start, 1)}
    row |= {"coefficients": s.raw.info["coefficients"], "estimate": float(f"{s.estimated_error:.1e}")}
    if "values" in case:
        exact, found = np.array(case["values"]())[: case["count"]], np.sort(np.real(s.eigenvalues))
        row["found"] = len(found)
        gap = np.max(np.abs(exact[: len(found)] - found)) if len(found) else np.inf
        row["error"] = float(f"{gap / exact.max():.1e}")
        return row
    points = places(case["part"], model)
    exact = case["exact"](*points.values())
    values = s(**points)
    value = values["u"] if "u" in values else np.hypot(*(values[n] for n in case["size"]))
    row["error"] = float(f"{np.max(np.abs(value - exact)) / np.max(np.abs(exact)):.1e}")
    return row


def self_check() -> None:
    """The reference solutions themselves, against another way to compute them."""
    r = np.array([1.0, 2.0])
    slope = 1 / (6 * (LA + MU)) - 4 / (6 * MU * r**2)
    assert np.allclose(LA * (slope + lame(r) / r) + 2 * MU * slope, [-1, 0])
    n, h = 220, 1e-5
    p = np.random.default_rng(1).uniform(-0.4, 0.4, (3, n))
    around = sum(point_source(*(p + s * h * 100 * np.eye(3)[:, [k]])) for k in range(3) for s in (1, -1))
    assert np.max(np.abs(around - 6 * point_source(*p))) / (h * 100) ** 2 < 1e-2


def main(names: list[str]) -> None:
    self_check()
    for name in names or list(CASES):
        case, rows = CASES[name], []
        for more, basis in case["choices"]:
            row = run(case, more, basis)
            rows.append(row)
            print(f"{name:<11} {row['coordinates']:<38} {row['status']:<14} error {row.get('error', '-')!s:<8}", end="")
            print(f" estimate {row.get('estimate', '-')!s:<8} {row.get('coefficients', '-')!s:>6} coefficients", end="")
            print(f" {row['seconds']:>6} s {row.get('why', '')[:150]}", flush=True)
        # Other runs may have added cases in the meantime.
        results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
        results[name] = {"title": case["title"], "rows": rows}
        ordered = {k: results[k] for k in CASES if k in results}
        RESULTS.write_text(json.dumps(ordered, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1:])
