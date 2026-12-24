"""Solve the examples of a COMSOL document collection and write the tables of the page `comsol.adoc`.

    python docs/tools/comsol_cases.py                # every case, four at a time
    python docs/tools/comsol_cases.py soliton coax   # only these, the others keep their last result

The collection: the introduction, the reference manual and the postprocessing handbook of COMSOL Multiphysics, two
posts of its blog, and the master's thesis of K.F.A. van Balkom (TU Eindhoven). Nothing is left out: an example
without a solution gets a row with the reason.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import checkout  # noqa: F401
import numpy as np

ROOT = Path(__file__).parents[2]
MODELS = ROOT / "docs/modules/ROOT/attachments/comsol"
RESULTS = Path(__file__).with_name("comsol_results.json")
TABLES = ROOT / "docs/modules/ROOT/partials"


def gauss(lo: float, hi: float, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return lo + (hi - lo) * (x + 1) / 2, w * (hi - lo) / 2


def grid(solution, **axes) -> dict[str, np.ndarray]:
    names = list(axes)
    return dict(zip(names, np.meshgrid(*(np.asarray(axes[n], dtype=float) for n in names), indexing="ij")))


# ------------------------------------------------------------------ exact solutions to compare with


def scattered(k: float, s: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Pressure times distance behind the hard sphere, without the factor exp(i k (r - 1)): the series of spherical harmonics."""
    from scipy.special import eval_legendre, spherical_jn, spherical_yn

    r, out = 1 / s, 0
    for n in range(40):
        slope = spherical_jn(n, k, True)
        hankel, dhankel = spherical_jn(n, k * r) + 1j * spherical_yn(n, k * r), spherical_jn(n, k, True) + 1j * spherical_yn(n, k, True)
        out = out - 1j**n * (2 * n + 1) * slope / dhankel * hankel * eval_legendre(n, m)
        if abs(slope) < 1e-18:
            break
    return out * r * np.exp(-1j * k * (r - 1))


def sphere(solution) -> float:
    p = grid(solution, s=np.linspace(0.05, 1, 60), m=np.linspace(-1, 1, 61))
    found = solution(**p)
    exact = scattered(2.0, p["s"], p["m"])
    return float(np.abs(found["a"] + 1j * found["b"] - exact).max() / np.abs(exact).max())


def thiele(solution) -> float:
    p = grid(solution, r=np.linspace(0.01, 1, 100), P=np.linspace(0.05, 10, 200))
    exact = np.sinh(p["P"] * p["r"]) / (p["r"] * np.sinh(p["P"]))
    return float(np.abs(solution(**p)["c"] - exact).max())


def bed(reversible: float):
    """The liquid follows a linear equation as soon as the sphere is replaced by its effectiveness."""

    def deviation(solution) -> float:
        from scipy.linalg import expm

        q = {k: float(v.value) for k, v in solution.model.parameters.items()}
        rate = q["kv"] * np.array([[1.0, -reversible], [-1.0, reversible]])[: 2 if reversible else 1, : 2 if reversible else 1]
        values, vectors = np.linalg.eig(rate * q["Rp"] ** 2 / q["D"])
        f = np.sqrt(np.maximum(values, 0))
        uptake = np.where(f > 1e-9, f / np.tanh(np.maximum(f, 1e-9)) - 1, 0.0)
        slope = (vectors * uptake) @ np.linalg.inv(vectors)
        film = np.eye(len(rate)) + q["D"] / (q["Rp"] * q["kls"]) * slope
        gas = np.zeros_like(rate)
        gas[0, 0] = q["g"]
        decay = gas + q["q"] * slope @ np.linalg.inv(film)
        x = np.linspace(0, 1, 101)
        steady = np.linalg.solve(decay, gas[:, 0])
        exact = np.array([steady - expm(-decay * v) @ steady for v in x])
        found = solution(x=x, r=np.ones_like(x))
        ours = np.column_stack([found[n] for n in ("l", "m")[: len(rate)]])
        return float(np.abs(ours - exact).max())

    return deviation


def balance(solution) -> float:
    """Every A becomes a B, a C or a D, so the four sums to one."""
    p = grid(solution, r=np.linspace(0, 1, 50), P=np.linspace(0, 5, 50))
    v = solution(**p)
    inside = np.maximum(p["r"], 1e-9)
    thiele = np.maximum(p["P"], 1e-6) * np.sqrt(1.5)
    exact = np.sinh(thiele * inside) / (inside * np.sinh(thiele))
    return float(max(np.abs(v["a"] + v["b"] + v["c"] + v["d"] - 1).max(), np.abs(v["a"] - exact).max()))


def height(solution) -> float:
    """Height at which the exact relation between liquid and surface puts the final concentration; it must be 1."""
    from scipy.integrate import quad

    g, a, rate, k = (float(solution.model.parameters[n].value) for n in "gaRK")
    end = float(solution(x=1.0)["s"])
    used = lambda s: rate * s / (1 + k * s)  # noqa: E731
    return quad(lambda s: (1 + rate / a / (1 + k * s) ** 2) / (g * (1 - s - used(s) / a) - used(s)), 0, end, epsabs=1e-13)[0]


def moments(solution) -> tuple[float, float]:
    t, w = gauss(0, 5, 600)
    c = solution(x=np.ones_like(t), t=t)["c"]
    mean = (w @ (c * t)) / (w @ c)
    # The pulse at the inlet starts at 0.5 on average and has the variance 1/120 itself.
    return float(mean - 0.5), float((w @ (c * (t - mean) ** 2)) / (w @ c) - 1 / 120)


def loss(solution) -> float:
    a, b = (solution.integral(f"on(Out.east): {n}") / 0.4 for n in ("a3", "b3"))
    return float(-20 * np.log10(np.hypot(a, b)))


def plane_waves(k: float = 1.2, length: float = 3.0, ratio: float = 0.4) -> float:
    return float(10 * np.log10(1 + 0.25 * (ratio - 1 / ratio) ** 2 * np.sin(k * length) ** 2))


def matched_modes(k: float = 1.2, length: float = 3.0, h: float = 0.4, pipe: int = 80) -> float:
    """The same loss from sums of cosine modes in the pipes and the chamber, matched where they meet."""
    rows, columns = np.arange(pipe)[:, None], np.arange(int(pipe / h))[None, :]
    overlap = h / 2 * (np.sinc(rows - columns * h) + np.sinc(rows + columns * h))
    of_pipe, of_box = (np.sqrt(k**2 - (np.pi * n) ** 2 + 0j) for n in (rows.ravel() / h, columns.ravel()))
    own, box = h * np.where(rows.ravel() == 0, 1, 0.5), np.where(columns.ravel() == 0, 1, 0.5)
    there = np.exp(1j * of_box * length)
    # Unknown: reflected and transmitted waves. The flow through the openings gives the waves in the chamber.
    flow = overlap * of_pipe[:, None] / (of_box * box)
    inverse = 1 / (1 - there**2)
    same, other = (1 + there**2) * inverse, 2 * there * inverse
    direct, across = (overlap * same) @ flow.T, (overlap * other) @ flow.T
    unit = np.eye(pipe)[0]
    matrix = np.block([[np.diag(own) + direct, across], [across, np.diag(own) + direct]])
    wave = np.linalg.solve(matrix, np.concatenate([direct @ unit - own * unit, across @ unit]))
    return float(-20 * np.log10(abs(wave[pipe])))


def perrins(f: float) -> float:
    """Conductivity of a square array of insulating cylinders with the volume fraction f."""
    return 1 - 2 * f / (1 + f - 0.305827 * f**4 - 0.013362 * f**8)


def hub(solution) -> float:
    """Force on the hub in the direction of the belt, for the whole ring."""
    t, w = gauss(0, np.pi)
    nu = 0.3
    fit = solution.raw.fit
    from pdae_asymp.jets import Jet

    at = np.column_stack([np.full_like(t, 0.4), t])
    pick = lambda f, o: fit.ansatz.jet_matrix(Jet(f, o, fit.ansatz.s.space.field_axes(f)), at) @ fit.c  # noqa: E731
    radial = pick("u", (1, 0)) / (1 - nu**2)
    shear = pick("v", (1, 0)) / (2 * (1 + nu))
    return float(-2 * 0.4 * w @ (radial * np.cos(t) - shear * np.sin(t)))


def belt() -> float:
    from scipy.special import ive

    return float(2 * np.pi * ive(1, 4.0))


def rotor(solution) -> float:
    n, spin, j = np.arange(1, 4)[:, None] * np.pi, 2.0, 0.01
    sign = np.array([[1.0, -1.0]])
    # w^2 (1 + J n^2) - 2 S J n^2 w = n^4
    a, b = 1 + j * n**2, -2 * spin * j * n**2
    exact = np.sort(np.abs(((-b + sign * np.sqrt(b * b + 4 * a * n**4)) / (2 * a)).ravel()))[:4]
    return float(np.abs(np.sort(np.abs(np.real(solution.eigenvalues)))[:4] / exact - 1).max())


def room(solution) -> float:
    exact = sorted((i / 5) ** 2 + (j / 4) ** 2 + (k / 2.6) ** 2 for i in range(5) for j in range(5) for k in range(4))
    found = np.sqrt(np.abs(np.real(solution.eigenvalues))) / np.pi
    return float(np.abs(found - np.sqrt(exact[: len(found)])).max() * 343 / 2)


def glass(solution) -> float:
    """Reflected and transmitted wave for every angle, against the formulas of Fresnel and Airy."""
    c = np.linspace(0.05, 1, 200)
    n, k = 1.5, 2 * np.pi * 0.4
    inner = np.sqrt(n * n - 1 + c * c)
    r = (c - inner) / (c + inner)
    phase = np.exp(1j * k * inner)
    exact = (1 - r * r) * phase / (1 - r * r * phase**2)
    v = solution(z=np.ones_like(c), C=c)
    return float(np.abs(np.abs(v["a"] + 1j * v["b"]) - np.abs(exact)).max())


def pulse(solution) -> float:
    p = grid(solution, x=np.linspace(0, 1, 41), t=np.linspace(0, 2.4, 241))
    shape = lambda t: np.exp(-40 * (t - 0.6) ** 2)  # noqa: E731
    exact = shape(p["t"] - p["x"]) + shape(p["t"] - 2 + p["x"])
    return float(np.abs(solution(**p)["V"] - exact).max())


def solitons(solution) -> float:
    p = grid(solution, x=np.linspace(-2, 2, 81), t=np.linspace(-0.12, 0.12, 61))
    x, t = p["x"], p["t"]
    top = 12 * (3 + 4 * np.cosh(2 * x - 8 * t) + np.cosh(4 * x - 64 * t))
    exact = top / (3 * np.cosh(x - 28 * t) + np.cosh(3 * x - 36 * t)) ** 2
    return float(np.abs(solution(**p)["u"] - exact).max() / 8)


def water(solution) -> float:
    """Water that has appeared or vanished, relative to the volume of the first wave."""
    x, w = gauss(-1, 1, 80)
    volume = [w @ solution(x=x, t=np.full_like(x, t))["h"] for t in np.linspace(0, 3, 31)]
    return float(np.abs(volume).max() / (0.1 * 4 / np.pi))


def heat(solution) -> float:
    """Heat of reaction minus cooling minus heat carried out, relative to the heat of reaction."""
    r, w = gauss(0, 1, 60)
    z, wz = gauss(0, 1, 400)
    out = solution(z=np.ones_like(r), r=r)
    made = 0.3 * w @ (r * (1 - out["c"]))
    cooled = 0.15 * 2 * wz @ (solution(z=z, r=np.ones_like(z))["T"] - 1)
    return float(abs(made - cooled - w @ (r * (out["T"] - 1))) / made)


def outflow(solution) -> float:
    return -sum(solution.integral(f"on(Square.{k}): pder(T,n)") for k in ("east", "north", "west"))


def value(name: str, **place):
    return lambda s: float(s(**place)[name])


def largest(expression: str):
    return lambda s: float(s.extremes(expression)[1][0])


THESIS, MANUAL, BOOK, BLOG = "Thesis", "Manual", "Handbook", "Blog"
EXACT = "exact solution"

# source, title, model, options, [(quantity, reference value or None, where it comes from, function, format)], remark
CASES = [
    (BLOG, "Spherical scatterer in unbounded space", "sphere_scatter", {"tol": 1e-6},
     [("largest deviation", 0.0, EXACT, sphere, ".0e")], "One wavelength is 3.1 times the radius."),
    (BLOG, "Two blocks and two thin layers, one of them heated", "layers", {"tol": 1e-4},
     [("temperature under the layers at x = 0", None, "", value("a", x=0.0, y=1.0), ".5f")], "Every layer is a part of its own."),
    (BLOG, "The same layers as a jump of the temperature", "layers_jump", {"tol": 1e-6},
     [("temperature under the layers at x = 0", None, "", value("a", x=0.0, y=1.0), ".5f")], ""),
    (MANUAL, "Heat flux through a square", "flux", {"tol": 1e-8},
     [("heat that leaves (W/m)", 1.0, "exact; 0.986 in the manual without its remedy", outflow, ".7f")], ""),
    (MANUAL, "Overtaking solitons (KdV equation)", "soliton", {"tol": 1e-3}, [("largest deviation", 0.0, EXACT, solitons, ".0e")], ""),
    (MANUAL, "Tubular reactor with a cooled wall", "tubular_reactor", {"tol": 1e-3},
     [("error of the heat balance", 0.0, "exact balance", heat, ".0e"),
      ("highest temperature / inlet", None, "", lambda s: float(s(z=np.linspace(0, 1, 401), r=np.zeros(401))["T"].max()), ".4f")],
     "Plug flow. With no flow at the wall itself, as in a parabolic profile, the solution is singular there."),
    (MANUAL, "Effective diffusivity of a porous material", "diffusivity", {"tol": 1e-7},
     [("diffusivity / that of the fluid", perrins(0.09 * np.pi), "formula of Rayleigh and Perrins",
       lambda s: s.integral("on(C.east): pder(c,n)"), ".6f")], ""),
    (MANUAL, "Coaxial cable, transient", "coax", {"tol": 1e-3}, [("largest deviation", 0.0, EXACT, pulse, ".0e")], ""),
    (MANUAL, "Fresnel equations", "glass_plate", {"tol": 1e-6},
     [("largest deviation of the transmission", 0.0, "exact, Fresnel and Airy", glass, ".0e")],
     "The angle is a coordinate: one solution holds for all angles up to 87 degrees."),
    (MANUAL, "Eigenmodes of a room", "room_modes", {"tol": 1e-6, "n_eigenvalues": 10},
     [("largest error of ten frequencies (Hz)", 0.0, "exact formula", room, ".0e")], "Room of 5 x 4 x 2.6 m."),
    (MANUAL, "Muffler", "muffler", {"tol": 1e-3},
     [("transmission loss (dB)", matched_modes(), "separate calculation with modes", loss, ".3f")], "Plane model, one expansion chamber."),
    (MANUAL, "PID control", "pid_rod", {"tol": 1e-4}, [("controlled temperature at the end", None, "", value("T", x=1.0, t=4.0), ".4f")],
     "Proportional and integral part."),
    (BOOK, "Stresses in a pulley", "pulley", {"tol": 1e-5},
     [("force on the hub / that of the belt", 1.0, "balance of forces", lambda s: hub(s) / belt(), ".7f")], "A plain ring; belt pressure and rotation."),
    (BOOK, "Shallow water", "shallow_water", {"tol": 1e-3}, [("water lost", 0.0, "exact balance", water, ".0e")],
     "One horizontal dimension, small viscosity."),
    (BOOK, "Geared rotors, whirling speeds", "rotor", {"tol": 1e-7},
     [("largest error of four frequencies", 0.0, "exact formula", rotor, ".0e")], "One shaft with gyroscopic moments, no gears."),
    (THESIS, "Catalyst sphere, Thiele modulus 0 to 10", "pellet", {"tol": 1e-8}, [("largest deviation", 0.0, EXACT, thiele, ".0e")],
     "The modulus is a coordinate: one solution for all values."),
    (THESIS, "Packed bed, irreversible reaction", "packed_bed", {"tol": 1e-5}, [("largest deviation", 0.0, EXACT, bed(0.0), ".0e")], ""),
    (THESIS, "Packed bed, reversible reaction", "packed_reversible", {"tol": 1e-5}, [("largest deviation", 0.0, EXACT, bed(0.1), ".0e")], ""),
    (THESIS, "Reaction network", "network", {"tol": 1e-7}, [("largest deviation, substance A and sum", 0.0, "exact", balance, ".0e")],
     "Inside a sphere; the modulus is a coordinate."),
    (THESIS, "Langmuir-Hinshelwood kinetics", "surface_kinetics", {"tol": 1e-10},
     [("height that belongs to the final value", 1.0, "separate integration", height, ".10f")], "Constants chosen for this page."),
    (THESIS, "Residence time distribution", "residence", {"tol": 1e-4},
     [("mean time", 1.0, "exact, closed vessel", lambda s: moments(s)[0], ".4f"),
      ("variance", 2 / 20 - 2 / 400 * (1 - np.exp(-20)), "exact, closed vessel", lambda s: moments(s)[1], ".5f")],
     "Axial dispersion with a Peclet number of 20, not the real packing."),
]  # fmt: skip

# Examples with a description or a picture in the documents.
OPEN = [
    ("Introduction", "Wrench", "The shape exists only as a COMSOL file. Contact with the bolt is not supported either."),
    ("Introduction", "Busbar with titanium bolts, also with air flow", "Inward edges and several materials in 3D. The tutorial on the busbar has the same three kinds of physics in one curved bar."),
    (MANUAL, "Transport with little diffusion (stabilization)", "Tried with 200 times the diffusion of the manual, estimated error 27 %. The boundary values jump in two corners, and the functions for such jumps do not exist for equations with transport."),
    (BOOK, "Helmholtz coil", "Tried as a power series from the field on the axis. The solver finds the series but reports free coefficients, because the equation is singular on the axis."),
    (BOOK, "Heat sink with air flow", "The air flow between the fins needs 3D flow around corners. The tutorial on the heat spreader replaces the air by a transfer coefficient."),
    (BOOK, "Loudspeaker in a vented enclosure", "Electromagnetic, elastic and acoustic parts in 3D."),
    (BOOK, "Pyramidal absorber, corrugated horn, conical antenna", "Vector waves between different materials in 3D are not supported."),
    (BOOK, "Perforated well", "Many small holes in 3D. There are no Laurent terms in 3D."),
    (BLOG, "Wire gauze in a channel, shell-and-tube heat exchanger", "3D or turbulent flow with thin porous walls."),
    (BLOG, "Vibroacoustic loudspeaker, tonpilz array, Bessel panel, driver in a baffle", "Sound around bodies without spherical symmetry in unbounded 3D space."),
    (THESIS, "Packed bed in two dimensions (axisymmetric)", "Not attempted. Its solution is that of the 1D model."),
    (THESIS, "Monoliths and random foams, flow and mass transfer", "Hundreds of struts in 3D."),
]  # fmt: skip


def run(model: str) -> tuple[str, dict]:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    from pdae_asymp import TaylorConfig, parse_modelica_file, solve

    _, title, _, options, wanted, _ = next(c for c in CASES if c[2] == model)
    start = time.time()
    try:
        s = solve(parse_modelica_file(MODELS / f"{model}.pmo"), taylor=TaylorConfig(max_seconds=600, **options))
        took = time.time() - start
        info = s.raw.info if hasattr(s.raw, "info") else {}
        found = {"status": s.status, "error": s.estimated_error, "seconds": took, "degree": info.get("degree"),
                 "expansions": info.get("expansions", 1), "values": [float(f(s)) for *_, f, _ in wanted]}  # fmt: skip
    except Exception as exc:  # a failure is a result as well
        found = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "seconds": time.time() - start}
    print(f"{title:50s} {found}", flush=True)
    return model, found


def tables(results: dict) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = ['[cols="1,3,3,2,2,1,1",options="header"]', "|===", "|Source |Case |Quantity |Reference |Here |Estimated error |Time (s)", ""]
    for source, title, model, _, wanted, remark in CASES:
        r = results[model]
        span = f".{len(wanted)}+" if len(wanted) > 1 and "values" in r else ""
        lines += [f"{span}|{source}", f"{span}|xref:attachment$comsol/{model}.pmo[{title}]{' + ' + chr(10) + remark if remark else ''}"]
        if "values" not in r:
            lines += ["|", "|", f"|not solved: {r['reason']}", "|", f"|{r['seconds']:.0f}", ""]
            continue
        for k, ((quantity, theirs, origin, _, form), ours) in enumerate(zip(wanted, r["values"])):
            given = "" if theirs is None else f"{theirs:.6g} ({origin})"
            lines += [f"|{quantity}", f"|{given}", f"|{ours:{form}}"]
            if k == 0:
                mark = "" if r["status"] == "converged" else ", tolerance not reached"
                lines += [f"{span}|{r['error']:.0e}{mark}", f"{span}|{r['seconds']:.0f}"]
        lines.append("")
    (TABLES / "comsol-solved.adoc").write_text("\n".join([*lines, "|===", ""]), encoding="utf-8")
    lines = ['[cols="1,2,4",options="header"]', "|===", "|Source |Case |Why not", ""]
    lines += [f"|{source} |{title} |{reason}" for source, title, reason in OPEN]
    (TABLES / "comsol-open.adoc").write_text("\n".join([*lines, "|===", ""]), encoding="utf-8")


if __name__ == "__main__":
    known = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    todo = [c[2] for c in CASES if not sys.argv[1:] or c[2] in sys.argv[1:]]
    with ProcessPoolExecutor(4) as pool:
        for name, found in pool.map(run, todo):
            known[name] = found
            RESULTS.write_text(json.dumps(known, indent=1), encoding="utf-8")
    if all(c[2] in known for c in CASES):
        tables(known)
