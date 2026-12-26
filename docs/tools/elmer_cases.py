"""Solve the cases of the Elmer tutorials and write the comparison tables of the page `elmer.adoc`.

    python docs/tools/elmer_cases.py               # every case, four at a time
    python docs/tools/elmer_cases.py angle cavity  # only these, the others keep their last result

Elmer's values are those printed in "Elmer Tutorials" (GUI and non-GUI edition, CSC 2025). Nothing is left out:
a case without a solution gets a row with the reason.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from checkout import own_errors, shown
import numpy as np

ROOT = Path(__file__).parents[2]
MODELS = ROOT / "docs/modules/ROOT/attachments/elmer"
RESULTS = Path(__file__).with_name("elmer_results.json")
TABLES = ROOT / "docs/modules/ROOT/partials"


def largest(expression: str, scale: float = 1.0):
    return lambda s: scale * s.extremes(expression)[1][0]


def smallest(expression: str, scale: float = 1.0):
    return lambda s: scale * s.extremes(expression)[0][0]


def fourier(solution) -> float:
    """Largest difference between the intrusion and its Fourier series after 10 000 years and later, in degrees."""
    x, t = np.meshgrid(np.linspace(-8, -4, 81), np.linspace(10, 200, 39))
    node, weight = np.polynomial.legendre.leggauss(200)
    z = -6 + 0.5 * node
    exact, a = 320 - 40 * (x + 8), 2.5 / (2800 * 1250) * 3.15576e10 / 1e6
    for n in range(1, 200):
        k = n * np.pi / 4
        b = 0.5 * np.sum(0.5 * weight * (580 + 40 * (z + 8)) * np.sin(k * (z + 8)))
        exact = exact + b * np.sin(k * (x + 8)) * np.exp(-a * k * k * t)
    return float(np.abs(solution(x=x, t=t)["T"] - exact).max())


def reflection(solution) -> float:
    re = 2 * solution.integral("on(In.south): u1*sin(pi*(x-0.2))") - 1
    im = 2 * solution.integral("on(In.south): v1*sin(pi*(x-0.2))")
    return float(np.hypot(re, im))


def throughput(solution) -> float:
    """Share of the power that arrives at the outlet or returns to the inlet; 1 without losses."""
    re = 2 * solution.integral("on(Out.west): u3*sin(pi*(y-Y))".replace("Y", outlet(solution)))
    im = 2 * solution.integral("on(Out.west): v3*sin(pi*(y-Y))".replace("Y", outlet(solution)))
    return float(re**2 + im**2 + reflection(solution) ** 2)


def outlet(solution) -> str:
    return repr(float(solution.model.geometries["Out"].geometry.bbox["y"][0]))


def capacitance(solution) -> float:
    return -sum(solution.integral(f"on({g}.z0): pder({f},n)") for g, f in (("A", "a"), ("B", "b"), ("C", "c"))) / 25


def ball(name: str):
    """Charge on the ball at h = e, radius 0.5 m, for both balls at 1 V (P) or at 1 and -1 V (N), in bispherical coordinates."""
    slope = f"(sqrt(b - m)*pder({name},h) + sqrt(b^2 - 1)/(2*sqrt(b - m))*{name})/(b - m)"
    return lambda s: np.pi * np.sqrt(3) * s.integral(f"at(h=e): {slope}")


def reattachment(solution) -> float:
    """Where the shear stress on the lower wall changes its sign for the last time."""
    from pdae_asymp.jets import Jet

    fit = solution.raw.fit
    x = np.linspace(0.5, 9.5, 1801)
    at, axes = np.column_stack([x, np.zeros_like(x)]), fit.ansatz.s.space.field_axes("f")
    jet = Jet("f", (0, 2), axes)
    shear = fit.ansatz.jet_matrix(jet, at) @ fit.c + fit.extra.matrix(jet, at) @ fit.q
    k = np.flatnonzero(shear[:-1] * shear[1:] < 0)[-1]
    return float(x[k] - shear[k] * (x[k + 1] - x[k]) / (shear[k + 1] - shear[k]))


def along(name: str, orders: tuple[int, int], x, y, pick):
    """`pick` of a derivative of one unknown on a line."""

    def value(solution) -> float:
        from pdae_asymp.jets import Jet

        fit = solution.raw.fit
        at = np.column_stack([a.ravel() for a in np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))])
        jet = Jet(name, orders, fit.ansatz.s.space.field_axes(name))
        return float(pick(fit.ansatz.jet_matrix(jet, at) @ fit.c + fit.extra.matrix(jet, at) @ fit.q))

    return value


def mode(k: int, scale: float = 1.0):
    return lambda s: scale * s.eigenvalues[k - 1]


LINE = np.linspace(0.02, 0.98, 961)
PLATE = 1e9 * 1e-9 / (12 * (1 - 0.3**2)) / (1000 * 1e-3)  # D / (rho h) of the pentagon
SILICON = 1e11 / 2330

# number, title, model, options, [(quantity, Elmer's value or None, function, format)], remark
CASES = [
    ("GUI 2", "L-shaped plate with a heat source", "angle", {"tol": 1e-6}, [("largest T", 0.14925, largest("T"), ".5f")], ""),
    ("GUI 3", "Geological intrusion", "intrusion", {"tol": 1e-9},
     [("largest deviation from the Fourier series (K)", None, fourier, ".0e")], "Elmer prints no number."),
    ("GUI 6", "Loaded beam, 2D", "beam2d", {"tol": 1e-3},
     [("largest displacement (mm)", 57.55, largest("sqrt(u^2+v^2)", 1e7 / 193e9 * 1e3), ".2f")], ""),
    ("GUI 7", "Loaded beam, 3D", "beam3d", {"tol": 1e-2},
     [("largest displacement (mm)", 63.6, largest("sqrt(u^2+v^2+w^2)", 1e6 / 1e10 * 1e3), ".1f")], ""),
    ("GUI 9", "Clamped L-shaped plate", "plate", {"tol": 1e-6}, [("largest deflection (mm)", None, largest("w", 1e3), ".3f")],
     "Elmer prints no number. It uses Reissner-Mindlin elements, this model is a thin plate."),
    ("GUI 10", "Modes of a pentagon", "pentagon", {"tol": 1e-4, "n_eigenvalues": 10},
     [(f"ω² of mode {k} (1/s²)", e, mode(k, PLATE), ".2f") for k, e in ((1, 18.9), (2, 81.3), (4, 214.5), (6, 281.1), (7, 472.5), (9, 621.0))],
     "Elmer's plate elements on one mesh; the higher the mode, the coarser that mesh."),
    ("GUI 11", "Fringe field of a capacitor", "fringe", {"tol": 5e-3},
     [("capacitance", 13.697, lambda s: s.integral("on(Air.plate): pder(V,n)"), ".3f")], ""),
    ("GUI 12", "Capacitance of two balls", "../studio/two_balls", {"tol": 1e-9},
     [("self capacitance / ε₀ (m)", 5.019, ball("P"), ".4f"), ("mutual capacitance / ε₀ (m)", 1.691, lambda s: (ball("N")(s) - ball("P")(s)) / 2, ".4f")],
     "The values in the third column are the approximate formulas that the tutorial compares with; its own results are 5.08 and 1.698. Here space is unbounded."),
    ("GUI 13, non-GUI 3", "Perforated capacitor plate", "perforated", {"degree": 9},
     [("capacitance / that of a full plate", 0.965, capacitance, ".3f")], ""),
    ("GUI 14", "Wire with alternating current", "wire", {"tol": 1e-8},
     [("largest real part of B (mT)", 1.11, largest("sqrt(pder(a,x)^2+pder(a,y)^2)", 1e3), ".3f"),
      ("largest imaginary part (mT)", 5.22, largest("sqrt(pder(b,x)^2+pder(b,y)^2)", 1e3), ".3f")], ""),
    ("GUI 15", "Horseshoe magnet", "horseshoe", {"tol": 1e-3},
     [("flux density in the middle between the arms (T)", None,
       lambda s: 4e-7 * np.pi * 5000 * 750e3 * abs(float(s.evaluate("pder(g,x)", x=0.2, y=0.0))), ".4f")], "Elmer prints no number."),
    ("GUI 17", "Sound in a cavity", "cavity", {"tol": 1e-6},
     [("largest pressure", 0.32, largest("sqrt(a^2+b^2)"), ".4f"), ("smallest pressure", 0.21, smallest("sqrt(a^2+b^2)"), ".4f")], ""),
    ("GUI 18", "Bent waveguide", "waveguide", {"tol": 1e-3},
     [("size of the reflection", 0.0326, reflection, ".4f"), ("power out / power in", None, throughput, ".5f")],
     "The values differ. The power balance of this solution closes, and finite differences on a fine grid give 0.0099."),
    ("GUI 19, non-GUI 11", "Flow over a step", "step", {"tol": 5e-3},
     [("smallest velocity", -0.1666, smallest("pder(f,y)"), ".4f"), ("largest velocity", 1.5, largest("pder(f,y)"), ".3f"),
      ("reattachment behind the step", 5.0, reattachment, ".2f")], ""),
    ("GUI 20", "Lid-driven cavity, Re = 400", "driven_cavity", {"degree": 32},
     [("smallest u on x = 0.5", -0.32726, along("f", (0, 1), 0.5, LINE, np.min), ".4f"),
      ("smallest v on y = 0.5", -0.44993, along("f", (1, 0), LINE, 0.5, lambda v: np.min(-v)), ".4f"),
      ("largest v on y = 0.5", 0.30203, along("f", (1, 0), LINE, 0.5, lambda v: np.max(-v)), ".4f")],
     "Elmer compares with these values of Ghia, Ghia and Shin (1982)."),
    ("GUI 26", "Rayleigh-Bénard cells", "benard", {"degree": 20},
     [("largest velocity (mm/s)", 0.516, lambda s: max(largest("pder(f,y)")(s), largest("pder(f,x)")(s)) * 0.58 / (998.3 * 4183) / 0.01 * 1e3, ".3f")],
     "Not the same quantity: one steady roll here, the unsteady start of a whole tank there."),
    ("GUI 27", "Temperature of a glacier", "glacier", {"tol": 1e-7}, [("largest T (°C)", 0.11166, largest("-log(U)/a"), ".5f")], ""),
    ("GUI 28", "Glacier on bedrock", "bedrock", {"tol": 1e-3}, [("largest T (°C)", 12.955, largest("R"), ".3f")],
     "Temperature only; the ice flow follows a power law and is not solved."),
    ("GUI 29", "Equation in four joined cubes", "angle3d", {"degree": 12},
     [("largest value", None, lambda s: max(largest(f)(s) for f in "abcd"), ".3f")], "Elmer prints no number."),
    ("GUI 30", "Channels of a chip", "crossing", {"tol": 1e-4},
     [("current through the left inlet", None, lambda s: s.integral("on(Chip.left): pder(V,n)"), ".5f")],
     "Potential only; Elmer prints no number. The transport of the species is not solved: its front is far thinner than the channel."),
    ("non-GUI 1", "Modes of a silicon beam", "beam_modes", {"tol": 1e-3, "n_eigenvalues": 4},
     [(f"ω² of mode {k} (10⁶/s²)", e, mode(k, SILICON / 1e6), ".2f") for k, e in ((1, 16.738), (2, 48.176), (3, 99.675), (4, 110.393))],
     "With a stationary energy the lower value is the better one."),
    ("non-GUI 8", "Heater in a box", "heater", {"tol": 1e-6}, [("largest T", None, largest("T"), ".5f")], "Elmer prints no number."),
    ("non-GUI 9", "Poisson equation on a line", "poisson1d", {}, [("largest value (exact 1/8)", 0.125, lambda s: float(s(x=0.5)["u"]), ".6f")], ""),
    ("non-GUI 10", "Given volume flow in a channel", "volume_flow", {"tol": 5e-3},
     [("smallest velocity", None, smallest("pder(f,y)"), ".2f"), ("largest velocity", None, largest("pder(f,y)"), ".2f")],
     "Elmer prints no number. The flow runs in both directions at times, as in Elmer's figure."),
    ("GUI 5, last state", "Two plates that a bar connects, after a long time", "switched_steady", {"tol": 1e-5},
     [("temperature in the middle of the bar", None, lambda s: float(s(x=1.25, y=1.5)["b"]), ".5f"), ("largest temperature", None, largest("c"), ".5f")],
     "Elmer prints no number. The left half is drawn. The way to this state is in the list of open cases."),
    ("GUI 8", "Rod bent to a U, large displacements, 3D", "hook", {"tol": 5e-3, "max_seconds": 1500},
     [("rise of the top (cm)", 0.1322, lambda s: float(s.evaluate("v[1]", a=0, b=0, s=1 + np.pi / 2)), ".4f"),
      ("movement of the axis where the bend begins (cm)", 0.3615, lambda s: -float(s.evaluate("v[1]", a=0, b=0, s=1)), ".4f")],
     "The ends are pressed together by 1.2 cm, twice the thickness of the rod. The coordinates follow the axis of the rod, so a quarter of it is two straight half cylinders. Elmer prints no number; its values come from our run of the tutorial with 44 496 elements."),
    ("non-GUI 5", "Thermal actuator, 3D", "actuator", {"tol": 1e-2, "max_seconds": 1800},
     [("movement of the arm (um)", 3.335, largest("vcold"), ".3f"),
      ("electric resistance (ohm)", 21505.0, lambda s: 7 / (21922.286e-6 * s.integral("on(Gtip.hot): pder(ptip,n)")) * -1, ".0f")],
     "26 boxes with the dimensions of Elmer's mesh, but without two dimples of 5 um under the arms. Elmer's values come from a run of its test, the tutorial prints 3.3 um. "
     "The potential is replaced by a harmonic function, of which the temperature is a known function; the highest temperature is 1121.4 K for any shape, in Elmer 1121.2 K."),
]  # fmt: skip

OPEN = [
    ("GUI 1", "Heat equation in a pump carter", "The part has 119 faces, and the solver reads them all. But a 3D body must lie on one side of each of its faces. This one would have to be divided into more than a hundred such parts."),
    ("GUI 4", "Radiation between surfaces", "The walls hide each other. That needs an integral over the visible part of all other walls, and the language has no such integrals."),
    ("GUI 5", "Active and passive elements", "The state after a long time is solved. The way to it was attempted with xref:attachment$elmer/switched.pmo[this model]. At the moment of contact the temperature jumps by up to 10 K where three parts meet, and the result still changes by 30 % at the highest degree."),
    ("GUI 16, non-GUI 4", "Induction heating of a crucible", "Attempted with xref:attachment$elmer/crucible.pmo[this model]. The coil is a long thin hole in the gas, and the conditions are still violated by a few percent of the largest term at the highest degree that fits into memory."),
    ("GUI 21", "Turbulent flow over a step", "There are no turbulence models. The flow without one was attempted with xref:attachment$elmer/step.pmo[this model] at a Reynolds number of 10 000: no solution was found within the time limit."),
    ("GUI 22", "Compressible flow over a step", "Attempted with xref:attachment$elmer/step_compressible.pmo[this model]. The functions for flow round a corner exist for one incompressible fluid only, and without them Newton's method does not find the solution."),
    ("GUI 23", "Vortex shedding", "Attempted with xref:attachment$elmer/vortices.pmo[this model]. The start of the flow until t = 1 still changes by 2 % at degree 21, the highest that fits into memory. The vortices appear only much later."),
    ("GUI 24", "Heat transfer in a curved pipe", "The flow alone was attempted with xref:attachment$elmer/curved_pipe.pmo[this model], in coordinates along the axis, where the pipe is straight. The velocities still change by about 20 % between degrees 8 and 11, the highest that fits into the time limit. The temperature, which follows from the flow, would have still thinner layers."),
    ("GUI 25", "Flow that bends an obstacle", "The shape of the fluid part would be an unknown, which is not supported."),
    ("GUI 31", "Eddy currents, TEAM problem 7", "A plate with a hole, a coil with round corners and the air around them would have to be divided into about a hundred parts with four unknowns each. That is several times more than fits into memory."),
    ("non-GUI 2", "Slow flow through a hole, 3D", "Attempted with xref:attachment$elmer/hole3d.pmo[this model], seven boxes with four unknowns each. The pressure is infinite along the edges of the hole. The result still changes by 60 % at degree 6, the highest that fits into memory."),
    ("non-GUI 6", "Coating of a fibre", "The radius of the free surface would be an unknown function on a piece of one side, which is not supported."),
    ("non-GUI 7", "Pulse in an artery", "Flow and wall in one 2D model are not supported. The tutorial on arteries solves the 1D version."),
]  # fmt: skip


def run(model: str) -> tuple[str, dict]:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    from pdae_asymp import TaylorConfig, parse_modelica_file, solve

    number, _, _, options, wanted, _ = next(c for c in CASES if c[2] == model)
    start = time.time()
    try:
        s = solve(parse_modelica_file(MODELS / f"{model}.pmo"), taylor=TaylorConfig(**{"max_seconds": 900, **options}))
        took = time.time() - start
        values = [float(f(s)) for _, _, f, _ in wanted]
        info = s.raw.info if hasattr(s.raw, "info") else {}
        found = {"status": s.status, "error": s.estimated_error, "seconds": took, "degree": info.get("degree"),
                 "coefficients": info.get("coefficients"), "values": values}  # fmt: skip
        found["errors"] = own_errors(s, [f for _, _, f, _ in wanted], values)
    except Exception as exc:  # a failure is a result as well
        found = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "seconds": time.time() - start}
    print(f"{number:20s} {found}", flush=True)
    return model, found


def difference(theirs: float | None, ours: float) -> str:
    return "" if theirs is None else f"{100 * (ours / theirs - 1):+.1f} %".replace("+0.0", "0.0").replace("-0.0", "0.0")


def tables(results: dict) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = ['[cols="2,3,3,2,2,1,1,1,1",options="header"]', "|===", "|Elmer |Case |Quantity |Elmer's value |Here |Difference |Its error |Estimated error |Time (s)", ""]
    for number, title, model, _, wanted, remark in CASES:
        r = results[model]
        link = f"xref:attachment${model[3:] if model.startswith('../') else 'elmer/' + model}.pmo[{title}]"
        rows = len(wanted) if "values" in r else 1
        span = f".{rows}+" if rows > 1 else ""
        lines.append(f"{span}|{number}")
        lines.append(f"{span}|{link}{' + ' + chr(10) + remark if remark else ''}")
        if "values" not in r:
            lines += ["|", "|", f"|not solved: {r['reason']}", "|", "|", "|", f"|{r['seconds']:.0f}", ""]
            continue
        for k, ((quantity, theirs, _, form), ours) in enumerate(zip(wanted, r["values"])):
            given = "" if theirs is None else f"{theirs:g}"
            lines += [f"|{quantity}", f"|{given}", f"|{ours:{form}}", f"|{difference(theirs, ours)}", f"|{shown(r['errors'][k])}"]
            if k == 0:
                error = r["error"]
                mark = ", tolerance not reached" if r["status"] == "not_converged" else ""
                lines += [f"{span}|{'exact' if error is None or error < 1e-13 else format(error, '.0e')}{mark}", f"{span}|{r['seconds']:.0f}"]
        lines.append("")
    (TABLES / "elmer-solved.adoc").write_text("\n".join([*lines, "|===", ""]), encoding="utf-8")
    lines = ['[cols="1,2,4",options="header"]', "|===", "|Elmer |Case |Why not", ""]
    lines += [f"|{number} |{title} |{reason}" for number, title, reason in OPEN]
    (TABLES / "elmer-open.adoc").write_text("\n".join([*lines, "|===", ""]), encoding="utf-8")


if __name__ == "__main__":
    known = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    todo = [c[2] for c in CASES if not sys.argv[1:] or c[2] in sys.argv[1:]]
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 4))) as pool:
        for name, found in pool.map(run, todo):
            known[name] = found
            RESULTS.write_text(json.dumps(known, indent=1), encoding="utf-8")
    if all(c[2] in known for c in CASES):
        tables(known)
