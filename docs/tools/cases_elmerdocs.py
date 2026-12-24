"""Examples of the Elmer documents beyond the tutorials: talks, manuals, ElmerParam, guided examples, and a thesis.

The tutorials themselves have their own list in `elmer_cases.py`.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import i0, i1, k0, k1

from replicate import Case, Open, Want

EXACT = "exact"


def at(name: str, **place):
    return lambda s: float(s(**place)[name])


def interface() -> float:
    water, air = 0.6, 0.025873
    return (water * 353.15 + air * 293.15) / (water + air)


def wave_source(x: float, y: float) -> float:
    g = -math.sin(2 * math.pi * y) + math.sinh(2 * math.pi * (y - 0.5)) / math.cosh(math.pi)
    return math.cos(2 * math.pi * x) * g / (8 * math.pi**2)


def fin(r: float) -> float:
    """Thin ring with an insulated rim; r in mm."""
    m, rim = math.sqrt(2 * 50 / (186 * 0.006)), 0.045
    a, b = m * r / 1000, m * rim
    size = i0(m * 0.023) * k1(b) + k0(m * 0.023) * i1(b)
    return 300 + 200 * float((i0(a) * k1(b) + k0(a) * i1(b)) / size)


def hot_edge(x: float, y: float) -> float:
    n = np.arange(1, 200, 2) * math.pi / 2
    return 200 + 800 * float(np.sum(2 / n * np.sin(n * x) * np.exp(n * (y - 2)) * (1 - np.exp(-2 * n * y)) / (1 - np.exp(-4 * n))))


def bend(load: float):
    return lambda s: load / 193e9 * s.extremes("sqrt(u^2+v^2)")[1][0]


THESIS = "Thesis, UPS"
CASES = [
    Case("water_air", "pyelmer", "Water below air", "elmer/water_air.pmo",
         [Want("temperature between them (K)", interface(), EXACT, at("W", x=0.5, y=1, z=1), ".5f")]),
    Case("wave_source", "Solver manual", "Insulated square with a source that averages to zero", "elmer/wave_source.pmo",
         [Want("T at (0, 0)", wave_source(0, 0), EXACT, at("T", x=0, y=0), ".8f"),
          Want("T at (0.5, 0.25)", wave_source(0.5, 0.25), EXACT, at("T", x=0.5, y=0.25), ".8f")],
         remark="The equations leave a constant free; here the mean along the line y = 0.5 is zero."),
    Case("rosenbrock", "ElmerParam", "Lowest point of the function of Rosenbrock", "elmer/rosenbrock.pmo",
         [Want("a", 1.0, EXACT, lambda s: float(s()["a"]), ".6f"), Want("b", 1.0, EXACT, lambda s: float(s()["b"]), ".6f")],
         remark="Both derivatives are set to zero, instead of a search that calls a program."),
    Case("beam8", "Guided examples", "Beam in 2D, load rising to 100 MPa", "elmer/beam2d.pmo",
         [Want("largest displacement (m)", 0.5755, "Elmer", bend(1e8), ".4f")], {"tol": 1e-4}),
    Case("beam9", "Guided examples", "Beam in 2D, load rising to 1 GPa", "elmer/beam2d.pmo",
         [Want("largest displacement (m)", 5.755, "Elmer", bend(1e9), ".3f")], {"tol": 1e-4},
         remark="Linear theory, as there; the document itself says that it does not hold for such a load."),
    Case("beam_along", "Guided examples", "Beam in 3D with gravity along its axis", "elmer/beam3d.pmo",
         [Want("deflection of the end (mm)", None, "none given; 64.0 from beam theory", lambda s: -0.1 * float(s(x=1, y=0.025, z=0.05)["v"]), ".2f")],
         {"tol": 2e-2}, {"g": 0, "gx": 550 * 9.81 / 1e6}),
    Case("both_ends", "Guided examples", "Beam in 2D with both ends fixed", "elmer/both_ends.pmo",
         [Want("largest displacement (mm)", None, "none given", lambda s: 1e3 * bend(1e7)(s), ".4f")]),
    Case("hot_edge", THESIS, "Plate of 2 m with one hot edge", "elmer/hot_edge.pmo",
         [Want("temperature at (2/3, 4/3) (°C)", hot_edge(2 / 3, 4 / 3), "exact series", at("T", x=2 / 3, y=4 / 3), ".4f"),
          Want("temperature at (2/3, 2/3) (°C)", hot_edge(2 / 3, 2 / 3), "exact series", at("T", x=2 / 3, y=2 / 3), ".4f")],
         remark="The thesis has 504.13 and 295.39 from an exact formula, probably after few terms, and 504.91 and 295.35 from Elmer."),
    Case("ring_fin", THESIS, "Cooling fin around a cylinder", "elmer/ring_fin.pmo",
         [Want(f"temperature at {r} mm (K)", fin(r), "exact, Bessel functions", at("T", r=r / 1000), ".3f") for r in (25, 35, 45)],
         remark="The thesis has 498.378, 490.899 and 483.809 K, which do not follow from the thickness of 6 mm that it gives."),
    Case("ring_fin3d", THESIS, "The same fin with its thickness", "elmer/ring_fin3d.pmo",
         [Want("temperature of the middle at 25 mm (K)", 499.242, "Elmer", at("T", r=25, z=0), ".3f"),
          Want("temperature of the middle at 35 mm (K)", 494.907, "Elmer", at("T", r=35, z=0), ".3f")], {"tol": 1e-5},
         remark="The thesis does not say how the rim and the sides of its solid model were cooled."),
    Case("poisson_line", "Code development", "Poisson equation on a line, constant source and source from a table", "elmer/poisson_line.pmo",
         [Want("value in the middle, constant source", 0.5, EXACT, at("c", x=1, z=1), ".6f"),
          Want("value in the middle, source from the table", 4 / 3, EXACT, at("a", x=1, z=1), ".6f")]),
    Case("poisson_square", "Code development", "Poisson equation on a square, source sin(2πx) cos(2πy)", "elmer/poisson_square.pmo",
         [Want("value at (0.25, 0.5)", None, "none given", at("u", x=0.25, y=0.5), ".7f")], {"tol": 1e-5}, remark="The document leaves the shape open."),
    Case("simple_radiation", "Solver manual", "Radiation law programmed by the user", "elmer/simple_radiation.pmo",
         [Want("highest temperature", None, "none given", lambda s: s.extremes("T")[1][0], ".5f")], {"tol": 1e-5},
         remark="The manual gives no result, and temperatures in its example that mean nothing physically; size of the square assumed."),
    Case("deep_cantilever", THESIS, "Deep cantilever, 4 m long and 4 m high", "elmer/deep_cantilever.pmo",
         [Want("stress at the top, 1 m from the clamped end (kg/m²)", 575620, "Elmer; 562245 from beam theory",
               lambda s: float(s.evaluate("(pder(u,x) + 0.3*pder(v,y))/(1 - 0.3^2)", x=1, y=2)), ".0f")],
         {"tol": 1e-5}, remark="The thesis does not give the stiffness that belongs to its displacements."),
    Case("pulled_plate", THESIS, "Plate with a round hole, pulled with 2 MPa", "elmer/pulled_plate.pmo",
         [Want(f"stress across the hole, {5 * y:g} cm from its centre (MPa)", 1 * (2 + y**-2 + 3 * y**-4), "exact for an infinite plate",
               lambda s, y=y: 2 * float(s.evaluate("(pder(u,x) + 0.33*pder(v,y))/(1 - 0.33^2)", x=0, y=y)), ".4f") for y in (1, 2.2, 5)],
         remark="The document compares with an infinite plate. The sides of this one are five radii away from the middle, which raises the stress at the hole by 12 %."),
    Case("step20", THESIS, "Flow over a step, Reynolds number 100", "elmer/step20.pmo",
         [Want(f"speed at ({x}, {y}) (m/s)", v, f"Elmer; {w} from Fluent",
               lambda s, x=x, y=y: math.hypot(float(s.evaluate("pder(f,x)", x=x, y=y)), float(s.evaluate("pder(f,y)", x=x, y=y))), ".4f")
          for x, y, v, w in ((-9.58, 0.5, 1.01674, 1.0206), (-5.55, 0.5, 1.24443, 1.2614), (-1.91, 0.5, 1.14124, 1.1474), (1.87, 0.5, 0.93555, 0.9318))],
         {"tol": 1e-3}),
]  # fmt: skip

OPEN = [
    Open("Guided examples", "Beam in 2D, load that starts suddenly", "Attempted with xref:attachment$elmer/beam_struck.pmo[this model]. The load starts at full strength, so waves run through the height of 10 cm about 1000 times in the 20 ms. The errors at their fronts add up, and after 1700 s only a small part of the time was covered. The document gives no result."),
    Open(THESIS, "Flow over a step with turbulence", "Models of turbulence are not available, see xref:reference/limits.adoc[Limits]."),
    Open(THESIS, "Heated water in a pipe, Reynolds number 20404", "Turbulent, as above."),
    Open(THESIS, "Flow past a circle, Reynolds number about 100", "The document lacks the size of the channel; the flow is unsteady as well."),
    Open("Get started", "Electroplating cell", "The document lacks data for the electrodes."),
    Open("Applications", "Artery with its wall, and its outlets", "The document gives no numbers for the walls and the flow."),
]
