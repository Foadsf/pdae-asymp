"""The tutorials, library models and checks of the ElmerStudio site, https://altelmer.github.io/ElmerStudio/.

Reference values are exact solutions where one exists, otherwise the number printed on that site ("Elmer").
"""

from __future__ import annotations

import math

import numpy as np
import sympy as sp
from scipy.optimize import brentq

from replicate import Case, Open, Want

EXACT = "exact"


def at(name: str, **place):
    return lambda s: float(s(**place)[name])


def largest(expression: str, scale: float = 1.0):
    return lambda s: scale * s.extremes(expression)[1][0]


def deviation(name: str, exact, **axes):
    """Largest difference from an exact solution on a grid of points."""

    def value(solution) -> float:
        names = list(axes)
        grid = dict(zip(names, np.meshgrid(*(np.asarray(axes[n], dtype=float) for n in names), indexing="ij")))
        return float(np.abs(solution(**grid)[name] - exact(**grid)).max())

    return value


def mode(k: int, scale: float = 1.0):
    """Frequency in Hz of the k-th mode, for an eigenvalue proportional to the square of the frequency."""
    return lambda s: math.sqrt(abs(sorted(np.real(s.eigenvalues))[k - 1]) * scale) / (2 * math.pi)


# ------------------------------------------------------------------ plates and beams
STEEL, RHO = 200e9, 7850.0
FRONTS = "The speeds of the waves are known, so position and time are divided along the fronts, where strain and speed jump."
D = 70e9 * 1e-6 / (12 * (1 - 0.3**2))
PLATE = D / (2700 * 0.01)


def navier(k: float) -> float:
    m, n = np.meshgrid(np.arange(1, 400, 2), np.arange(1, 400, 2))
    sign = np.where((m + n) // 2 % 2 == 1, 1.0, -1.0)
    return float((16e3 / (np.pi**2 * m * n) * sign / (D * np.pi**4 * (m**2 + n**2) ** 2 + k)).sum())


def timoshenko_tip() -> float:
    inertia, area = 0.05 * 0.1**3 / 12, 0.05 * 0.1
    return 1e3 * (1000 / (3 * STEEL * inertia) + 1000 / (5 / 6 * STEEL / 2.6 * area))


# ------------------------------------------------------------------ electrochemistry
F = 96485.33212 / (8.314462618 * 298.15)
LAWS = {
    "ideal electrode": lambda e: 1e30 * e,
    "linear law": lambda e: 50 * F * e,
    "Butler-Volmer": lambda e: 100 * math.sinh(0.5 * F * e),
    "Tafel": lambda e: 50 * 10 ** (e / 0.118),
    "limited current": lambda e: (lambda a, b: a / (1 + a / 100) - b / (1 + b / 100))(50 * math.exp(F * e / 2), 50 * math.exp(-F * e / 2)),
}


def current(law, volts: float) -> float:
    return brentq(lambda i: law(volts - i * 1e-5) - i, 0, volts * 1e5, xtol=1e-12, rtol=1e-15)


def table(e: float) -> float:
    return float(np.interp(e, [0, 0.05, 0.1, 0.2, 0.3], [0, 40, 150, 600, 2000]))


def cell(k: int):
    return lambda s: (s(x=50, y=0)[f"p{k}"] - s(x=50, y=200)[f"p{k}"]) * 20e6 / 200


def electrolyte(solution) -> float:
    return -2 * math.pi * 1e-3 * 5 * solution.integral("on(C.counter): pder(V,z)*r")


def bessel_disc() -> float:
    """Current from a disc of 1 mm in the floor of a cylinder of 2 x 5 mm. The density is a sum of (1 - r^2)^(k - 1/2)."""
    from scipy.special import gamma, j0, jn_zeros, jv

    zeros = np.pi * (np.arange(1, 80001) + 0.25)
    zeros[:200] = jn_zeros(1, 200)
    for _ in range(4):
        zeros -= jv(1, zeros) / (j0(zeros) - jv(1, zeros) / zeros)
    k = zeros / 2
    parts = np.array([2 ** (n - 0.5) * gamma(n + 0.5) * k ** -(n + 0.5) * jv(n + 0.5, k) for n in range(6)])
    total = 1 / (2 * np.arange(6) + 1)
    matrix = (parts * (np.tanh(5 * k) / k / (2 * j0(2 * k) ** 2))) @ parts.T + np.outer(total, total) * 5 / 2
    return 2 * math.pi * 1e-3 * 5 * 0.1 * float(total @ np.linalg.solve(matrix, total))


def coil_energy(solution) -> float:
    """Energy (J) of the whole coil from the integral of J*A over the winding; the vector potential is r*w in T*m, lengths in 10 mm."""
    return math.pi * 2e6 * 2 * 0.01**3 * solution.integral("r^2*w")


def drag(solution, x: float = 2.0, y: float = 2.0, Re: float = 20.0) -> float:
    """Drag coefficient from an integral over the whole fluid that needs second derivatives only.

    The momentum equation is multiplied by a flow without divergence that is 1 along x on the cylinder and dies away before
    the walls. Its stream function is (y - 2) (1 + 7q) exp(-7q) with q = distance^2 - 1/4. The pressure drops out.
    """
    X, Y = sp.symbols("x y")
    q = 7 * ((X - x) ** 2 + (Y - y) ** 2 - sp.Rational(1, 4))
    w = (Y - y) * (1 + q) * sp.exp(-q)
    at = lambda *v: f"({sp.sstr(sp.simplify(sp.diff(w, *v)))})"  # noqa: E731
    fx, fy, fxx, fxy, fyy = "pder(f,x)", "pder(f,y)", "pder(f,x,2)", "pder(f,x,1,y,1)", "pder(f,y,2)"
    friction = f"({fxx}*{at(X, 2)} + 2*{fxy}*{at(X, Y)} + {fyy}*{at(Y, 2)})/{Re}"
    inertia = f"({fy}*{fxy} - {fx}*{fyy})*{at(Y)} + ({fy}*{fxx} - {fx}*{fxy})*{at(X)}"
    return -2 * solution.integral(f"{friction} + {inertia}".replace("**", "^"))


def wake(x: float):
    """Length of the zone behind the cylinder in which the fluid flows back, in diameters."""
    return lambda s: brentq(lambda v: float(s.evaluate("pder(f,y)", x=v, y=2.0)), x + 0.55, x + 3) - x - 0.5


# ------------------------------------------------------------------ sound and heat
def pulsating(solution) -> float:
    s, f = np.meshgrid(np.linspace(0.02, 1, 80), np.linspace(250, 1000, 61))
    k = 2 * np.pi * f * 0.1 / 343
    v = solution(s=s, F=f)
    exact = 1 / (1 + 1j * k)
    return float(np.abs(v["a"] + 1j * v["b"] - exact).max())


def quench(t: float) -> float:
    """Temperature in the centre of the sphere, from the series of eigenfunctions."""
    bi, fo = 500 * 0.02 / 44.5, 44.5 / (7850 * 475) * t / 0.02**2
    roots = [brentq(lambda z: z * math.cos(z) - (1 - bi) * math.sin(z), n * math.pi + 1e-9, (n + 1) * math.pi - 1e-9) for n in range(30)]
    return 20 + 580 * sum(4 * (math.sin(z) - z * math.cos(z)) / (2 * z - math.sin(2 * z)) * math.exp(-z * z * fo) for z in roots)


RING = RHO * (10000 * 2 * np.pi / 60) ** 2 * 0.06**2  # rho Omega^2 b^2 in Pa


def hoop(r: float) -> float:
    nu, a = 0.3, 1 / 6
    return RING / 1e6 * ((3 + nu) / 8 * (1 + a * a + a * a / r**2) - (1 + 3 * nu) / 8 * r * r)


def ring_hoop(r: float):
    """sigma_theta = E/(1-nu^2) (u/r + nu du/dr); with a free rim the radial stress is zero, so it is E u / r."""
    return lambda s: float(s(r=r, f=0.7)["u"]) / r * RING / 1e6


def spin(rpm: float) -> float:
    """rho Omega^2 R^2 of the aluminium pulley, in Pa."""
    return 2700 * (rpm * 2 * math.pi / 60) ** 2 * 0.06**2


A, B, C = "(pder(u,x)+0.33*pder(v,y))/(1-0.33^2)", "(pder(v,y)+0.33*pder(u,x))/(1-0.33^2)", "(pder(u,y)+pder(v,x))/(2*(1+0.33))"
MISES = f"sqrt(({A})^2 + ({B})^2 - ({A})*({B}) + 3*({C})^2)"
SLOPES = "sqrt(pder(V,x)^2 + pder(V,y)^2)"
FLAT = 100 * (-3 + math.sqrt(9 + 2 * 0.055845 / (2 * F * 8.314462618 * 298.15 * 7870) * 10 * 0.05 * 600 / 1e-8))


def balls() -> tuple[float, float]:
    """Self and mutual capacitance of two balls of radius 0.5 m, 2 m apart, from Maxwell's series of images."""
    n, a, angle = np.arange(1, 60), 0.5, math.acosh(2.0)
    even = np.sum(1 / np.sinh((2 * n - 1) * angle))
    odd = np.sum(1 / np.sinh(2 * n * angle))
    unit = 4 * math.pi * a * math.sinh(angle)
    return float(unit * (even - odd)), float(unit * odd)


def removed(s) -> float:
    x, weight = np.polynomial.legendre.leggauss(16)
    return 100 * (sum(w / 2 * float(s(x=(1 + q) / 2, s=0, t=1)["H"]) for q, w in zip(x, weight)) - 3)


def wave(x: float, y: float):
    """Current density of the wavy anode; conductivity * voltage is 0.4 A/m, lengths in units of 100 um."""
    return lambda s: 0.4 / 1e-4 * float(s.evaluate(SLOPES, x=x, y=y))


CASES = [
    Case("bar", "Quick start, Scripting", "Copper bar", "studio/copper_bar.pmo",
         [Want("highest temperature (°C)", 45.0, EXACT, at("T", x=0.1, y=0.01, z=0.005), ".6f")]),
    Case("block", "Verification, Postprocessing", "Block between 300 and 400 K", "studio/heat_block.pmo",
         [Want("temperature at x = 10 mm (K)", 325.0, EXACT, at("T", x=0.01, y=0.01, z=0.005), ".6f"),
          Want("largest deviation from a line (K)", 0.0, EXACT,
               deviation("T", lambda x, y, z: 300 + 2500 * x, x=np.linspace(0, 0.04, 9), y=[0, 0.02], z=[0, 0.01]), ".0e")]),
    Case("slab", "Verification", "Slab with a heat source", "studio/heat_slab.pmo",
         [Want("highest temperature (K)", 1e6 * 0.01 / (8 * 44.5), EXACT, at("T", x=0.05, y=0.01, z=0.01), ".6f")]),
    Case("tip", "Verification", "Cantilever with a load at the end", "studio/cantilever_tip.pmo",
         [Want("deflection of the end (mm)", timoshenko_tip(), "beam theory with shear",
               lambda s: -1e3 * 1000 / (0.05 * 0.1) / STEEL * float(s(x=1, y=0.025, z=0.05)["w"]), ".5f")], {"tol": 1e-3}),
    Case("modes", "Library, Verification", "Cantilever, eigenfrequencies in 3D", "studio/cantilever_modes.pmo",
         [Want("first frequency (Hz)", 40.80, "Elmer; 40.77 from beam theory", mode(1, STEEL / RHO), ".2f")], {"tol": 1e-3}),
    Case("bar3d", "NASTRAN-95", "Bar pulled with 10 kN, 3D", "studio/pulled_bar3d.pmo",
         [Want("elongation (mm)", 0.0998, "Elmer; 0.1 for a bar free to narrow at its end",
               lambda s: 1e3 * 20e6 / STEEL * float(s(x=1, y=0.005, z=0.025)["u"]), ".5f")], {"tol": 1e-3}),
    Case("plate", "Verification", "Clamped square plate", "studio/plate_clamped.pmo",
         [Want("deflection of the centre (mm)", 1e3 * 0.00126532 * 1000 / D, "published coefficient 0.0012653", lambda s: 1e3 * float(s(x=0.5, y=0.5)["w"]), ".5f")],
         remark="Thin plate; Elmer's elements include shear."),
    Case("supported", "Verification", "Simply supported square plate", "studio/plate_supported.pmo",
         [Want("deflection of the centre (mm)", 1e3 * navier(0), "series of Navier", lambda s: 1e3 * float(s(x=0.5, y=0.5)["w"]), ".6f")]),
    Case("foundation", "Verification", "Plate on an elastic foundation", "studio/plate_foundation.pmo",
         [Want("deflection of the centre (mm)", 1e3 * navier(1e6), "series of Navier", lambda s: 1e3 * float(s(x=0.5, y=0.5)["w"]), ".6f")], {"tol": 1e-5}),
    Case("strip", "Verification", "Strip of a plate, held at one end", "studio/plate_strip.pmo",
         [Want("deflection of the end (mm)", 1e3 * 1000 / (8 * 70e9 * 1e-6 / 12), EXACT, lambda s: 1e3 * float(s(x=1, y=0.1)["w"]), ".5f")]),
    Case("platemodes", "Verification", "Modes of a simply supported plate", "studio/plate_modes_supported.pmo",
         [Want(f"frequency {k} (Hz)", math.pi / 2 * math.sqrt(PLATE) * n, EXACT, mode(k, PLATE), ".4f") for k, n in ((1, 2), (2, 5), (3, 5), (4, 8))],
         {"n_eigenvalues": 4}),
    Case("clampedmodes", "Verification", "Modes of a clamped plate", "studio/plate_modes_clamped.pmo",
         [Want("first frequency (Hz)", 35.98519 / (2 * math.pi) * math.sqrt(PLATE), "published value 35.985", mode(1, PLATE), ".4f")], {"n_eigenvalues": 2}),
    Case("platescap", "Verification", "Parallel plates", "studio/plate_capacitor.pmo",
         [Want("largest deviation from a line (V)", 0.0, EXACT, deviation("V", lambda x, y: 1e4 * y, x=np.linspace(0, 0.1, 9), y=np.linspace(0, 0.01, 9)), ".0e")]),
    Case("diffusion", "Verification", "Diffusion through a strip", "studio/diffusion_strip.pmo",
         [Want("largest deviation from a line", 0.0, EXACT, deviation("c", lambda x, y: 1 - x, x=np.linspace(0, 1, 9), y=[0, 0.1]), ".0e")]),
    Case("duct", "Verification", "Sound in a duct", "studio/acoustic_duct.pmo",
         [Want("largest deviation (Pa)", 0.0, EXACT,
               deviation("p", lambda x, y: np.sin(2 * np.pi * 100 / 343.2 * (1 - x)) / np.sin(2 * np.pi * 100 / 343.2), x=np.linspace(0, 1, 101), y=[0, 0.05]), ".0e")],
         {"tol": 1e-9}),
    Case("ring", "Verification, Postprocessing", "Spinning ring", "studio/spinning_ring.pmo",
         [Want("hoop stress at the bore (MPa)", hoop(1 / 6), "exact, Lamé", ring_hoop(1 / 6), ".5f"),
          Want("hoop stress at the rim (MPa)", hoop(1.0), "exact, Lamé", ring_hoop(1.0), ".5f"),
          Want("displacement of the rim (µm)", hoop(1.0) * 0.06 / STEEL * 1e12, "exact, Lamé", lambda s: float(s(r=1, f=0.7)["u"]) * RING * 0.06 / STEEL * 1e6, ".6f")]),
    Case("pulsating", "Acoustics", "Pulsating sphere, 250 to 1000 Hz", "studio/pulsating_sphere.pmo",
         [Want("largest deviation of the pressure", 0.0, EXACT, pulsating, ".0e")],
         remark="Unbounded air; the frequency is a coordinate, so one solution holds for all."),
    *(Case(f"scatter{f}", "Library, Acoustics", f"Hard sphere in a sound wave, {f} Hz", "comsol/sphere_scatter.pmo",
           [Want("largest deviation", 0.0, EXACT, lambda s, ka=2 * math.pi * f * 0.25 / 343: scattering(s, ka), ".0e")],
           {"tol": 1e-5}, {"ka": 2 * math.pi * f * 0.25 / 343}, "Unbounded air.") for f in (500, 1400)),
    Case("kinetics", "Electrochemistry", "Cell with five laws for the current", "studio/cell_kinetics.pmo",
         [Want(f"current density, {name} (A/m²)", current(law, 0.1), "root of one equation", cell(k), ".6f") for k, (name, law) in enumerate(LAWS.items(), 1)]),
    Case("polarization", "Electrochemistry", "Polarization curve", "studio/polarization.pmo",
         [Want(f"current density at {v} V (A/m²)", current(LAWS["Butler-Volmer"], v), "root of one equation",
               lambda s, v=v: float(s(y=0, V=v)["p"]) * 1e5, ".5f") for v in (0.05, 0.1, 0.15, 0.2, 0.25)], {"tol": 1e-9},
         remark="The voltage is a coordinate."),
    Case("tabulated", "Electrochemistry", "Current that follows a table", "studio/tabulated.pmo",
         [Want("current density (A/m²)", current(table, 0.3), "root of one equation", lambda s: float(s(x=50, y=0)["p"]) * 1e5, ".5f")]),
    Case("tertiary", "Electrochemistry", "Anode with a diffusion layer", "studio/tertiary.pmo",
         [Want("current density (A/m²)", 20 * 0.02 / (200e-6 + 15e-6 + 4e-6), EXACT, lambda s: float(s(x=10, y=0, z=0)["p"]) * 1e5, ".5f"),
          Want("concentration at the anode (mol/m³)", 684.64, "Elmer", at("c", x=10, y=0, z=0), ".3f")], {"tol": 1e-9}),
    Case("quench", "Library", "Quenching of a steel sphere", "studio/quenched_sphere.pmo",
         [Want("centre after 60 s (°C)", quench(60), "exact series", at("T", r=0, t=60), ".5f"),
          Want("centre after 300 s (°C)", quench(300), "exact series", at("T", r=0, t=300), ".5f")]),
    Case("disc", "Electrochemistry", "Disc electrode (Newman)", "studio/disc_electrode.pmo",
         [Want("cell resistance (Ω)", 50 - 1 / (2 * math.pi * 5 * 0.03), "formula of Newman",
               lambda s: 1 / (5 * 1e-3 * 2 * math.pi * -s.integral("at(w=0): pder(V,w)")), ".4f")],
         remark="In coordinates of the disc the edge is no longer a singular point. The counter electrode is a spheroid that differs from a half sphere by 0.06 % of its radius."),
    Case("balls", "Electrostatics", "Capacitance of two balls", "studio/two_balls.pmo",
         [Want("self capacitance / ε₀ (m)", balls()[0], "exact series", lambda s: charge(s, "P"), ".6f"),
          Want("mutual capacitance / ε₀ (m)", balls()[1], "exact series", lambda s: (charge(s, "N") - charge(s, "P")) / 2, ".6f")], {"tol": 1e-9},
         remark="In coordinates of the two balls, with unbounded space around them. Elmer: 5.0428 and 1.6917 within 0.02 % and 1.1 %."),
    Case("elastica", "Nonlinear mechanics", "Cantilever with large rotation", "studio/elastica.pmo",
         [Want("deflection / length", 0.493457, "elastica", at("Y", s=1), ".6f"), Want("shortening / length", 0.16064, "elastica", lambda s: 1 - float(s(s=1)["X"]), ".6f")],
         {"tol": 1e-9}, remark="Slender beam that does not stretch; Elmer solves the 2D body."),
    Case("stretch", "Nonlinear mechanics", "Bar pulled to 1.5 times its length", "studio/stretched_bar.pmo",
         [Want("elongation / length", 0.5, EXACT, at("u", x=1, P=0.9375), ".6f")], remark="The load is a coordinate, so one solution holds for all load steps."),
    Case("inflated", "Nonlinear mechanics", "Block under a pressure that follows its surface", "studio/inflated_block.pmo",
         [Want("elongation / length", math.sqrt(2) - 1, EXACT, at("u", x=1, y=1), ".6f")]),
    *(Case(key, "Nonlinear mechanics", title, "studio/beam_modes.pmo",
           [Want(f"ω² of mode {2 * k - 1} (1/s²)", ref, "Timoshenko beam", lambda s, k=k: sorted(np.real(s.eigenvalues))[k - 1] * STEEL / RHO, ".5g")
            for k, ref in enumerate(refs, 1)], {"tol": 1e-4, "n_eigenvalues": 3}, {"s": load / STEEL})
      for key, title, load, refs in (("free", "Beam on two pins", 0.0, (8.263e4, 6.634e6, 5.030e7)),
                                     ("tension", "Beam with a tension of 30 MPa", 30e6, (1.2031e5, 6.9701e6, 5.1214e7)),
                                     ("compression", "Beam with a compression of 30 MPa", -30e6, (4.4957e4, 6.2979e6, 4.9380e7)))),
    Case("buckling", "Nonlinear mechanics", "Buckling of a column", "studio/beam_buckling.pmo",
         [Want(f"stress of mode {2 * k - 1} (MPa)", ref, f"Elmer; {euler} from beam theory with shear",
               lambda s, k=k: sorted(v for v in np.real(s.eigenvalues) if v > 0)[k - 1] * STEEL / 1e6, ".5g")
          for k, (ref, euler) in enumerate(((65.724, "65.745"), (586.3, "588.0"), (1600, "1613")), 1)], {"tol": 1e-4, "n_eigenvalues": 3}),
    Case("pulley", "Library", "Pulley with six openings, spinning", "studio/pulley.pmo",
         [Want("change of the diameter at 2000 rpm (µm)", 0.2094, "Elmer", lambda s: 1e6 * spin(2000) * 0.06 / 70e9 * 2 * float(s(x=1, y=0)["u"]), ".4f"),
          Want("equivalent stress at (19, 54) mm, 8000 rpm (MPa)", 1.947, "Elmer", lambda s: spin(8000) / 1e6 * float(s.evaluate(MISES, x=19 / 60, y=0.9)), ".3f"),
          Want("largest equivalent stress at 8000 rpm (MPa)", 6.135, "Elmer", lambda s: spin(8000) / 1e6 * s.extremes(MISES)[1][0], ".3f")],
         remark="Elmer's largest value is an average over the elements around a point, which cuts off the peak at the openings."),
    Case("capacitor", "Library", "Capacitor with fringe field", "studio/capacitor.pmo",
         [Want("field in the middle between the plates (V/m)", 5e5, "voltage / distance", lambda s: 1e5 * float(s.evaluate(SLOPES, x=0, y=0)), ".6g"),
          Want("capacitance / permittivity", None, "none given", lambda s: s.integral("on(Air.upper): pder(V,n)"), ".6f")]),
    Case("wavy", "Tutorials, Electrochemistry", "Wavy anode", "studio/wavy_anode.pmo",
         [Want("current density at the crest (A/m²)", 2126, "Elmer", wave(0.0, 0.01), ".1f"),
          Want("current density in the trough (A/m²)", 1875, "Elmer", wave(0.5, -0.01), ".1f")], {"tol": 1e-8}),
    Case("flatanode", "Tutorials, Electrochemistry", "Flat anode that dissolves for ten minutes", "studio/dissolving_anode.pmo",
         [Want("removed metal (µm)", FLAT, EXACT, lambda s: 100 * (float(s(x=0.5, s=0, t=1)["H"]) - 3), ".6f")], {"tol": 1e-6}, {"a": 0}),
    Case("roughanode", "Tutorials, Electrochemistry", "Rough anode that dissolves for ten minutes", "studio/dissolving_anode.pmo",
         [Want("height of the waves that remain, half of it (µm)", 3.39, "Elmer", lambda s: 50 * float(s(x=1, s=0, t=1)["H"] - s(x=0, s=0, t=1)["H"]), ".3f"),
          Want("removed metal, mean (µm)", 34.8, "Elmer", removed, ".2f")], {"tol": 1e-3}),
    Case("channel", "Tutorials, Fluid", "Flow between plates with an even inlet", "studio/channel.pmo",
         [Want("velocity in the middle of the outlet / mean velocity", 1.5, EXACT, lambda s: float(s.evaluate("pder(f,y)", x=10, y=0.5)), ".5f"),
          Want("velocity half a height behind the inlet, in the middle", None, "none given", lambda s: float(s.evaluate("pder(f,y)", x=0.5, y=0.5)), ".5f")],
         {"tol": 1e-4}),
    Case("bar2d", "NASTRAN-95", "Bar pulled with 20 MPa, 2D", "studio/pulled_strip.pmo",
         [Want("elongation (mm)", 0.0999, "Elmer; 0.1 for a bar free to narrow at its end", lambda s: 0.1 * float(s(x=1, y=0)["u"]), ".5f")], {"tol": 1e-4}),
    Case("strip2d", "NASTRAN-95", "Cantilever, frequencies in 2D", "studio/strip_modes.pmo",
         [Want("first frequency (Hz)", 40.72, "Elmer; 40.77 from beam theory", mode(1, STEEL / RHO), ".2f"),
          Want("second frequency (Hz)", 252.3, "Elmer; 255.5 from beam theory", mode(2, STEEL / RHO), ".1f")], {"tol": 1e-4, "n_eigenvalues": 2}),
    Case("electrolyte", "Tutorials, Electrochemistry", "Cylinder of electrolyte with a disc electrode", "studio/electrolyte.pmo",
         [Want("current at 0.1 V (mA)", 1e3 * bessel_disc(), "series of Bessel functions", lambda s: 1e3 * electrolyte(s), ".6f")], {"tol": 1e-6},
         remark="Elmer: 1.05805 mA, 2 % too high because the current is infinite at the edge of the disc."),
    Case("fullelectrode", "Tutorials, Electrochemistry", "The same with an electrode over the whole floor", "studio/electrolyte_full.pmo",
         [Want("current at 0.1 V (mA)", 1e3 * 5 * 0.1 * math.pi * 0.002**2 / 0.005, EXACT, lambda s: 1e3 * electrolyte(s), ".6f")]),
    Case("sink", "Library, Postprocessing", "Heat sink with six fins, 20 W", "studio/heat_sink.pmo",
         [Want("highest temperature (°C)", 113.8, "Elmer", lambda s: 20 + s.extremes("u")[1][0], ".2f"),
          Want("lowest temperature (°C)", 110.8, "Elmer", lambda s: 20 + min(s.extremes(f"u{k}")[0][0] for k in (1, 2, 3)), ".2f")],
         {"tol": 1e-3}, {"P": 20}),
    Case("busbar", "Tutorials, Library", "Busbar with titanium bolts, width 5 cm, 20 mV", "studio/busbar.pmo",
         [Want("highest temperature (K)", 330.5, "Elmer", lambda s: 293.15 + max(s.extremes(f"T{c}")[1][0] for c in "fbulmhs"), ".2f"),
          Want("mean temperature (K)", 322.8, "Elmer", lambda s: 293.15 + mean_of(s, "FBULMHS", "T"), ".2f"),
          Want("current (A)", None, "none given", lambda s: 2 * 0.01 * 7.407e5 * s.integral("on(S.east): pder(Vs,n)"), ".1f")],
         {"tol": 1e-2, "max_seconds": 900},
         remark="Half of the bar, drawn as seven parts. The current is infinite along the edges where the bolts meet the copper, so the error falls slowly."),
    *(Case(f"busbar{w}", "Tutorials", f"Busbar with titanium bolts, width {w} cm", "studio/busbar.pmo",
           [Want("mean temperature (K)", reference, "Elmer", lambda s: 293.15 + mean_of(s, "FBULMHS", "T"), ".2f")],
           {"tol": 1e-2, "max_seconds": 900}, {"width": w}, remark="The same model with another value of one parameter, which sets a dimension of the STEP files.")
      for w, reference in ((6, 318.5), (7, 315.3), (8, 312.8), (9, 310.9), (10, 309.2))),
    Case("library", "Library", "Busbar with holes, 20 mV between its ends", "studio/busbar_library.pmo",
         [Want("highest temperature (K)", None, "none given", lambda s: 293.15 + max(s.extremes(f"T{c}")[1][0] for c in "acfdb"), ".2f"),
          Want("current (A)", None, "none given", lambda s: 2 * 0.01 * 5.998e7 * s.integral("on(A.high): pder(Va,n)"), ".0f")],
         {"tol": 1e-2, "max_seconds": 900}, remark="Half of the bar, drawn as five parts. The inward edges limit the accuracy."),
    *(Case(f"loudspeaker{f}", "Library, Acoustics", f"Loudspeaker in a box, {f} Hz", "studio/loudspeaker.pmo",
           [Want("level in front minus level behind, 1 m (dB)", None, "more than 1 in the check of the source" if f == 800 else "none given", lambda s: front_to_back(s), ".2f"),
            Want("fall of the level from 1 m to 2 m (dB)", None, "3 to 9 in the check of the source, 6 far away", lambda s: per_doubling(s), ".2f")],
           {"tol": 1e-2, "max_seconds": 900}, {"f": f},
         remark="A quarter in four parts. The piston is level with the box; in the source it stands out by 1 cm. Outside the ball the pressure goes on as a sum of spherical waves.")
      for f in (300, 800)),
    Case("coil", "Library, Postprocessing", "Coil with an iron core", "studio/coil.pmo",
         [Want("magnetic energy (mJ)", 23.00, "Elmer, coarse net; 22.8 to 23.4 with finer ones", lambda s: 1e3 * coil_energy(s), ".2f")],
         {"tol": 1e-2, "max_seconds": 900}, remark="The outer boundary is 10 cm away, as in the library model."),
    Case("wrench", "Library, Tutorials", "Ring wrench with 150 N across its end", "studio/wrench.pmo",
         [Want("deflection of the end (mm)", 3.117, "Elmer; 3.19 from beam theory without the head", lambda s: -10 * float(s(x=15, y=0, z=0)["wh"]), ".3f")],
         {"tol": 1e-2, "max_seconds": 900}, remark="Half of the wrench, drawn as four parts. The largest stress is infinite in the corner between handle and head and is not compared."),
    Case("bath", "Tutorials, Electrochemistry", "Plate electrode in a bath, 3D", "studio/plate_bath.pmo",
         [Want("current to the wall at 1 V (mA)", None, "none given", lambda s: -2 * sum(s.integral(f"on({p}.north): pder(v{p.lower()},y)") for p in ("NRL", "NRH", "FRL", "FRH")), ".3f")],
         {"tol": 1e-2, "max_seconds": 900}, remark="Half of the bath, drawn as eleven boxes between the planes of the plate. The current density is infinite along the edges of the plate."),
    Case("cylinder", "Library, Tutorials", "Flow past a cylinder with an even inflow, Re 20", "studio/cylinder.pmo",
         [Want("length of the zone of back flow (diameters)", None, "none given", wake(5), ".3f")], {"tol": 1e-3, "max_seconds": 900}),
    Case("benchmark", "Check of the case above", "Flow past a cylinder, benchmark 2D-1 of Schäfer and Turek", "studio/benchmark.pmo",
         [Want("drag coefficient", 5.57953523384, "published value", drag, ".4f"),
          Want("length of the zone of back flow (diameters)", 0.847, "published range 0.842 to 0.852", wake(2), ".4f")], {"tol": 1e-3, "max_seconds": 900}),
    Case("barwave", "OpenCourant", "Elastic wave in a bar that hits a wall with 10 m/s", "studio/bar_wave.pmo",
         [Want("stress behind the wave (MPa)", math.sqrt(210e9 * 7850) * 10 / 1e6, EXACT, lambda s: -math.sqrt(210e9 * 7850) * 10 / 1e6 * s.extremes("pder(b,x)")[1][0], ".4f"),
          Want("speed of the free end after the reflection (m/s)", 10.0, EXACT, lambda s: 10 * s.extremes("pder(c,t)")[0][0], ".5f")], {"tol": 1e-8},
         remark=FRONTS),
    Case("barplastic", "OpenCourant", "Elastic-plastic bar with hardening", "studio/bar_hardening.pmo",
         [Want("stress behind the plastic wave / yield stress", 2.0, EXACT, lambda s: 1 + (-s.extremes("pder(p,x)")[1][0] - 1) / 4, ".6f"),
          Want("stress between the waves / yield stress", 1.0, EXACT, lambda s: -s.extremes("pder(b,x)")[1][0], ".6f")], {"tol": 1e-8}, remark=FRONTS),
    Case("barperfect", "OpenCourant", "Elastic-plastic bar without hardening", "studio/bar_perfect.pmo",
         [Want("stress behind the wave / yield stress", 1.0, EXACT, lambda s: -s.extremes("pder(b,x)")[1][0], ".6f"),
          Want("plastic work at the wall per second / (yield stress * area * speed)", 0.5, EXACT, lambda s: -s.extremes("pder(b,t)")[1][0] / 2, ".6f")],
         {"tol": 1e-8}, remark=FRONTS),
]  # fmt: skip


def loudness(solution):
    """Sound pressure level in dB around the loudspeaker for places in dm, also outside the ball of air.

    The pressure on the ball is written as a sum of spherical harmonics; each of them goes on as a spherical Hankel function.
    """
    from scipy.special import lpmv, spherical_jn, spherical_yn

    k, radius, top = float(solution.model.parameters["k"].value), 5.0, 24
    u, wu = np.polynomial.legendre.leggauss(60)
    v, wv = np.polynomial.legendre.leggauss(24)
    angle, wa = np.pi / 4 * (v + 1), np.pi * wv  # a quarter of the way round, four times
    uu, aa = np.meshgrid(u, angle, indexing="ij")
    flat = np.sqrt(1 - uu**2)
    r = radius * (1 - 1e-9)
    at = solution(x=r * flat * np.cos(aa), y=r * flat * np.sin(aa), z=r * uu)
    p = sum(np.nan_to_num(at[f"a{c}"]) + 1j * np.nan_to_num(at[f"b{c}"]) for c in "tsbl")
    hankel = lambda n, x: spherical_jn(n, x) - 1j * spherical_yn(n, x)  # noqa: E731
    parts = []
    for n in range(top):
        for m in range(0, n + 1, 2):
            shape = lpmv(m, n, uu) * np.cos(m * aa)
            size = (wu[:, None] * wa * shape**2).sum()
            parts.append((n, m, (wu[:, None] * wa * shape * p).sum() / size / hankel(n, k * radius)))

    def level(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        d = np.sqrt(x**2 + y**2 + z**2)
        found = sum(c * hankel(n, k * d) * lpmv(m, n, z / d) * np.cos(m * np.arctan2(y, x)) for n, m, c in parts)
        return 20 * np.log10(np.abs(found) / np.sqrt(2) / 2e-5)

    return level


def front_to_back(solution) -> float:
    level = loudness(solution)
    front, back = (level(np.zeros(1), np.full(1, 1e-9), np.full(1, z))[0] for z in (10.0, -10.0))
    return float(front - back)


def per_doubling(solution) -> float:
    """How much the median of the level falls between spheres with radii of 1 m and 2 m."""
    level = loudness(solution)
    u, a = np.meshgrid(np.linspace(-0.98, 0.98, 25), np.linspace(0.05, np.pi / 2 - 0.05, 12))
    flat = np.sqrt(1 - u**2)
    near, far = (np.median(level(d * flat * np.cos(a), d * flat * np.sin(a), d * u)) for d in (10.0, 20.0))
    return float(near - far)


def mean_of(solution, parts: str, name: str) -> float:
    from pdae_asymp.polynomial import measure

    volumes = [measure(solution.model.geometries[p].geometry) for p in parts]
    return sum(solution.integral(f"{name}{p.lower()}") for p in parts) / sum(volumes)


def charge(solution, name: str) -> float:
    """Charge / permittivity of the ball at h = e, radius 0.5 m; the distance of the foci from the middle is sqrt(3)/2 m."""
    c = math.sqrt(3) / 2
    slope = f"(sqrt(b - m)*pder({name},h) + sqrt(b^2 - 1)/(2*sqrt(b - m))*{name})/(b - m)"
    return 2 * math.pi * c * solution.integral(f"at(h=e): {slope}")


def scattering(solution, ka: float) -> float:
    from comsol_cases import scattered

    s, m = np.meshgrid(np.linspace(0.05, 1, 60), np.linspace(-1, 1, 61), indexing="ij")
    v = solution(s=s, m=m)
    exact = scattered(ka, s, m)
    return float(np.abs(v["a"] + 1j * v["b"] - exact).max() / np.abs(exact).max())


OPEN = [
    Open("NASTRAN-95", "Plate with two temperatures", "The same problem as the block between 300 and 400 K above.", "solved in another row"),
    Open("OpenCourant", "Elastic wave in a strip in plane strain", "The elastic wave above, with the modulus E/(1 - ν²).", "solved in another row"),
]
