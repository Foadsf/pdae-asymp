"""Bending of plates: the energy of equations of fourth order, plates that share an edge, and forces in free corners."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import sympy as sp

from pdae_asymp import TaylorConfig, energy, parse_modelica_source, solve
from pdae_asymp import polynomial as P

sys.path.insert(0, str(Path(__file__).parents[1] / "docs/tools"))

NU = 0.3


def biharmonic(f: str, load: str = "0", x: str = "x", y: str = "y") -> str:
    return f"pder({f},{x},4) + 2*pder({f},{x},2,{y},2) + pder({f},{y},4) = {load}; "


def edge(at: str, kind: str, across: str, f: str = "w", nu: float = NU, axes: str = "xy") -> str:
    """A clamped, simply supported or free edge; `at` names it."""
    along = axes.replace(across, "")
    moment = f"{at}: pder({f},{across},2) + {nu}*pder({f},{along},2) = 0; "
    shear = f"{at}: pder({f},{across},3) + {2 - nu}*pder({f},{across},1,{along},2) = 0; "
    held = f"{at}: {f} = 0; "
    return {"clamped": held + f"{at}: pder({f},{across}) = 0; ", "supported": held + moment, "free": moment + shear}[kind]


def square(left: str, right: str, low: str, top: str, load: str = "1", more: str = "", extra: str = "") -> str:
    sides = (("at(x=0)", left, "x"), ("at(x=1)", right, "x"), ("at(y=0)", low, "y"), ("at(y=1)", top, "y"))
    return f"""model Plate {extra} domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real w(x,y);
    equation {biharmonic("w", load)} boundary equation {"".join(edge(*s) for s in sides)} {more} end Plate;"""


def two_free_sides(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Levy's solution for an evenly loaded unit square that is supported at x = 0 and 1 and free at y = 0 and 1."""
    total, away = np.zeros(np.broadcast(x, y).shape), np.abs(np.asarray(y) - 0.5)
    for m in range(1, 400, 2):
        k = m * np.pi
        # Both hyperbolic functions are divided by exp(k / 2).
        (c, s), (cosh, sinh) = (
            [0.5 * (np.exp(k * (v - 0.5)) + sign * np.exp(-k * (v + 0.5))) for sign in (1, -1)] for v in (0.5, away)
        )
        moment = [(1 - NU) * c, 2 * c + (1 - NU) * 0.5 * k * s]
        shear = [-(1 - NU) * s, (1 + NU) * s - (1 - NU) * 0.5 * k * c]
        a, b = np.linalg.solve([moment, shear], [NU, 0.0])
        total += 4 / (m * np.pi * k**4) * (1 + a * cosh + b * k * away * sinh) * np.sin(k * np.asarray(x))
    return total


def by_energy(text: str, degree: int, **at) -> dict[str, np.ndarray]:
    """Ritz's method alone, with one degree."""
    s = P._Setup(parse_modelica_source(text))
    s.minimum = True  # until a direction is found in which the energy falls
    a = P._Ansatz(s, degree)
    c = energy.balance(s, a, P._Block(set(s.fields), s.interior, s.conditions), np.zeros(a.n))
    assert c is not None and s.minimum
    return P._Fit(a, P.Laurent(s, 0), c, np.zeros(0), 0.0, 0.0, a.n, 0, 1, "energy").evaluate(at)


FOLD = """model Fold parameter Real b = 0.6; domain Real s(start=0, end=1); domain Real z(start=0, end=b);
    field Real {0}(s,z); field Real {1}(s,z);
    equation """ + "".join(biharmonic(f, x="s", y="z") for f in ("{0}", "{1}")) + " boundary equation "  # fmt: skip


def fold(nu: float, stiffness: float = 1.0) -> str:
    """Two leaves that meet at 90 degrees, one held, the other moved across its plane by 1."""
    free = "".join(edge(f"at(z={z})", "free", "z", f, nu, "sz") for z in ("0", "b") for f in ("w1", "w2"))
    return (FOLD.format("w1", "w2") + "w1(0,z) = 0; at(s=0): pder(w1,s) = 0; w2(0,z) = 1; at(s=0): pder(w2,s) = 0; "
        "w1(1,z) = 0; w2(1,z) = 0; at(s=1): pder(w1,s) = pder(w2,s); "
        f"at(s=1): pder(w1,s,2) + {nu}*pder(w1,z,2) "
        f"+ {stiffness}*(pder(w2,s,2) + {nu}*pder(w2,z,2)) = 0; {free} end Fold;")  # fmt: skip


def test_plates_that_meet_at_a_fold() -> None:
    """The first leaf was computed alone, with one condition at the fold where a plate needs two, and stayed flat."""
    s = P._Setup(parse_modelica_source(fold(NU)))
    assert [b.fields for b in s.blocks] == [{"w1", "w2"}]
    here = dict(s=np.array([0.5, 0.5, 0.8, 0.9]), z=np.array([0.3, 0.0, 0.0, 0.6]))
    found = solve(parse_modelica_source(fold(NU)), taylor=TaylorConfig(tol=1e-3))
    assert found.status == "converged"
    free = "".join(edge(f"at(z={z})", "free", "z", f, NU, "sz") for z in ("0", "b") for f in ("sum", "gap"))
    apart = (FOLD.format("sum", "gap") + "sum(0,z) = 1; gap(0,z) = 1; at(s=0): pder(sum,s) = 0; at(s=0): pder(gap,s) = 0; "
        f"sum(1,z) = 0; gap(1,z) = 0; at(s=1): pder(gap,s) = 0; at(s=1): pder(sum,s,2) "
        f"+ {NU}*pder(sum,z,2) = 0; {free} end Fold;")  # fmt: skip
    other = solve(parse_modelica_source(apart), taylor=TaylorConfig(tol=1e-3))(**here)
    values = found(**here)
    assert values["w1"] == pytest.approx((other["sum"] - other["gap"]) / 2, abs=1e-3)
    assert values["w2"] == pytest.approx((other["sum"] + other["gap"]) / 2, abs=1e-3)
    assert values["w1"][0] == pytest.approx(0.09317, abs=1e-4)


def test_leaves_of_unequal_stiffness_bend_like_beams() -> None:
    """Without Poisson's ratio both are beams: w1 = a (s^3 - s^2) and w2 = 1 - 3 s^2 + 2 s^3 + a (s^3 - s^2), a = -5/4."""
    s = np.array([0.2, 0.5, 0.8, 0.9])
    values = by_energy(fold(0.0, 5.0), 12, s=s, z=np.array([0.0, 0.3, 0.6, 0.1]))
    turned = -1.25 * (s**3 - s**2)
    assert values["w1"] == pytest.approx(turned, abs=1e-9)
    assert values["w2"] == pytest.approx(1 - 3 * s**2 + 2 * s**3 + turned, abs=1e-9)


def test_free_edges_against_levy() -> None:
    x, y = np.array([0.5, 0.5, 0.25]), np.array([0.5, 1.0, 0.75])
    text = square("supported", "supported", "free", "free")
    assert by_energy(text, 24, x=x, y=y)["w"] == pytest.approx(two_free_sides(x, y), rel=2e-7)
    found = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-4))
    assert found.status == "converged"
    assert found(x=x, y=y)["w"] == pytest.approx(two_free_sides(x, y), rel=1e-4)


def test_a_clamped_plate_has_no_admissible_function_of_a_low_degree() -> None:
    text = square(*["clamped"] * 4)
    with pytest.raises(energy.DegreeTooLow):
        by_energy(text, 6, x=np.array([0.5]), y=np.array([0.5]))
    assert by_energy(text, 18, x=np.array([0.5]), y=np.array([0.5]))["w"][0] == pytest.approx(0.0012653191, rel=1e-4)


def bell(kinds: str, k: int) -> tuple[str, object]:
    """A plate bent to 1/(1 + k (x - 0.3)^2 + 2 k y^2/3), whose load has a pole near the plate, and this deflection.

    The letters say how x = 0, x = 1, y = 0 and y = 1 are held: clamped, supported or free.
    """
    x, y = sp.symbols("x y")
    w = 1 / (1 + k * (x - sp.Rational(3, 10)) ** 2 + sp.Rational(2 * k, 3) * y**2)
    said = lambda e: str(e).replace("**", "^")  # noqa: E731
    given = ""
    for (a, b, at), kind in zip(((x, y, 0), (x, y, 1), (y, x, 0), (y, x, 1)), kinds):
        value, slope = ("w", w), (f"pder(w,{a})", w.diff(a))
        moment = (f"pder(w,{a},2) + {NU}*pder(w,{b},2)", w.diff(a, 2) + NU * w.diff(b, 2))
        shear = (f"pder(w,{a},3) + {2 - NU}*pder(w,{a},1,{b},2)", w.diff(a, 3) + (2 - NU) * w.diff(a, b, 2))
        for text, e in {"c": (value, slope), "s": (value, moment), "f": (moment, shear)}[kind]:
            given += f"at({a}={at}): {text} = {said(e.subs(a, at))}; "
    load = said(w.diff(x, 4) + 2 * w.diff(x, 2, y, 2) + w.diff(y, 4))
    return f"""model Bell domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real w(x,y);
    equation {biharmonic("w", load)} boundary equation {given} end Bell;""", sp.lambdify((x, y), w, "numpy")


GRID = [v.ravel() for v in np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 41))]


def test_the_energy_uses_the_whole_load() -> None:
    """Its Taylor series, cut at the degree, was wrong by several times the load, and the error stayed near 1e-2."""
    text, exact = bell("scsc", 3)
    errors = [np.abs(by_energy(text, n, x=GRID[0], y=GRID[1])["w"] - exact(*GRID)).max() for n in (10, 14, 18)]
    assert errors[0] < 1e-3 and errors[1] < 5e-5 and errors[2] < 2e-6


def test_no_force_is_made_up_in_a_corner_that_is_held() -> None:
    """The free corners are the only places where a force might do work here, but nothing can move there."""
    text, exact = bell("cccc", 5)
    assert np.abs(by_energy(text, 18, x=GRID[0], y=GRID[1])["w"] - exact(*GRID)).max() < 5e-5


@pytest.mark.parametrize(("kinds", "k"), [("scsc", 3), ("cccc", 5), ("cfsc", 3)])
def test_the_error_of_a_plate_with_an_uneven_load(kinds: str, k: int) -> None:
    text, exact = bell(kinds, k)
    found = solve(parse_modelica_source(text), "polynomial", taylor=TaylorConfig(tol=1e-2))
    error = np.abs(found(x=GRID[0], y=GRID[1])["w"] - exact(*GRID)).max()
    assert found.status == "converged" and error < found.estimated_error and error < 1e-3


def test_a_force_in_a_free_corner() -> None:
    """Held in three corners and pulled in the fourth, a square twists to w = x y."""
    corners = "w(0,0) = 0; w(1,0) = 0; w(0,1) = 0; at(x=1, y=1): pder(w,x,1,y,1) = 1;"
    x, y = np.array([0.5, 1.0, 0.25]), np.array([0.5, 1.0, 0.75])
    assert by_energy(square(*["free"] * 4, load="0", more=corners), 9, x=x, y=y)["w"] == pytest.approx(x * y, abs=1e-9)


def test_no_force_acts_where_two_free_edges_meet(tmp_path) -> None:
    """A plate made of two parts. No condition says that no force acts at the ends of the joint, and the fit was off by 3e-4
    with an estimated error of 6e-5; the energy knows better."""
    from coordinate_cases import flat_part

    text, sides = "model Joined ", ""
    for name, f, start, held in (("A", "u", 0.0, "left"), ("B", "v", 0.5, "right")):
        corners = {"a": (start, 0), "b": (start + 0.5, 0), "c": (start + 0.5, 1), "d": (start, 1)}
        part = flat_part(corners, [("low", "a", "b"), ("right", "b", "c"), ("top", "c", "d"), ("left", "d", "a")])
        (tmp_path / f"{name}.step").write_text(part)
        text += f'geometry {name} = transclude("{name}.step", coords=(x, y)); '
        sides += edge(f"on({name}.{held})", "supported", "x", f)
        sides += edge(f"on({name}.low)", "free", "y", f) + edge(f"on({name}.top)", "free", "y", f)
    joint = "".join(
        f"on(A.right): {one.format('u')} = {one.format('v')}; "
        for one in ("{0}", "pder({0},x)", "pder({0},x,2) + 0.3*pder({0},y,2)", "pder({0},x,3) + 1.7*pder({0},x,1,y,2)")
    )
    text += f"field Real u(A); field Real v(B); equation {biharmonic('u', '1')}{biharmonic('v', '1')}"
    model = parse_modelica_source(f"{text} boundary equation {sides}{joint} end Joined;", base_dir=tmp_path)
    found = solve(model, taylor=TaylorConfig(tol=1e-4))
    x, y = np.array([0.1, 0.25, 0.4, 0.5]), np.array([0.0, 0.5, 1.0, 1.0])
    error = np.abs(found(x=x, y=y)["u"] - two_free_sides(x, y)).max() / two_free_sides(0.5, 1.0)
    assert found.status == "converged" and error < found.estimated_error


def test_frequency_of_a_cantilever_plate() -> None:
    """3.4711 for a square with Poisson's ratio 0.3."""
    text = square("clamped", "free", "free", "free", load="k*w", extra="eigenvalue Real k;")
    s = P._Setup(parse_modelica_source(text))
    values = energy.modes(s, P._Ansatz(s, 13))[0]
    assert np.sqrt(values[0]) == pytest.approx(3.471, abs=2e-3)


def test_rounding_leaves_the_lowest_frequency_alone() -> None:
    """The highest eigenvalue of this degree is 1e10 times the lowest, which was off by 4e-7."""
    text = """model Beam eigenvalue Real k; domain Real x(start=0, end=1); field Real w(x); equation pder(w,x,4) = k*w;
    boundary equation w(0) = 0; pder(w,x)(0) = 0; pder(w,x,2)(1) = 0; pder(w,x,3)(1) = 0; end Beam;"""
    s = P._Setup(parse_modelica_source(text))
    assert energy.modes(s, P._Ansatz(s, 28))[0][0] == pytest.approx(1.875104068711961**4, rel=1e-9)


def test_a_velocity_shared_at_the_start_needs_the_other_wave_first() -> None:
    """u_tt = u_xx needs a value and a velocity at the start. The velocity is that of v."""
    text = """model Waves domain Real x(start=0, end=1); domain Real t(start=0, end=0.5); field Real u(x,t); field Real v(x,t);
    equation pder(u,t,2) = pder(u,x,2); pder(v,t,2) = pder(v,x,2);
    boundary equation u(0,t) = 0; u(1,t) = 0; v(0,t) = 0; v(1,t) = 0;
      u(x,0) = 0; at(t=0): pder(u,t) = pder(v,t); v(x,0) = 0; at(t=0): pder(v,t) = pi*sin(pi*x); end Waves;"""
    s = P._Setup(parse_modelica_source(text))
    assert [b.fields for b in s.blocks] == [{"v"}, {"u"}]
    found = solve(parse_modelica_source(text), taylor=TaylorConfig(tol=1e-5))(x=0.3, t=0.4)
    assert found["u"] == pytest.approx(np.sin(0.3 * np.pi) * np.sin(0.4 * np.pi), abs=1e-5)
