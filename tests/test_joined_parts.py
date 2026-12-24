"""Bodies made of joined parts: pieces of one plane, round faces, conductivities that differ, weak cooling."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from pdae_asymp import TaylorConfig, energy, parse_modelica_file, solve
from pdae_asymp.jets import Jet
from pdae_asymp.polynomial import _by_energy, _inside_points, _JointAnsatz, _patch_quadrature, _Regions, _volume_quadrature
from pdae_asymp.polynomial import measure
from pdae_asymp.watch import watching

STUDIO = Path(__file__).parents[1] / "docs/modules/ROOT/attachments/studio"


@pytest.fixture(scope="module")
def busbar() -> _Regions:
    return _Regions(parse_modelica_file(STUDIO / "busbar.pmo"))


def test_pieces_of_one_plane_are_told_apart_by_their_edges() -> None:
    """The top of the base has three feet and four strips between them; each used to count as the whole top."""
    base = parse_modelica_file(STUDIO / "heat_sink.pmo").geometries["B"].geometry
    top = {name: measure(base, name) for name in ("top", "foot1", "foot2", "foot3", "bottom")}
    assert top == pytest.approx({"top": 2.7, "foot1": 0.3, "foot2": 0.3, "foot3": 0.3, "bottom": 3.6}, rel=1e-8)
    x = _patch_quadrature(base, base.resolve_selector("foot2")[0], 8)[0]
    assert 0.825 < x[:, 0].min() and x[:, 0].max() < 0.975


def test_weak_cooling_decides_the_temperature() -> None:
    """Least squares misses the convection by a third and settles on 59.7 K; Elmer has 45.4 to 46.9 K at 10 W."""
    s = solve(parse_modelica_file(STUDIO / "heat_sink.pmo"), taylor=TaylorConfig(tol=1e-3))
    assert s.ok and s.raw.info["principle"].startswith("stationary energy")
    assert s.extremes("u")[1][0] == pytest.approx(46.90, abs=0.05)
    assert min(s.extremes(f"u{k}")[0][0] for k in (1, 2, 3)) == pytest.approx(45.41, abs=0.05)


def test_a_round_part_that_is_not_the_first(busbar: _Regions) -> None:
    """The range of a coordinate in an earlier part once took the place of the coordinate itself."""
    bend, upright = busbar.parts[1].geometry, busbar.parts[2].geometry
    assert bend.bbox == {"x": (9.0, 10.0), "y": (0.0, 2.5), "z": (0.0, 1.0)}
    assert measure(bend) == pytest.approx(2.5 * np.pi / 4 * 0.75, rel=1e-8)
    assert measure(upright) == pytest.approx(0.5 * (2.5 * 9 - np.pi * 0.18), rel=1e-7)  # the hole starts on a side


def test_products_of_polynomials_in_bodies(busbar: _Regions) -> None:
    for body in (busbar.parts[k].geometry for k in (0, 2, 3)):
        x, w = _volume_quadrature(body, 7)
        y, v = _volume_quadrature(body, 16)
        assert w @ x[:, 0] ** 6 == pytest.approx(v @ y[:, 0] ** 6, rel=1e-6)
        assert w @ (x[:, 1] ** 6 * x[:, 2] ** 6) == pytest.approx(v @ (y[:, 1] ** 6 * y[:, 2] ** 6), rel=1e-6)


def test_potential_before_heat(busbar: _Regions) -> None:
    assert [{f[0] for f in b.fields} for b in busbar.blocks] == [{"V"}, {"T"}]
    assert [len(b.interior) for b in busbar.blocks] == [7, 7]


def test_equations_divided_by_their_conductivity_have_one_energy(busbar: _Regions) -> None:
    """The model says that the Laplacian of the potential is zero in copper and in titanium alike."""
    with watching(TaylorConfig()):
        a = _JointAnsatz(busbar, 5)
        c = energy.balance(busbar, a, busbar.blocks[0], np.zeros(a.n))
    assert c is not None
    flow = []
    for part, name, face, sigma in ((6, "Vs", "east", 7.407e5), (4, "Vm", "low", 7.407e5), (1, "Vb", "high", 5.998e7)):
        geometry = busbar.parts[part].geometry
        x, n, w = _patch_quadrature(geometry, geometry.resolve_selector(face)[0], 14)
        slopes = [a.jet_matrix(j, x) @ c for j in _gradient(busbar, name)]
        flow.append(sigma * 0.02 * float(w @ sum(n[:, k] * slopes[k] for k in range(3))))
    assert 162.5 < flow[0] < 166  # a stationary energy gives too much current, 162.8 A in the limit
    assert flow == pytest.approx([flow[0], -flow[0], flow[0]], rel=0.03)


def _gradient(s: _Regions, name: str) -> list:
    return [Jet(name, tuple(int(k == j) for j in range(3)), s.space.field_axes(name)) for k in range(3)]


def test_elastic_parts_with_a_round_side() -> None:
    """The accuracy of the round faces once passed for a sign that the parts need other factors, and none were found."""
    s = _Regions(parse_modelica_file(STUDIO / "wrench.pmo"))
    with watching(TaylorConfig()):
        a = _JointAnsatz(s, 4)
        c = energy.balance(s, a, s.blocks[0], np.zeros(a.n))
    assert c is not None
    end = a.jet_matrix(Jet("wh", (0, 0, 0), s.space.field_axes("wh")), np.array([[15.0, 0.0, 0.0]])) @ c
    assert -3.117 < 10 * end[0] < -2.95  # in mm; an energy with few functions is too stiff


def test_parts_with_unequal_powers() -> None:
    """Where the least squares have given one coordinate fewer powers, the energy needs all of them back."""
    s = _Regions(parse_modelica_file(STUDIO / "heat_sink.pmo"))
    for p in s.parts:
        p.cost = np.array([1.0, 1.0, 2.0])
    s.probes = {f: _inside_points(p, 50) for p in s.parts for f in p.fields}
    with watching(TaylorConfig()):
        found = _by_energy(s, TaylorConfig(tol=0.5), time.monotonic() + 60)
    assert found is not None and all(p.cost[2] == 2 for p in s.parts)


def test_derivatives_at_points_of_a_part() -> None:
    """This once failed for every model with several parts."""
    s = solve(parse_modelica_file(STUDIO / "bar_wave.pmo"), taylor=TaylorConfig(tol=1e-8))
    assert s.evaluate("pder(b,x)", x=0.2, t=0.6) == pytest.approx(-1, abs=1e-9)
    assert s.evaluate("pder(c,t)", x=0.98, t=1.2) == pytest.approx(1, abs=1e-9)
    assert np.isnan(s.evaluate("pder(b,x)", x=0.9, t=0.2))  # not a point of this part
