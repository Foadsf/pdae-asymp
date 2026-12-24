"""Bodies made of joined parts: pieces of one plane, round faces, conductivities that differ, weak cooling."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from pdae_asymp import TaylorConfig, energy, parse_modelica_file, parse_modelica_source, solve
from pdae_asymp.jets import Jet
from pdae_asymp.polynomial import _Ansatz, _by_energy, _inside_points, _JointAnsatz, _patch_quadrature, _Regions, _Setup
from pdae_asymp.polynomial import _volume_quadrature, measure
from pdae_asymp.results import relative_change
from pdae_asymp.watch import watching

STUDIO = Path(__file__).parents[1] / "docs/modules/ROOT/attachments/studio"
ELMER = STUDIO.parent / "elmer"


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


def test_a_dimension_of_a_step_file_follows_a_parameter() -> None:
    bar = parse_modelica_file(STUDIO / "busbar.pmo", param_overrides={"width": 8}).geometries
    assert measure(bar["F"].geometry) == pytest.approx(0.5 * (9 * 4 - np.pi * 0.36), rel=1e-7)
    assert measure(bar["B"].geometry) == pytest.approx(4 * np.pi / 4 * 0.75, rel=1e-7)
    assert bar["M"].geometry.bbox["y"] == pytest.approx((2 - 0.6, 2 + 0.6))


def test_a_ball_cut_by_planes() -> None:
    """Its largest y lies on the edge between the ball and the plane x = 1, between the points that are sampled."""
    part = parse_modelica_file(STUDIO / "loudspeaker.pmo").geometries["S"].geometry
    assert part.bbox["y"][1] == pytest.approx(np.sqrt(24), rel=1e-9)
    assert measure(part) == pytest.approx(41.9584638834, rel=1e-8)
    x, w = _volume_quadrature(part, 10)
    left = w @ (5 * x[:, 0] ** 4 * x[:, 1] ** 4)  # the derivative of x^5 y^4 with respect to x
    faces = [_patch_quadrature(part, p, 10) for p in part.patches]
    assert sum(w @ (y[:, 0] ** 5 * y[:, 1] ** 4 * n[:, 0]) for y, n, w in faces) == pytest.approx(left, rel=1e-6)


@pytest.mark.parametrize("name", ["T", "S", "B", "L"])
def test_high_powers_in_parts_of_a_ball(name: str) -> None:
    """On a short strip next to an arc the ends of the lines move far; such strips used to get too few points."""
    model = parse_modelica_file(STUDIO / "loudspeaker.pmo")
    part, order = model.geometries[name].geometry, 24
    middle, half = np.array([[(hi + lo) / 2, (hi - lo) / 2] for lo, hi in part.bbox.values()]).T
    legendre = np.polynomial.legendre
    slope = np.vstack([legendre.legder(np.eye(order + 1), axis=0), np.zeros(order + 1)])

    def factors(x: np.ndarray, powers: tuple[int, ...], axis: int | None = None) -> np.ndarray:
        """Product of three Legendre polynomials, or its derivative in one direction."""
        tables = [legendre.legvander(v, order) for v in ((x - middle) / half).T]
        if axis is not None:
            tables[axis] = tables[axis] @ slope / half[axis]
        return np.column_stack([np.prod([tables[(j + k) % 3][:, p] for j, p in enumerate(powers)], axis=0) for k in range(3)])

    x, w = _volume_quadrature(part, 13)
    faces = [_patch_quadrature(part, p, 30) for p in part.patches]
    for powers in ((4, 8, 12), (0, 1, 23), (11, 13, 0)):
        for axis in range(3):
            inside = factors(x, powers, axis)
            found = sum((w * n[:, axis]) @ factors(y, powers) for y, n, w in faces)
            assert np.abs(found - w @ inside).max() < 3e-6 * (w @ np.abs(inside)).max()


def test_functions_of_a_part_that_fills_little_of_its_box() -> None:
    """Some polynomials are 1e-8 of the largest there. Mean squares of products hid them: 12 % error instead of 1e-8."""
    s = _Regions(parse_modelica_file(STUDIO / "loudspeaker.pmo"))
    part, degree = s.parts[3], 12
    a = energy._InLegendre(_JointAnsatz(s, degree).parts[3])
    x, w = _volume_quadrature(part.geometry, degree + 2)
    name = part.fields[0]
    values = a.jet_matrix(Jet(name, (0, 0, 0), s.space.field_axes(name)), x)[:, a.members(name)] @ energy.orthonormal(part, a)
    assert np.abs((values * w[:, None]).T @ values / w.sum() - np.eye(values.shape[1])).max() < 1e-6


def test_faces_of_a_slender_box_are_exact() -> None:
    """A tolerance with the square of the size moved flat edges of a bar with a length of 200 by 4e-5."""
    bar = parse_modelica_source(
        """model B domain geometry H = transclude("actuator_hot.step", coords=(x, y, z)); field Real u(H);
        equation pder(u,x,2) + pder(u,y,2) + pder(u,z,2) = 0; boundary equation on(H.root): u = 0; on(H.free): pder(u,n) = 0;
        on(H.tip): pder(u,n) = 1; end B;""",
        base_dir=ELMER,
    ).geometries["H"].geometry
    assert sum(measure(bar, name) for name in ("root", "tip", "free")) == pytest.approx(1608, rel=1e-10)


def test_a_face_far_from_the_origin_of_its_plane() -> None:
    """The cut through this pipe is a face at z = 0 to 3 in a plane that the file places at z = -20."""
    pipe = parse_modelica_file(ELMER / "curved_pipe.pmo").geometries["I"].geometry
    areas = {"middle": 6, "wall": 3 * np.pi, "start": np.pi / 2, "stop": np.pi / 2}
    assert {k: measure(pipe, k) for k in areas} == pytest.approx(areas, rel=1e-10)


def test_a_load_does_not_couple_backwards() -> None:
    """The temperature on a free face loads the body there, but it has a condition of its own and can be found first."""
    text = """model L domain geometry A = transclude("angle_a.step", coords=(x, y, z));
    domain geometry B = transclude("angle_b.step", coords=(x, y, z));
    field Real a(A), b(B), p(A), q(B);
    equation pder(a,x,2) + pder(a,y,2) + pder(a,z,2) = 0; pder(b,x,2) + pder(b,y,2) + pder(b,z,2) = 0;
    pder(p,x,2) + pder(p,y,2) + pder(p,z,2) = 0; pder(q,x,2) + pder(q,y,2) + pder(q,z,2) = 0;
    boundary equation on(A.y1): a = b; on(A.y1): pder(a,n) = pder(b,n); on(A.y1): p = q; on(A.y1): pder(p,n) = pder(q,n);
    on(A.y0): a = 1; on(B.y1): b = 0; on(A.y0): p = 0; on(B.y1): pder(b,n) = 0; on(B.y1): pder(q,n) = b^2;
    on(A.x0): pder(a,n) = 0; on(A.x0): pder(p,n) = a^2; on(B.x0): pder(b,n) = 0; on(B.x0): pder(q,n) = b^2; end L;"""
    found = [b.fields for b in _Regions(parse_modelica_source(text, base_dir=ELMER)).blocks]
    assert found == [{"a", "b"}, {"p", "q"}]


def test_a_cut_does_not_change_how_errors_are_measured(busbar: _Regions) -> None:
    """The potential is small in the lower bar and 20 mV in the bolt: one quantity, so one size."""
    assert busbar.same["Vf"] == {"Vf", "Vb", "Vu", "Vl", "Vm", "Vh", "Vs"}
    assert not busbar.same["Tf"] & busbar.same["Vf"]
    old, new = {"Vf": np.array([0.0]), "Vs": np.array([1.0])}, {"Vf": np.array([1e-3]), "Vs": np.array([1.0])}
    assert relative_change(old, new)["Vf"] == 1
    assert relative_change(old, new, busbar.same)["Vf"] == pytest.approx(1e-3)


def test_a_load_that_follows_a_curved_law() -> None:
    """The equation used to be cut off at twice the degree, which spoils a load of 1/(1.1 - a)^2: 1.3e-3 instead of 1e-4."""
    text = """model L domain geometry Q = transclude("square.step", coords=(x, y)); field Real a(Q), b(Q);
    equation pder(a,x,2) + pder(a,y,2) = 0; pder(b,x,2) + pder(b,y,2) = 1/(1.1 - a)^2;
    boundary equation on(Q.west): a = 0; on(Q.east): a = 1; on(Q.north): pder(a,n) = 0; on(Q.south): pder(a,n) = 0;
    on(Q.west): b = -log(1.1); on(Q.east): b = -log(0.1); on(Q.north): pder(b,n) = 0; on(Q.south): pder(b,n) = 0; end L;"""
    s = _Setup(parse_modelica_source(text, base_dir=STUDIO.parent / "comsol"))
    a, x = _Ansatz(s, 12), np.column_stack([np.linspace(0, 1, 21), np.full(21, 0.3)])
    c = np.zeros(a.n)
    for block in s.blocks:
        c = c + energy.balance(s, a, block, c)
    found = a.jet_matrix(Jet("b", (0, 0), s.space.field_axes("b")), x) @ c
    assert np.abs(found + np.log(1.1 - x[:, 0])).max() < 2e-4


def test_the_energy_of_joined_parts_needs_little_memory() -> None:
    """One full matrix per condition took gigabytes; every condition couples two parts at most."""
    s = _Regions(parse_modelica_file(STUDIO / "loudspeaker.pmo"))
    a = _JointAnsatz(s, 5)
    energy.system(s, a, s.blocks[0], np.zeros(a.n))  # prepares the formulas
    tracemalloc.start()
    try:
        assert energy.system(s, a, s.blocks[0], np.zeros(a.n)) is not None
        assert tracemalloc.get_traced_memory()[1] < 200e6
    finally:
        tracemalloc.stop()


def test_waves_that_leave_have_a_stationary_energy() -> None:
    """Real and imaginary part need factors of opposite sign, and sides with one special corner exact integrals."""
    text = """model W domain geometry Q = transclude("square.step", coords=(x, y)); field Real a(Q), b(Q);
    equation pder(a,x,2) + pder(a,y,2) + 9*a = 0; pder(b,x,2) + pder(b,y,2) + 9*b = 0;
    boundary equation on(Q.west): pder(a,n) = -cos(pi*y); on(Q.west): pder(b,n) = 0;
    on(Q.east): pder(a,n) = 3*b; on(Q.east): pder(b,n) = -3*a;
    on(Q.north): pder(a,n) = 0; on(Q.north): pder(b,n) = 0; on(Q.south): pder(a,n) = 0; on(Q.south): pder(b,n) = 0; end W;"""
    s = _Setup(parse_modelica_source(text, base_dir=STUDIO.parent / "comsol"))
    s.probes = {f: _inside_points(s, 200) for f in s.fields}
    found = _by_energy(s, TaylorConfig(tol=1e-8), time.monotonic() + 100)
    assert found and found[0] < 1e-7 and not s.minimum
    g = np.sqrt(np.pi**2 - 9)
    one, two = np.linalg.solve([[-g, g], [(3j - g) * np.exp(-g), (3j + g) * np.exp(g)]], [1, 0])
    exact = (one * np.exp(-0.3 * g) + two * np.exp(0.3 * g)) * np.cos(0.4 * np.pi)
    values = found[1].evaluate({"x": np.array([0.3]), "y": np.array([0.4])})
    assert values["a"][0] + 1j * values["b"][0] == pytest.approx(exact, abs=1e-7)
