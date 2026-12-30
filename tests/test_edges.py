"""Straight edges of bodies in 3D along which slopes are infinite, and the points in which such edges meet."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

from pdae_asymp import TaylorConfig, edges, parse_modelica_file, parse_modelica_source, solve
from pdae_asymp.jets import Jet
from pdae_asymp.polynomial import _crowded, _Regions

ROOT = Path(__file__).parents[1]
ELMER = ROOT / "docs/modules/ROOT/attachments/elmer"
sys.path.insert(0, str(ROOT / "benchmarks"))


@pytest.fixture(scope="module")
def problems() -> dict:
    from estimates import along_edges

    return along_edges()


def joined(problem) -> object:
    text = problem.text
    for n in "abc":
        text = text.replace(f'"{n}.step"', f'"angle_{n}.step"')
    return parse_modelica_source(text, base_dir=ELMER)


@pytest.fixture(scope="module")
def angle() -> _Regions:
    return _Regions(parse_modelica_file(ELMER / "angle3d.pmo"))


@pytest.mark.parametrize(
    ("name", "first"), [("value beside slope", 1 / 2), ("inward, value and slope", 1 / 3), ("inward, source", 2 / 3)]
)
def test_powers_follow_from_angles_and_conditions(problems, name: str, first: float) -> None:
    (edge,) = _Regions(joined(problems[f"edge:{name}"])).sharp_edges
    powers = [p for p, _ in edge.shapes]
    assert powers[0] == pytest.approx(first, abs=1e-12)
    assert all(abs(p - round(p)) > 1e-6 for p in powers)  # the others are polynomials


def test_two_materials_have_a_power_of_their_own(problems) -> None:
    (edge,) = _Regions(joined(problems["edge:two materials"])).sharp_edges
    p = edge.shapes[0][0]
    assert np.tan(p * np.pi / 4) * np.tan(p * np.pi / 2) == pytest.approx(10, rel=1e-6)


def test_cubes_without_an_inward_edge_have_no_such_functions() -> None:
    text = (ELMER / "angle3d.pmo").read_text(encoding="utf-8")
    others = [mark for k in "CD" for mark in (f"({k}", f" {k.lower()}(", f" {k} =")]
    keep = [line for line in text.splitlines() if not any(mark in line for mark in others)]
    text = "\n".join(line for line in keep if "pder(c" not in line and "pder(d" not in line and "x1): a" not in line)
    text = text.replace("boundary algorithm", "boundary algorithm\n on(A.x1): pder(a,n) := 0;")
    s = _Regions(parse_modelica_source(text, base_dir=ELMER))
    assert len(s.parts) == 2 and not s.sharp_edges


def test_functions_solve_the_equation_and_the_conditions_between_parts(angle: _Regions) -> None:
    angle.vertices = edges.meet(angle, angle.sharp_edges, 1.6)
    assert [d for d, _ in angle.vertices[0].shapes] == pytest.approx([0.4516515, 1.0936513, 1.4695221], abs=1e-6)
    every = edges.Edges(angle, angle.sharp_edges, angle.vertices, 7)
    x = np.random.default_rng(3).random((20, 3)) * 0.9 + 0.05
    jet = lambda name, *orders: Jet(name, orders, tuple(angle.symbols))  # noqa: E731
    sizes = np.abs(every.matrix(jet("a", 2, 0, 0), x)).max(axis=0) + 1e-300
    total = sum(every.matrix(jet("a", *o), x) for o in ((2, 0, 0), (0, 2, 0), (0, 0, 2)))
    assert np.max(np.abs(total) / sizes) < 1e-9
    step = 1e-5 * np.array([1.0, 0.0, 0.0])
    slopes = (every.matrix(jet("a", 0, 0, 0), x + step) - every.matrix(jet("a", 0, 0, 0), x - step)) / 2e-5
    assert np.allclose(slopes, every.matrix(jet("a", 1, 0, 0), x), rtol=1e-5, atol=1e-5)
    x[:, 0] = 1.0  # the face between the cubes a and c
    for o in ((0, 0, 0), (1, 0, 0)):
        here, there = every.matrix(jet("a", *o), x), every.matrix(jet("c", *o), x)
        of_edges = slice(len(every.columns), None)
        assert np.allclose(here[:, of_edges], there[:, of_edges], atol=1e-5)


def test_three_inward_edges_meet_like_in_fichera_s_corner() -> None:
    """A number known from the literature: 0.45417 for the outside of a cube whose faces are kept at zero."""
    s = _Regions(parse_modelica_file(ELMER.parent / "studio/plate_bath.pmo"))
    assert [len(e.sectors) for e in s.sharp_edges] == [3] * 5
    faces, at = [edges._faces(p) for p in s.parts], np.array([3.0, 0.5, -5.0])
    corner = edges._vertex(s.parts, faces, s.sharp_edges, at, 5.0, 1.4)
    assert [d for d, _ in corner.shapes][:2] == pytest.approx([0.4541737, 1.2308703], abs=1e-6)


def test_solution_with_an_infinite_slope(problems) -> None:
    from estimates import _quad

    p = problems["edge:value beside slope"]
    s = solve(joined(p), taylor=TaylorConfig(tol=1e-5))
    assert s.ok and s.raw.info["edges"] == 1
    x = np.random.default_rng(4).random((500, 3))
    x[::3, 2] = 1e-9  # on the face with the condition for the value, and next to the edge
    x[::5, 1] = 1 - 1e-9
    gap = np.abs(s(x=x[:, 0], y=x[:, 1], z=x[:, 2])["a"] - p.exact["a"](*x.T)).max() / np.abs(p.exact["a"](*x.T)).max()
    assert gap <= max(s.estimated_error, 1e-12) <= 1e-5
    flux = -0.25 * np.sin(2) * _quad(lambda v: np.sinh(2 * v**4) * v**-6 * 4 * v**3)
    assert s.integral("on(A.z0): pder(a, n)") == pytest.approx(flux, rel=1e-4)
    at = {"x": 0.3, "y": 0.8, "z": 0.2}
    formula = s.raw.to_sympy()["a"]
    assert float(formula.subs({q: at[str(q)] for q in formula.free_symbols})) == pytest.approx(float(s(**at)["a"]), rel=1e-10)


def test_polynomials_alone_do_not_promise_too_much(monkeypatch) -> None:
    """Between a good and a poor conductor r^0.99 is nearly smooth, but polynomials approach it as slowly as other powers."""
    import estimates

    monkeypatch.setattr(estimates, "MATERIAL", 100.0)
    p = estimates.along_edges()["edge:two materials"]
    s = solve(joined(p), taylor=TaylorConfig(tol=1e-3))
    x = np.random.default_rng(6).random((400, 3))
    x[::4, :2] = 1.0  # on the edge
    gaps, size = [], 0.0
    for name, start in estimates.CUBES.items():
        at = x + start if name == "a" else np.where(np.arange(len(x))[:, None] % 4 == 0, x, x + start)
        exact = p.exact[name](*at.T)
        gaps.append(np.abs(s(x=at[:, 0], y=at[:, 1], z=at[:, 2])[name] - exact).max())
        size = max(size, np.abs(exact).max())
    assert s.ok and s.estimated_error > 1.2 * max(gaps) / size


def test_joined_cubes_whose_edges_meet_in_a_point() -> None:
    """Finite volumes with 20, 40 and 64 cells per side give 1.95753, 1.95682 and 1.95657, and 1.95629 in the limit."""
    s = solve(parse_modelica_file(ELMER / "angle3d.pmo"), taylor=TaylorConfig(tol=1e-3))
    assert s.ok
    assert s.extremes("a")[1][0] == pytest.approx(1.95626, abs=2e-3 * 0.5)


def test_points_next_to_edges() -> None:
    x, w = _crowded(36)
    r = 0.5 * (x + 1)
    assert w @ r**-0.5 == pytest.approx(4, rel=1e-9)
    assert w @ x**20 == pytest.approx(2 / 21, rel=1e-9)
