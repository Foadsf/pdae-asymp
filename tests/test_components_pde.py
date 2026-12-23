"""Components with partial differential equations: each part has its own coordinate."""

# ruff: noqa: E501 - the models are kept compact

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from pdae_asymp import GeometryError, parse_modelica_file, parse_modelica_source, solve
from pdae_asymp.coordinates import share_coordinates
from pdae_asymp.geometry import load_step_geometry
from pdae_asymp.report import plot, text

PARTS = """
connector Surface Real T; flow Real q; end Surface;
model Layer parameter Real L, k; parameter Real c = 1; domain Real x(start = 0, end = L); field Real u(x, t); Surface a, b;
equation
  c*pder(u, t) = k*pder(u, x, 2);
  {inside}
boundary equation
  {outside}
  u(0, t) = a.T; u(L, t) = b.T;
  u(x, 0) = u(x, 1);
end Layer;
model Face parameter Real mean = 0; parameter Real swing = 0; Surface p; equation p.T = mean + swing*sin(2*pi*t); end Face;
"""
FLUX = "a.q = -k*pder(u, x)(0, t); b.q = k*pder(u, x)(L, t);"
WALL = """
model Wall
  domain Real t(start = 0, end = 1);
  Layer l1(L = 0.5, k = 1), l2(L = 2, k = 4), l3(L = 0.3, k = 0.5);
  Face left(mean = 10, swing = 3), right(mean = 2);
equation
  connect(left.p, l1.a); connect(l1.b, l2.a); connect(l2.b, l3.a); connect(l3.b, right.p);
end Wall;
"""


def slabs(times: float) -> dict[str, complex]:
    """Temperatures and heat flow of the three layers from their transfer matrices."""
    layers = [(0.5, 1.0), (2.0, 4.0), (0.3, 0.5)]
    out = {}
    for w, left, right in ((0.0, 10.0, 2.0), (2 * np.pi, 3.0, 0.0)):
        total, matrices = np.eye(2, dtype=complex), []
        for length, k in layers:
            s = np.sqrt(1j * w / k)
            c, d = np.cosh(s * length), length / k if w == 0 else np.sinh(s * length) / (k * s)
            matrices.append(np.array([[c, -d], [0 if w == 0 else -np.sinh(s * length) * k * s, c]]))
            total = matrices[-1] @ total
        state = np.array([left, (right - total[0, 0] * left) / total[0, 1]])
        turn = 1 if w == 0 else np.exp(1j * w * times)
        part = (lambda v: v.real) if w == 0 else (lambda v: v.imag)
        for name, m in zip(("l1", "l2", "l3"), matrices):
            for quantity, v in zip((f"{name}.a.T", f"{name}.a.q"), state):
                out[quantity] = out.get(quantity, 0) + part(v * turn)
            state = m @ state
    return out


@pytest.fixture(scope="module")
def wall():
    s = solve(parse_modelica_source(PARTS.replace("{inside}", FLUX).replace("{outside}", "") + WALL))
    assert s.ok, s.warnings
    return s


def test_layers_with_their_own_coordinates(wall) -> None:
    at = {"t": 0.3, "l1.x": 0.0, "l2.x": 1.1, "l3.x": 0.3}
    values = wall(**at)
    for name, exact in slabs(0.3).items():
        assert float(values[name]) == pytest.approx(exact, abs=1e-5), name
    assert float(values["l1.u"]) == pytest.approx(float(values["l1.a.T"]), abs=1e-9)
    assert float(values["l3.u"]) == pytest.approx(2, abs=1e-9)
    shared = share_coordinates(wall.model)
    assert sorted(shared.small.domains) == ["l1.x", "t"]


def test_quantities_name_only_their_own_coordinates(wall) -> None:
    (low, where), (high, there) = wall.extremes("l2.a.T")
    assert set(where) == {"t"} and low < high
    assert float(wall(**{"t": there["t"], "l1.x": 0, "l2.x": 0, "l3.x": 0})["l2.a.T"]) == pytest.approx(high, abs=1e-9)
    (_, where), _ = wall.extremes("l2.u")
    assert set(where) == {"t", "l2.x"} and 0 <= where["l2.x"] <= 2
    # Over a period the mean temperature is linear in each layer.
    drop = 8 / (0.5 + 0.5 + 0.6)
    assert wall.integral("l2.u") == pytest.approx(2 * (10 - 0.5 * drop - 0.25 * drop), abs=1e-6)


def test_report_and_plot_by_own_coordinates(wall, tmp_path) -> None:
    pytest.importorskip("matplotlib")
    heads = [ln.split() for ln in text(wall).splitlines() if ln.split()[:1] == ["t"]]
    assert {h[1] for h in heads} == {"l1.a.T", "l1.x", "l2.x", "l3.x"} and len(heads) == 4
    plot(wall, tmp_path / "wall.png")
    assert (tmp_path / "wall.png").stat().st_size > 10_000


def test_heat_flows_among_the_boundary_conditions(wall) -> None:
    s = solve(parse_modelica_source(PARTS.replace("{inside}", "").replace("{outside}", FLUX) + WALL))
    assert s.ok, s.warnings
    at = {"t": 0.7, "l1.x": 0.2, "l2.x": 1.5, "l3.x": 0.1}
    for name, v in wall(**at).items():
        assert float(s(**at)[name]) == pytest.approx(float(v), abs=1e-6), name


def test_coordinates_that_meet_stay_apart() -> None:
    model = parse_modelica_source("""model M domain Real x(start=0,end=1); domain Real y(start=0,end=1); field Real u(x,y);
      equation pder(u,x,2) + pder(u,y,2) = 0; boundary equation u(0,y)=0; u(1,y)=y; u(x,0)=0; u(x,1)=x; end M;""")  # fmt: skip
    assert share_coordinates(model) is None


@pytest.mark.parametrize("size, message", [(2.5, "turns inside out"), (2, "closed outlines"), (1.9, None)])
def test_impossible_flat_parts_are_refused(examples, size: float, message: str | None) -> None:
    def load():
        return load_step_geometry(
            examples / "quarter_annulus.step", "Part", ("x", "y"), sp.symbols("x y", real=True), {"#31.radius": sp.Float(size)}
        )

    if message is None:
        load()
        return
    with pytest.raises(GeometryError, match=message):
        load()


def test_a_hole_through_the_side_is_refused() -> None:
    file = Path(__file__).parents[1] / "docs/modules/ROOT/attachments/plate_sizes.pmo"
    with pytest.raises(GeometryError, match="cross each other"):
        parse_modelica_file(file, param_overrides={"R": 2.5})


def test_messages_show_places_as_in_the_model() -> None:
    model = parse_modelica_source("""model M domain Real x(start=0,end=1); domain Real t(start=0,end=1); field Real T(x,t);
      equation pder(T,t) = pder(T,x,2); boundary equation T(0,t)=1; pder(T,x)(1,t)=0; T(x,0)=1; end M;""")  # fmt: skip
    shown = [e.raw_text for e in model.boundary_equations]
    assert any("T(0, t)" in s for s in shown) and not any("Subs" in s or "Derivative" in s for s in shown), shown
