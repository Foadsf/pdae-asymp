"""Fields that are declared with their value are names for expressions, not unknowns."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pdae_asymp import energy, parse_modelica_source, solve
from pdae_asymp.jets import Jet
from pdae_asymp.polynomial import _Ansatz, _Setup

BLOCK = """
function piola "first Piola-Kirchhoff stress for Young's modulus 1 and no lateral contraction"
  input Real G[2, 2];
  output Real P[2, 2];
protected
  Real F[2, 2] = identity(2) + G;
algorithm
  P := F*(transpose(F)*F - identity(2))/2;
end piola;
model InflatedBlock
  parameter Real p = -0.5;
  domain Real x(start=0, end=1);
  domain Real y(start=0, end=1);
  field Real u[2](x, y);
  field Real P[2, 2](x, y) = piola({{pder(u[1],x), pder(u[1],y)}, {pder(u[2],x), pder(u[2],y)}});
equation
  for i in 1:2 loop
    pder(P[i,1], x) + pder(P[i,2], y) = 0;
  end for;
boundary equation
  at(x=0): u[1] = 0;
  at(x=0): pder(u[2], x) = 0;
  at(y=0): u[2] = 0;
  at(y=0): pder(u[1], y) = 0;
  P[1,1](1, y) = -p*(1 + pder(u[2],y)(1, y));
  at(x=1): P[2,1] = p*pder(u[1],y);
  at(y=1): P[1,2] = p*pder(u[2],x);
  at(y=1): P[2,2] = -p*(1 + pder(u[1],x));
end InflatedBlock;
"""


def test_a_stress_with_a_name() -> None:
    model = parse_modelica_source(BLOCK)
    assert list(model.fields) == ["u[1]", "u[2]"]
    s = solve(model)
    stretch = np.sqrt(2)  # both directions: stretch * (stretch^2 - 1) / 2 = stretch / 2
    found = s(x=[0.3, 1], y=0.7)
    assert found["u[1]"] == pytest.approx([0.3 * (stretch - 1), stretch - 1])
    assert found["P[1,1]"] == pytest.approx([stretch / 2] * 2)
    assert float(s.evaluate("P[2,2](1, y) + pder(P[2,2], y)", x=0.5, y=0.2)) == pytest.approx(stretch / 2)
    assert s.integral("P[1,1] + 2*P[1,2]") == pytest.approx(stretch / 2)


def test_definitions_that_use_each_other() -> None:
    model = parse_modelica_source("""
    model Heat
      domain Real x(start=0, end=1);
      domain Real y(start=0, end=1);
      field Real power(x, y) = 2*q + 1;
      field Real q(x, y) = -pder(T, x);
      field Real T(x, y);
      field Real a(x, y) = 2*b - x;
      field Real b(x, y) = a - y;
    equation
      pder(q, x) - pder(T, y, 2) = 0;
    boundary equation
      at(x=0): T = 0;  at(x=1): q = -3;  at(y=0): T = 3*x;  at(y=1): T = 3*x;
    end Heat;
    """)
    assert list(model.fields) == ["T", "a", "b"]  # a and b depend on each other, so they have to be solved for
    found = solve(model)(x=0.5, y=0.25)
    assert {k: float(v) for k, v in found.items()} == pytest.approx({"T": 1.5, "q": -3, "power": -5, "a": 1.0, "b": 0.75})


def test_a_flux_on_a_part_of_a_step_file() -> None:
    disk = Path(__file__).parents[1] / "docs/modules/ROOT/attachments/disk_parametric.step"
    s = solve(parse_modelica_source(f"""
    model Disk
      domain geometry D = transclude("{disk.as_posix()}", coords=(x, y), params=(R=1));
      field Real T(D);
      field Real q(D) = -pder(T, x);
    equation
      pder(T, x, 2) + pder(T, y, 2) = 0;
    boundary equation
      on(D): T = 2*x;
    end Disk;
    """))
    assert float(s(x=0.1, y=0.2)["q"]) == pytest.approx(-2)
    assert float(s.evaluate("q(0, y)", y=0.3)) == pytest.approx(-2)


def test_large_deformation_by_its_energy() -> None:
    """A drawn block without lateral contraction is pulled to sqrt(2) times its size by a load of sqrt(2)/2."""
    bar = Path(__file__).parents[1] / "docs/modules/ROOT/attachments/elmer/switched_bar.step"  # 1 < x < 1.5, 1 < y < 2
    function = BLOCK[: BLOCK.index("model Inflated")]
    model = parse_modelica_source(f"""{function}
    model Pulled
      constant Real load = sqrt(2)/2;
      domain geometry A = transclude("{bar.as_posix()}", coords=(x, y));
      field Real u[2](A);
      field Real P[2, 2](A) = piola({{{{pder(u[1],x), pder(u[1],y)}}, {{pder(u[2],x), pder(u[2],y)}}}});
    equation
      for i in 1:2 loop
        pder(P[i,1], x) + pder(P[i,2], y) = 0;
      end for;
    boundary equation
      on(A.left): u[1] = 0;  on(A.left): P[2,1] = 0;
      on(A.low): u[2] = 0;  on(A.low): P[1,2] = 0;
      on(A.right): P[1,1] = load;  on(A.right): P[2,1] = 0;
      on(A.high): P[2,2] = load;  on(A.high): P[1,2] = 0;
    end Pulled;
    """)
    s = _Setup(model)
    a = _Ansatz(s, 5)
    c = energy.balance(s, a, s.blocks[0], np.zeros(a.n))
    x = np.array([[1.2, 1.7], [1.5, 1.1]])
    for name, k in (("u[1]", 0), ("u[2]", 1)):
        found = a.jet_matrix(Jet(name, (0, 0), s.space.field_axes(name)), x) @ c
        assert found == pytest.approx((np.sqrt(2) - 1) * (x[:, k] - 1), abs=1e-10)


def test_defined_field_inside_point_argument() -> None:
    """A defined field used as the evaluation coordinate of another field is substituted inside Subs points and calls."""
    from pdae_asymp.definitions import insert

    model = parse_modelica_source("""
    model Midpoint
      domain Real x(start=0, end=1);
      domain Real y(start=0, end=1);
      field Real u(x, y);
      field Real q(x, y) = 0.5;
    equation
      pder(u, x, 2) + pder(u, y, 2) = 0;
    boundary equation
      at(x=0): u = 0;
      at(x=1): u(q, y) = 1;
      at(y=0): pder(u, y) = 0;
      at(y=1): pder(u, y) = 0;
    end Midpoint;
    """)
    s = solve(model)
    assert float(s(x=0.5, y=0.3)["u"]) == pytest.approx(1.0)
    assert float(s(x=1.0, y=0.3)["u"]) == pytest.approx(2.0)
    x, y = model.domains["x"].symbol, model.domains["y"].symbol
    u_fn = model.fields["u"].symbol_or_func
    q_fn = model.metadata["defined"]["q"][0].symbol_or_func
    assert insert(u_fn(q_fn(x, y), y), model, model.metadata["defined"]) == u_fn(model.metadata["defined"]["q"][1], y)
