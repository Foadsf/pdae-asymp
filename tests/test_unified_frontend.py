"""End-to-end tests for the unified Modelica 3.7 + PDE-Modelica front-end."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pdae_asymp import parse_modelica_file, parse_modelica_source, solve
from pdae_asymp.cli import main

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _make_thermal_library(root: Path) -> Path:
    """Create a multi-file Modelica 3.7 package with units, records, connectors, models, and functions."""
    pkg = root / "ThermalLib"
    pkg.mkdir()
    (pkg / "package.mo").write_text(
        '''
package ThermalLib
  type Temperature = Real(unit="K");
  type Length = Real(unit="m");
  type Time = Real(unit="s");
  type Diffusivity = Real(unit="m2/s");
  constant Real scale = 2.0;

  record Material
    Real k;
    Real source;
  end Material;

  connector HeatPort
    Temperature T;
    flow Real Q;
  end HeatPort;

  partial model BaseMaterial
    parameter Real alpha = 1.0;
  end BaseMaterial;

  model Copper
    extends BaseMaterial(alpha = 0.5);
  end Copper;

  model FixedTemp
    HeatPort port;
    parameter Temperature T_fixed = 10;
  equation
    port.T = T_fixed;
  end FixedTemp;

  function sourceProfile
    input Real s;
    output Real y;
  algorithm
    y := 1 - s^2;
  end sourceProfile;
end ThermalLib;
''',
        encoding="utf-8",
    )
    return root


def test_unified_import_redeclare_record_causal_and_units(tmp_path: Path) -> None:
    lib = _make_thermal_library(tmp_path)
    source = """
model UnifiedHeat
  import ThermalLib.*;
  replaceable BaseMaterial mat;
  parameter Material props = Material(k = 4.0, source = 8.0);
  domain Length x(start = 0, end = 1);
  field Temperature T(x);
equation
  (mat.alpha * props.k) * pder(T, x, 2) = -props.source;
boundary algorithm
  T(0) := 0;
  T(1) := 0;
end UnifiedHeat;

model CopperHeat
  extends UnifiedHeat(redeclare ThermalLib.Copper mat);
end CopperHeat;
"""
    model = parse_modelica_source(source, model_name="CopperHeat", library=lib, check_units=True)
    assert model.metadata["unit_conflicts"] == []
    sol = solve(model)
    assert sol.ok
    # mat.alpha = 0.5, props.k = 4.0 -> 2*T'' = -8 -> T(x) = 2*x*(1-x), T(0.5) = 0.5
    assert float(sol(x=0.5)["T"]) == pytest.approx(0.5, rel=1e-6)


def test_unified_unit_checking_catches_pder_mismatch(tmp_path: Path) -> None:
    lib = _make_thermal_library(tmp_path)
    source_good = """
model GoodHeatUnits
  import ThermalLib.*;
  parameter Diffusivity alpha = 0.5;
  domain Length x(start = 0, end = 1);
  domain Time t(start = 0, end = 1);
  field Temperature T(x, t);
equation
  pder(T, t) = alpha * pder(T, x, 2);
initial equation
  T(x, 0) = sin(pi * x);
boundary equation
  T(0, t) = 0;
  T(1, t) = 0;
end GoodHeatUnits;
"""
    good = parse_modelica_source(source_good, library=lib, check_units=True)
    assert good.metadata["unit_conflicts"] == []

    source_bad = """
model BadHeatUnits
  import ThermalLib.*;
  parameter Real bad_alpha(unit = "m/s") = 0.5;
  domain Length x(start = 0, end = 1);
  domain Time t(start = 0, end = 1);
  field Temperature T(x, t);
equation
  pder(T, t) = bad_alpha * pder(T, x, 2);
initial equation
  T(x, 0) = sin(pi * x);
boundary equation
  T(0, t) = 0;
  T(1, t) = 0;
end BadHeatUnits;
"""
    bad = parse_modelica_source(source_bad, library=lib, check_units=True)
    conflicts = bad.metadata["unit_conflicts"]
    assert len(conflicts) == 1
    assert "K/s" in conflicts[0] and "K/(m.s)" in conflicts[0]


def test_unified_connect_pde_to_modelica_with_conditional_and_break(tmp_path: Path) -> None:
    lib = _make_thermal_library(tmp_path)
    source = """
model Rod1D
  import ThermalLib.HeatPort;
  parameter Real k = 2.0;
  HeatPort a, b;
  domain Real x(start = 0, end = 1);
  field Real T(x);
equation
  k * pder(T, x, 2) = 0;
  a.Q = -k * pder(T, x)(0);
  b.Q =  k * pder(T, x)(1);
boundary equation
  T(0) = a.T;
  T(1) = b.T;
end Rod1D;

model BaseWall
  import ThermalLib.FixedTemp;
  parameter Boolean has_extra = false;
  Rod1D rod;
  FixedTemp left(T_fixed = 100);
  FixedTemp right(T_fixed = 20);
  FixedTemp extra(T_fixed = 999) if has_extra;
equation
  connect(left.port, rod.a);
  connect(rod.b, right.port);
  connect(extra.port, rod.a);
end BaseWall;

model RewiredWall
  import ThermalLib.FixedTemp;
  extends BaseWall(break connect(rod.b, right.port));
  FixedTemp warm_right(T_fixed = 60);
equation
  connect(rod.b, warm_right.port);
end RewiredWall;
"""
    base_model = parse_modelica_source(source, model_name="BaseWall", library=lib)
    base_sol = solve(base_model)
    assert base_sol.ok
    assert float(base_sol(**{"rod.x": 0.5})["rod.T"]) == pytest.approx(60.0, rel=1e-6)

    rewired_model = parse_modelica_source(source, model_name="RewiredWall", library=lib)
    rewired_sol = solve(rewired_model)
    assert rewired_sol.ok
    # Linear from 100 to 60 -> midpoint is 80
    assert float(rewired_sol(**{"rod.x": 0.5})["rod.T"]) == pytest.approx(80.0, rel=1e-6)


def test_unified_enum_static_if_and_imported_function(tmp_path: Path) -> None:
    lib = _make_thermal_library(tmp_path)
    source = """
model EnumBC
  import T = ThermalLib;
  type Mode = enumeration(Dirichlet, Neumann);
  parameter Mode mode = Mode.Dirichlet;
  domain Real x(start = 0, end = 1);
  field Real u(x);
equation
  pder(u, x, 2) = -T.sourceProfile(x);
boundary equation
  u(0) = 0;
  if mode == Mode.Dirichlet then
    u(1) = 0;
  else
    pder(u, x)(1) = 0;
  end if;
end EnumBC;
"""
    m_dir = parse_modelica_source(source, library=lib)
    sol_dir = solve(m_dir)
    assert sol_dir.ok
    # u'' = x^2 - 1, u(0)=0, u(1)=0 -> u(x) = x^4/12 - x^2/2 + 5x/12 -> u(0.5) = 17/192
    assert float(sol_dir(x=0.5)["u"]) == pytest.approx(17 / 192, rel=1e-6)

    m_neu = parse_modelica_source(source.replace("Mode.Dirichlet;", "Mode.Neumann;"), library=lib)
    sol_neu = solve(m_neu)
    assert sol_neu.ok
    # u'' = x^2 - 1, u(0)=0, u'(1)=0 -> u'(x) = x^3/3 - x + 2/3 -> u(x) = x^4/12 - x^2/2 + 2x/3 -> u(0.5) = 41/192
    assert float(sol_neu(x=0.5)["u"]) == pytest.approx(41 / 192, rel=1e-6)


def test_unified_step_transclude_with_import_and_causal_override(tmp_path: Path) -> None:
    lib = _make_thermal_library(tmp_path)
    step_file = EXAMPLES_DIR / "disk_parametric.step"
    source = f"""
model UnifiedDisk
  import ThermalLib.scale;
  domain geometry Omega = transclude("{step_file.as_posix()}", coords=(x, y), params=(R=1));
  field Real u(Omega);
equation
  pder(u, x, 2) + pder(u, y, 2) = -4 * scale;
boundary algorithm
  on(Omega): u := 0;
  on(Omega.rim): u := 0;
end UnifiedDisk;
"""
    model = parse_modelica_source(source, base_dir=EXAMPLES_DIR, library=lib)
    sol = solve(model)
    assert sol.ok
    # Laplacian(u) = -8 on unit disk with u=0 on rim -> u(r) = 2*(1 - r^2), u(0, 0) = 2.0
    assert float(sol(x=0.0, y=0.0)["u"]) == pytest.approx(2.0, rel=1e-5)


def test_cli_unified_pde_with_library_and_unit_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lib = _make_thermal_library(tmp_path)
    model_file = tmp_path / "rod_from_lib.mo"
    model_file.write_text(
        """
model RodFromLib
  import ThermalLib.{Length, Temperature, scale};
  domain Length x(start = 0, end = 1);
  field Temperature T(x);
equation
  pder(T, x, 2) = -scale;
boundary equation
  T(0) = 0;
  T(1) = 0;
end RodFromLib;
""",
        encoding="utf-8",
    )

    rc_check = main([str(model_file), "--library", str(lib), "--check"])
    assert rc_check == 0
    check_out = capsys.readouterr().out
    assert "Units         : no contradiction found" in check_out

    rc_solve = main([str(model_file), "--library", str(lib), "--eval", "x=0.5", "--format", "json"])
    assert rc_solve == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "RodFromLib"
    # T'' = -2, T(0)=T(1)=0 -> T(x) = x*(1-x), T(0.5) = 0.25
    assert float(payload["evaluation"]["T"]) == pytest.approx(0.25, rel=1e-6)


def test_parse_modelica_file_auto_detects_unified_features(tmp_path: Path) -> None:
    model_file = tmp_path / "record_pde.pmo"
    model_file.write_text(
        """
record Coeffs
  Real a;
  Real b;
end Coeffs;

model RecordPDE
  parameter Coeffs c = Coeffs(a = 2.0, b = 4.0);
  domain Real x(start = 0, end = 1);
  field Real u(x);
equation
  c.a * pder(u, x, 2) = -c.b;
boundary equation
  u(0) = 0;
  u(1) = 0;
end RecordPDE;
""",
        encoding="utf-8",
    )
    model = parse_modelica_file(model_file)
    sol = solve(model)
    assert sol.ok
    assert float(sol(x=0.5)["u"]) == pytest.approx(0.25, rel=1e-6)
