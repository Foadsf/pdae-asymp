"""The Modelica engine for models of time only: accuracy, both kernels, libraries in directories, Python and command line."""

from __future__ import annotations

import json
from math import cos, exp, sin, sqrt
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import pdae_asymp
from pdae_asymp.cli import main
from pdae_asymp.modelica import kernel
from pdae_asymp.modelica.api import load, simulate
from pdae_asymp.modelica.graph import ModelError, NotDetermined
from pdae_asymp.modelica.simulate import NoSolution

ROOT = Path(__file__).resolve().parents[1]

PENDULUM = """
model Pendulum "in Cartesian coordinates, index 3"
  parameter Real L = 1; parameter Real g = 9.81;
  Real x(start = 0.6); Real y(start = -0.8, fixed = true); Real u(start = 0, fixed = true); Real v; Real f;
  Real energy = (u^2 + v^2)/2 + g*y;
equation
  der(x) = u; der(y) = v; der(u) = -f*x; der(v) = -f*y - g;
  x^2 + y^2 = L^2;
end Pendulum;
"""

ANGLE = """
model Angle
  Real phi(start = atan2(0.6, 0.8), fixed = true); Real w(start = 0, fixed = true);
equation
  der(phi) = w; der(w) = -9.81*sin(phi);
end Angle;
"""

STIFF = """
model Robertson
  Real a(start = 1, fixed = true); Real b(start = 0, fixed = true); Real c(start = 0, fixed = true);
equation
  der(a) = -0.04*a + 1e4*b*c;
  der(b) = 0.04*a - 1e4*b*c - 3e7*b^2;
  der(c) = 3e7*b^2;
  annotation(experiment(StopTime = 40));
end Robertson;
"""

LADDER = """
connector Pin Real v; flow Real i; end Pin;
model R Pin p; Pin n; parameter Real R = 1; equation p.v - n.v = R*p.i; p.i + n.i = 0; end R;
model C Pin p; Pin n; Real v(start = 0, fixed = true); equation v = p.v - n.v; der(v) = p.i; p.i + n.i = 0; end C;
model Ground Pin p; equation p.v = 0; end Ground;
model Source Pin p; Pin n; equation p.v - n.v = 1; p.i + n.i = 0; end Source;
model Ladder
  parameter Integer n = 15;
  Source s; R r[n]; C c[n]; Ground g;
equation
  connect(s.p, r[1].p); connect(s.n, g.p);
  for k in 1:n loop connect(r[k].n, c[k].p); connect(c[k].n, g.p); end for;
  for k in 1:n - 1 loop connect(r[k].n, r[k + 1].p); end for;
end Ladder;
"""

BALL = """
model Ball
  parameter Real e = 0.7;
  Real h(start = 1, fixed = true); Real v(start = 0, fixed = true); Integer n(start = 0, fixed = true);
equation
  der(h) = v; der(v) = -9.81;
  when h < 0 then reinit(v, -e*pre(v)); n = pre(n) + 1; end when;
end Ball;
"""

DIODE = """
model Rectifier
  Real u = sin(6*time); Real v(start = 0, fixed = true); Real d; Real i; Real s; Boolean off = s < 0;
equation
  u = d + 0.1*i + v;
  d = if off then s else 0;
  i = if off then 0 else s;
  der(v) = i - v;
end Rectifier;
"""


def test_index_three_agrees_with_the_angle() -> None:
    a, b = simulate(PENDULUM, stop=3), simulate(ANGLE, stop=3)
    t = np.linspace(0, 3, 50)
    assert a("x", t) == pytest.approx(np.sin(b("phi", t)), abs=1e-8)
    assert a("energy", t) == pytest.approx(np.full(50, -0.8 * 9.81), abs=1e-8)


def test_stiff_reaction() -> None:
    r = simulate(STIFF)  # reference values at t = 40: Hairer and Wanner, Solving Ordinary Differential Equations II
    assert r.at_end("a") == pytest.approx(0.7158270688, rel=1e-7)
    assert r.at_end("b") == pytest.approx(9.185534765e-6, rel=1e-6)
    assert "implicit" in r.method


def test_ladder_against_its_matrix() -> None:
    n = 15
    a = -2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    a[-1, -1] = -1
    values, vectors = np.linalg.eigh(a)
    steady = np.ones(n)
    exact = steady + vectors @ (np.exp(values) * (vectors.T @ -steady))
    r = simulate(LADDER)
    got = [r.at_end(f"c[{k + 1}].v") for k in range(n)]
    assert got == pytest.approx(exact, abs=1e-10)


def test_bouncing_ball_has_its_impacts_at_the_right_time() -> None:
    r = simulate(BALL, stop=2)
    first = sqrt(2 / 9.81)
    impacts = [first * (1 + 2 * sum(0.7**k for k in range(1, m + 1))) for m in range(10)]
    impacts = [t for t in impacts if t < 2]
    assert r.events[::2] == pytest.approx(impacts, abs=1e-9)  # below zero, and above it again
    assert r.events[1::2] == pytest.approx(impacts, abs=1e-9)
    assert r.at_end("n") == len(impacts)


def test_ideal_diode_with_a_loop_through_its_switch() -> None:
    r = simulate(DIODE, stop=2, tolerance=1e-12)
    t = np.linspace(0, 2, 400)
    d, i = r("d", t), r("i", t)
    assert np.all(d <= 1e-9) and np.all(i >= -1e-9) and np.all(np.abs(d * i) < 1e-12)
    # While it conducts, der(v) = 10 (sin(6 t) - v) - v; the current ends at the root of sin(6 t) = v.
    a, w = 11, 6
    first = t[(t > 0) & (t < 0.25)]
    exact = 10 / (a**2 + w**2) * (a * np.sin(w * first) - w * np.cos(w * first) + w * np.exp(-a * first))
    assert r("v", first) == pytest.approx(exact, abs=1e-10)
    off = r.events[0]
    assert r("v", off) == pytest.approx(sin(w * off), abs=1e-10)
    assert r("v", off + 0.1) == pytest.approx(sin(w * off) * exp(-0.1), abs=1e-10)


@pytest.mark.parametrize(
    "text, stop", [(PENDULUM, 0.5), (STIFF, 1.0), (BALL, 1.0), (DIODE, 1.0)], ids=["pendulum", "stiff", "ball", "diode"]
)
def test_both_kernels_agree(text: str, stop: float, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernel, "_library", None)
    monkeypatch.delenv("PDAE_ASYMP_KERNEL", raising=False)
    kernel.library()
    if not kernel.compiled():
        pytest.skip("the compiled kernel is not installed")
    a = simulate(text, stop=stop)
    monkeypatch.setattr(kernel, "_library", None)
    monkeypatch.setenv("PDAE_ASYMP_KERNEL", "python")
    b = simulate(text, stop=stop)
    assert not kernel.compiled()
    t = np.linspace(0, stop, 20)
    for name in (v.name for v in a.system.flat.variables):
        assert a(name, t) == pytest.approx(b(name, t), rel=1e-8, abs=1e-8), name


def test_the_python_kernel_is_the_translation_of_the_c_kernel() -> None:
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "kernel_to_python.py"), "--check"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout + done.stderr


SEARCH = """
package P
function table "piecewise linear, by a search"
  input Real x; input Real t[:, 2]; output Real y;
protected Integer i = 1;
algorithm
  while i < size(t, 1) - 1 and x >= t[i + 1, 1] loop i := i + 1; end while;
  y := t[i, 2] + (x - t[i, 1])*(t[i + 1, 2] - t[i, 2])/(t[i + 1, 1] - t[i, 1]);
end table;
function root "by Newton's method"
  input Real u; output Real y;
algorithm
  y := 1 + u;
  while abs(y*y - u) > 1e-13*(1 + u) loop y := (y + u/y)/2; end while;
end root;
function sum "exp(x) by its series until it has converged, with the number of terms"
  input Real x; output Real y; output Integer n;
protected Real term = 1;
algorithm
  y := 1; n := 0;
  while abs(term) > 1e-17 loop n := n + 1; term := term*x/n; y := y + term; end while;
end sum;
constant Real T[:, 2] = {{0, 0}, {1, 2}, {2, 1}, {4, 5}};
end P;
model Table Real x(start = 0, fixed = true); Real y = P.table(time, P.T); equation der(x) = y; end Table;
model Swing Real y = P.table(2 + 1.9*sin(3*time), P.T); end Swing;
model Root Real y = P.root(2 + sin(time)); Real v = der(y); end Root;
model State Real u(start = 1, fixed = true); equation der(u) = -P.root(u); end State;
model Inverse Real u(start = 1); equation P.root(u) = 1 + time^2; end Inverse;
model Index Real x(start = 1); Real v; Real f; equation P.root(x) = 1 + time^2; der(x) = v; der(v) = f - x; end Index;
model Sum Real y; Integer n; Real z(start = 1, fixed = true); equation (y, n) = P.sum(time); der(z) = y; end Sum;
model Stiff Real x(start = 0, fixed = true); equation der(x) = -1e5*(x - P.table(time, P.T)); end Stiff;
"""


@pytest.mark.parametrize(
    ("name", "variable", "t", "value", "error"),
    [
        ("Table", "x", 4.0, 8.5, 1e-13),
        ("Swing", "y", 2.7, float(np.interp(2 + 1.9 * sin(8.1), [0, 1, 2, 4], [0, 2, 1, 5])), 1e-12),
        ("Root", "v", 7.3, cos(7.3) / 2 / sqrt(2 + sin(7.3)), 1e-10),
        ("State", "u", 1.5, 0.0625, 1e-12),
        ("Inverse", "u", 1.5, 3.25**2, 1e-7),
        ("Index", "f", 1.5, 4 * 3.25 + 18 + 3.25**2, 1e-8),
        ("Sum", "z", 3.0, exp(3), 1e-11),
        ("Sum", "n", 3.0, 29, 0.0),
        ("Stiff", "x", 3.0, 3 - 2e-5, 1e-9),
    ],
)
def test_loops_whose_course_depends_on_a_continuous_variable(
    name: str, variable: str, t: float, value: float, error: float
) -> None:  # fmt: skip
    result = simulate(SEARCH, name, stop=t)
    assert abs(float(result(variable, t)) - value) <= error


def test_a_function_with_a_changing_course_has_a_series_in_both_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    times = np.linspace(0, 4, 9)
    first = simulate(SEARCH, "Table", stop=4)("x", times)
    monkeypatch.setenv("PDAE_ASYMP_KERNEL", "python")
    monkeypatch.setattr(kernel, "_library", None)
    assert np.allclose(simulate(SEARCH, "Table", stop=4)("x", times), first, rtol=0, atol=1e-13)


def test_an_assertion_in_a_function_with_a_loop_names_the_value() -> None:
    text = """function f input Real x; output Real y; algorithm y := 1; while y*y < x loop y := y + 1; end while;
    assert(x < 5, "too large: " + String(integer(x)) + "!"); end f;
    model M Real y = f(10*time); end M;"""
    assert simulate(text, "M", stop=0.4)("y", [0.05, 0.3]).tolist() == [1.0, 2.0]
    with pytest.raises(ModelError, match="too large: 5!"):
        simulate(text, "M", stop=1)


def test_what_changes_without_an_event_is_not_kept() -> None:
    text = """function f input Real x; output Integer n; algorithm n := if x > 1 then 2 else 1; end f;
    model M Integer n = f(time); end M;"""
    assert simulate(text, "M", stop=2)("n", [0.5, 1.5]).tolist() == [1.0, 2.0]


def test_a_value_that_holds_for_a_moment_only() -> None:
    text = """function f input Real x; output Real y; algorithm y := if x == 0 then 1 else sin(x)/x; end f;
    model M Real y = f(time); end M;"""
    assert abs(float(simulate(text, "M", stop=2)("y", 1.0)) - sin(1.0)) < 1e-10


def test_conditions_that_only_the_initialisation_needs() -> None:
    more = "initial equation 0 = if v > 1 then v - 1 else atan2(v, 2); u = if x > 5 then 1 else 0; end Pendulum;"
    text = PENDULUM.replace("end Pendulum;", more).replace("Real energy", "Boolean late = time > 0.5; Real energy")
    result = simulate(text, stop=1)
    assert abs(float(result("energy", 1.0)) - 9.81 * -0.8) < 1e-9


@pytest.fixture
def library(tmp_path: Path) -> Path:
    """A library in a directory, with a class in a file of its own and a second version."""
    for version, factor in (("1.0.0", 2), ("2.0.0", 3)):
        top = tmp_path / f"Lib {version}"
        (top / "Parts").mkdir(parents=True)
        (top / "package.mo").write_text(
            f'within; package Lib constant Real factor = {factor}; annotation(version="{version}"); end Lib;'
        )
        (top / "Parts" / "package.mo").write_text("within Lib; package Parts end Parts;")
        (top / "Parts" / "Gain.mo").write_text("within Lib.Parts; model Gain Real y = factor*time; end Gain;")
        (top / "Example.mo").write_text(
            "within Lib; model Example Parts.Gain g; annotation(experiment(StopTime = 2)); end Example;"
        )
    return tmp_path


def test_libraries_in_directories(library: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert simulate("Lib.Example", library=[library]).at_end("g.y") == 6  # the newest version
    assert simulate("Lib.Example", library=[library / "Lib 1.0.0"]).at_end("g.y") == 4
    text = 'model M extends Lib.Example; annotation(uses(Lib(version = "1.0.0"))); end M;'
    assert simulate(text, library=[library]).at_end("g.y") == 4
    assert not load(text, library=[library]).warnings
    (found,) = load(text.replace("1.0.0", "1.5.0"), library=[library]).warnings
    assert "written for Lib 1.5.0" in found and "2.0.0 is used" in found
    assert simulate(library / "Lib 1.0.0" / "Example.mo").at_end("g.y") == 4
    monkeypatch.setenv("MODELICAPATH", str(library))
    assert simulate("Lib.Parts.Gain").at_end("y") == 3
    with pytest.raises(ModelError, match="Nothing"):
        simulate("Nothing.Example", library=[library])
    with pytest.raises(ModelError, match="does not exist"):
        simulate("Lib.Example", library=[library / "missing"])


def test_limits_of_variables_and_parameters() -> None:
    text = """
    model Limits
      parameter Real R(min = 0) = -1; parameter Integer k(min = 1) = 1;
      Real x(start = 1, fixed = true, min = 0.5); Integer n(max = 2, start = 0, fixed = true); Real y(min = 0) = x;
    equation
      der(x) = -x; when sample(0.1, 0.2) then n = pre(n) + 1; end when;
    end Limits;
    """
    found = simulate(text).warnings
    assert [w.split(" ")[0] for w in found] == ["'R'", "'x'", "'n'"], found
    assert "min = 0.5" in found[1] and "t = 0.5: 3, max = 2" in found[2]


def test_units_of_equations() -> None:
    text = """
    connector Pin Real v(unit = "V"); flow Real i(unit = "A"); end Pin;
    connector Flange Real v(unit = "m/s"); flow Real i(unit = "A"); end Flange;
    function f input Real x(unit = "s"); output Real y(unit = "m"); algorithm y := 2*x; end f;
    model Units
      Real x(unit = "m"); Real v(unit = "m/s"); Real t(unit = "s") = time; parameter Real a(unit = "N") = 1; Pin p; Flange q;
      Real good(unit = "J") = a*x + 3*a*v*t + a*sqrt(x^2) + (if x > 1 then a*x else 2) + a*f(t)*cos(v*t/f(1)) + a*der(x)*t;
      Real c[2](each unit = "m") = {x, v*t};
    equation
      der(x) = v; der(v) = sin(x); v + a = 2*f(x); connect(p, q); q.v = 1; when x > t then reinit(v, x); end when;
    end Units;
    """
    found = load(text, units=True).units
    assert load(text).units is None
    for part in ("der(v) and sin(x)", "sin x", "v and a", "x of f and x", "p.v and q.v", "x and t", "v and x"):
        assert sum(part in w for w in found) <= 1
    for part in ("argument of sin x", "units of v and a differ", "units of x of f and x differ", "units of p.v and q.v differ",
                 "units of x and t differ", "units of v and x differ"):  # fmt: skip
        assert any(part in w for w in found), (part, found)
    assert not any("good" in w or "c and" in w for w in found), found
    with pytest.raises(ModelError, match="units of actual and simplified differ"):
        simulate("""model H Real x(unit = "m"); equation x = homotopy(actual = 1'm', simplified = 1's'); end H;""")
    named_bad = load(
        """model H Real a(unit = "m") = 1; Real b(unit = "m") = 2; Real x(unit = "s");
        equation x = homotopy(actual = a, simplified = b); end H;""",
        units=True,
    )
    assert any("m" in w and "s" in w for w in named_bad.units), named_bad.units


def test_parameters_times_and_errors() -> None:
    text = "model A parameter Real p = 1; parameter Real v[2] = {1, 2}; Real x(start = p, fixed = true); "
    text += "equation der(x) = -v[2]*x; end A;"
    assert pdae_asymp.simulate(text, parameters={"p": "2*3", "v": [0, 1]}, stop=2).at_end("x") == pytest.approx(6 * exp(-2))
    r = simulate(text)
    with pytest.raises(KeyError):
        r("y", 0)
    with pytest.raises(ValueError, match="between"):
        r("x", 2)
    with pytest.raises(ModelError, match="q"):
        simulate(text, parameters={"q": 1})
    with pytest.raises(ValueError, match="method"):
        simulate(text, method="euler")
    with pytest.raises(NotDetermined):
        simulate("model A Real x; Real y; equation x = 1; end A;")
    with pytest.raises(NoSolution, match="small|bound"):
        simulate("model A Real x(start = 1, fixed = true); equation der(x) = x^2; end A;", stop=2)
    with pytest.raises(ModelError, match="choose one"):
        load("package P model A Real x = 1; end A; model B Real x = 1; end B; end P;")
    assert load("package P model A Real x = 1; end A; model B Real x = 1; end B; end P;", "B").name == "P.B"


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str], library: Path) -> None:
    assert (
        main(
            [
                "Lib.Example",
                "--library",
                str(library),
                "--format",
                "json",
                "--eval",
                "time=1",
                "--export-csv",
                str(tmp_path / "a.csv"),
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["evaluation"] == {"time": 1.0, "g.y": 3.0} and out["stop"] == 2
    rows = (tmp_path / "a.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "time,g.y" and len(rows) == 22
    file = tmp_path / "ball.mo"
    file.write_text(BALL)
    assert (
        main([str(file), "--engine", "time", "--stop", "0.5", "-p", "e=0.5", "--show", "h", "--plot", str(tmp_path / "a.png")])
        == 0
    )
    text = capsys.readouterr().out
    assert "  h = " in text and "  v = " not in text and "Taylor series" in text
    assert (tmp_path / "a.png").stat().st_size > 1000
    assert main([str(file), "--engine", "time", "--check"]) == 0
    assert "States        : 2" in capsys.readouterr().out


@pytest.mark.parametrize(
    "text, options, code, message",
    [
        ("model A Real x; Real y; equation x = 1; end A;", [], 2, "Without an equation"),
        ("model A Real x(start = 1, fixed = true); equation der(x) = x^2; end A;", ["--stop", "2"], 3, "Not solved"),
        ("model A Real x = 1 end A;", [], 1, "line 1"),
        ("model A Real x = 1; end A;", ["--basis", "fourier"], 1, "--basis"),
        ("model A Real x = 1; end A;", ["--show", "z*"], 1, "no variable"),
        ("model A Real x = 1; end A;", ["--eval", "x=1"], 1, "--eval"),
        ("model A Real x = 1; end A;", ["--format", "latex"], 1, "--format"),
    ],
)
def test_command_line_errors(
    text: str, options: list[str], code: int, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "a.mo"
    file.write_text(text)
    assert main([str(file), "--engine", "time", *options]) == code
    assert message in capsys.readouterr().err


def test_a_file_that_only_the_new_engine_reads(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = tmp_path / "a.mo"
    file.write_text(
        "model L Real y = time; end L; model Q Real y = time^2 + 1; end Q; model A replaceable L c; end A;"
        "model M A a(redeclare Q c); end M;"
    )
    assert main([str(file), "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["evaluation"]["a.c.y"] == 2


def test_the_hash_of_a_text_is_that_of_the_standard_library() -> None:
    """Random numbers with an automatic seed depend on it; the numbers are those of the C code of the library."""
    from pdae_asymp.modelica.external import REGISTRY

    assert REGISTRY["ModelicaStrings_hashString"]("abc") == 633864072


def test_a_variable_whose_equation_vanishes_keeps_its_start_value() -> None:
    """Without a flow, the enthalpy at the other side has no meaning."""
    text = """model A Real h(start = 3); Real H; Real m; parameter Real n = 0;
      equation m = 0; H = semiLinear(m, h, 2.0); H = n*h; end A;"""
    r = simulate(text)
    assert r("h", 0.5) == 3 and any("No equation determines h" in w for w in r.warnings)
    with pytest.raises(ModelError, match="contradict|equation"):
        simulate("model A Real h; Real H; equation H = 2; H = 3; end A;")
    with pytest.raises(ModelError, match="Without an equation: h"):
        simulate("model A Real h; Real H; equation H = 2*time; end A;")
