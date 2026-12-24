"""Files, streams and scanning of text as in Modelica.Utilities, and calls for their effect."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pdae_asymp.modelica.api import load, simulate
from pdae_asymp.modelica.graph import ModelError
from pdae_asymp.modelica.tables import read_mat

IO = """package IO
  impure function print input String s = ""; input String f = "";
    external "C" ModelicaInternal_print(s, f); end print;
  impure function write input String f; input String name; input Real m[:, :]; input Boolean append = false;
    input String format = "4"; output Boolean success;
    external "C" success = ModelicaIO_writeRealMatrix(f, name, m, size(m, 1), size(m, 2), append, format); end write;
  impure function make input String d; external "C" ModelicaInternal_mkdir(d); end make;
  impure function remove input String f; external "C" ModelicaInternal_removeFile(f); end remove;
  impure function copy input String a; input String b; external "C" ModelicaInternal_copyFile(a, b); end copy;
  function real input String s; input Integer i = 1; input Boolean u = false; output Integer next; output Real x;
    external "C" ModelicaStrings_scanReal(s, i, u, next, x); end real;
  function integer input String s; input Integer i = 1; input Boolean u = false; output Integer next; output Integer x;
    external "C" ModelicaStrings_scanInteger(s, i, u, next, x); end integer;
  function string input String s; input Integer i = 1; output Integer next; output String x;
    external "C" ModelicaStrings_scanString(s, i, next, x); end string;
  function identifier input String s; input Integer i = 1; output Integer next; output String x;
    external "C" ModelicaStrings_scanIdentifier(s, i, next, x); end identifier;
end IO;
"""
START = "Real x(start = 0, fixed = true); Real y = 3*x; Integer n(start = 0, fixed = true);"


def run(body: str, declarations: str = START, **options):
    return simulate(IO + f"model A {declarations} {body} end A;", "A", **options)


def test_text_is_printed_at_its_moment(capsys: pytest.CaptureFixture) -> None:
    run("""equation der(x) = 1; when x > 0.5 then n = pre(n) + 1;
      IO.print("x " + String(x) + " y " + String(y) + " n " + String(n)); IO.print("fixed"); end when;""")
    assert capsys.readouterr().err == "x 0.5 y 1.5 n 1\nfixed\n"
    run("""equation der(x) = 1; n = 0; when terminal() then IO.print("end " + String(x)); end when;
      when initial() then IO.print("begin"); end when;""")
    assert capsys.readouterr().err == "begin\nend 1\n"
    run('initial equation IO.print("x = " + String(x)); equation der(x) = 1; n = 0;')
    assert capsys.readouterr().err == "x = 0\n"


def test_a_text_in_an_algorithm_has_the_values_of_its_statement(capsys: pytest.CaptureFixture) -> None:
    r = run("""algorithm when sample(0.25, 0.25) then n := n + 1;
      if n == 2 then IO.print("two at " + String(time)); else IO.print("n " + String(n)); end if;
      assert(n <> 1, "one: " + String(n), AssertionLevel.warning);
      if n == 3 then terminate("three: " + String(n)); end if; end when; equation der(x) = 1;""")
    assert capsys.readouterr().err == "n 1\ntwo at 0.5\nn 3\n"
    assert r.warnings == ["t = 0.25: one: 1"]
    assert r.stopped == "three: 3"


def test_a_call_outside_of_when_is_reported(capsys: pytest.CaptureFixture) -> None:
    r = run('equation der(x) = 1; n = 0; IO.print("x = " + String(x));')
    assert capsys.readouterr().err == "x = 0\n"
    assert any("at the start only" in w for w in r.warnings)


def test_files_are_written_below_the_current_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    run("""equation der(x) = 1; n = 0; when sample(0, 0.5) then IO.print(String(time), "log.txt"); end when;
      when terminal() then IO.make("sub"); IO.copy("log.txt", "sub/copy.txt"); IO.remove("log.txt"); end when;""")
    assert (tmp_path / "sub/copy.txt").read_text() == "0\n0.5\n1\n"
    assert not (tmp_path / "log.txt").exists()
    for bad in ('IO.print("a", "../b.txt")', 'IO.remove("../b.txt")', 'IO.copy("sub/copy.txt", "../b.txt")'):
        with pytest.raises(ModelError, match="only below the current directory"):
            run(f"equation der(x) = 1; n = 0; when initial() then {bad}; end when;")
    assert not (tmp_path.parent / "b.txt").exists()


@pytest.mark.parametrize("version", ["4", "6", "7"])
def test_matrices_in_matlab_files(version: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    r = run(
        f"""algorithm when initial() then a := IO.write("m.mat", "A", [1, 2; 3, 4; 5, 6], format = "{version}");
          b := IO.write("m.mat", "B", [7], append = true, format = "{version}"); end when;""",
        "Boolean a; Boolean b;",
    )
    assert r.at_end("a") and r.at_end("b")
    assert np.array_equal(read_mat("m.mat", "A"), [[1, 2], [3, 4], [5, 6]])
    assert np.array_equal(read_mat("m.mat", "B"), [[7]])


def test_scanning() -> None:
    """The token, and the place after it; the starting point if there is none."""
    r = run(
        """initial algorithm
      (i[1], x[1]) := IO.real("a -1.5e3,", 2); (i[2], x[2]) := IO.real(" .1"); (i[3], x[3]) := IO.real("-1", 1, true);
      (i[4], x[4]) := IO.real("12"); (i[5], k[1]) := IO.integer(" +12 "); (i[6], k[2]) := IO.integer("12.5");
      (i[7], s) := IO.string("  \\"a b\\" c"); (i[8], t) := IO.identifier(" w_1, "); (i[9], t0) := IO.identifier("1w");
      same := s == "a b" and t == "w_1" and t0 == "";""",
        """parameter Integer i[9](each fixed = false); parameter Real x[4](each fixed = false);
      parameter Integer k[2](each fixed = false); parameter Boolean same(fixed = false); protected
      parameter String s(fixed = false); parameter String t(fixed = false); parameter String t0(fixed = false);""",
    )
    assert [r.at_end(f"i[{k}]") for k in range(1, 10)] == [9, 1, 1, 3, 5, 1, 8, 5, 1]
    assert [r.at_end(f"x[{k}]") for k in range(1, 5)] == [-1500, 0, 0, 12]
    assert [r.at_end(f"k[{k}]") for k in (1, 2)] == [12, 0]
    assert r.at_end("same") == 1


def test_a_random_number_is_drawn_once_at_each_moment() -> None:
    """At the start as well, where initial() and the first sample come together."""
    from pdae_asymp.modelica.external import _xorshift1024star

    text = """package R
      impure function set input Integer s[33]; input Integer id; output Integer done;
        protected function put input Integer s[33]; input Integer id;
          external "C" ModelicaRandom_setInternalState_xorshift1024star(s, size(s, 1), id); end put;
        algorithm put(s, id); done := id; end set;
      impure function draw input Integer id; output Real y;
        external "C" y = ModelicaRandom_impureRandom_xorshift1024star(id); end draw;
      model A parameter Integer s[33] = {if i == 33 then 0 else 7919*i for i in 1:33};
        parameter Integer id(fixed = false); discrete Real y; initial algorithm id := set(s, 5);
        equation when {initial(), sample(0, 0.25)} then y = draw(id); end when; end A; end R;"""
    r = simulate(text, "R.A")
    state, wanted = np.array([0 if i == 33 else 7919 * i for i in range(1, 34)]), []
    for _ in range(4):
        y, state = _xorshift1024star(state)
        wanted.append(y)
    assert r("y", np.array([0.1, 0.3, 0.6, 0.9])) == pytest.approx(wanted, abs=0)


FILES = """
function ModelicaPrint
  input String text;
  input String file;
  external "C" ModelicaInternal_print(text, file);
end ModelicaPrint;
function keep "writes, and says so"
  input String file;
  output Boolean ok;
algorithm
  ModelicaPrint("here", file);
  ok := true;
end keep;
"""


def test_what_a_call_writes_waits_for_its_moment(tmp_path, monkeypatch) -> None:
    """All arguments are known while the model is translated, but nothing may be written then, nor if the time never comes."""
    monkeypatch.chdir(tmp_path)
    text = (
        FILES
        + """model M Boolean ok(start = false, fixed = true); equation when time > 0.5 then ok = keep("a.txt"); end when;
      when time > 2 then ModelicaPrint("never", "b.txt"); end when; end M;"""
    )
    load(text, model="M")
    assert not list(tmp_path.iterdir())
    r = simulate(text, model="M")
    assert [f.name for f in tmp_path.iterdir()] == ["a.txt"] and r("ok", 0.4) == 0 and r("ok", 0.6) == 1


def test_a_result_that_nobody_uses_does_not_stop_the_call(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    simulate(FILES + """model M algorithm when terminal() then keep("end.txt"); end when; end M;""", model="M")
    assert (tmp_path / "end.txt").read_text().split() == ["here"]
