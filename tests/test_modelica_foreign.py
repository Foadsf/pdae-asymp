"""External functions in C, which only run if the user allows foreign code."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from pdae_asymp.cli import main
from pdae_asymp.modelica.api import simulate
from pdae_asymp.modelica.graph import ModelError

FILE = Path(__file__).with_name("foreign.mo")


@pytest.fixture(scope="module")
def compiler() -> None:
    """A C compiler that makes libraries for this Python."""
    if not any(map(shutil.which, ("clang", "gcc", "cc"))):
        pytest.skip("There is no C compiler.")
    try:
        simulate(FILE, "T", foreign=True)
    except ModelError as exc:
        if "could not be translated" in str(exc):
            pytest.skip(str(exc))


def test_foreign_code_is_refused_unless_it_is_allowed() -> None:
    with pytest.raises(ModelError, match="iincr.*foreign=True or --foreign-code"):
        simulate(FILE, "T")


def test_arguments_and_results_of_all_kinds(compiler: None) -> None:
    r = simulate(FILE, "T", foreign=True, stop=1.05)
    found = {n: float(r(n, 1.0)) for n in ("p", "a[1]", "a[2]", "s", "ok", "z")}
    assert found == {"p": 112, "a[1]": 3, "a[2]": 6, "s": 32, "ok": 1, "z": 0}  # 10*3 + 2: matrices by rows
    assert r("q", [0.05, 0.15, 1.0]).tolist() == [0, 3, 30]  # the object keeps its numbers


def test_an_error_in_c_is_a_message(compiler: None) -> None:
    with pytest.raises(ModelError, match="too large: 2.5"):
        simulate(FILE, "T", foreign=True, parameters={"level": 2.5})


def test_code_that_is_no_c(compiler: None) -> None:
    text = """model A
      function f input Real x; output Real y; external "C" y = f(x) annotation(
        Include = "double f(double x) { return y; }"); end f;
      Real x = f(1.0); end A;"""
    with pytest.raises(ModelError, match="'f' could not be translated"):
        simulate(text, foreign=True)


def test_a_result_that_would_need_derivatives_is_refused(compiler: None) -> None:
    text = """model A
      function f input Real x; output Real y; external "C" y = f(x) annotation(
        Include = "double f(double x) { return x*x; }"); end f;
      Real x(start = 1, fixed = true); equation der(x) = -f(x); end A;"""
    with pytest.raises((ModelError, NotImplementedError), match="f"):
        simulate(text, foreign=True)


def test_the_option_of_the_command_line(compiler: None, capsys: pytest.CaptureFixture) -> None:
    assert main([str(FILE), "--model", "T", "--foreign-code", "--show", "s", "--eval", "0.5"]) == 0
    assert "32" in capsys.readouterr().out
    assert main([str(FILE), "--model", "T", "--show", "s"]) != 0
    assert "--foreign-code" in capsys.readouterr().err


LAST = """
import sys, weakref
weakref.finalize(sys, int)  # what a library may do: the finalizers then run after the functions of atexit
from pdae_asymp.modelica.api import simulate
text = r'''model A
  class Pen extends ExternalObject;
    function constructor input String name; output Pen pen; external "C" pen = pen_new(name) annotation(Include = "
      #include <stdlib.h>
      #include <string.h>
      static void *pen_new(const char *name) { return strcpy(malloc(strlen(name) + 1), name); }"); end constructor;
    function destructor input Pen pen; external "C" pen_end(pen) annotation(Include = "
      #include <stdio.h>
      static void pen_end(void *pen) { FILE *f = fopen(pen, \\"w\\"); fputs(\\"closed\\", f); fclose(f); }"); end destructor;
  end Pen;
  function busy input Pen pen; output Integer y; external "C" y = pen_busy(pen) annotation(Include = "
      static int pen_busy(void *pen) { return pen != 0; }"); end busy;
  parameter String name; Pen pen = Pen(name); Integer x = busy(pen);
end A;'''
result = simulate(text, "A", foreign=True, parameters={"name": f'"{sys.argv[1]}"'})
"""


def test_destructors_run_at_the_end_of_the_program(compiler: None, tmp_path: Path) -> None:
    file = tmp_path / "pen.txt"
    done = subprocess.run([sys.executable, "-c", LAST, file.as_posix()], capture_output=True, text=True, timeout=300)
    assert (done.returncode, done.stderr) == (0, "") and file.read_text() == "closed"
