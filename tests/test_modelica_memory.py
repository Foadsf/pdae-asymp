"""The compiled kernel without enough memory: an exception, never a crash.

A copy of the kernel is compiled in which a chosen request for memory is refused. Each model runs once for many of its
requests in another process, which would end without a word if the kernel used memory that it did not get.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from pdae_asymp.modelica import kernel

SOURCE = Path(kernel.__file__).with_name("_kernel.c")

MODELS = {
    "sparse equations, a loop of decisions and events": (
        """model M
  Real x(start=1, fixed=true); Real u[6]; Real i; Boolean on(start=false, fixed=true); discrete Integer n(start=0, fixed=true);
equation
  der(x) = -x + 0.1*u[1];
  u[1] = 1 + 0.1*u[2] + 0.01*u[1]^3;
  for k in 2:5 loop u[k] = 0.3*u[k-1] + 0.2*u[k+1] + 0.01*u[k]^3; end for;
  u[6] = 0.1*u[5] + x;
  i = if on then 2*x else x; on = i > 0.8;
  when sample(0.2, 0.2) then n = pre(n) + 1; end when;
end M;""",
        "",
    ),
    "the implicit method": (
        "model M Real x(start=1, fixed=true); Real y(start=0, fixed=true);\n"
        "equation der(x) = -2000*(x - cos(time)); der(y) = x - y; end M;",
        "implicit",
    ),
    "functions with loops, a singular block": (
        """package P
  function root input Real u; output Real y;
  algorithm y := 1 + u; while abs(y*y - u) > 1e-13*(1 + u) loop y := (y + u/y)/2; end while; end root;
  model M Real x(start=1, fixed=true); Real a, b, c;
  equation der(x) = -root(1 + x); a + b = x; c*(a + b) = c*x; c = 1 + 0*a; end M;
end P;""",
        "",
    ),
    "constraints and a delay": (
        """model M
  Real x(start=1, fixed=true), y, v(start=0, fixed=true), w, f, d, c;
equation
  x^2 + y^2 = 1; der(x) = v; der(y) = w; der(v) = f*x; der(w) = f*y - 9.81;
  d = delay(x, 0.1); c = d + 1;
end M;""",
        "",
    ),
}

CHILD = """
import ctypes, json, sys
from pdae_asymp.modelica import kernel
from pdae_asymp.modelica.api import load
from pdae_asymp.modelica.simulate import simulate
text, method, single = json.loads(sys.argv[1])
lib = kernel.library()
assert kernel.compiled()
refuse, every, requests = (ctypes.c_int.in_dll(lib, n) for n in ("pm_refuse", "pm_refuse_all", "pm_requests"))
flat = load(text)
def run():
    simulate(flat, stop=0.5, method=method)
run()
requests.value = 0
run()
total = requests.value
every.value = not single
cases = sorted(set(range(min(total, 150))) | set(range(0, total, max(1, total // 100))))
told = 0
for k in cases:
    print(k, flush=True)
    refuse.value = k
    try:
        run()
    except MemoryError as exc:
        assert "not enough memory" in str(exc), exc
        told += 1
    except ValueError as exc:  # the past of a delay has a message of its own
        assert "No memory is left" in str(exc), exc
        told += 1
    else:
        print("not told", k, flush=True)
    refuse.value = -1
run()
print("told", told, "of", len(cases), "total", total, flush=True)
assert told == len(cases) and total > 20
"""


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = next(filter(None, map(shutil.which, ("clang", "gcc", "cc"))), None)
    if compiler is None:
        pytest.skip("no C compiler")
    out = tmp_path_factory.mktemp("kernel") / "_kernel.so"
    command = [compiler, "-shared", "-O1", "-std=c99", "-DPM_TEST_MEMORY", "-o", str(out), str(SOURCE)]
    command += [] if os.name == "nt" else ["-fPIC", "-lm"]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return out


@pytest.mark.parametrize("single", [True, False], ids=["one request", "all later requests"])
@pytest.mark.parametrize("name", MODELS)
def test_a_refused_request_is_an_exception(name: str, single: bool, library: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-c", CHILD, json.dumps([*MODELS[name], single])], capture_output=True, text=True, timeout=600,
        env=os.environ | {"PDAE_ASYMP_KERNEL": str(library)}, cwd=SOURCE.parents[2],
    )  # fmt: skip
    assert done.returncode == 0, f"exit status {done.returncode}\n{done.stdout[-600:]}\n{done.stderr[-2500:]}"
