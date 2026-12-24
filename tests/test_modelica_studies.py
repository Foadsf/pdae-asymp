"""Many cases of one model: a single translation for all of them, and the same results as one by one."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pdae_asymp.cli import main
from pdae_asymp.modelica import studies
from pdae_asymp.modelica.api import simulate
from pdae_asymp.modelica.graph import ModelError
from pdae_asymp.modelica.studies import study

RC = """
model RC
  parameter Real R = 100 "resistance"; parameter Real C = 1e-3; parameter Real tau = R*C; parameter Real v0 = 0.1*R;
  parameter Real level = 2; parameter Integer n = 2; Real v(start = v0, fixed = true); Real w[n]; Boolean high; Real z(start = 0);
equation
  tau*der(v) = 5*sin(20*time) - v; high = v > level; w = {k*v for k in 1:n};
  der(z) = if high then 1/R else v;
end RC;
"""


def alone(name: str, value: float, output: str, t: np.ndarray, text: str = RC) -> np.ndarray:
    return simulate(text, parameters={name: value})(output, t)


@pytest.mark.parametrize("name, values", [("R", [50.0, 100.0, 170.0]), ("level", [-1.0, 0.0, 4.9]), ("C", [1e-4, 5e-3])])
def test_one_translation_serves_all_cases(name: str, values: list[float]) -> None:
    t = np.linspace(0, 1, 7)
    s = study(RC, vary={name: values}, outputs=["v", "z", "w[2]", "tau"], times=t)
    assert len(s) == len(values) and not s.translated and not s.reason and not any(s.problems)
    for i, x in enumerate(values):
        for output in ("v", "z", "w[2]"):
            assert np.allclose(s[output][i], alone(name, x, output, t), rtol=1e-9, atol=1e-10), (output, x)
    assert np.allclose(s["tau"][:, 0], [(x if name == "R" else 100) * (x if name == "C" else 1e-3) for x in values])


def test_the_order_of_the_cases_does_not_matter() -> None:
    a = study(RC, vary={"R": [40, 400, 90]}, outputs=["v", "z"])
    b = study(RC, vary=[{"R": 90}, {"R": 40}, {"R": 400}], outputs=["v", "z"])
    for x in ("v", "z"):
        assert np.array_equal(a[x][:, 0], b[x][[1, 2, 0], 0])


def test_parameters_that_decide_about_the_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    text = """
    model S parameter Real p = 1; Real x; Real y(start = 1, fixed = true);
    equation if p > 1.5 then x = 2*y; else x = p*y + time; end if; der(y) = -x; end S;
    """
    s = study(text, vary={"p": [1, 2]}, outputs=["y"])
    assert np.allclose(s["y"][:, 0], [alone("p", p, "y", np.array([1.0]), text)[0] for p in (1, 2)])
    size = "model N parameter Integer n = 1; parameter Real p = 2; Real x[integer(p)] = {k*time for k in 1:integer(p)}; end N;"
    s = study(size, vary={"p": [2, 3]}, outputs=["x[2]"])
    assert s.translated == [0, 1] and s.reason and np.allclose(s["x[2]"], 2)


def test_a_case_that_needs_another_translation() -> None:
    """With k = 0 the first equation says nothing of x any more."""
    text = "model K parameter Real k = 1; Real x; Real y; equation k*x = k*y; if k > 0 then x = time; else x = 3; end if; end K;"
    s = study(text, vary={"k": [1, 2]}, outputs=["y"])
    assert np.allclose(s["y"], 1)
    bad = "model B parameter Real a = 1; Real x(start = 1, fixed = true); equation der(x) = a*x^2; end B;"
    s = study(bad, vary={"a": [0.5, 2]}, outputs=["x"])
    assert s["x"][0, 0] == pytest.approx(2) and np.isnan(s["x"][1, 0]) and s.problems[1] and not s.problems[0]


def test_wrong_requests() -> None:
    with pytest.raises(ValueError, match="same length"):
        study(RC, vary={"R": [1, 2], "C": [1]}, outputs=["v"])
    with pytest.raises(ValueError, match="same parameters"):
        study(RC, vary=[{"R": 1}, {"C": 1}], outputs=["v"])
    with pytest.raises(ValueError, match="list of names"):
        study(RC, vary={"R": [1]}, outputs="v")
    with pytest.raises(ModelError, match="no element 'Q'"):
        study(RC, vary={"Q": [1]}, outputs=["v"])
    with pytest.raises(KeyError):
        study(RC, vary={"R": [1]}, outputs=["nothing"])
    with pytest.raises(ModelError, match="cannot be replaced by a value"):
        study("model R parameter Real r = 1; Real x = r; end R; model A R r; end A;", vary={"r": [1]}, outputs=["r.x"])


def test_several_processes_give_the_same() -> None:
    values = np.linspace(50, 150, 6)
    a = study(RC, vary={"R": values}, outputs=["v", "z"])
    b = study(RC, vary={"R": values}, outputs=["v", "z"], processes=2)
    assert np.array_equal(a["v"], b["v"]) and np.array_equal(a["z"], b["z"])


def test_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file = tmp_path / "rc.mo"
    file.write_text(RC)
    table = tmp_path / "out.csv"
    options = ["--vary", "R=50:150:3", "--vary", "level=1,2,3", "--show", "v", "--eval", "time=0.5", "--eval", "time=1"]
    assert main([str(file), *options, "--export-csv", str(table)]) == 0
    text = capsys.readouterr().out
    assert "3 case(s), translated once" in text and len(text.splitlines()) == 8
    rows = table.read_text(encoding="utf-8").splitlines()
    assert rows[0] == "R,level,time,v" and len(rows) == 7
    assert float(rows[2].split(",")[3]) == pytest.approx(float(alone("R", 50, "v", np.array([1.0]))[0]))
    assert main([str(file), *options, "--format", "json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["cases"]) == 3
    assert main([str(file), "--vary", "R=a", "--show", "v"]) == 1 and "--vary expects" in capsys.readouterr().err
    assert main([str(file), "--vary", "R=1"]) == 1 and "--show" in capsys.readouterr().err
    assert main([str(file), "--engine", "fields", "--processes", "2"]) == 1 and "--engine time" in capsys.readouterr().err


def test_no_worker_is_left_in_this_process() -> None:
    assert studies._worker is None


def test_a_study_runs_to_the_last_moment_asked_for() -> None:
    text = "model D parameter Real k = 1; Real x(start = 1, fixed = true); equation der(x) = -k*x; end D;"
    t = [0.5, 2, 4]
    s = study(text, vary={"k": [0.25, 1]}, outputs=["x"], times=t)
    assert np.allclose(s["x"], np.exp(-np.outer([0.25, 1], t)), rtol=1e-9)
    size = "model N parameter Real p = 2; Real x[integer(p)] = {k*time for k in 1:integer(p)}; end N;"
    s = study(size, vary={"p": [2, 3]}, outputs=["x[2]"], times=[1, 5])  # translated for each case
    assert s.translated == [0, 1] and np.allclose(s["x[2]"], [[2, 10], [2, 10]])
    s = study(text, vary={"k": [1]}, outputs=["x"], times=t, stop=2)  # an end that is given counts
    assert np.isfinite(s["x"][0, :2]).all() and np.isnan(s["x"][0, 2])
    end = text.replace("end D;", 'when x < 0.2 then terminate("low"); end when; end D;')
    s = study(end, vary={"k": [1]}, outputs=["x"], times=t)
    assert np.isfinite(s["x"][0, 0]) and np.isnan(s["x"][0, 1:]).all()
