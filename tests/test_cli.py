"""End-to-end CLI tests for pdae-asymp."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import pytest

from pdae_asymp.cli import main

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_cli_wave_1d_json_and_eval(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            str(EXAMPLES_DIR / "wave_1d.pmo"),
            "--show-recurrence",
            "--verify",
            "--eval",
            "x1=0.5,x2=0.25",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["model"] == "Wave1D"
    assert data["status"] == "unique"
    # 0.5^2 + 2*0.5*0.25 + 0.5 + 0.25^2 + 0.25 = 1.3125
    assert float(data["evaluation"]["u"]) == pytest.approx(1.3125)
    assert data["residuals"]["max_pde"] == 0.0
    assert len(data["recurrences"]) == 1


def test_cli_formats_latex_python_and_output_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_tex = tmp_path / "sol.tex"
    rc = main(
        [
            str(EXAMPLES_DIR / "riccati_ode.pmo"),
            "--pade",
            "3,3",
            "--format",
            "latex",
            "-o",
            str(out_tex),
        ]
    )
    assert rc == 0
    tex = out_tex.read_text(encoding="utf-8")
    assert "\\approx" in tex
    assert "Pad\\'e" in tex

    rc_py = main([str(EXAMPLES_DIR / "wave_1d.pmo"), "--format", "python"])
    assert rc_py == 0
    py_out = capsys.readouterr().out
    assert "import sympy as sp" in py_out
    assert "u = " in py_out


def test_cli_inspect_step_and_export_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_insp = main([str(EXAMPLES_DIR / "heat_cylinder.pmo"), "--inspect-step"])
    assert rc_insp == 0
    insp = capsys.readouterr().out
    assert "Omega.wall" in insp
    assert "Omega.inlet" in insp
    assert "Omega.outlet" in insp

    csv_path = tmp_path / "disk.csv"
    rc_csv = main(
        [
            str(EXAMPLES_DIR / "laplace_disk.pmo"),
            "--step-param",
            "R=1.0",
            "--verify",
            "--export-csv",
            str(csv_path),
            "--grid-points",
            "5",
        ]
    )
    assert rc_csv == 0
    capsys.readouterr()
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["x", "y", "u"]
    # 5x5 square grid has corners (+-1, +-1) outside unit disk -> strictly fewer than 25 points
    assert 1 < len(rows) - 1 < 25


def test_cli_error_and_inconsistent_exit_codes(tmp_path: Path) -> None:
    rc_missing = main([str(tmp_path / "missing.pmo")])
    assert rc_missing == 1

    bad_pmo = tmp_path / "bad.pmo"
    bad_pmo.write_text(
        """
        model Bad
          domain Real x(order=2);
          field Real u(x);
        equation
          pder(u, x) = 0;
        boundary equation
          u(0) = 1;
          u(1) = 2;
        end Bad;
        """,
        encoding="utf-8",
    )
    rc_inconsistent = main([str(bad_pmo)])
    assert rc_inconsistent == 2


def test_cli_subprocess_module_invocation() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pdae_asymp",
            "examples/heat_cylinder.pmo",
            "--step-param",
            "L=4.0",
            "--verify",
        ],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert ("T(x, y, z) = 25*z + 300" in proc.stdout) or ("T(x, y, z) = 25.0*z + 300" in proc.stdout)
    assert "Max PDE/algebraic residual : 0.000e+00" in proc.stdout
    assert "Max BC/IC residual         : 0.000e+00" in proc.stdout
