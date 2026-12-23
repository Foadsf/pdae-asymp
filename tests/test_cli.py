"""End-to-end CLI tests for pdae-asymp."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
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


def run(capsys, *args: str) -> tuple[int, str, str]:
    code = main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_cli_polynomial_json_and_compare(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(
        capsys,
        str(EXAMPLES_DIR / "boundary_layer.pmo"),
        "-p",
        "eps=0.05",
        "--eval",
        "x=0.05",
        "--eval",
        "x=1/2",
        "--compare",
        "u=(1-exp(-x/eps))/(1-exp(-1/eps))",
        "--format",
        "json",
    )
    data = json.loads(out)
    assert code == 0
    assert data["method"] == "polynomial"
    assert data["status"] == "converged"
    assert data["evaluation"][0]["u"] == pytest.approx(0.632120558, rel=1e-6)
    assert data["comparison"]["u"] < 1e-6


def test_cli_eigen_and_csv(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "modes.csv"
    code, out, _ = run(
        capsys, str(EXAMPLES_DIR / "cantilever_modes.pmo"), "--eigenvalues", "2", "--export-csv", str(target)
    )
    assert code == 0
    assert "12.36236" in out
    assert target.read_text().splitlines()[0] == "x,w#1,w#2"


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["bessel.pmo", "-m", "frobenius", "-c", "0"], "log(x)"),
        (["airy.pmo", "-m", "wkb"], "x**(1/4)"),
        (["weakly_nonlinear.pmo", "--perturb", "eps=1", "-m", "series"], "Expansion in eps"),
        (["riccati_ode.pmo", "-m", "exact"], "tan(t)"),
        (["riccati_ode.pmo", "-m", "taylor", "-n", "5"], "2*t**5/15"),
        (["pendulum.mo", "--check"], "DAE index     : 3"),
    ],
)
def test_cli_methods(args: list[str], expected: str, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, str(EXAMPLES_DIR / args[0]), *args[1:])
    assert code == 0, err
    assert expected in out


def test_cli_python_output_runs(capsys: pytest.CaptureFixture[str]) -> None:
    _, out, _ = run(capsys, str(EXAMPLES_DIR / "riccati_ode.pmo"), "-m", "exact", "--format", "python")
    scope: dict = {}
    exec(out, scope)
    assert str(scope["y"]) == "tan(t)"


def test_cli_plot(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("matplotlib")
    for name in ("decay.mo", "heat_rod.pmo", "laplace_disk.pmo"):
        target = tmp_path / f"{name}.png"
        assert run(capsys, str(EXAMPLES_DIR / name), "--plot", str(target))[0] == 0
        assert target.stat().st_size > 5000
    model, target = tmp_path / "string.pmo", tmp_path / "string.png"  # each eigenfunction gets a panel
    model.write_text("model M domain Real x(end=1); field Real u(x); eigenvalue Real k; equation pder(u,x,2) = -k*u; "
                     "boundary equation u(0) = 0; u(1) = 0; end M;")  # fmt: skip
    assert run(capsys, str(model), "--plot", str(target))[0] == 0
    assert target.stat().st_size > 5000


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model = tmp_path / "m.pmo"
    head = "model M domain Real t(end=2); field Real y(t); equation "
    model.write_text(head + "der(y)=1+y^2; initial equation y(0)=0; end M;")
    code, _, err = run(capsys, str(model), "-m", "polynomial")
    assert (code, "1.57" in err) == (3, True)
    model.write_text(head + "der(y)=y; end M;")
    assert run(capsys, str(model), "-m", "polynomial")[0] == 2
    model.write_text(head + "der(y)=q; end M;")
    assert run(capsys, str(model))[0] == 1
    assert run(capsys, str(EXAMPLES_DIR / "decay.mo"), "-p", "nope=1")[0] == 1
    assert run(capsys, str(EXAMPLES_DIR / "decay.mo"), "--eval", "time=99")[0] == 1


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


R_END = 1 + 0.3 * np.sin(2)  # of the breathing disk at time 1


@pytest.mark.parametrize(
    "name, radii, within, beyond",
    [
        ("annulus.pmo", (1, 2), (1.0, 1.0), (0.6, 0.6)),
        ("heat_cylinder.pmo", (1,), (0.7, 0.7), (0.72, 0.72)),
        ("breathing_disk.pmo", (R_END,), (0.89, 0.89), (0.91, 0.91)),
    ],
)
def test_pictures_end_on_the_outline(name: str, radii: tuple, within: tuple, beyond: tuple) -> None:
    """The edge in a picture is the curve of the part, not the edge of a pixel; for a body, that of the cut."""
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import PathPatch
    from pdae_asymp import parse_modelica_file
    from pdae_asymp.report import _shape, inside_parts

    model = parse_modelica_file(EXAMPLES_DIR / name)
    x, y = np.meshgrid(*(np.linspace(model.domains[n].start, model.domains[n].end, 90) for n in ("x", "y")))
    rest = {n: d.end if n == "t" else 0.5 * (d.start + d.end) for n, d in model.domains.items()}
    points = {n: np.full(x.size, v) for n, v in rest.items()} | {"x": x.ravel(), "y": y.ravel()}
    shape = _shape(model, points, x, y, inside_parts(model, points).reshape(x.shape), ("x", "y"))
    (ring,) = shape.rings
    off = np.min([np.abs(np.hypot(*ring.T) - r) for r in radii], axis=0)
    if name == "annulus.pmo":  # two of its edges are straight
        off = np.minimum(off, np.min(np.abs(ring), axis=1))
    assert off.max() < 2e-4
    fig = Figure(figsize=(8, 8), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(-2, 2), ylim=(-2, 2))
    ax.set_axis_off()
    ax.add_patch(PathPatch(shape.outside, facecolor="black", edgecolor="none"))
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba())[::-1, :, 0]
    dark = [pixels[int((b + 2) * 200), int((a + 2) * 200)] < 128 for a, b in (within, beyond)]
    assert dark == [False, True]  # what lies beyond is covered, the part is not
