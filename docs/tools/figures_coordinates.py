"""The table of the tutorial about coordinate systems, and the coordinates of its pictures.

    python docs/tools/figures_coordinates.py

figures_parts.py draws the pipes, figures_surfaces.py the drum. The table shows the results of coordinate_cases.py, which has to run before.
"""

from __future__ import annotations

import json
import sys

from coordinate_cases import RESULTS
from figures import ROOT
from figures_series import number
from matplotlib.path import Path as Outline
import numpy as np


def circles(a: float) -> Outline:
    """The section of insulation of radius 2 around a pipe of radius 1, where bipolar coordinates with the poles +-a put it."""
    t = np.linspace(0, 2 * np.pi, 1441)
    rings = [np.column_stack([np.hypot(a, r) + r * np.cos(t), r * np.sin(t)]) for r in (2.0, 1.0)]
    return Outline.make_compound_path(Outline(rings[0]), Outline(rings[1][::-1]))


def bipolar(a: float):
    """tau + i sigma of a place; the temperature depends on tau only."""
    return lambda x, y: {
        "tau": np.arctanh(2 * a * x / (a**2 + x**2 + y**2)),
        "sigma": np.mod(np.arctan2(2 * a * y, x**2 + y**2 - a**2), 2 * np.pi),
    }


def table() -> None:
    lines = [
        '[cols="4,4,2,2,2,2",options="header"]',
        "|===",
        "|Problem |Coordinates |Converged |True error |Coefficients |Seconds",
        "",
    ]
    for case in json.loads(RESULTS.read_text(encoding="utf-8")).values():
        title, comma, formula = case["title"].partition(", u = ")
        lines.append(f".{len(case['rows'])}+|{title}" + (f", `+u = {formula}+`" if comma else ""))
        for row in case["rows"]:
            done = "yes" if row["status"] == "converged" else "**no**"
            lines.append(f"|{row['coordinates']} |{done} |{number(row['error'])} |{row['coefficients']} |{row['seconds']:g}")
        lines.append("")
    path = ROOT / "docs/modules/ROOT/partials/coordinate-table.adoc"
    path.write_text("\n".join([*lines[:-1], "|==="]) + "\n", encoding="utf-8", newline="\n")
    print(f"  {path.name}: {len(lines)} lines")


ALL = {f.__name__: f for f in (table,)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
