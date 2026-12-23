"""Figures and the table of the tutorial about coordinate systems.

    python docs/tools/figures_coordinates.py              # everything
    python docs/tools/figures_coordinates.py off_centre   # only this

The same conventions as figures.py. The table shows the results of coordinate_cases.py, which has to run before.
"""

from __future__ import annotations

import json
import sys

from coordinate_cases import RESULTS, elliptic_modes
from figures import DOCS, HEAT, MUTED, ROOT, SIGNED, bar, paint, plt, save
from figures_language import solved
from figures_series import number
from matplotlib.path import Path as Outline
import numpy as np
from scipy.ndimage import binary_dilation


def pixels(outlines: list[np.ndarray], solution, name: str, places, n: int = 900, pad: float = 0.02):
    """Values on pixels in and just around closed curves, for `paint`. `places(x, y)` gives the coordinates of a pixel."""
    domains = solution.model.domains
    path = Outline.make_compound_path(*(Outline(line, closed=True) for line in outlines))
    lo, hi = outlines[0].min(0), outlines[0].max(0)
    margin = pad * (hi - lo).max()
    step = ((hi - lo).max() + 2 * margin) / n
    x, y = np.meshgrid(np.arange(lo[0] - margin, hi[0] + margin, step), np.arange(lo[1] - margin, hi[1] + margin, step))
    spots = np.column_stack([x.ravel(), y.ravel()])
    inside = np.sum([Outline(line).contains_points(spots) for line in outlines], axis=0).reshape(x.shape) == 1
    near = binary_dilation(inside, iterations=3)
    own = {k: np.clip(v, domains[k].start, domains[k].end) for k, v in places(x[near], y[near]).items()}
    z = np.full(x.shape, np.nan)
    z[near] = solution(**own)[name]
    return x, y, z, inside, path


def around(centre: float, a: float, b: float) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, 2001)
    return np.column_stack([centre + a * np.cos(t), b * np.sin(t)])


def bipolar(a: float):
    """tau + i sigma of a place; the temperature depends on tau only."""
    return lambda x, y: {
        "tau": np.arctanh(2 * a * x / (a**2 + x**2 + y**2)),
        "sigma": np.mod(np.arctan2(2 * a * y, x**2 + y**2 - a**2), 2 * np.pi),
    }


def elliptic(x: np.ndarray, y: np.ndarray, c: float = 1.5) -> dict[str, np.ndarray]:
    w = np.arccosh((x + 1j * y) / c)
    return {"mu": np.abs(w.real), "nu": np.mod(np.sign(w.real + 1e-300) * w.imag, 2 * np.pi)}


def off_centre() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.9), layout="constrained")
    middle = 2 * np.pi / np.log(2)
    for ax, e in zip(axes, (0.2, 0.5, 0.8)):
        s = solved(DOCS / "off_centre.pmo", params={"e": e})
        flow = s.integral("at(tau = asinh(a/ri)): pder(T, n)")
        a = np.sqrt((3 - e**2) ** 2 - 4 * e**2) / (2 * e)
        rings = [around(np.hypot(a, r), r, r) for r in (2.0, 1.0)]
        image = paint(ax, pixels(rings, s, "T", bipolar(a)), HEAT, 0, 1, levels=np.arange(0.2, 0.9, 0.2))
        print(
            f"  e = {e}: flow {flow:.8f}, exact {2 * np.pi / np.arccosh((5 - e**2) / 4):.8f}, {flow / middle - 1:+.1%} against the middle"
        )
        ax.set_title(f"{e:g} off centre: {100 * (flow / middle - 1):.0f} % more heat")
    bar(fig, image, axes, "temperature")
    save(fig, "off-centre")


def drum() -> None:
    s = solved(DOCS / "elliptic_drum.pmo")
    exact = elliptic_modes(6)
    print("  largest error of the eigenvalues", max(abs(np.real(v) - w) for v, w in zip(s.eigenvalues, exact)))
    rim = [around(0, 1.5 * np.cosh(1), 1.5 * np.sinh(1))]
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.6), layout="constrained")
    for k, ax in enumerate(axes.flat):
        data = pixels(rim, s, f"u#{k + 1}", elliptic)
        top = np.nanmax(np.abs(data[2]))
        paint(ax, data, SIGNED, -top, top)
        tone = np.sqrt(np.real(s.eigenvalues[k] / s.eigenvalues[0]))
        ax.set_title(f"{tone:.3f}", color=MUTED, loc="center")
    save(fig, "elliptic-drum")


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


ALL = {f.__name__: f for f in (off_centre, drum, table)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
