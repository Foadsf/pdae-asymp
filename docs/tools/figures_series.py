"""Figures and the table of the tutorial about the choice of a series.

    python docs/tools/figures_series.py        # everything
    python docs/tools/figures_series.py choice   # only this

The same conventions as figures.py. The table shows the results of series_cases.py, which has to run before.
"""

from __future__ import annotations

import json
import sys

from charts import chart, narrow, panels
from figures import ROOT
import numpy as np
from series_cases import CASES, RESULTS

from pdae_asymp import TaylorConfig, parse_modelica_source, solve


def errors(case: dict, choice: dict | None, steps: list[dict]) -> tuple[list[int], list[float]]:
    """Number of coefficients and largest true error for one degree or one tolerance after another."""
    model = parse_modelica_source(case["model"])
    rng = np.random.default_rng(12)
    points = {n: d.start + (d.end - d.start) * rng.random(1500) for n, d in model.domains.items()}
    exact = case["exact"](*points.values())
    count, error = [], []
    for step in steps:
        s = solve(model, "polynomial", taylor=TaylorConfig(**({"basis": choice, "tol": 1e-12} | step)))
        if count and s.raw.info["coefficients"] == count[-1]:
            continue
        count.append(s.raw.info["coefficients"])
        error.append(max(np.max(np.abs(s(**points)["u"] - exact)) / np.max(np.abs(exact)), 1e-16))
    print(f"  {case['title']}, {choice or 'powers'}: " + " ".join(f"{i}:{j:.0e}" for i, j in zip(count, error)))
    return count, error


def choice() -> None:
    # The program divides the functions between two coordinates itself, so the wall is solved for one tolerance after another.
    few = [{"degree": n} for n in (4, 6, 8, 10, 12, 14, 17, 20, 24, 28, 32, 36, 40)]
    finer = [{"tol": 10.0**-n} for n in range(1, 13)]
    many = [{"degree": n} for n in (4, 5, 6, 8, 10, 12, 14, 16, 18, 20)]
    wanted = (
        (0, "wall", None, few, 0, "powers"),
        (0, "wall", {"t": "fourier"}, finer, 1, "Fourier in time, powers in space"),
        (1, "plain", None, many, 0, "powers"),
        (1, "plain", {"x": "fourier"}, many, 1, "Fourier"),
        (1, "plain", {"x": "fourier+powers"}, many, 2, "Fourier and a few powers"),
    )
    lines = [(panel, errors(CASES[name], series, degrees), color, label) for panel, name, series, degrees, color, label in wanted]

    def draw(fig, c) -> None:
        axes = panels(fig)
        for panel, values, color, label in lines:
            axes[panel].semilogy(*values, "o-", color=c.series[color], markersize=5.5, label=label)
        for ax, title in zip(axes, ("A day that repeats: true error", "Nothing repeats: true error")):
            ax.set(xlabel="number of coefficients", ylim=(1e-17, 1e10 if narrow(fig) else 1e7), xlim=(0, None), yticks=10.0 ** np.arange(-16, 1, 4), title=title)
            ax.legend(loc="upper right")

    chart("choose-series", draw, 3.9, 6.6)


NAMES = {"powers": "powers", "fourier": "Fourier", "fourier+powers": "Fourier and powers", "sine": "sine"}
NAMES |= {"chebyshev": "Chebyshev", "exponential": "exponential", "plane-waves": "plane waves"}


def number(value: float) -> str:
    return f"{value:.2g}" if 1e-3 < value < 1e3 else f"{value:.0e}".replace("e-0", "e-").replace("e+0", "e").replace("e+", "e")


def table() -> None:
    lines = [
        '[cols="4,4,2,2,2,2",options="header"]',
        "|===",
        "|Problem |Series |Converged |True error |Coefficients |Seconds",
        "",
    ]
    for name, case in json.loads(RESULTS.read_text(encoding="utf-8")).items():
        lines.append(f".{len(case['rows'])}+|" + case["title"].replace("u'' + 9 u", "`+u'' + 9 u+`"))
        for row in case["rows"]:
            series = NAMES.get(row["series"])
            if not series:
                pairs = [part.split(" = ") for part in row["series"].split(", ")]
                kinds = {NAMES[kind] for _, kind in pairs}
                each = ", ".join(f"{NAMES[kind]} in `{axis}`" for axis, kind in pairs)
                series = kinds.pop() if len(kinds) == 1 and len(pairs) == len(CASES[name]["choices"][-1]) > 1 else each
            done = "yes" if row["status"] == "converged" else "**no**"
            lines.append(f"|{series} |{done} |{number(row['error'])} |{row['coefficients']} |{row['seconds']:g}")
        lines.append("")
    path = ROOT / "docs/modules/ROOT/partials/series-table.adoc"
    path.write_text("\n".join([*lines[:-1], "|==="]) + "\n", encoding="utf-8", newline="\n")
    print(f"  {path.name}: {len(lines)} lines")


ALL = {f.__name__: f for f in (choice, table)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
