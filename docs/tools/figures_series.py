"""Figures and the table of the tutorial about the choice of a series.

    python docs/tools/figures_series.py        # everything
    python docs/tools/figures_series.py pool   # only this

The same conventions as figures.py. The table shows the results of series_cases.py, which has to run before.
"""

from __future__ import annotations

import json
import sys

from figures import AQUA, BLUE, DOCS, ORANGE, PAPER, ROOT, SIGNED, bar, field_on, paint, plt, save
from figures_language import solved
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.3), layout="constrained", sharey=True)
    # The program divides the functions between two coordinates itself, so the wall is solved for one tolerance after another.
    few = [{"degree": n} for n in (4, 6, 8, 10, 12, 14, 17, 20, 24, 28, 32, 36, 40)]
    finer = [{"tol": 10.0**-n} for n in range(1, 13)]
    many = [{"degree": n} for n in (2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20)]
    lines = (
        (a, "wall", None, few, BLUE, "powers"),
        (a, "wall", {"t": "fourier"}, finer, ORANGE, "Fourier in time, powers in space"),
        (b, "plain", None, many[2:], BLUE, "powers"),
        (b, "plain", {"x": "fourier"}, many, ORANGE, "Fourier"),
        (b, "plain", {"x": "fourier+powers"}, many, AQUA, "Fourier and a few powers"),
    )
    for ax, name, series, degrees, color, label in lines:
        ax.semilogy(*errors(CASES[name], series, degrees), "o-", color=color, markersize=6, markeredgecolor=PAPER, label=label)
    a.set_title("A day that repeats: true error")
    b.set_title("Nothing repeats: true error")
    for ax in (a, b):
        ax.set(xlabel="number of coefficients", ylim=(1e-17, 1e6), xlim=(0, None), yticks=10.0 ** np.arange(-16, 1, 4))
        ax.legend(loc="upper right")
    save(fig, "choose-series")


def pool() -> None:
    s = solved(DOCS / "shaken_pool.pmo", basis="plane-waves")
    part = s.model.geometries["Pool"].geometry
    dx, dy = (s.model.domains[n] for n in ("x", "y"))
    data = field_on(part, lambda x, y: s(x=np.clip(x, dx.start, dx.end), y=np.clip(y, dy.start, dy.end))["u"], n=1400)
    top = np.max(np.abs(data[2][data[3]]))
    print(f"  largest height {top:.3f}")
    fig, ax = plt.subplots(figsize=(7.6, 5.2), layout="constrained")
    image = paint(ax, data, SIGNED, -top, top)
    bar(fig, image, ax, "height of the water, rim = 1")
    save(fig, "shaken-pool")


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


ALL = {f.__name__: f for f in (choice, pool, table)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
