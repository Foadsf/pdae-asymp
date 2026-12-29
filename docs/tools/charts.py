"""How the charts of this site look. A chart compares numbers; what exists in space is drawn by studio.py.

    from charts import chart, panels

    def draw(fig, c):                      # c has the colours of the page: c.ink, c.soft, c.grid, c.paper, c.blue, ...
        left, right = panels(fig, 2)       # beside each other, or below each other on a phone
        left.plot(x, y, color=c.blue)

    chart("name", draw)

Every chart is written four times: `name.webp` for the light page, `name-dark.webp` for the dark one, and both again
as `name-tall.webp` and `name-tall-dark.webp` for phones, where the letters would be too small otherwise. One without
letters needs no dark version. `moving` makes films in the same way, always on the dark stage. The background is that of the page. docs/lib/media.js chooses. The solution is computed once, before `chart`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
import io
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from studio import film

OUT = Path(__file__).parents[2] / "docs/modules/ROOT/images"
FONTS = [f for f in ("Segoe UI", "Helvetica Neue", "Roboto", "Arial", "DejaVu Sans") if f in {k.name for k in font_manager.fontManager.ttflist}]


@dataclass(frozen=True)
class Colours:
    dark: bool
    paper: str  # of the page behind the chart
    ink: str
    soft: str  # labels of the axes
    grid: str
    fill: str  # areas that only mark a range
    blue: str
    orange: str
    green: str
    violet: str

    @property
    def series(self) -> tuple[str, ...]:
        return self.blue, self.orange, self.green, self.violet


LIGHT = Colours(False, "#fffefb", "#1d2530", "#566070", "#e3e7ec", "#eef1f5", "#257de0", "#f47230", "#00a583", "#7a4fe0")
DARK = Colours(True, "#16171b", "#e8ecf2", "#a4aebc", "#2f353f", "#22262e", "#338ced", "#e76624", "#00a888", "#9a7cf5")


def _style(c: Colours) -> dict:
    return {
        "font.family": FONTS, "font.size": 10, "axes.unicode_minus": True, "mathtext.fontset": "dejavusans",
        "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
        "text.color": c.ink, "axes.labelcolor": c.soft, "xtick.color": c.soft, "ytick.color": c.soft,
        "axes.edgecolor": c.grid, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
        "axes.grid": True, "grid.color": c.grid, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.markersize": 7, "lines.markeredgecolor": c.paper, "lines.markeredgewidth": 1.4,
        "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 10, "axes.titlecolor": c.ink,
        "legend.frameon": False, "legend.fontsize": 10, "legend.handlelength": 1.4, "legend.labelcolor": c.ink,
    }  # fmt: skip


def panels(fig, count: int = 2, shares: tuple[float, ...] | None = None, **options) -> np.ndarray:
    """Axes beside each other, or below each other when the figure is narrow. `shares` are the widths beside each other."""
    if fig.get_figwidth() > 5:
        return fig.subplots(1, count, width_ratios=shares, **options)
    fig.get_layout_engine().set(h_pad=0.1, hspace=0.04)
    return fig.subplots(count, 1, **options)


def narrow(fig) -> bool:
    return fig.get_figwidth() < 5


def chart(name: str, draw: Callable, high: float = 3.7, tall: float = 3.2, folder: Path | None = None) -> None:
    """`high` and `tall` are the heights in inches of the chart for a wide page (8 inches) and for a phone (3.6 inches).
    One inch is about 96 pixels of the page, so 10 points are the size of its small letters."""
    folder = folder or (Path(os.environ["STUDIO_CACHE"]) if os.environ.get("STUDIO_DRAFT") == "0" else OUT)
    size, light = 0, None
    for phone, box, fine in ((False, (8, high), 200), (True, (3.6, tall), 300)):
        for c in (LIGHT, DARK):
            with plt.rc_context(_style(c)):
                fig = plt.figure(figsize=box, layout="constrained")
                draw(fig, c)
                with io.BytesIO() as big:  # drawn twice as large and scaled down, so that no edge shows steps
                    fig.savefig(big, dpi=2 * fine, format="png")
                    picture = Image.open(big).convert("RGBa")  # weighted with the cover, so that edges get no dark rim
                    picture = picture.resize((picture.width // 2, picture.height // 2), Image.Resampling.BOX).convert("RGBA")
                plt.close(fig)
            path = folder / f"{name}{'-tall' if phone else ''}{'-dark' if c.dark else ''}.webp"
            if c.dark and np.array_equal(light, picture):  # a field that fills its frame is the same on both pages
                path.unlink(missing_ok=True)
                continue
            light = np.asarray(picture)
            picture.save(path, lossless=False, quality=90, method=6, alpha_quality=100)
            size += path.stat().st_size
    print(f"  {name}: {size / 1024:.0f} kB", flush=True)

STAGE = Colours(True, "#0d1017", "#e8ecf2", "#a4aebc", "#252b36", "#1a2029", "#3f97f2", "#f0803c", "#10b896", "#a58bfa")


def _shot(fig, draw: Callable[[int], None], k: int) -> np.ndarray:
    """Picture number k, drawn twice as large and scaled down, so that no edge shows steps."""
    draw(k)
    fig.canvas.draw()
    fig.set_layout_engine("none")  # the axes keep their places from the first picture on
    picture = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    return np.asarray(picture.resize(tuple(n // 4 * 2 for n in picture.size), Image.Resampling.BOX))


def moving(name: str, build: Callable, frames: int, high: float = 4.4, tall: float = 4.6, still: int = 0, fps: int = 30) -> None:
    """A chart that moves, on the dark stage of the films, for wide pages (`name.mp4`) and for phones (`name-tall.mp4`).
    `build(fig, c)` draws what stays and returns a function that puts the picture with number k into the figure.
    STUDIO_DRAFT=0 writes one picture of each into the folder STUDIO_CACHE."""
    draft = os.environ.get("STUDIO_DRAFT") == "0"
    for end, box, fine in (("", (8, high), 160), ("-tall", (3.6, tall), 200)):
        with plt.rc_context({**_style(STAGE), "figure.facecolor": STAGE.paper, "savefig.facecolor": STAGE.paper}):
            fig = plt.figure(figsize=box, dpi=2 * fine, layout="constrained")
            fig.get_layout_engine().set(w_pad=0.16, h_pad=0.14)
            draw = build(fig, STAGE)

            if draft:
                Image.fromarray(_shot(fig, draw, still)).save(Path(os.environ["STUDIO_CACHE"]) / f"{name}{end}.png")
            else:
                film(f"{name}{end}", partial(_shot, fig, draw), frames, still=still, fps=fps)
            plt.close(fig)
