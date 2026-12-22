"""Draw the CAD parts used by the tutorials and export them with a real CAD kernel.

    pip install cadquery
    python docs/tools/make_step.py

The files are committed, so this is only needed to change a shape.
"""

from __future__ import annotations

from pathlib import Path
import re

import cadquery as cq
import numpy as np

OUT = Path(__file__).parents[1] / "modules/ROOT/attachments"


def export(face: cq.Workplane, name: str) -> None:
    path = OUT / f"{name}.step"
    cq.exporters.export(face, str(path))
    text = path.read_text()
    # Drop the time stamp, so that an unchanged shape gives an unchanged file.
    text = re.sub(r"(FILE_NAME\('[^']*',')[^']*", r"\g<1>2026-12-21T00:00:00", text)
    path.write_text(text, newline="\n")
    print(f"{path.name}: {text.count('EDGE_CURVE')} edges, {len(text) / 1024:.0f} kB")


def plate(outline: np.ndarray, holes: list[tuple[float, float, float]] = ()) -> cq.Workplane:
    """Planar face bounded by a smooth closed spline, with round holes."""
    wire = cq.Workplane("XY").spline([tuple(map(float, p)) for p in outline], periodic=True).wire().val()
    inner = [cq.Wire.makeCircle(r, cq.Vector(x, y, 0), cq.Vector(0, 0, 1)) for x, y, r in holes]
    return cq.Workplane(cq.Face.makeFromWires(wire, inner))


def guitar() -> cq.Workplane:
    half = [(0.0, 0.0), (0.45, 0.02), (0.80, 0.22), (0.95, 0.62), (0.82, 1.02), (0.60, 1.32), (0.62, 1.62),
            (0.70, 1.88), (0.60, 2.16), (0.32, 2.30), (0.0, 2.33)]  # fmt: skip
    other = [(-x, y) for x, y in half[-2:0:-1]]
    return plate(np.array(half + other))


def blade() -> cq.Workplane:
    theta = np.linspace(0, 2 * np.pi, 41)[:-1]
    x = 0.5 * (1 + np.cos(theta))
    camber = 0.62 * x * (1 - x)
    thickness = 0.19 * (1 - 0.55 * x) + 0.02
    y = camber + np.sin(theta) * thickness
    holes = [(0.17, 0.090, 0.060), (0.36, 0.145, 0.058), (0.55, 0.153, 0.046), (0.72, 0.125, 0.032)]
    return plate(np.column_stack([x, y]), holes)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    export(guitar(), "guitar")
    export(blade(), "blade")
