"""Draw the CAD parts used by the tutorials and export them with a real CAD kernel.

    pip install cadquery
    python docs/tools/make_step.py

The files are committed, so this is only needed to change a shape.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from pathlib import Path
import re

import cadquery as cq
import numpy as np

OUT = Path(__file__).parents[1] / "modules/ROOT/attachments"


def export(face: cq.Workplane, name: str, names: tuple[str, ...] = ()) -> None:
    """Write the STEP file; `names` label the faces of a body, or the edges of a flat part, in their order."""
    path = OUT / f"{name}.step"
    cq.exporters.export(face, str(path))
    text = path.read_text()
    # Drop the time stamp, so that an unchanged shape gives an unchanged file.
    text = re.sub(r"(FILE_NAME\('[^']*',')[^']*", r"\g<1>2026-12-21T00:00:00", text)
    kind = "ADVANCED_FACE" if text.count("ADVANCED_FACE") > 1 else "EDGE_CURVE"
    for label in names:
        text = text.replace(f"{kind}('',", f"{kind}('{label}',", 1)
    path.write_text(text, newline="\n")
    print(f"{path.name}: {text.count('EDGE_CURVE')} edges, {len(text) / 1024:.0f} kB")


def with_parameter(draw: Callable[[float], None], names: tuple[str, ...], parameter: str, value: float) -> None:
    """Let a dimension of a drawing stay open: the files get comments that bind every point that depends on it.

    The shape is drawn three times. Points that differ must follow the dimension in a straight line.
    """
    point = re.compile(r"#(\d+) = CARTESIAN_POINT\('[^']*',\(([^,()]+),([^,()]+),([^,()]+)\)\)")
    found = []
    for v in (1.3 * value, 1.7 * value, value):
        draw(v)
        found.append([{m[1]: [float(m[k]) for k in (2, 3, 4)] for m in point.finditer((OUT / f"{n}.step").read_text())} for n in names])
    for name, near, far, own in zip(names, *found):
        lines = [f"/* @param {parameter} = {value:g} */"]
        for eid, place in own.items():
            for axis, (a, b, c) in enumerate(zip(near[eid], far[eid], place)):
                slope = round((b - a) / (0.4 * value), 9)
                if abs(a + slope * 0.4 * value - b) > 1e-7 or abs(c + slope * 0.3 * value - a) > 1e-7:
                    raise ValueError(f"{name}: point #{eid} does not follow {parameter} in a straight line")
                if slope:
                    lines.append(f"/* @bind #{eid}.coordinates[{axis}] = {round(c - slope * value, 9):g} + {slope:g}*{parameter} */")
        path = OUT / f"{name}.step"
        path.write_text(path.read_text().replace("DATA;", "DATA;\n" + "\n".join(lines), 1), newline="\n")
        print(f"{name}: {len(lines) - 1} numbers follow {parameter}")


def plate(outline: np.ndarray, holes: list[tuple[float, float, float]] = ()) -> cq.Workplane:
    """Planar face bounded by a smooth closed spline, with round holes."""
    wire = cq.Workplane("XY").spline([tuple(map(float, p)) for p in outline], periodic=True).wire().val()
    inner = [cq.Wire.makeCircle(r, cq.Vector(x, y, 0), cq.Vector(0, 0, 1)) for x, y, r in holes]
    return cq.Workplane(cq.Face.makeFromWires(wire, inner))


def outline(points: list[tuple[float, float]]) -> cq.Wire:
    return cq.Workplane("XY").polyline(points).close().wire().val()


def rectangle(x0: float, y0: float, x1: float, y1: float) -> cq.Wire:
    return outline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def flat(outer: cq.Wire, *holes: cq.Wire) -> cq.Workplane:
    return cq.Workplane(cq.Face.makeFromWires(outer, list(holes)))


def ring(r: float) -> cq.Wire:
    return cq.Wire.makeCircle(r, cq.Vector(0, 0, 0), cq.Vector(0, 0, 1))


def elmer() -> None:
    """The parts of the Elmer tutorials, with the dimensions of the manual."""
    global OUT
    home, OUT = OUT, OUT / "elmer"
    OUT.mkdir(exist_ok=True)
    sides = ("south", "east", "north", "west")
    export(flat(outline([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)])), "angle")
    turn = 2 * np.pi * np.arange(5) / 5
    export(flat(outline([(float(np.cos(a)), float(np.sin(a))) for a in turn])), "pentagon")
    export(flat(rectangle(-5, -5, 5, 5), rectangle(-0.5, 0.1, 0.5, 0.2), rectangle(-0.5, -0.2, 0.5, -0.1)), "fringe",
           ("wall",) * 4 + ("plate",) * 4 + ("mirror",) * 4)  # fmt: skip
    export(flat(rectangle(0, 0, 3, 3), rectangle(1, 1, 2, 2)), "heater", ("wall",) * 4 + ("heater",) * 4)
    export(flat(ring(1)), "wire", ("skin",))
    export(flat(ring(5), ring(1)), "air", ("outside", "inside"))
    # Cavity with a source on the lower part of the left wall, and its pipe.
    export(flat(outline([(0, -0.1), (0.3, -0.1), (0.3, 0.11), (0.3, 0.19), (0.3, 0.4), (0, 0.4), (0, 0.15), (0, 0)])), "cavity",
           ("wall", "wall", "mouth", "wall", "wall", "wall", "source", "wall"))  # fmt: skip
    export(flat(rectangle(0.3, 0.11, 0.4, 0.19)), "pipe", sides)
    # Waveguide of 10 cm width with a bend between radii of 2 and 12 cm (H-plane; units of 10 cm).
    export(flat(rectangle(0.2, -1, 1.2, 0)), "guide_in", sides)
    bend = (cq.Workplane("XY").moveTo(0.2, 0).lineTo(1.2, 0).threePointArc((1.2 * 0.5**0.5,) * 2, (0, 1.2)).lineTo(0, 0.2)
            .threePointArc((0.2 * 0.5**0.5,) * 2, (0.2, 0)).close().wire().val())  # fmt: skip
    export(flat(bend), "guide_bend", ("start", "outer", "end", "inner"))
    export(flat(rectangle(-1, 0.2, 0, 1.2)), "guide_out", sides)
    export(flat(rectangle(0, -2, 4, 2)), "square4", sides)
    quarter = cq.Workplane("XY").moveTo(1, 0).lineTo(5, 0).lineTo(5, 5).lineTo(0, 5).lineTo(0, 1).threePointArc((0.5**0.5,) * 2, (1, 0))
    export(flat(quarter.close().wire().val()), "quarter_hole", ("south", "east", "north", "west", "hole"))
    # Plate of 2 m, and a channel with a step at its floor, lengths in heights of the step.
    export(flat(rectangle(0, 0, 2, 2)), "square2", sides)
    export(flat(outline([(-10, -0.5), (-6, -0.5), (-6, -1.5), (10, -1.5), (10, 1.5), (-10, 1.5)])), "step20",
           ("floor", "floor", "floor", "outlet", "roof", "inlet"))  # fmt: skip
    # Half section (r, z) of a graphite crucible in insulation with powder in it, a coil and the air around, in cm.
    shell = [(0, -6), (4, -6), (4, 6), (0, 6), (0, 4), (2.5, 4), (2.5, -4), (0, -4)]
    export(flat(outline(shell)), "insulation", ("outside",) * 3 + ("axis",) + ("inside",) * 3 + ("axis",))
    shell = [(0, -4), (2.5, -4), (2.5, 4), (0, 4), (0, 3), (2, 3), (2, -2), (2, -3), (0, -3)]
    export(flat(outline(shell)), "crucible", ("outside",) * 3 + ("axis", "gas", "gas", "powder", "powder", "axis"))
    export(flat(rectangle(0, -3, 2, -2)), "powder", ("wall", "wall", "top", "axis"))
    export(flat(rectangle(0, -2, 2, 3)), "gas", ("powder", "wall", "wall", "axis"))
    export(flat(rectangle(5, -6, 5.5, 6)), "coil", ("skin",) * 4)
    around = [(0, -12), (15, -12), (15, 12), (0, 12), (0, 6), (4, 6), (4, -6), (0, -6)]
    export(flat(outline(around), rectangle(5, -6, 5.5, 6)), "around_crucible",
           ("far",) * 3 + ("axis",) + ("insulation",) * 3 + ("axis",) + ("coil",) * 4)  # fmt: skip
    # Glacier in km; its front is a parabola.
    front = cq.Edge.makeBezier([cq.Vector(2, 1.04, 0), cq.Vector(0, 1, 0), cq.Vector(0, 0, 0)])
    ice = [cq.Edge.makeLine(cq.Vector(*a), cq.Vector(*b)) for a, b in (((0, 0), (7, 0.1)), ((7, 0.1), (7, 1.2)), ((7, 1.2), (2, 1.04)))]
    export(flat(cq.Wire.assembleEdges([*ice, front])), "glacier", ("base", "end", "top", "front"))
    export(flat(outline([(0, 0), (-2, -0.04), (-2, -2), (7, -2), (7, 0.1)])), "bedrock", ("open", "west", "deep", "east", "ice"))
    # Channel with a step, and the square of the lid-driven cavity.
    export(flat(outline([(-2, 1), (0, 1), (0, 0), (10, 0), (10, 2), (-2, 2)])), "step",
           ("floor", "floor", "floor", "outlet", "roof", "inlet"))  # fmt: skip
    export(flat(outline([(-4, 1), (0, 1), (0, 0), (10, 0), (10, 2), (-4, 2)])), "step_long",
           ("floor", "floor", "floor", "outlet", "roof", "inlet"))  # fmt: skip
    export(flat(rectangle(0, 0, 1, 1)), "square", sides)
    export(flat(outline([(0, 2), (5, 2), (5, 0), (5.5, 0), (5.5, 4.5), (5, 4.5), (5, 2.5), (0, 2.5)])), "crossing",
           ("wall", "wall", "bottom", "wall", "top", "wall", "wall", "left"))  # fmt: skip
    # A quarter of a unit cell of a perforated plate, in mm: gap, hole and the space above, in boxes that end where the
    # edges of the hole end.
    cell = {"gap_a": (0, 0, 0, 1.5, 1.5, 1), "gap_b": (1.5, 0, 0, 5, 1.5, 1), "gap_c": (0, 1.5, 0, 1.5, 5, 1),
            "gap_d": (1.5, 1.5, 0, 5, 5, 1), "hole": (0, 0, 1, 1.5, 1.5, 2.5),
            "top_a": (0, 0, 2.5, 1.5, 1.5, 7.5), "top_b": (1.5, 0, 2.5, 5, 1.5, 7.5),
            "top_c": (0, 1.5, 2.5, 1.5, 5, 7.5), "top_d": (1.5, 1.5, 2.5, 5, 5, 7.5)}  # fmt: skip
    for name, (x0, y0, z0, x1, y1, z1) in cell.items():
        box = cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))
        export(box, name, ("x0", "x1", "y0", "y1", "z0", "z1"))
    corners = {"angle_a": (0, 0, 0), "angle_b": (0, 1, 0), "angle_c": (1, 0, 0), "angle_d": (1, 0, 1)}
    for name, at in corners.items():
        export(cq.Workplane("XY").box(1, 1, 1, centered=False).translate(at), name, ("x0", "x1", "y0", "y1", "z0", "z1"))
    actuator()
    holed_cell()
    pipe()
    hook()
    switched()
    OUT = home


def comsol() -> None:
    """The parts of the cases on the COMSOL page."""
    global OUT
    home, OUT = OUT, OUT / "comsol"
    OUT.mkdir(exist_ok=True)
    sides = ("south", "east", "north", "west")
    d = 0.02  # thickness of each thin layer
    export(flat(rectangle(0, 0, 1, 1)), "block_low", sides)
    export(flat(rectangle(0, 1, 1, 1 + d)), "layer_cold", sides)
    export(flat(rectangle(0, 1 + d, 1, 1 + 2 * d)), "layer_hot", sides)
    export(flat(rectangle(0, 1 + 2 * d, 1, 2 + 2 * d)), "block_high", sides)
    export(flat(rectangle(0, 1, 1, 2)), "block_high0", sides)
    export(flat(rectangle(-0.5, -0.5, 0.5, 0.5), ring(0.3)), "cell", (*sides, "solid"))
    export(flat(rectangle(-2, 0, 0, 0.4)), "muffler_in", sides)
    export(flat(rectangle(3, 0, 5, 0.4)), "muffler_out", sides)
    export(flat(outline([(0, 0), (3, 0), (3, 0.4), (3, 1), (0, 1), (0, 0.4)])), "muffler_box",
           ("wall", "mouth_out", "wall", "wall", "wall", "mouth_in"))  # fmt: skip
    export(flat(rectangle(0, 0, 1, 1)), "square", sides)
    OUT = home


def tests() -> None:
    """Small parts for the tests, among the examples."""
    global OUT
    home, OUT = OUT, Path(__file__).parents[2] / "examples"
    export(flat(ring(1), ring(0.3)), "ring", ("outer", "inner"))
    export(flat(rectangle(-1, -0.8, 1, 0.8), rectangle(-0.5, -0.025, 0.5, 0.025)), "thin_plate", ("wall",) * 4 + ("plate",) * 4)
    export(flat(outline([(0, 0), (2, 0), (0, 1)])), "wedge", ("bottom", "slope", "left"))
    cone = cq.Workplane("XY").circle(1).workplane(offset=1).circle(0.5).loft()
    export(cone, "frustum", ("side", "bottom", "top"))
    OUT = home


def studio() -> None:
    """The parts of the ElmerStudio cases."""
    global OUT
    home, OUT = OUT, OUT / "studio"
    OUT.mkdir(exist_ok=True)
    # Pulley, lengths in units of its radius of 60 mm: hub hole and six openings.
    angles = np.pi / 6 + np.pi / 3 * np.arange(6)
    openings = [cq.Wire.makeCircle(0.2, cq.Vector(35 / 60 * np.cos(a), 35 / 60 * np.sin(a), 0), cq.Vector(0, 0, 1)) for a in angles]
    export(flat(ring(1), ring(1 / 6), *openings), "pulley", ("rim", "hub", *("opening",) * 6))
    # Capacitor in a box of 40 x 30 mm, lengths in units of 10 mm.
    export(flat(rectangle(-2, -1.5, 2, 1.5), rectangle(-0.5, 0.1, 0.5, 0.15), rectangle(-0.5, -0.15, 0.5, -0.1)), "capacitor",
           ("wall",) * 4 + ("upper",) * 4 + ("lower",) * 4)  # fmt: skip
    # Channel of 0.1 x 0.01 m, lengths in units of its height.
    export(flat(rectangle(0, 0, 10, 1)), "channel", ("floor", "outlet", "roof", "inlet"))
    # The same with a cylinder, lengths in units of its diameter of 10 mm, and the benchmark of Schaefer and Turek.
    for name, x in (("cylinder", 5), ("benchmark", 2)):
        body = cq.Wire.makeCircle(0.5, cq.Vector(x, 2, 0), cq.Vector(0, 0, 1))
        export(flat(rectangle(0, 0, 22, 4.1), body), name, ("floor", "outlet", "roof", "inlet", "cylinder"))
    # Cell above a wavy anode: one half wave, lengths in units of the wavelength of 100 um. The curve passes 41 points.
    x = np.linspace(0, 0.5, 41)
    wave = cq.Edge.makeSpline([cq.Vector(v, 0.01 * np.cos(2 * np.pi * v), 0) for v in x], tangents=[cq.Vector(1, 0, 0)] * 2,
                              parameters=list(x), scale=False)  # x itself is the parameter
    line = lambda a, b: cq.Edge.makeLine(cq.Vector(*a), cq.Vector(*b))  # noqa: E731
    edges = [wave, line((0.5, -0.01), (0.5, 2)), line((0.5, 2), (0, 2)), line((0, 2), (0, 0.01))]
    export(flat(cq.Wire.assembleEdges(edges)), "wavy", ("anode", "right", "cathode", "left"))
    # A quarter of a heat sink with six fins, lengths in cm: the base, whose top is divided along the fins, and the fins.
    ends = [0, 0.225, 0.375, 0.825, 0.975, 1.425, 1.575, 1.8]
    side = [(0, 0), (1.8, 0), *((x, 0.4) for x in reversed(ends))]
    wire = cq.Workplane("XZ").polyline(side).close().wire().val()
    names = ("bottom", "middle", "top", "foot3", "top", "foot2", "top", "foot1", "top", "end", "front", "back")
    export(cq.Workplane(cq.Solid.extrudeLinear(wire, [], cq.Vector(0, 2, 0))), "sink_base", names)
    for k in range(3):
        fin = cq.Workplane("XY").box(0.15, 2, 2.5, centered=False).translate((0.225 + 0.6 * k, 0, 0.4))
        export(fin, f"sink_fin{k + 1}", ("left", "right", "front", "back", "foot", "tip"))
    with_parameter(bolted_bar, BOLTED, "W", 5.0)
    bent_bar()
    loudspeaker()
    # Half sections (r, z) of round parts. Cylinder of electrolyte in mm, with a disc electrode in its floor.
    export(flat(outline([(0, 0), (1, 0), (2, 0), (2, 5), (0, 5)])), "electrolyte", ("disc", "floor", "wall", "counter", "axis"))
    # Coil with an iron core in air, upper half, lengths in units of 10 mm.
    export(flat(rectangle(0, 0, 1, 3)), "core", ("middle", "side", "top", "axis"))
    export(flat(rectangle(1.5, 0, 2.5, 2)), "winding", ("middle", "outside", "top", "inside"))
    around = [(1, 0), (1.5, 0), (1.5, 2), (2.5, 2), (2.5, 0), (10, 0), (10, 10), (0, 10), (0, 3), (1, 3)]
    export(flat(outline(around)), "around_coil",
           ("middle", "inside", "windingtop", "outside", "middle", "far", "far", "axis", "coretop", "coreside"))  # fmt: skip
    wrench()
    bath()
    # Position and time of a bar that hits a wall, cut along the fronts of the waves. Time in units of length / wave speed.
    export(flat(outline([(0, 0), (1, 0), (1, 1)])), "wave_ahead", ("start", "end", "front"))
    export(flat(outline([(0, 0), (1, 1), (0.7, 1.3), (0, 1.3)])), "wave_behind", ("front", "echo", "late", "wall"))
    export(flat(outline([(1, 1), (1, 1.3), (0.7, 1.3)])), "wave_after", ("end", "late", "echo"))
    export(flat(outline([(0, 0), (1, 0), (1, 0.9), (0.9, 0.9)])), "yield_ahead", ("start", "end", "late", "front"))
    export(flat(outline([(0, 0), (0.9, 0.9), (0.45, 0.9)])), "yield_between", ("front", "late", "slow"))
    export(flat(outline([(0, 0), (0.45, 0.9), (0, 0.9)])), "yield_behind", ("slow", "late", "wall"))
    export(flat(outline([(0, 0), (0.9, 0.9), (0, 0.9)])), "yield_perfect", ("front", "late", "wall"))
    OUT = home


def wrench() -> None:
    """Half of a ring wrench, 6 mm thick, lengths in units of 10 mm: the head in three sectors, one per side of the hexagon."""
    corner, neck = 1.7 / np.sqrt(3), float(np.sqrt(1.8**2 - 0.6**2))
    at = lambda r, k: (float(r * np.cos(k * np.pi / 3)), float(r * np.sin(k * np.pi / 3)))  # noqa: E731
    for k in range(3):
        middle = (1.8 * float(np.cos((k + 0.5) * np.pi / 3)), 1.8 * float(np.sin((k + 0.5) * np.pi / 3)))
        draw = cq.Workplane("XY", origin=(0, 0, -0.3)).moveTo(*at(corner, k))
        if k == 0:  # the handle begins where its side meets the ring
            middle = (1.8 * float(np.cos(0.7)), 1.8 * float(np.sin(0.7)))
            draw = draw.lineTo(neck, 0).lineTo(neck, 0.6)
        else:
            draw = draw.lineTo(*at(1.8, k))
        body = draw.threePointArc(middle, at(1.8, k + 1)).lineTo(*at(corner, k + 1)).close().extrude(0.6)
        names = []
        for f in body.val().Faces():
            c, n = f.Center(), f.normalAt()
            flat = f.geomType() == "PLANE"
            angle = np.arctan2(c.y, c.x) / (np.pi / 3)
            names.append("rim" if not flat else "low" if n.z < -0.5 else "high" if n.z > 0.5 else "neck" if n.x > 0.99
                         else "middle" if abs(c.y) < 1e-9 else "hexagon" if abs(angle - k - 0.5) < 1e-6
                         else "last" if angle < k + 0.5 else "next")  # fmt: skip
        export(body, f"wrench_head{k + 1}", tuple(names))
    handle = cq.Workplane("XY").box(15 - neck, 0.6, 0.6, centered=False).translate((neck, 0, -0.3))
    export(handle, "wrench_handle", ("neck", "end", "middle", "side", "low", "high"))


def spline(poles: list[tuple[float, float]], end: float) -> cq.Edge:
    """The first part of a clamped cubic B-spline with whole numbers as knots, up to the parameter `end`."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.Geom import Geom_BSplineCurve
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array1OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

    spans = len(poles) - 3
    points, knots, times = TColgp_Array1OfPnt(1, len(poles)), TColStd_Array1OfReal(1, spans + 1), TColStd_Array1OfInteger(1, spans + 1)
    for k, (x, y) in enumerate(poles, 1):
        points.SetValue(k, gp_Pnt(x, y, 0))
    for k in range(spans + 1):
        knots.SetValue(k + 1, float(k))
        times.SetValue(k + 1, 4 if k in (0, spans) else 1)
    curve = Geom_BSplineCurve(points, knots, times, 3)
    curve.Segment(0.0, end)
    return cq.Edge(BRepBuilderAPI_MakeEdge(curve).Edge())


def horseshoe() -> None:
    """Upper half of a horseshoe magnet in a round piece of air, lengths in units of 0.4 of the length of its arm."""
    outer = spline([(0.6, 0.4), (1, 0.4), (1, 0), (1, 0), (1, -0.4), (0.6, -0.4)], 1.5)
    inner = spline([(0.6, 0.2), (0.8, 0.2), (0.8, 0), (0.8, -0.2), (0.6, -0.2)], 1.0)
    a, b = outer.endPoint(), inner.endPoint()
    line = lambda p, q: cq.Edge.makeLine(cq.Vector(*p), cq.Vector(*q))  # noqa: E731
    export(flat(rectangle(0, 0.2, 0.4, 0.4)), "magnet_bar", ("low", "joint", "top", "pole"))
    bend = [line((0.4, 0.2), (0.6, 0.2)), inner, line((b.x, 0), (a.x, 0)), outer, line((0.6, 0.4), (0.4, 0.4)), line((0.4, 0.4), (0.4, 0.2))]
    export(flat(cq.Wire.assembleEdges(bend)), "magnet_bend", ("under", "inner", "middle", "outer", "over", "joint"))
    # The air: between the arms, close to the magnet, and far away.
    gap = [line((0, 0), (b.x, 0)), inner, line((0.6, 0.2), (0.4, 0.2)), line((0.4, 0.2), (0, 0.2)), line((0, 0.2), (0, 0))]
    export(flat(cq.Wire.assembleEdges(gap)), "magnet_gap", ("middle", "inner", "under", "low", "mouth"))
    middle, r = 0.45, 1.05
    half = lambda x, q: cq.Edge.makeThreePointArc(cq.Vector(x + q, 0, 0), cq.Vector(x, q, 0), cq.Vector(x - q, 0, 0))  # noqa: E731
    near = [line((middle - r, 0), (0, 0)), line((0, 0), (0, 0.2)), line((0, 0.2), (0, 0.4)), line((0, 0.4), (0.4, 0.4)),
            line((0.4, 0.4), (0.6, 0.4)), outer, line((a.x, 0), (middle + r, 0)), half(middle, r)]  # fmt: skip
    export(flat(cq.Wire.assembleEdges(near)), "magnet_near", ("middle", "mouth", "pole", "top", "over", "outer", "middle", "round"))
    far = [line((-3, 0), (middle - r, 0)), half(middle, r), line((middle + r, 0), (3, 0)), half(0, 3)]
    export(flat(cq.Wire.assembleEdges(far)), "magnet_far", ("middle", "round", "middle", "far"))


def bath() -> None:
    """Half of a bath around a plate of 6 x 1 x 5 mm, cut along the planes of the plate, lengths in mm."""
    x, y, z = {"n": (0, 3), "f": (3, 10)}, {"l": (-10, -0.5), "m": (-0.5, 0.5), "r": (0.5, 10)}, {"l": (-10, -5), "h": (-5, 0)}
    for (a, i), (b, j), (c, k) in product(x.items(), y.items(), z.items()):
        if a + b + c != "nmh":
            box = cq.Workplane("XY").box(i[1] - i[0], j[1] - j[0], k[1] - k[0], centered=False).translate((i[0], j[0], k[0]))
            export(box, f"bath_{a}{b}{c}", ("west", "east", "south", "north", "bottom", "top"))


BOLTED = ("bar_flat", "bar_bend", "bar_upright", "bolt_low", "stub_low", "bolt_high", "stub_high")


def bolted_bar(width: float = 5.0) -> None:
    """Half of the copper bar with titanium bolts of the busbar tutorial, lengths in cm, cut where the pieces are simple."""
    place = {"west": (-1, 0, 0), "east": (1, 0, 0), "mid": (0, -1, 0), "back": (0, 1, 0), "low": (0, 0, -1), "high": (0, 0, 1)}

    def save(body: cq.Workplane, name: str) -> None:
        labels = []
        for f in body.val().Faces():
            n = f.normalAt().toTuple() if f.geomType() == "PLANE" else None
            flat = [k for k, v in place.items() if n and all(abs(a - b) < 1e-6 for a, b in zip(n, v))]
            round_ = "bolt" if name != "bar_bend" else "outer" if f.Area() > 0.6 * np.pi / 2 * width / 2 else "inner"
            labels.append(flat[0] if flat else round_)
        export(body, name, tuple(labels))

    box = lambda *a: cq.Workplane("XY").box(*a[3:], centered=False).translate(a[:3])  # noqa: E731
    lower = lambda z: cq.Workplane("XY", origin=(1.5, width / 4, z)).circle(0.6).extrude(0.5)  # noqa: E731
    save(box(0, 0, 0, 9, width / 2, 0.5).cut(lower(0)), "bar_flat")
    save(lower(0), "bolt_low")
    save(lower(-0.5), "stub_low")
    half = box(9, 0, 0, 2, width, 10)
    upper = lambda x: cq.Workplane("YZ", origin=(x, 0, 5.5)).circle(0.6).extrude(0.5).intersect(half)  # noqa: E731
    save(box(9.5, 0, 1, 0.5, width / 2, 9).cut(upper(9.5)), "bar_upright")
    save(upper(9.5), "bolt_high")
    save(upper(10), "stub_high")
    bend = cq.Workplane("XZ", origin=(9, 0, 1)).moveTo(0, -1).radiusArc((1, 0), -1).lineTo(0.5, 0).radiusArc((0, -0.5), 0.5).close()
    save(bend.extrude(-width / 2), "bar_bend")


def bent_bar() -> None:
    """Half of the bar of the library model of ElmerStudio: two legs with holes on a flat piece, lengths in cm."""
    place = {"west": (-1, 0, 0), "east": (1, 0, 0), "mid": (0, -1, 0), "back": (0, 1, 0), "low": (0, 0, -1), "high": (0, 0, 1)}

    def save(name: str, x: tuple[float, float], z: tuple[float, float], hole: float | None = None) -> None:
        body = cq.Workplane("XY").box(x[1] - x[0], 2.5, z[1] - z[0], centered=False).translate((x[0], 0, z[0]))
        if hole is not None:
            body = body.cut(cq.Workplane("YZ", origin=(x[0] - 1, 0, hole)).circle(0.6).extrude(3))
        labels = []
        for f in body.val().Faces():
            n = f.normalAt().toTuple() if f.geomType() == "PLANE" else None
            flat = [k for k, v in place.items() if n and all(abs(a - b) < 1e-6 for a, b in zip(n, v))]
            labels.append(flat[0] if flat else "hole")
        export(body, name, tuple(labels))

    save("leg_high", (0, 0.5), (0.5, 9.5), 6.75)
    save("elbow_high", (0, 0.5), (0, 0.5))
    save("leg_flat", (0.5, 9.5), (0, 0.5))
    save("elbow_low", (9.5, 10), (0, 0.5))
    save("leg_low", (9.5, 10), (-4, 0), -2.25)


def loudspeaker() -> None:
    """Air around a box of 2 x 2 x 3 dm with a piston on top, in a ball with a radius of 5 dm: a quarter in four parts."""
    from OCP.BOPAlgo import BOPAlgo_Builder

    def box(x: tuple[float, float], y: tuple[float, float], z: tuple[float, float]) -> cq.Workplane:
        return cq.Workplane("XY").box(x[1] - x[0], y[1] - y[0], z[1] - z[0], centered=False).translate((x[0], y[0], z[0]))

    ball = cq.Workplane("XY").sphere(5)
    air = {
        "air_top": ball.intersect(box((0, 6), (0, 6), (1, 6))),
        "air_beside": ball.intersect(box((1, 6), (0, 6), (-2, 1))),
        "air_behind": ball.intersect(box((0, 1), (1, 6), (-2, 1))),
        "air_low": ball.intersect(box((0, 6), (0, 6), (-6, -2))),
    }
    piston = cq.Workplane("XY").circle(0.6).extrude(1).intersect(box((0, 1), (0, 1), (0, 1)))
    # Where bodies touch, the fusion divides their faces.
    builder = BOPAlgo_Builder()
    for body in (*air.values(), piston, box((0, 1), (0, 1), (0, 1)).cut(piston), box((0, 1), (0, 1), (-2, 0))):
        builder.AddArgument(body.val().wrapped)
    builder.Perform()

    def label(f: cq.Face) -> str:
        c, near = f.Center(), lambda a, b: abs(a - b) < 1e-6
        if f.geomType() == "SPHERE":
            return "far"
        if near(c.x, 0) or near(c.y, 0):
            return "mirror"
        if near(c.x, 1) and abs(f.normalAt().x) > 0.9:
            return "beside" if c.y > 1 else "wall"
        if near(c.y, 1) and abs(f.normalAt().y) > 0.9:
            return "wall"
        if c.x < 1 and c.y < 1:
            return "piston" if c.x < 0.3 else "wall"
        return ("beside_" if c.x > 1 else "behind_") + ("top" if c.z > 0 else "low")

    solids = cq.Shape.cast(builder.Shape()).Solids()
    for name, body in air.items():
        own = body.val()
        gaps = [abs(q.Volume() - own.Volume()) + (q.Center() - own.Center()).Length for q in solids]
        found = solids[int(np.argmin(gaps))]
        export(cq.Workplane(obj=found), name, tuple(label(f) for f in found.Faces()))


def _foot(k: str, side: int) -> dict[str, tuple]:
    """One foot of the thermal actuator: a plate with a hollow whose floor is held, on a frame of twice its height."""
    y = lambda *v: tuple(sorted(side * a for a in v))  # noqa: E731
    high, low, inner = (7.6, 9.6), (5.6, 7.6), (-70, -16)
    return {
        f"west{k}": ((-76, -70), y(3, 39), high), f"east{k}": ((-16, -10), y(3, 39), high),
        f"south{k}": (inner, y(33, 39), high), f"north{k}": (inner, y(3, 9), high),
        f"floor{k}": (inner, y(9, 33), low),
        f"below_west{k}": ((-72, -70), y(7, 35), low), f"below_east{k}": ((-16, -14), y(7, 35), low),
        f"below_south{k}": (inner, y(33, 35), low), f"below_north{k}": (inner, y(7, 9), low),
        f"tab{k}": ((-10, 0), y(3, 16), high),
    }  # fmt: skip


# The thermal actuator of Elmer's test as boxes in um: two feet, a thin hot arm and a wide cold one.
ACTUATOR = _foot("", -1) | _foot("2", 1) | {
    "root": ((-15, 0), (-3, -1), (7.6, 9.6)), "hot": ((0, 200), (-3, -1), (7.6, 9.6)),
    "tip": ((195, 200), (-1, 1), (7.6, 9.6)), "cold": ((40, 200), (1, 16), (7.6, 9.6)),
    "neck": ((0, 40), (1, 3), (7.6, 9.6)), "root2": ((-15, 0), (1, 3), (7.6, 9.6)),
}  # fmt: skip


def joined_boxes(prefix: str, sizes: dict[str, tuple], label: Callable[[str, cq.Vector], str]) -> None:
    """Boxes that touch: a face is divided where it meets another box and named after that, and others by `label`."""
    from OCP.BOPAlgo import BOPAlgo_Builder

    builder = BOPAlgo_Builder()
    boxes = {n: cq.Workplane("XY").box(*(b - a for a, b in r), centered=False).translate(tuple(a for a, _ in r)) for n, r in sizes.items()}
    for body in boxes.values():
        builder.AddArgument(body.val().wrapped)
    builder.Perform()
    solids = cq.Shape.cast(builder.Shape()).Solids()

    def holds(name: str, c: cq.Vector) -> bool:
        return all(a - 1e-6 < v < b + 1e-6 for v, (a, b) in zip(c.toTuple(), sizes[name]))

    for name in boxes:
        own = next(q for q in solids if holds(name, q.Center()))
        beside = [next((n for n in boxes if n != name and holds(n, f.Center())), None) for f in own.Faces()]
        export(cq.Workplane(obj=own), f"{prefix}_{name}", tuple(n or label(name, f.Center()) for n, f in zip(beside, own.Faces())))


def actuator() -> None:
    joined_boxes("actuator", ACTUATOR, lambda name, c: "fixed" if name.startswith("floor") and c.z > 7.5 else "free")


# A quarter of a cell of a plate with square holes: the gap under it, the hole and the space above, lengths in um.
CELL = {
    f"{layer}{k}": (x, y, z)
    for layer, z in {"gap": (0, 1), "hole": (1, 4), "above": (4, 9)}.items()
    for k, (x, y) in {"": ((0, 2.5), (0, 2.5)), "_east": ((2.5, 5), (0, 5)), "_north": ((0, 2.5), (2.5, 5))}.items()
    if layer != "hole" or not k
}


def holed_cell() -> None:
    def label(name: str, c: cq.Vector) -> str:
        if c.z in (0, 9):
            return "low" if c.z == 0 else "open"
        if name == "hole":
            return "wall" if max(c.x, c.y) > 2.49 else "mirror_x" if c.x < 1e-6 else "mirror_y"
        return "wall" if c.z in (1, 4) else "mirror_x" if min(c.x, 5 - c.x) < 1e-6 else "mirror_y"

    joined_boxes("cell", CELL, label)


def pipe() -> None:
    """Half of the water in a pipe with a bend, straightened: its axis is z. Lengths in units of 1 cm."""
    bend = 0.75 * np.pi * 2
    for name, z0, z1 in (("in", 0, 3), ("bend", 3, 3 + bend), ("out", 3 + bend, 6 + bend)):
        water = cq.Workplane("XY", origin=(0, 0, z0)).circle(1).extrude(z1 - z0)
        body = water.intersect(cq.Workplane("XY").box(4, 4, 40, centered=(True, False, True)))
        where = lambda f: ("wall" if f.geomType() != "PLANE" else "middle" if abs(f.normalAt().y) > 0.5  # noqa: E731
                           else "start" if f.normalAt().z < 0 else "stop")  # fmt: skip
        export(body, f"pipe_{name}", tuple(where(f) for f in body.val().Faces()))


def hook() -> None:
    """A quarter of a round rod bent to a U, straightened: its axis is z. Lengths in units of 1 cm."""
    for name, z0, z1 in (("arm", 0, 1), ("bend", 1, 1 + np.pi / 2)):
        rod = cq.Workplane("XY", origin=(0, 0, z0)).circle(0.3).extrude(z1 - z0)
        body = rod.intersect(cq.Workplane("XY").box(4, 4, 40, centered=(True, False, True)))
        where = lambda f: ("side" if f.geomType() != "PLANE" else "middle" if abs(f.normalAt().y) > 0.5  # noqa: E731
                           else "start" if f.normalAt().z < 0 else "stop")  # fmt: skip
        export(body, f"hook_{name}", tuple(where(f) for f in body.val().Faces()))


def switched() -> None:
    """Left half of two plates and of the bar between them, for the tutorial on parts that become active later."""
    export(flat(outline([(0, 0), (2.5, 0), (2.5, 1), (1.5, 1), (1, 1), (0, 1)])), "switched_low", ("bottom", "middle", "right", "joint", "left", "side"))
    export(flat(outline([(1, 1), (1.5, 1), (1.5, 2), (1, 2)])), "switched_bar", ("low", "right", "high", "left"))
    export(flat(outline([(0, 2), (1, 2), (1.5, 2), (2.5, 2), (2.5, 3), (0, 3)])), "switched_high", ("left", "joint", "right", "middle", "top", "side"))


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


def plate_with_hole() -> cq.Workplane:
    """One quarter of a 4 x 6 plate with a central hole of diameter 2; the other three are mirror images."""
    outline = cq.Workplane("XY").moveTo(1, 0).lineTo(2, 0).lineTo(2, 3).lineTo(0, 3).lineTo(0, 1)
    wire = outline.threePointArc((2**-0.5, 2**-0.5), (1, 0)).close().wire().val()
    return cq.Workplane(cq.Face.makeFromWires(wire))


def ellipse(a: float, b: float) -> cq.Workplane:
    return cq.Workplane(cq.Face.makeFromWires(cq.Workplane("XY").ellipse(a, b).wire().val()))


def busbar(inner: float = 15, outer: float = 25, thickness: float = 6) -> cq.Workplane:
    """Copper elbow: a quarter of a flat ring."""
    c = 2**-0.5
    path = cq.Workplane("XY").moveTo(inner, 0).lineTo(outer, 0).threePointArc((outer * c, outer * c), (0, outer))
    return path.lineTo(0, inner).threePointArc((inner * c, inner * c), (inner, 0)).close().extrude(thickness)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    export(guitar(), "guitar")
    export(blade(), "blade")
    export(plate_with_hole(), "plate_with_hole")
    export(ellipse(1.0, 0.8), "pool")
    export(ellipse(1.0, 0.7), "artery")
    export(busbar(), "busbar", ("earth", "outside", "live", "inside", "bottom", "top"))
    elmer()
    comsol()
    studio()
    tests()
