"""STEP files of flat parts whose outline consists of lines and arcs, without a CAD program.

    python docs/tools/flat_step.py     # writes the outlines listed at the end

`make_step.py` draws the solids and needs CadQuery; this needs nothing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DOCS = Path(__file__).parents[1] / "modules/ROOT/attachments"
HEAD = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Flat part'),'2;1');
FILE_NAME('{name}','2026-12-28T00:00:00',(''),(''),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 1 1 1 1 }}'));
ENDSEC;
DATA;
"""


def write(name: str, start: tuple[float, float], edges: list[tuple], holes: tuple = ()) -> Path:
    """`edges` go around with the part on the left: (name, end) for a line, (name, end, centre, "left" or "right") for an arc
    that turns to that side. `holes` are circles: (name, centre, radius)."""
    rows: list[str] = []

    def add(text: str) -> str:
        rows.append(f"#{len(rows) + 1} = {text};")
        return f"#{len(rows)}"

    def point(p) -> str:
        return add("CARTESIAN_POINT('',(" + ",".join(f"{float(v):.12g}".rstrip(".") + ("." if "." not in f"{float(v):.12g}" and "e" not in f"{float(v):.12g}" else "") for v in (*p, 0.0)) + "))")

    def direction(d) -> str:
        return add("DIRECTION('',(" + ",".join(f"{float(v):.15f}" for v in d) + "))")

    def frame(p, z: float, x=(1.0, 0.0, 0.0)) -> str:
        a, b, c = point(p), direction((0, 0, z)), direction(x)
        return add(f"AXIS2_PLACEMENT_3D('',{a},{b},{c})")

    corners = [np.array(start, float), *(np.array(e[1], float) for e in edges)]
    marks = [add(f"VERTEX_POINT('',{point(p)})") for p in corners[:-1]]
    around = []
    for k, edge in enumerate(edges):
        a, b = corners[k], corners[k + 1]
        if len(edge) == 2:
            size = np.linalg.norm(b - a)
            way = add(f"VECTOR('',{direction((*((b - a) / size), 0))},1.)")
            curve = add(f"LINE('',{point(a)},{way})")
        else:
            centre = np.array(edge[2], float)
            r = np.linalg.norm(a - centre)
            assert abs(np.linalg.norm(b - centre) - r) < 1e-9 * r, edge
            curve = add(f"CIRCLE('',{frame(centre, 1 if edge[3] == 'left' else -1, (*((a - centre) / r), 0))},{r:.12g}{'' if '.' in f'{r:.12g}' else '.'})")
        body = add(f"EDGE_CURVE('{edge[0]}',{marks[k]},{marks[(k + 1) % len(edges)]},{curve},.T.)")
        around.append(add(f"ORIENTED_EDGE('',*,*,{body},.T.)"))
    loop = add(f"EDGE_LOOP('',({','.join(around)}))")
    bounds = [add(f"FACE_BOUND('',{loop},.T.)")]
    for label, centre, r in holes:
        centre = np.array(centre, float)
        mark = add(f"VERTEX_POINT('',{point(centre + (r, 0))})")
        curve = add(f"CIRCLE('',{frame(centre, -1)},{r:.12g}{'' if '.' in f'{r:.12g}' else '.'})")
        body = add(f"EDGE_CURVE('{label}',{mark},{mark},{curve},.T.)")
        ring = add(f"ORIENTED_EDGE('',*,*,{body},.T.)")
        ring = add(f"EDGE_LOOP('',({ring}))")
        bounds.append(add(f"FACE_BOUND('',{ring},.T.)"))
    plane = add(f"PLANE('',{frame((0, 0), 1)})")
    face = add(f"ADVANCED_FACE('',({','.join(bounds)}),{plane},.T.)")
    shell = add(f"OPEN_SHELL('',({face}))")
    add(f"SHELL_BASED_SURFACE_MODEL('',({shell}))")
    path = DOCS / f"{name}.step"
    path.write_text(HEAD.format(name=name) + "\n".join(rows) + "\nENDSEC;\nEND-ISO-10303-21;\n", encoding="utf-8", newline="\n")
    return path


def hinge(name: str, neck: float, radius: float, end: float) -> Path:
    """A quarter of a flexure hinge with two circular notches: the neck at x=0, the middle plane at y=0."""
    top = neck / 2 + radius
    return write(name, (0, 0), [("middle", (end, 0)), ("end", (end, top)), ("top", (radius, top)), ("notch", (0, neck / 2), (0, top), "right"), ("neck", (0, 0))])


if __name__ == "__main__":
    print(hinge("flexure_hinge", 1.0, 5.0, 8.0))
    print(write("air_pad", (0, 0), [("middle_y", (40, 0)), ("side", (40, 30)), ("front", (0, 30)), ("middle_x", (0, 0))], [("hole", (21, 15), 1.5)]))
    print(write("cooling_plate", (0, 0), [("bottom", (80, 0)), ("right", (80, 15)), ("top", (0, 15)), ("left", (0, 0))], [(f"channel{k + 1}", (13 + 18 * k, 6.5), 3.5) for k in range(4)]))
