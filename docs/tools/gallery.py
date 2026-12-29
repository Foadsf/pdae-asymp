"""One picture for every solved case of the five lists, and the page that shows them.

    python docs/tools/gallery.py                  # solve and draw every case that has no picture yet
    python docs/tools/gallery.py studio elmer:angle   # one list, one case: always again
    python docs/tools/gallery.py --page           # only write the page again

The cases, their references and errors come from replicate.py, elmer_cases.py and comsol_cases.py. The picture is
drawn from the same solution. What it shows is chosen by the kind of domain:

* one coordinate: curves
* two coordinates in space: a plate with the values on it
* one coordinate and time: the values as a height above place and time
* three coordinates: the surface of the part with the values on it
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import html
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).parent
PAGES = HERE.parent / "modules/ROOT"
MODELS, IMAGES = PAGES / "attachments", PAGES / "images/cases"
FOUND = HERE / "gallery.json"
LISTS = {"studio": "ElmerStudio", "elmer": "Tutorials of Elmer", "elmerdocs": "Documents about Elmer", "comsol": "COMSOL documents, first list", "comsoldocs": "COMSOL documents, second list", "series": "Series solutions"}
PAGE_OF = {"studio": "collections.adoc#elmerstudio", "elmer": "elmer.adoc", "elmerdocs": "collections.adoc#documents-about-elmer", "comsol": "comsol.adoc", "comsoldocs": "comsol.adoc", "series": "collections.adoc#series-solutions"}  # fmt: skip
WHAT = {  # what the picture shows, where the first unknown is not the interesting one
    **{k: ("s*(a*cos(ka*(1/s - 1)) - b*sin(ka*(1/s - 1)))", "scattered sound pressure") for k in ("comsol:sphere_scatter", "studio:scatter500", "studio:scatter1400", "comsoldocs:sphere500", "comsoldocs:sphere1400")},
    "elmer:glacier": ("-log(U)/0.0057", "temperature"),  # the unknown is not the temperature itself
    **{k: ("sqrt(cosh(h) - m)*N", "potential, one ball at 1 V and the other at -1 V") for k in ("studio:balls", "elmer:two_balls")},
}
NAMES = {  # of models in parts, where every part has an unknown of its own
    "studio:busbar": "temperature", "studio:library": "temperature", "studio:sink": "temperature", "studio:barwave": "displacement", "studio:barp": "displacement", "elmer:bedrock": "temperature",
    "elmer:switched_steady": "temperature", "comsol:layers": "temperature", "comsol:muffler": "sound pressure", "elmer:cavity": "sound pressure", "studio:loudspeaker": "sound pressure in a quarter of the air around the box",
    "studio:pulley": "size of the movement", "elmer:horseshoe": "potential", "elmer:waveguide": "electric field", "studio:coil": "potential", "elmer:wire": "potential", "elmer:perforated": "potential of the air under, in and above a quarter of a hole. The grey slab is the plate", "studio:bath": "potential",
}  # fmt: skip
OWN = {("elmer:bedrock", "Ice"): "-log(U)/0.0057"}  # the unknown of the ice is not the temperature itself
SECOND = {"studio:busbar", "studio:library"}  # potential and temperature in every part: the temperature is drawn
MAPS = {  # models in coordinates of their own that the text of the model explains: place in space, part of the domain that is drawn
    "sphere_scatter.pmo": (lambda s, m: (np.sqrt(np.maximum(1 - m * m, 0)) / s, m / s), {"s": (0.22, 1.0)}),
    "disc_electrode.pmo": (lambda w, n: (np.sqrt((1 + np.tan(w) ** 2) * np.maximum(1 - n * n, 0)), np.tan(w) * n), {"w": (0.0, 1.2)}),
}


def around_balls(z, rho):
    """Bispherical coordinates h and m of a place, the distance from the centre to the poles is 1."""
    square = z * z + rho * rho
    return np.arctanh(np.clip(2 * z / (square + 1), -1 + 1e-15, 1 - 1e-15)), np.cos(np.arctan2(2 * np.abs(rho), square - 1))


def hook(p, normal):
    """The straight cylinder of the hook as half of the U that it stands for: 1 straight, then a quarter of a turn."""
    a, b, s = p.T
    s = s - 1
    turn = np.maximum(s, 0)
    c, d = np.cos(turn), np.sin(turn)
    where = np.stack([(1 + a) * c, b, (1 + a) * d + np.minimum(s, 0)], axis=1)
    return where, np.stack([normal[:, 0] * c - normal[:, 2] * d, normal[:, 1], normal[:, 0] * d + normal[:, 2] * c], axis=1)


BLOCKS = {  # parts that are held at one value and have no unknown, drawn in grey: corners
    "perforated.pmo": [((1.5, 0, 1), (5, 5, 2.5)), ((0, 1.5, 1), (1.5, 5, 2.5))],
}


def upside_down(p, normal):
    """The busbar turned over, so that both bolts are on the sides that the viewer sees."""
    return p * [-1, 1, -1], normal * [-1, 1, -1]


TURNED = {"hook.pmo": hook, "busbar.pmo": upside_down}
WHOLE = {  # models of a half or a quarter: the planes of symmetry (coordinate and place) and the faces that lie in them
    "wrench.pmo": ("half", {1: 0.0}, {"middle"}), "busbar.pmo": ("half", {1: 0.0}, {"mid"}), "busbar_library.pmo": ("half", {1: 0.0}, {"mid"}),
    "hook.pmo": ("quarter", {0: 0.0, 1: 0.0}, {"middle", "stop"}), "heat_sink.pmo": ("quarter", {0: 1.8, 1: 0.0}, {"middle", "front"}),
}  # fmt: skip


FIELD = {  # words in the title or the key, and the field of physics; the first match counts
    "Electromagnetics": "capaci current electro busbar coil anode disc electrode polariz cell bath magnet wire waveguide glass plate_optics fresnel coax helmholtz perforated chip crossing kinetics tabulated tertiary horseshoe balls scap fringe",
    "Acoustics and waves": "sound loudspeaker muffler sphere_sc spherical scatter pulsating duct cavity room soliton wave kdv shallow",
    "Flow": "flow cylinder benchmark channel vortices couette driven step wake burgers groove",
    "Chemistry": "bed reactor catalyst washcoat langmuir reaction residence pellet diffusi monolith",
    "Structures": "cantilever plate beam bar strip pulley wrench ring column buckling rod rotor cracks mode pentagon hook stresses block_pressure deep stretch elastica inflated plastic",
    "Heat": "heat temperature copper block slab quench sink layers intrusion glacier bedrock fin radiation heater rayleigh water_air hot_edge switched pid benard actuator",
}

FIRST = [  # what a visitor sees before choosing a field
    "elmer:actuator", "studio:sink", "comsoldocs:sphere500", "studio:busbar", "elmer:cavity", "comsol:soliton",
    "elmer:hook", "studio:wrench", "elmer:waveguide", "studio:balls", "series:burgersperiodic", "elmer:pentagon",
]  # fmt: skip
SPECIAL = {  # and where words are not enough: keys, or the beginning of a title
    "Heat": ["bar", "Plate with two temp", "hot_edge", "ring_fin", "ring_fin3d", "angle", "switched_steady", "pid_rod", "bedrock", "wave_source", "Active and passive", "Heat sink with air"],
    "Chemistry": ["langmuir", "surface_kinetics"],
    "Flow": ["benard", "Kelvin-Helmholtz", "Perforated well", "Wire gauze", "driven_cavity", "Vortex shedding", "Coating of a fibre", "Pulse in an artery", "Artery with"],
    "Mathematics": ["transport", "sine_product", "heatpole", "projection", "angle3d", "poisson1d", "poisson_line", "poisson_square", "rosenbrock", "Extrusion", "Transport with", "Rosenbrock"],
    "Electromagnetics": ["Induction heating", "Pyramidal"],
    "Structures": ["Elastic wave", "barwave"],
}


WHY = {  # why a solved case is far from its reference, where the remark on the page of the list does not say it
    "elmer:waveguide": "Here the power balance closes, and finite differences on a fine grid give 0.0099.",
    "studio:coil": "The reference is from a coarse mesh; Elmer gives 22.8 to 23.4 with finer ones.",
    "elmerdocs:deep_cantilever": "Beam theory gives 562245, close to the value here. Why Elmer's is higher is not known.",
}


def cases() -> dict[str, dict]:
    """All rows of the five lists, solved or not."""
    sys.path.insert(0, str(HERE))
    import comsol_cases
    import elmer_cases
    import replicate

    sys.modules["replicate"] = replicate
    out = {}
    known = json.loads(replicate.RESULTS.read_text(encoding="utf-8"))
    for source in replicate.SOURCES:
        listed = replicate.load(source)
        for c in listed.CASES:
            r = known.get(f"{source}:{c.key}", {})
            out[f"{source}:{c.key}"] = {"title": c.title, "where": c.where, "model": c.model, "options": c.options, "params": c.params, "method": c.method, "order": c.order, "remark": c.remark,
                                        "wanted": [[w.name, w.reference, w.origin] for w in c.wanted], "result": r}  # fmt: skip
        for k, o in enumerate(listed.OPEN):
            out[f"{source}:open{k}"] = {"title": o.title, "where": o.where, "reason": o.reason, "open": o.status}
    for source, script in (("elmer", elmer_cases), ("comsol", comsol_cases)):
        known_here = json.loads(script.RESULTS.read_text(encoding="utf-8"))
        for where, title, model, options, wanted, remark in script.CASES:
            out[f"{source}:{model.split('/')[-1]}"] = {"title": title, "where": where, "model": f"{'comsol' if source == 'comsol' else 'elmer'}/{model}.pmo", "options": options, "params": {}, "method": "auto", "order": None, "remark": remark,
                                                       "wanted": [[w[0], w[1], ""] for w in wanted], "result": known_here.get(model, {})}  # fmt: skip
        for k, (where, title, reason) in enumerate(script.OPEN):
            out[f"{source}:open{k}"] = {"title": title, "where": where, "reason": reason, "open": "open"}
    return out


# ---------------------------------------------------------------------------------------- drawing


def chosen(s, key: str) -> tuple[str, str]:
    """The expression to draw and its name."""
    if key in WHAT:
        return WHAT[key]
    fields = {n: f for n, f in s.model.fields.items() if f.domain_args}
    if not fields:  # only numbers, nothing to draw
        return "", ""
    most = max(len(f.domain_args) for f in fields.values())
    full = [n for n, f in fields.items() if len(f.domain_args) == most]
    for parts, name in ((("u", "v", "w"), "size of the movement"), (("u", "v"), "size of u and v")):
        if set(parts) <= set(full):
            return f"sqrt({' + '.join(f'{p}^2' for p in parts)})", name
    return full[0], fields[full[0]].description or full[0]


def used_names(expr: str) -> set[str]:
    return set("".join(c if c.isalnum() or c == "_" else " " for c in expr).split())


def draw(s, key: str, path: Path, field: str = "", model: str = "") -> dict:
    from studio import HEAT, SIGNED, WATER, Lamp, Stage, plate, relief

    m = s.model
    expr, name = chosen(s, key)
    if not expr:
        return {"shows": "", "coordinates": []}
    used = [f for n, f in m.fields.items() if f.domain_args and n in used_names(expr)] or [f for f in m.fields.values() if f.domain_args]
    axes = list(used[0].domain_args)
    parts = [g.geometry for g in m.geometries.values() if g.geometry is not None]
    shown_in = {id(g.geometry): expr for g in m.geometries.values()}
    if len(parts) > 1:  # every part has unknowns of its own
        for n, g in m.geometries.items():
            own = [q for q, f in m.fields.items() if f.geometry == n and f.domain_args]
            moves = [q for q in own if q[0] in "uvw"]
            if (key, n) in OWN:
                shown_in[id(g.geometry)] = OWN[key, n]
            elif len(moves) == 3:
                shown_in[id(g.geometry)], name = f"sqrt({' + '.join(f'{q}^2' for q in moves)})", "size of the movement"
            elif own:
                shown_in[id(g.geometry)] = own[1 if any(key.startswith(q) for q in SECOND) else 0]
        name = next((v for q, v in NAMES.items() if key.startswith(q)), name)
    system = m.metadata.get("system")

    def at(part=None, **p):
        shape = np.broadcast(*p.values()).shape
        p = {k: np.clip(np.broadcast_to(v, shape).ravel(), m.domains[k].start, m.domains[k].end) for k, v in p.items()}
        if modes:  # one of them, which has a richer shape than the first
            v = s(**{k: q for k, q in p.items() if k in m.domains})
            parts_ = [np.real(v.get(f"{n}#{shown}", v.get(n))) for n in mode_of]
            return (parts_[0] if len(parts_) == 1 else np.sqrt(sum(q**2 for q in parts_))).reshape(shape)
        return np.real(np.asarray(s.evaluate(shown_in.get(id(part), expr), **p), dtype=complex)).reshape(-1)[: int(np.prod(shape))].reshape(shape)

    modes = [k for k in sorted(range(len(s.eigenvalues)), key=lambda k: abs(s.eigenvalues[k])) if abs(s.eigenvalues[k]) > 1e-6]
    shown = modes[min(4, len(modes)) - 1] + 1 if modes else 0
    mode_of = [n for n in ("u", "v", "w") if n in used_names(expr)] or [expr]
    if modes:
        name = f"the {('first', 'second', 'third', 'fourth')[min(4, len(modes)) - 1]} of the modes that the model computes"  # a half of a part has only some of its modes
    span = {a: (float(m.domains[a].start), float(m.domains[a].end)) for a in m.domains}
    info = {"shows": name, "coordinates": axes}

    if len(axes) == 1:
        info["shows"] = curves(s, m, axes[0], span[axes[0]], path)
        return info

    def coloured(values, lo=None, hi=None):
        good = values[np.isfinite(values)]
        lo, hi = np.min(good) if lo is None else lo, np.max(good) if hi is None else hi
        if lo < 0 < hi and min(-lo, hi) > 0.12 * max(-lo, hi):
            top = max(-lo, hi)
            return SIGNED(np.nan_to_num((values / top + 1) / 2, nan=0.5))[..., :3]
        return (WATER if field in ("Flow", "Chemistry", "Acoustics and waves") else HEAT)(0.06 + 0.94 * np.nan_to_num((values - lo) / max(hi - lo, 1e-300)))[..., :3]

    lamps = [Lamp((-2.2, -1.4, 4.4), 2.2, 1.6, 1.1, "#fff6ec"), Lamp((4.6, -1.8, 1.4), 1.0, 2.6, 0.4, "#dbe8ff"), Lamp((0.4, 4.4, 2.6), 4.6, 0.7, 0.4, "#f2f6ff")]
    timed = [a for a in axes if a in ("t", "time")]
    place = [a for a in axes if a not in timed]
    if parts and any(q in parts[0].coord_names for q in timed):  # the parts lie in the plane of place and time
        place, timed = axes, []
        info["shows"] = f"{name}, over {axes[0]} (to the right) and time (to the back)"
    fixed = {a: span[a][1] for a in m.domains if a not in place or a in timed}
    things, eye, samples = [], (0.0, -3.0, 3.3), 5

    if len(place) == 1 and timed:  # a height above place and time
        a, b = np.meshgrid(np.linspace(*span[place[0]], 260), np.linspace(*span[timed[0]], 260), indexing="ij")
        z = at(**{place[0]: a, timed[0]: b})
        flat = (z - z.min()) / max(np.ptp(z), 1e-300)
        x, y = np.meshgrid(np.linspace(-1, 1, 260), np.linspace(-0.75, 0.75, 260), indexing="ij")
        things.append((relief(x, y, 0.62 * flat - 0.31, coloured(z)), "dull"))
        samples = 16
        eye, info["shows"] = (-1.5, -3.3, 2.2), f"{name}, over {place[0]} (to the right) and time (to the back)"
    elif parts and len(place) == 3:
        things = [(t, "dull") for t in body(parts, lambda g, x, y, z: at(g, **{**fixed, **dict(zip(place, (x, y, z)))}), coloured, TURNED.get(model), WHOLE.get(model), BLOCKS.get(model, ()))]
        if model in WHOLE:
            info["whole"] = WHOLE[model][0]
        eye = (-2.0, -2.7, 1.9)
    elif len(place) == 3:
        things = [(t, "dull") for t in box([span[a] for a in place], lambda x, y, z: at(**{**fixed, **dict(zip(place, (x, y, z)))}), coloured)]
        eye = (-2.0, -2.7, 1.9)
    elif parts:
        from figures import field_on_all

        moving = {str(q): 0.0 for g in parts for q in g.moving_symbols}
        moving = {q: fixed.get(q, 0.0) for q in moving}
        if moving:
            from figures import field_on

            data = field_on(parts[0], lambda x, y: at(**{**fixed, place[0]: x, place[1]: y}), n=560, **moving)
        else:
            data = field_on_all([(g, lambda x, y, g=g: at(g, **{**fixed, place[0]: x, place[1]: y})) for g in parts], n=560)
        x, y, z, inside, outline = data
        outline = united(parts) if len(parts) > 1 else outline
        from scipy.ndimage import distance_transform_edt

        # outside of the part there is no value; the rim takes the nearest one, or it would show the pixels
        z = z[tuple(distance_transform_edt(~np.isfinite(z), return_distances=False, return_indices=True))]
        things = flat_part(plate, x, y, coloured(z, z[inside].min(), z[inside].max()), outline)
    elif model == "two_balls.pmo":
        from matplotlib.path import Path as Outline

        e = span["h"][1]
        x, y = np.meshgrid(np.linspace(-2.6, 2.6, 900), np.linspace(-1.5, 1.5, 520))
        h, c = around_balls(x, y)
        turn = np.linspace(2 * np.pi, 0, 721)
        rings = [Outline(np.column_stack([side / np.tanh(e) + np.cos(turn) / np.sinh(e), np.sin(turn) / np.sinh(e)]), closed=True) for side in (1, -1)]
        frame = Outline([(-2.6, -1.5), (2.6, -1.5), (2.6, 1.5), (-2.6, 1.5), (-2.6, -1.5)], [1, 2, 2, 2, 79])
        things = flat_part(plate, x, y, coloured(at(h=h, m=c)), Outline.make_compound_path(frame, *rings))
    elif model in MAPS:
        where, part = MAPS[model]
        a, b = np.meshgrid(*(np.linspace(*part.get(q, span[q]), 500) for q in place), indexing="ij")
        across, along = where(a, b)
        z = coloured(at(**{**fixed, place[0]: a, place[1]: b}))
        big = max(np.abs(across).max(), np.ptp(along) / 2)
        for side in (1, -1):
            half = relief(along / big - (along.max() + along.min()) / 2 / big, side * across / big, 0 * along, z)
            half.normals = np.tile([0.0, 0.0, 1.0], (len(half.points), 1))
            things.append((half, "dull"))
    elif system is not None and set(system.cartesian) - set(place) or "theta" in place and place[0] in ("r", "R"):  # other coordinates: the plane that they fill
        a, b = np.meshgrid(*(np.linspace(*span[q], 500) for q in place), indexing="ij")
        round_ = {"x": a * np.sin(b), "z": a * np.cos(b)}  # a sphere seen from the side
        where = round_ if system is None else system.to_cartesian({**{q: np.full(a.size, sum(span.get(q, (0, 0))) / 2) for q in system.names}, place[0]: a.ravel(), place[1]: b.ravel()})
        flat = sorted((np.asarray(v, dtype=float).reshape(a.shape) for v in where.values()), key=np.ptp, reverse=True)[:2]
        x, y = (q for q in (np.asarray(v, dtype=float).reshape(a.shape) for v in where.values()) if any(q is f or np.array_equal(q, f) for f in flat))
        big = max(np.ptp(x), np.ptp(y)) / 2
        x, y = (x - (x.max() + x.min()) / 2) / big, (y - (y.max() + y.min()) / 2) / big
        z = at(**{**fixed, place[0]: a, place[1]: b})
        top = relief(x, y, np.zeros_like(x), coloured(z))
        top.normals = np.tile([0.0, 0.0, 1.0], (len(top.points), 1))
        things = [(top, "dull")]
    else:
        from matplotlib.path import Path as Outline

        (a0, a1), (b0, b1) = (span[q] for q in place)
        x, y = np.meshgrid(np.linspace(a0, a1, 700), np.linspace(b0, b1, 500))
        z = at(**{**fixed, place[0]: x, place[1]: y})
        ratio = (a1 - a0) / (b1 - b0)
        if not 0.25 < ratio < 5:  # a long strip is drawn less long, and the text says so
            y, info["stretched"] = y * ratio / (4 if ratio > 1 else 0.4), True
            b0, b1 = y.min(), y.max()
        things = flat_part(plate, x, y, coloured(z), Outline([(a0, b0), (a1, b0), (a1, b1), (a0, b1), (a0, b0)]))

    everything = np.vstack([t.points for t, _ in things])
    direction = np.array(eye) / np.linalg.norm(eye)
    ahead = -direction
    right = np.cross(ahead, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, ahead)
    middle = everything.mean(axis=0) * 0
    far, wide = 9.0, 0.0
    for p in everything[:: max(len(everything) // 4000, 1)]:
        d = p - middle
        depth = far + d @ ahead
        wide = max(wide, abs(d @ right) / depth / 1.6, abs(d @ up) / depth)
    stage = Stage(eye=tuple(middle + far * direction), at=tuple(middle), view=2 * np.degrees(np.arctan(1.14 * wide)), ground=None, bloom=0.08, lamps=lamps)
    for t, look in things:
        stage.add(t, look, rough=0.3)
    from PIL import Image

    picture = stage.on_stage(720, 450, samples=samples, over=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(picture).save(path, quality=82, method=6)
    return info


def united(parts) -> list:
    """The outline of plane parts that touch, without the lines between them."""
    from figures import outline
    from matplotlib.path import Path as Outline
    import shapely
    from studio import rings

    shapes = [shapely.Polygon(q[0], q[1:]).buffer(0) for q in (rings(outline(g)) for g in parts)]
    small = 1e-5 * max(np.ptp(np.array(shapely.union_all(shapes).bounds).reshape(2, 2), axis=0))
    whole = shapely.union_all([q.buffer(small, join_style="mitre") for q in shapes]).buffer(-small, join_style="mitre")
    out = []
    for shape in getattr(whole, "geoms", [whole]):
        # growing and shrinking leaves edges of almost no length, whose directions would show as stripes on the rim
        lines = [np.array(q.simplify(small).coords) for q in (shape.exterior, *shape.interiors)]
        out.append(Outline.make_compound_path(*(Outline(q, closed=True) for q in lines)))
    return out


def flat_part(plate, x, y, colours, outline):
    """A plane part as a plate that lies on the desk."""
    from matplotlib.path import Path as Outline

    outlines = outline if isinstance(outline, list) else [outline]
    every = np.vstack([q.vertices for q in outlines])
    lo, hi = every.min(axis=0), every.max(axis=0)
    middle, half = (lo + hi) / 2, (hi - lo).max() / 2
    dx, dy = (x[0, 1] - x[0, 0]) / 2, (y[1, 0] - y[0, 0]) / 2
    extent = ((x.min() - dx - middle[0]) / half, (x.max() + dx - middle[0]) / half, (y.min() - dy - middle[1]) / half, (y.max() + dy - middle[1]) / half)
    turn = -np.pi / 2 if (hi - lo)[1] > 1.2 * (hi - lo)[0] else 0  # a tall part lies on its side
    return [(t.moved(turn=turn), "dull") for q in outlines for t in plate(Outline((q.vertices - middle) / half, q.codes), colours, extent, 0.09, 0.01, z=-0.045)]


def box(spans, value, coloured):
    """The faces of a box that the viewer sees: front, left and top."""
    from studio import relief

    lo, hi = np.array(spans, dtype=float).T
    half = (hi - lo).max() / 2
    ends = [np.linspace(a, b, 160) for a, b in spans]
    sides = []
    for fixed_axis, end in ((1, lo[1]), (0, lo[0]), (2, hi[2])):
        p, q = [k for k in range(3) if k != fixed_axis]
        a, b = np.meshgrid(ends[p], ends[q], indexing="ij")
        at = [None] * 3
        at[p], at[q], at[fixed_axis] = a, b, np.full(a.shape, end)
        sides.append((at, value(*at), fixed_axis))
    low, high = min(v.min() for _, v, _ in sides), max(v.max() for _, v, _ in sides)
    out = []
    for at, v, axis in sides:
        t = relief(*[(c - (l0 + h0) / 2) / half for c, l0, h0 in zip(at, lo, hi)], coloured(v, low, high))
        n = np.zeros(3)
        n[axis] = 1.0 if axis == 2 else -1.0
        t.normals = np.tile(n, (len(t.points), 1))
        out.append(t)
    return out


def body(parts, value, coloured, where_is=None, whole=None, blocks=()):
    """The surface of parts from STEP files, every face cut along its exact edges."""
    import shapely
    from shapely.ops import unary_union
    from studio import Thing, linear

    pieces, seen = [], []
    for g in parts:
        for patch in g.patches:
            if patch.dim != 2 or whole and patch.name in whole[2]:
                continue
            if patch.outline:
                lines = [e.evaluate(np.linspace(*map(float, e.param_ranges[0]), 2 if e.kind.lower() == "line" else 97)[:, None])[0] for e in patch.outline]
                region = unary_union(list(shapely.get_parts(shapely.polygonize([shapely.node(shapely.MultiLineString([np.round(q, 12) for q in lines]))]))))
                shape = region
                for hole in shapely.get_parts(shapely.polygonize([shapely.MultiLineString(lines)])):
                    p = np.array(hole.representative_point().coords)
                    where = patch.evaluate(p)[0]
                    if not bool(np.all(g.contains(dict(zip(g.coord_names, where.T))))):
                        shape = shape.difference(hole)
            else:
                at = trimmed(g, patch)
                where, normal = patch.evaluate(at)
                seen.append(value(g, *where.T))
                pieces.append(where_is(where, normal) if where_is else (where, normal))
                continue
            if shape.is_empty:
                continue
            lo, hi = np.array(shape.bounds[:2]), np.array(shape.bounds[2:])
            n = 36
            grid = [shapely.box(*(lo + (hi - lo) * np.array([i, j]) / n), *(lo + (hi - lo) * np.array([i + 1, j + 1]) / n)) for i in range(n) for j in range(n)]
            cut = [c for c in shapely.intersection(np.array(grid), shape) if c.area > 0]
            corners = []
            for c in cut:
                for t in shapely.constrained_delaunay_triangles(c).geoms:
                    corners.append(np.asarray(t.exterior.coords)[:3])
            at = np.concatenate(corners)
            where, normal = patch.evaluate(at)
            seen.append(value(g, *where.T))
            pieces.append(where_is(where, normal) if where_is else (where, normal))
    for axis, plane in whole[1].items() if whole else ():  # the part on the other side of a plane of symmetry
        other = np.where(np.arange(3) == axis, -1.0, 1.0)
        pieces, seen = pieces + [(w * other + (1 - other) * plane, n * other) for w, n in pieces], seen + seen
    low = np.min([w.min(axis=0) for w, _ in pieces], axis=0)
    high = np.max([w.max(axis=0) for w, _ in pieces], axis=0)
    values = seen
    every = np.concatenate(values)
    every = every[np.isfinite(every)]
    out = []
    for (where, normal), v in zip(pieces, values):
        p = (where - (low + high) / 2) / ((high - low).max() / 2)
        out.append(Thing(p, np.arange(len(p)).reshape(-1, 3), normal, linear(coloured(v, every.min(), every.max())), np.zeros(len(p))))
    for start, end in blocks:
        for axis in (0, 1):  # the two sides in the planes of symmetry; air covers the others
            if start[axis] == low[axis]:
                a, b, c, d = (np.array(start, dtype=float) for _ in range(4))
                other = 1 - axis
                b[other], c[other], c[2], d[2] = end[other], end[other], end[2], end[2]
                p = (np.array([a, b, c, a, c, d]) - (low + high) / 2) / ((high - low).max() / 2)
                grey = linear(np.tile([0.45, 0.49, 0.55], (6, 1)))
                out.append(Thing(p, np.arange(6).reshape(-1, 3), np.tile(-np.eye(3)[axis], (6, 1)), grey, np.zeros(6)))
    return out


def trimmed(g, patch, n: int = 120) -> np.ndarray:
    """Triangles in the parameters of a curved face, cut where the part ends: the face itself knows only its full turn."""
    ends = [np.linspace(float(a), float(b), n + 1) for a, b in patch.param_ranges]
    a, b = np.meshgrid(*ends, indexing="ij")
    size = max(hi - lo for lo, hi in g.bbox.values())

    def inside(p):
        return g.contains_points(patch.evaluate(p.reshape(-1, 2))[0], tol=1e-6 * size).reshape(p.shape[:-1])

    q = np.stack([a, b], axis=-1)
    one, two, three, four = q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]
    tri = np.concatenate([np.stack(t, axis=2).reshape(-1, 3, 2) for t in ((one, two, three), (one, three, four))])
    keep = inside(tri)
    count = keep.sum(axis=1)
    out = [tri[count == 3]]
    for many in (1, 2):  # corners inside: a triangle remains, or a quadrangle
        t, k = tri[count == many], keep[count == many]
        if not len(t):
            continue
        lone = np.argmax(k if many == 1 else ~k, axis=1)
        p, q, r = (t[np.arange(len(t)), (lone + j) % 3] for j in range(3))

        def edge(good, bad):
            for _ in range(30):
                middle = 0.5 * (good + bad)
                ok = inside(middle)[:, None]
                good, bad = np.where(ok, middle, good), np.where(ok, bad, middle)
            return good

        if many == 1:
            out.append(np.stack([p, edge(p, q), edge(p, r)], axis=1))
        else:
            u, v = edge(q, p), edge(r, p)
            out += [np.stack([u, q, r], axis=1), np.stack([u, r, v], axis=1)]
    return np.concatenate(out).reshape(-1, 2)


def curves(s, m, axis: str, span, path: Path) -> str:
    """Up to four unknowns of one coordinate on the dark stage. Returns what is shown."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from studio import DARK

    x = np.linspace(*span, 900)
    x[0], x[-1] = span
    lines = {}
    if s.eigenvalues:  # the smallest values name their modes, each with its largest height as 1
        v = s(**{axis: x})
        first = next(iter(v)).split("#")[0]
        value = next(n for n, f in m.fields.items() if f.is_eigenvalue)
        for k in sorted(range(len(s.eigenvalues)), key=lambda k: abs(s.eigenvalues[k]))[:8]:
            q = np.real(v[f"{first}#{k + 1}"])
            lines[f"{value} = {np.real(s.eigenvalues[k]):.3g}".replace("-", "\u2212")] = q / q[np.argmax(np.abs(q) > 0.999 * np.abs(q).max())]
    else:
        for n in [n for n, f in m.fields.items() if f.domain_args == (axis,)][:4]:
            lines[n] = np.real(np.asarray(s.evaluate(n, **{axis: x}), dtype=complex)).ravel()[: len(x)]
    size = [np.abs(q).max() for q in lines.values()]
    alike = max(size) < 20 * max(min(size), 1e-300)
    if not alike:
        lines = {n: q / max(np.abs(q).max(), 1e-300) for n, q in lines.items()}
    low, high = min(q.min() for q in lines.values()), max(q.max() for q in lines.values())
    size, together = max(high - low, 1e-300), []
    for n, q in lines.items():  # lines that cover each other are one line with both names
        same = next((g for g in together if np.abs(lines[g[0]] - q).max() < 0.004 * size), None)
        if same:
            same.append(n)
        else:
            together.append([n])
    together = together[:4]
    hidden = any(len(g) > 1 for g in together)
    lines = {" and ".join([g[0], *(n.split(" = ")[-1] for n in g[1:])]): lines[g[0]] for g in together}
    # names that would lie on each other move apart around their middle; those of one height keep their order
    gap, blocks, order = 0.07 * size, [], list(lines)
    for n in sorted(lines, key=lambda n: (round(lines[n][-1] / (0.01 * size)), -order.index(n))):
        blocks.append([[n], lines[n][-1]])
        while len(blocks) > 1 and blocks[-1][1] - blocks[-2][1] < gap * (len(blocks[-1][0]) + len(blocks[-2][0])) / 2:
            (b, y1), (a, y0) = blocks.pop(), blocks.pop()
            blocks.append([a + b, (y0 * len(a) + y1 * len(b)) / (len(a) + len(b))])
    place = {n: y + gap * (k - (len(names) - 1) / 2) for names, y in blocks for k, n in enumerate(names)}
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=100, facecolor=DARK)
    ax.set_facecolor(DARK)
    for (n, y), colour in zip(lines.items(), ("#ffb347", "#4fb3ff", "#3ddbb0", "#ff7a6b")):
        for wide, faint in ((14, 0.05), (8, 0.09)):
            ax.plot(x, y, color=colour, lw=wide, alpha=faint, solid_capstyle="round")
        ax.plot(x, y, color=colour, lw=2.6, solid_capstyle="round")
        if len(lines) > 1:
            ax.annotate("\u2013", (x[-1], place[n]), xytext=(6, 0), textcoords="offset points", color=colour, va="center", fontsize=16, weight="bold")
        ax.annotate(n, (x[-1], place[n]), xytext=(20 if len(lines) > 1 else 9, 0), textcoords="offset points", color="#e8ecf2", va="center", fontsize=13 if len(n) < 5 else 11)
    ax.grid(color="#232a36", lw=0.8)
    ax.tick_params(colors="#9aa5b5", length=0, labelsize=11)
    ax.set_xlabel(axis, color="#9aa5b5", fontsize=12)
    ax.margins(x=0.02, y=0.12)
    if high - low < 1e-3 * max(abs(high), abs(low)):  # constant to the eye
        ax.set_ylim(min(0, 1.2 * low), max(0, 1.2 * high))
    for side in ax.spines.values():
        side.set_visible(False)
    fig.subplots_adjust(0.1, 0.13, min(0.87, 0.94 - 0.0105 * max(map(len, lines))), 0.95)  # room for the names
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, pil_kwargs={"quality": 84, "method": 6}, facecolor=DARK)
    plt.close(fig)
    if s.eigenvalues:
        return f"modes with {', '.join(lines)}" + (". Two values with one line have the same shape" if hidden else "")
    return ", ".join(lines) + ("" if alike else ", each divided by its largest value") + (". They differ by less than the width of the line" if hidden else "")


def work(key: str, case: dict) -> tuple[str, dict]:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.path.insert(0, str(HERE))
    import checkout  # noqa: F401
    from pdae_asymp import TaylorConfig, parse_modelica_file, solve

    start = time.time()
    try:
        s = solve(parse_modelica_file(MODELS / case["model"], param_overrides=case["params"] or None), case["method"], order=case["order"], taylor=TaylorConfig(**{"max_seconds": 600, **case["options"]}))
        took = time.time() - start
        found = draw(s, key, IMAGES / f"{key.replace(':', '-')}.webp", physics(key, case), case["model"].split("/")[-1])
        return key, {**found, "status": s.status, "seconds": round(took, 1), "drawing": round(time.time() - start - took, 1)}
    except Exception as exc:
        import traceback

        return key, {"failed": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-600:]}


# ---------------------------------------------------------------------------------------- the page


def physics(key: str, case: dict) -> str:
    for field, names in SPECIAL.items():
        if any(key.split(":")[1] == n or case["title"].startswith(n) for n in names):
            return field
    text = f"{key.split(':')[1]} {case['title']}".lower()
    for field, words in FIELD.items():
        if any(w in text for w in words.split()):
            return field
    return "Mathematics" if key.startswith("series") else "Other"


def page(every: dict, found: dict) -> None:
    """The cards as HTML, with the data that the filters need."""
    cards, count = [], {"solved": 0, "missed": 0, "open": 0, "other": 0}
    order = ["Structures", "Heat", "Flow", "Electromagnetics", "Acoustics and waves", "Chemistry", "Mathematics", "Other"]
    states = ["model" in c and "values" in c["result"] for c in every.values()]
    ranked = sorted(zip(every, states), key=lambda q: (FIRST.index(q[0]) if q[0] in FIRST and found.get(q[0], {}).get("shows") else len(FIRST), order.index(physics(q[0], every[q[0]])), not q[1], -len(found.get(q[0], {}).get("coordinates", ()))))
    for key, _ in ranked:
        c = every[key]
        source, field = key.split(":")[0], physics(key, c)
        r, f = c.get("result", {}), found.get(key, {})
        if "open" in c:
            state, note = ("open" if c["open"] == "open" else "other"), c["reason"]
        elif "values" not in r:
            state, note = "open", f"Not solved: {r.get('reason', 'no result')}"
        else:
            state = "solved" if r["status"] in ("converged", "exact", "unique") else "missed"
            note = measured(c, r)
            if state == "solved" and far(c, r) >= 0.015:  # shown as 2 % or more
                note += f". {WHY.get(key) or c['remark'] or 'The cause is not known.'}"
        count[state] += 1
        dims = len(f.get("coordinates", ()))
        picture = f'<img src="{{img}}/cases/{key.replace(":", "-")}.webp" alt="{html.escape(c["title"])}: {html.escape(f.get("shows", ""))}">' if f.get("shows") else ""
        link = f'<a href="{{files}}/{c["model"]}">{html.escape(c["title"])}</a>' if "model" in c else html.escape(c["title"])
        word = {"solved": "", "missed": "tolerance not reached", "open": "not solved", "other": "repeated, or nothing to solve"}[state]
        cards.append(f'<li class="case {state}" data-field="{field}" data-dims="{dims}" data-list="{LISTS[source].split(",")[0]}" data-state="{state}">{picture}<h3>{link}</h3>'
                     + (f'<p class="state">{word}</p>' if word else "") + f"<p>{html.escape(note)}</p>" + (f'<p class="from">{html.escape(shown(f, field))}</p>' if f.get("shows") else "") + f"<p class=\"from\">{html.escape(LISTS[source])}: {html.escape(c['where'])}</p></li>")  # fmt: skip
    body_ = "\n".join(cards).replace("{img}", "{imagesdir}").replace("{files}", "{attachmentsdir}")
    (PAGES / "partials/gallery.adoc").write_text(f'[subs="attributes"]\n++++\n<ul class="cases">\n{body_}\n</ul>\n++++\n', encoding="utf-8", newline="\n")
    print(count)


def shown(f: dict, field: str) -> str:
    """What the picture shows, in words."""
    what, names = f["shows"], {"T": "temperature", "V": "potential", "c": "concentration", "p": "pressure" if field in ("Flow", "Acoustics and waves") else "potential" if field == "Electromagnetics" else "p of the model"}
    if what == "size of u and v" and field == "Structures":
        what = "size of the movement"
    names |= {"f": "stream function"} if field == "Flow" else {}
    symbol, _, rest = what.partition(",")
    if len(f["coordinates"]) == 1:
        return f"Curves: {what}"
    if len(symbol) < 4 and rest.startswith(" over") or len(what) < 4:
        symbol = names.get(symbol, f"{symbol} of the model")
    return f"Picture: {symbol}{',' if rest else ''}{rest}" + (". Drawn shorter than it is" if f.get("stretched") else "") + (f". A {f['whole']} is computed, the rest is mirrored" if f.get("whole") else "")


def far(case: dict, r: dict) -> float:
    """The relative distance of the first number from its reference."""
    reference = case["wanted"][0][1]
    return abs(r["values"][0] / reference - 1) if reference else 0.0


def written(v: float) -> str:
    """Five digits; whole numbers up to ten million without a power of ten."""
    return f"{v:.0f}" if 1e5 <= abs(v) < 1e7 else f"{v:.5g}"


def measured(case: dict, r: dict) -> str:
    """How far the result is from its reference, in words."""
    name, reference, _ = case["wanted"][0]
    value = r["values"][0]
    if reference is None:
        return f"{name}: {written(value)}"
    if reference == 0:
        return f"{name}: {abs(value):.0e}"
    gap = abs(value / reference - 1)
    if gap < 1e-9:
        return f"{name}: {written(value)}, equal to the reference"
    if gap < 1e-5:
        return f"{name}: {written(value)}, less than 0.001\u00a0% from the reference"
    return f"{name}: {written(value)}, {float(f'{100 * gap:.{2 if gap >= 0.1 else 1}g}'):g}\u00a0% from the reference {written(reference)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--below", type=float, default=1e9, help="only cases that need fewer seconds than this")
    parser.add_argument("--page", action="store_true")
    args = parser.parse_args()
    every = cases()
    found = json.loads(FOUND.read_text(encoding="utf-8")) if FOUND.exists() else {}
    wanted = [k for k, c in every.items() if "model" in c and (k in args.names or k.split(":")[0] in args.names or not args.names and "shows" not in found.get(k, {})) and c["result"].get("seconds", 0) < args.below]
    if not args.page:
        import psutil

        wanted.sort(key=lambda k: every[k]["result"].get("seconds", 0))
        while wanted:  # new processes now and then, to give memory back; only one while the computer is short of it
            jobs = args.jobs if psutil.virtual_memory().available > 6 * 2**30 else 1
            now, wanted = wanted[: 4 * jobs], wanted[4 * jobs :]
            with ProcessPoolExecutor(jobs) as pool:
                for job in as_completed([pool.submit(work, k, every[k]) for k in now]):
                    key, r = job.result()
                    print(key, r if "failed" in r else f"{r['shows'][:50]} {r['seconds']} + {r['drawing']} s", flush=True)
                    found[key] = {k: v for k, v in r.items() if k not in ("trace", "seconds", "drawing")}
                    FOUND.write_text(json.dumps(dict(sorted(found.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    page(every, found)


if __name__ == "__main__":
    main()
