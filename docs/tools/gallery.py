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
}
FIELD = {  # words in the title or the key, and the field of physics; the first match counts
    "Electromagnetics": "capaci current electro busbar coil anode disc electrode polariz cell bath magnet wire waveguide glass plate_optics fresnel coax helmholtz perforated chip crossing kinetics tabulated tertiary horseshoe balls scap fringe",
    "Acoustics and waves": "sound loudspeaker muffler sphere_sc spherical scatter pulsating duct cavity room soliton wave kdv shallow",
    "Flow": "flow cylinder benchmark channel vortices couette driven step wake burgers groove",
    "Chemistry": "bed reactor catalyst washcoat langmuir reaction residence pellet diffusi monolith",
    "Structures": "cantilever plate beam bar strip pulley wrench ring column buckling rod rotor cracks mode pentagon hook stresses block_pressure deep stretch elastica inflated plastic",
    "Heat": "heat temperature copper block slab quench sink layers intrusion glacier bedrock fin radiation heater rayleigh water_air hot_edge switched pid benard actuator",
}

SPECIAL = {  # and where words are not enough: keys, or the beginning of a title
    "Heat": ["bar", "Plate with two temp", "hot_edge", "ring_fin", "ring_fin3d", "angle", "switched_steady", "pid_rod", "bedrock", "wave_source", "Active and passive", "Heat sink with air"],
    "Chemistry": ["langmuir", "surface_kinetics"],
    "Flow": ["benard", "Kelvin-Helmholtz", "Perforated well", "Wire gauze", "driven_cavity", "Vortex shedding", "Coating of a fibre", "Pulse in an artery", "Artery with"],
    "Mathematics": ["transport", "sine_product", "heatpole", "projection", "angle3d", "poisson1d", "poisson_line", "poisson_square", "rosenbrock", "Extrusion", "Transport with", "Rosenbrock"],
    "Electromagnetics": ["Induction heating", "Pyramidal"],
    "Structures": ["Elastic wave", "barwave"],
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
            out[f"{source}:{c.key}"] = {"title": c.title, "where": c.where, "model": c.model, "options": c.options, "params": c.params, "method": c.method, "order": c.order,
                                        "wanted": [[w.name, w.reference, w.origin] for w in c.wanted], "result": r}  # fmt: skip
        for k, o in enumerate(listed.OPEN):
            out[f"{source}:open{k}"] = {"title": o.title, "where": o.where, "reason": o.reason, "open": o.status}
    for source, script in (("elmer", elmer_cases), ("comsol", comsol_cases)):
        known_here = json.loads(script.RESULTS.read_text(encoding="utf-8"))
        for where, title, model, options, wanted, _ in script.CASES:
            out[f"{source}:{model.split('/')[-1]}"] = {"title": title, "where": where, "model": f"{'comsol' if source == 'comsol' else 'elmer'}/{model}.pmo", "options": options, "params": {}, "method": "auto", "order": None,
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
    most = max(len(f.domain_args) for f in fields.values())
    full = [n for n, f in fields.items() if len(f.domain_args) == most]
    for parts, name in ((("u", "v", "w"), "size of the movement"), (("u", "v"), "size of u and v")):
        if set(parts) <= set(full):
            return f"sqrt({' + '.join(f'{p}^2' for p in parts)})", name
    return full[0], fields[full[0]].description or full[0]


def draw(s, key: str, path: Path) -> dict:
    from studio import HEAT, SIGNED, Lamp, Stage, plate, relief

    m = s.model
    expr, name = chosen(s, key)
    used = [f for n, f in m.fields.items() if f.domain_args and n in expr.replace("(", " ").replace(")", " ").replace("^", " ").split()] or [f for f in m.fields.values() if f.domain_args]
    axes = list(used[0].domain_args)
    parts = [g.geometry for g in m.geometries.values() if g.geometry is not None]
    system = m.metadata.get("system")

    def at(**p):
        shape = np.broadcast(*p.values()).shape
        p = {k: np.clip(np.broadcast_to(v, shape).ravel(), m.domains[k].start, m.domains[k].end) for k, v in p.items()}
        return np.real(np.asarray(s.evaluate(expr, **p), dtype=complex)).reshape(-1)[: int(np.prod(shape))].reshape(shape)

    span = {a: (float(m.domains[a].start), float(m.domains[a].end)) for a in m.domains}
    info = {"shows": name, "coordinates": axes}

    if len(axes) == 1:
        curves(s, m, axes[0], span[axes[0]], path)
        return info

    def coloured(values, lo=None, hi=None):
        good = values[np.isfinite(values)]
        lo, hi = np.min(good) if lo is None else lo, np.max(good) if hi is None else hi
        if lo < 0 < hi and min(-lo, hi) > 0.12 * max(-lo, hi):
            top = max(-lo, hi)
            return SIGNED(np.nan_to_num((values / top + 1) / 2, nan=0.5))[..., :3]
        return HEAT(0.06 + 0.94 * np.nan_to_num((values - lo) / max(hi - lo, 1e-300)))[..., :3]

    lamps = [Lamp((-2.2, -1.4, 4.4), 2.2, 1.6, 1.1, "#fff6ec"), Lamp((4.6, -1.8, 1.4), 1.0, 2.6, 0.4, "#dbe8ff"), Lamp((0.4, 4.4, 2.6), 4.6, 0.7, 0.4, "#f2f6ff")]
    timed = [a for a in axes if a in ("t", "time")]
    place = [a for a in axes if a not in timed]
    fixed = {a: span[a][1] for a in m.domains if a not in place or a in timed}
    things, eye = [], (0.0, -3.0, 3.3)

    if len(place) == 1 and timed:  # a height above place and time
        a, b = np.meshgrid(np.linspace(*span[place[0]], 260), np.linspace(*span[timed[0]], 260), indexing="ij")
        z = at(**{place[0]: a, timed[0]: b})
        flat = (z - z.min()) / max(np.ptp(z), 1e-300)
        x, y = np.meshgrid(np.linspace(-1, 1, 260), np.linspace(-0.75, 0.75, 260), indexing="ij")
        things.append((relief(x, y, 0.62 * flat - 0.31, coloured(z)), "gloss"))
        eye, info["shows"] = (-1.5, -3.3, 2.2), f"{name}, over {place[0]} (to the right) and time (to the back)"
    elif parts and len(place) == 3:
        things = [(t, "dull") for t in body(parts, lambda x, y, z: at(**{**fixed, **dict(zip(place, (x, y, z)))}), coloured)]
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
            data = field_on_all([(g, lambda x, y: at(**{**fixed, place[0]: x, place[1]: y})) for g in parts], n=560)
        x, y, z, inside, outline = data
        things = flat_part(plate, x, y, coloured(np.where(np.isfinite(z), z, np.nan), z[inside].min(), z[inside].max()), outline)
    elif system is not None and set(system.cartesian) - set(place):  # other coordinates: the plane that they fill
        a, b = np.meshgrid(*(np.linspace(*span[q], 500) for q in place), indexing="ij")
        where = system.to_cartesian({**{q: np.full(a.size, sum(span.get(q, (0, 0))) / 2) for q in system.names}, place[0]: a.ravel(), place[1]: b.ravel()})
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

    picture = stage.on_stage(720, 450, samples=6, over=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(picture).save(path, quality=82, method=6)
    return info


def flat_part(plate, x, y, colours, outline):
    """A plane part as a plate that lies on the desk."""
    from matplotlib.path import Path as Outline

    lo, hi = outline.vertices.min(axis=0), outline.vertices.max(axis=0)
    middle, half = (lo + hi) / 2, (hi - lo).max() / 2
    path = Outline((outline.vertices - middle) / half, outline.codes)
    dx, dy = (x[0, 1] - x[0, 0]) / 2, (y[1, 0] - y[0, 0]) / 2
    extent = ((x.min() - dx - middle[0]) / half, (x.max() + dx - middle[0]) / half, (y.min() - dy - middle[1]) / half, (y.max() + dy - middle[1]) / half)
    return [(t, "dull") for t in plate(path, colours, extent, 0.09, 0.01, z=-0.045)]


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


def body(parts, value, coloured):
    """The surface of parts from STEP files, every face cut along its exact edges."""
    import shapely
    from shapely.ops import unary_union
    from studio import Thing, linear

    pieces = []
    for g in parts:
        for patch in g.patches:
            if patch.dim != 2:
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
                (a0, a1), (b0, b1) = patch.param_ranges
                shape = shapely.box(float(a0), float(b0), float(a1), float(b1))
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
            pieces.append((where, normal))
    low = np.min([w.min(axis=0) for w, _ in pieces], axis=0)
    high = np.max([w.max(axis=0) for w, _ in pieces], axis=0)
    values = [value(*w.T) for w, _ in pieces]
    every = np.concatenate(values)
    every = every[np.isfinite(every)]
    out = []
    for (where, normal), v in zip(pieces, values):
        p = (where - (low + high) / 2) / ((high - low).max() / 2)
        out.append(Thing(p, np.arange(len(p)).reshape(-1, 3), normal, linear(coloured(v, every.min(), every.max())), np.zeros(len(p))))
    return out


def curves(s, m, axis: str, span, path: Path) -> None:
    """All unknowns of one coordinate, each as a share of its largest value, on the dark stage."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from studio import DARK

    x = np.linspace(*span, 900)
    x[0], x[-1] = span
    names = [n for n, f in m.fields.items() if f.domain_args == (axis,)][:4]
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=100, facecolor=DARK)
    ax.set_facecolor(DARK)
    for n, colour in zip(names, ("#ffb347", "#4fb3ff", "#3ddbb0", "#ff7a6b")):
        y = np.real(np.asarray(s.evaluate(n, **{axis: x}), dtype=complex)).ravel()[: len(x)]
        for wide, faint in ((14, 0.05), (8, 0.09)):
            ax.plot(x, y, color=colour, lw=wide, alpha=faint, solid_capstyle="round")
        ax.plot(x, y, color=colour, lw=2.6, solid_capstyle="round")
        ax.annotate(n, (x[-1], y[-1]), xytext=(9, 0), textcoords="offset points", color="#e8ecf2", va="center", fontsize=13)
    ax.grid(color="#232a36", lw=0.8)
    ax.tick_params(colors="#9aa5b5", length=0, labelsize=11)
    ax.set_xlabel(axis, color="#9aa5b5", fontsize=12)
    ax.margins(x=0.02, y=0.12)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.subplots_adjust(0.1, 0.13, 0.92, 0.95)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, pil_kwargs={"quality": 84, "method": 6}, facecolor=DARK)
    plt.close(fig)


def work(key: str, case: dict) -> tuple[str, dict]:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.path.insert(0, str(HERE))
    import checkout  # noqa: F401
    from pdae_asymp import TaylorConfig, parse_modelica_file, solve

    start = time.time()
    try:
        s = solve(parse_modelica_file(MODELS / case["model"], param_overrides=case["params"] or None), case["method"], order=case["order"], taylor=TaylorConfig(**{"max_seconds": 600, **case["options"]}))
        took = time.time() - start
        found = draw(s, key, IMAGES / f"{key.replace(':', '-')}.webp")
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
    for key, c in every.items():
        source, field = key.split(":")[0], physics(key, c)
        r, f = c.get("result", {}), found.get(key, {})
        if "open" in c:
            state, note = ("open" if c["open"] == "open" else "other"), c["reason"]
        elif "values" not in r:
            state, note = "open", f"Not solved: {r.get('reason', 'no result')}"
        else:
            state = "solved" if r["status"] in ("converged", "exact", "unique") else "missed"
            note = measured(c, r)
        count[state] += 1
        dims = len(f.get("coordinates", ()))
        picture = f'<img src="{{img}}/cases/{key.replace(":", "-")}.webp" alt="{html.escape(c["title"])}: {html.escape(f.get("shows", ""))}" width="720" height="450" loading="lazy" decoding="async">' if f.get("shows") else ""
        link = f'<a href="{{files}}/{c["model"]}">{html.escape(c["title"])}</a>' if "model" in c else html.escape(c["title"])
        word = {"solved": "", "missed": "tolerance not reached", "open": "not solved", "other": "repeated, or nothing to solve"}[state]
        cards.append(f'<li class="case {state}" data-field="{field}" data-dims="{dims}" data-list="{LISTS[source].split(",")[0]}" data-state="{state}">{picture}<h3>{link}</h3>'
                     + (f'<p class="state">{word}</p>' if word else "") + f"<p>{html.escape(note)}</p><p class=\"from\">{html.escape(LISTS[source])}: {html.escape(c['where'])}</p></li>")  # fmt: skip
    body_ = "\n".join(cards).replace("{img}", "{imagesdir}").replace("{files}", "{attachmentsdir}")
    (PAGES / "partials/gallery.adoc").write_text(f'[subs="attributes"]\n++++\n<ul class="cases">\n{body_}\n</ul>\n++++\n', encoding="utf-8", newline="\n")
    print(count)


def measured(case: dict, r: dict) -> str:
    """How far the result is from its reference, in words."""
    name, reference, _ = case["wanted"][0]
    value = r["values"][0]
    if reference is None:
        return f"{name}: {value:.5g}"
    if reference == 0:
        return f"{name}: {abs(value):.0e}"
    gap = abs(value / reference - 1)
    if gap < 1e-9:
        return f"{name}: {value:.5g}, equal to the reference"
    return f"{name}: {value:.5g}, {100 * gap:.1g} % from the reference {reference:.5g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--page", action="store_true")
    args = parser.parse_args()
    every = cases()
    found = json.loads(FOUND.read_text(encoding="utf-8")) if FOUND.exists() else {}
    wanted = [k for k, c in every.items() if "model" in c and (k in args.names or k.split(":")[0] in args.names or not args.names and "shows" not in found.get(k, {}))]
    if not args.page:
        wanted.sort(key=lambda k: every[k]["result"].get("seconds", 0))
        with ProcessPoolExecutor(args.jobs) as pool:
            for job in as_completed([pool.submit(work, k, every[k]) for k in wanted]):
                key, r = job.result()
                print(key, r if "failed" in r else f"{r['shows'][:50]} {r['seconds']} + {r['drawing']} s", flush=True)
                found[key] = {k: v for k, v in r.items() if k not in ("trace", "seconds", "drawing")}
                FOUND.write_text(json.dumps(dict(sorted(found.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    page(every, found)


if __name__ == "__main__":
    main()
