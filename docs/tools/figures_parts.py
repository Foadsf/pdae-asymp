"""Plane parts as things that lie on the stage: cut from their CAD outline and coloured with the solution.

    python docs/tools/figures_parts.py            # everything
    python docs/tools/figures_parts.py blade      # only this
"""

from __future__ import annotations

import sys

from comsol_cases import MODELS as COMSOL
from elmer_cases import MODELS as ELMER
from figures import DOCS, EXAMPLES, at, beside_hole, load, outline
from figures_elmer import field
from figures_language import solved, stress
from matplotlib.path import Path as Outline
import numpy as np
from pdae_asymp import parse_modelica_file
from studio import HEAT, LOAD, SIGNED, WATER, Stage, kept, legend, lines, plate, relief, rings


def coloured(z: np.ndarray, cmap, lo: float, hi: float, levels=(), strength: float = 0.4, other: np.ndarray | None = None) -> np.ndarray:
    """An image of a field with fine lines of equal values, pale ones, or dark ones for the values of a second field.
    Pixels outside take the colour of the nearest one inside."""
    from scipy.ndimage import distance_transform_edt, zoom

    def finer(q):  # finer pixels for the lines
        near = distance_transform_edt(~np.isfinite(q), return_distances=False, return_indices=True)
        return zoom(q[tuple(near)], 3, order=3, grid_mode=True, mode="nearest")

    z = finer(z)
    image = cmap(np.clip((z - lo) / (hi - lo), 0, 1))[..., :3]
    if len(levels):
        w = strength * lines(z if other is None else finer(other), levels, 1.6 if other is None else 5.0)[..., None]
        image = image * (1 - w) + w * (1.0 if other is None else 0.06)
    return image


def on_part(path, function, n: int = 800) -> dict[str, np.ndarray]:
    """Values on pixels in and just around a part, given by its outline."""
    from scipy.ndimage import binary_dilation

    lo, hi = path.vertices.min(0), path.vertices.max(0)
    step = (hi - lo).max() / n
    x, y = (np.arange(a - 4 * step, b + 5 * step, step) for a, b in zip(lo, hi))
    u, v = np.meshgrid(x, y)
    spots = np.column_stack([u.ravel(), v.ravel()])
    inside, *holes = (Outline(np.vstack([line, line[:1]])).contains_points(spots).reshape(u.shape) for line in rings(path))
    for hole in holes:
        inside = inside & ~hole
    near = binary_dilation(inside, iterations=3)
    z = np.full(u.shape, np.nan)
    z[near] = function(u[near], v[near])
    return {"x": x, "y": y, "z": z, "inside": inside}


def blade() -> None:
    part = parse_modelica_file(DOCS / "blade_cooling.pmo").geometries["Blade"].geometry

    def values() -> dict:
        s = load(DOCS / "blade_cooling.pmo", tol=5e-3)
        return on_part(outline(part), lambda x, y: at(s, x, y)["T"].real)

    v = kept("blade", values)
    z, inside = v["z"], v["inside"]
    print(f"  T from {z[inside].min():.3f} to {z[inside].max():.3f}")
    half = 0.5 * (v["x"][1] - v["x"][0])
    extent = (v["x"][0] - half, v["x"][-1] + half, v["y"][0] - half, v["y"][-1] + half)
    path = outline(part)
    lo, hi = path.vertices.min(0), path.vertices.max(0)
    size, middle = (hi - lo).max(), 0.5 * (lo + hi)
    picture = coloured(z, HEAT, 0.1, 1.0, np.arange(0.05, 1, 0.05), 0.35)
    stage = Stage(eye=(middle[0] - 0.55 * size, middle[1] - 1.55 * size, 1.45 * size), at=(middle[0], middle[1] - 0.01 * size, 0.06 * size), view=21)
    plain = coloured(z, HEAT, 0.1, 1.0)
    stage.add(plate(path, picture, extent, 0.16 * size, plain=plain), "gloss", rough=0.16)
    stage.still("blade", 1600, 1000)
    legend("blade", ("temperature: 0 is the cooling air, 1 the hot gas", HEAT, {(t - 0.1) / 0.9: f"{t:g}" for t in (0.2, 0.4, 0.6, 0.8, 1)}))


def cut(v: dict, path, cmap, lo: float, hi: float, thick: float, levels=(), strength: float = 0.4, by=(0.0, 0.0), other: np.ndarray | None = None) -> list:
    """A plane part with its field on top, moved by `by`. `other` is a second field whose lines are drawn instead."""
    half = 0.5 * (v["x"][1] - v["x"][0])
    extent = (v["x"][0] - half + by[0], v["x"][-1] + half + by[0], v["y"][0] - half + by[1], v["y"][-1] + half + by[1])
    picture, plain = coloured(v["z"], cmap, lo, hi, levels, strength, other), coloured(v["z"], cmap, lo, hi)
    moved = Outline(path.vertices + np.asarray(by), path.codes)
    return plate(moved, picture, extent, thick, plain=plain)


def round_line(radius: float, height: float, centre=(0.0, 0.0)) -> np.ndarray:
    turn = np.linspace(0, 2 * np.pi, 721)[:-1]
    return np.column_stack([centre[0] + radius * np.cos(turn), centre[1] + radius * np.sin(turn), np.full(720, height)])


def quarter() -> None:
    """The quarter ring of the CAD tutorial, and the same part with one warm edge."""

    def values() -> dict:
        s, warm = load(EXAMPLES / "annulus.pmo"), solved(DOCS / "warm_edge.pmo")
        path = outline(s.model.geometries["Omega"].geometry)
        a = on_part(path, lambda x, y: at(s, x, y)["u"])
        b = on_part(path, lambda x, y: at(warm, x, y)["T"])
        return {**a, "warm": b["z"]}

    v = kept("quarter", values)
    path = outline(parse_modelica_file(EXAMPLES / "annulus.pmo").geometries["Omega"].geometry)
    for name, z, cmap, lo, hi, levels in (("annulus", v["z"], WATER, 0, 1, np.arange(0.1, 1, 0.1)), ("warm-edge", v["warm"], HEAT, 20, 100, np.arange(30, 100, 10))):
        stage = Stage(eye=(-1.1, -3.2, 3.6), at=(1.02, 0.98, 0.1), view=16.5)
        stage.add(cut({**v, "z": z}, path, cmap, lo, hi, 0.24, levels), "gloss", rough=0.16)
        stage.still(name, 1600, 860)
    legend("annulus", ("u", WATER, {k: f"{k:g}" for k in (0, 0.2, 0.4, 0.6, 0.8, 1)}))
    legend("warm-edge", ("temperature in °C", HEAT, {(k - 20) / 80: str(k) for k in (20, 40, 60, 80, 100)}))


def pierced(radius: float, long: float = 3.0) -> Outline:
    """A plate, 4 wide, with a hole in the middle; it is pulled in the direction x of the picture."""
    box = np.array([(-long, -2.0), (long, -2.0), (long, 2.0), (-long, 2.0), (-long, -2.0)])
    return Outline.make_compound_path(Outline(box), Outline(np.vstack([round_line(radius, 0)[::-1, :2], [[radius, 0]]])))


def hole() -> None:
    def values() -> dict:
        s = load(DOCS / "plate_with_hole.pmo", tol=1e-4)
        fx = beside_hole(s, "(pder(u,x) + nu*pder(v,y))/(1 - nu^2)", 1)
        fy = beside_hole(s, "(pder(v,y) + nu*pder(u,x))/(1 - nu^2)", 1)
        ft = beside_hole(s, "(pder(u,y) + pder(v,x))/(2*(1 + nu))", 1)

        def mises(x, y):  # the model pulls along y, the picture along x
            x, y = np.clip(np.abs(y), 0, 2), np.clip(np.abs(x), 0, 3)
            a, b, c = fx(x, y), fy(x, y), ft(x, y)
            return np.sqrt(a**2 - a * b + b**2 + 3 * c**2)

        return on_part(pierced(1), mises, 900)

    v = kept("hole", values)
    print(f"  von Mises stress from {v['z'][v['inside']].min():.3f} to {v['z'][v['inside']].max():.3f}")
    stage = Stage(eye=(-3.4, -9.6, 8.6), at=(0.0, -0.12, 0.1), view=23.5)
    stage.add(cut(v, pierced(1), LOAD, 0, 4.62, 0.42), "satin", rough=0.22)
    stage.still("plate-with-hole")
    legend("plate-with-hole", ("von Mises stress / applied stress", LOAD, {k / 4.62: str(k) for k in range(5)}))


def plates() -> None:
    radii = (0.6, 1.0, 1.4)

    def values() -> dict:
        out = {}
        for k, r in enumerate(radii):
            f = stress(solved(DOCS / "plate_sizes.pmo", params={"R": r}, tol=2e-3), r)
            print(f"  R = {r}: largest stress {f(r, 0.0):.3f}")
            path = Outline(pierced(r).vertices[:, ::-1] * [1, 1], pierced(r).codes)
            out |= {f"{n}{k}": w for n, w in on_part(path, lambda x, y, f=f: f(np.clip(np.abs(x), 0, 2), np.clip(np.abs(y), 0, 3)), 700).items()}
        return out

    v = kept("plates", values)
    stage = Stage(eye=(-1.0, -17.5, 15.5), at=(0.1, -0.2, 0), view=21.3)
    for k, r in enumerate(radii):
        path = Outline(pierced(r).vertices[:, ::-1], pierced(r).codes)
        stage.add(cut({n: v[f"{n}{k}"] for n in ("x", "y", "z", "inside")}, path, LOAD, 0, 7.8, 0.42, by=(4.9 * (k - 1), 0)), "satin", rough=0.22)
    stage.still("plate-sizes", 1600, 860)
    legend("plate-sizes", ("stress in the direction of the pull / pull; pale grey is 0 or compression", LOAD, {k / 7.8: str(k) for k in (0, 2, 4, 6)}))


def pipes() -> None:
    """A pipe in insulation, in the middle and further and further beside it."""
    from figures_coordinates import bipolar, circles

    offs = (0.2, 0.5, 0.8)
    middle = 2 * np.pi / np.log(2)

    def values() -> dict:
        out = {}
        for k, e in enumerate(offs):
            s = solved(DOCS / "off_centre.pmo", params={"e": e})
            flow = s.integral("at(tau = asinh(a/ri)): pder(T, n)")
            print(f"  e = {e}: flow {flow:.8f}, exact {2 * np.pi / np.arccosh((5 - e**2) / 4):.8f}, {flow / middle - 1:+.1%} against the middle")
            a = np.sqrt((3 - e**2) ** 2 - 4 * e**2) / (2 * e)
            d = s.model.domains

            def warm(x, y, s=s, a=a, d=d):
                spot = {n: np.clip(q, d[n].start, d[n].end) for n, q in bipolar(a)(x, y).items()}
                return s(**spot)["T"]

            out |= {f"{n}{k}": w for n, w in on_part(circles(a), warm, 700).items()}
        return out

    v = kept("pipes", values)
    stage = Stage(eye=(-1.0, -19.0, 14.5), at=(0, -0.15, 0.2), view=16.5)
    for k, e in enumerate(offs):
        a = np.sqrt((3 - e**2) ** 2 - 4 * e**2) / (2 * e)
        outer, inner = np.hypot(a, 2), np.hypot(a, 1)
        by = (4.6 * (k - 1) - outer, 0)
        stage.add(cut({n: v[f"{n}{k}"] for n in ("x", "y", "z", "inside")}, circles(a), HEAT, 0, 1, 0.9, np.arange(0.2, 0.9, 0.2), 0.45, by=by), "satin", rough=0.25)
        place, turn = np.array([inner + by[0], 0]), np.linspace(0, 2 * np.pi, 361)
        for radius, sign in ((0.985, 1), (0.86, -1)):  # the pipe is scenery
            wall = np.stack([np.cos(turn), np.sin(turn)], 1)
            rows = np.array([0.0, 1.25])[:, None]
            stage.add(relief(place[0] + radius * wall[None, :, 0] + 0 * rows, radius * wall[None, :, 1] + 0 * rows, rows + 0 * turn, "#d9a066", normals=np.stack([np.repeat(np.column_stack([sign * wall, 0 * turn])[None], 2, 0)])[0]), "metal", rough=0.3)
        ring = np.array([0.86, 0.985])[:, None]
        stage.add(relief(place[0] + ring * np.cos(turn), ring * np.sin(turn), 0 * ring * turn + 1.25, "#d9a066", normals=np.array([0.0, 0, 1])), "metal", rough=0.3)
    stage.still("off-centre", 1600, 760)
    legend("off-centre", ("temperature: 1 at the pipe, 0 outside", HEAT, {k: f"{k:g}" for k in (0, 0.2, 0.4, 0.6, 0.8, 1)}))


def sandwich() -> None:
    names = (("A", "a"), ("P", "p"), ("Q", "q"), ("B", "b"))
    box = Outline(np.array([(0, 0), (2.04, 0), (2.04, 1), (0, 1), (0, 0)]))  # it lies on its side

    def values() -> dict:
        s = load(COMSOL / "layers.pmo", tol=1e-4)
        parts = [field(s, lambda v, f=f: v[f]) for _, f in names]

        def every(along, across):
            y, x = np.clip(along, 0, 2.04), np.clip(across, 0, 1)
            out = np.empty_like(y)
            for f, lo, hi in zip(parts, (0, 1, 1.02, 1.04), (1, 1.02, 1.04, 2.05)):
                m = (y >= lo) & (y < hi)
                out[m] = f(x[m], y[m])
            return out

        return on_part(box, every, 2000)

    v = kept("sandwich", values)
    print(f"  T from {v['z'][v['inside']].min():.3f} to {v['z'][v['inside']].max():.3f}")
    stage = Stage(eye=(0.6, -3.6, 3.0), at=(1.02, 0.46, 0.08), view=17)
    stage.add(cut(v, box, HEAT, 0, 1.28, 0.3, np.arange(0.1, 1.25, 0.1), 0.3), "dull")
    stage.still("thin-layers-heated", 1600, 860)
    legend("thin-layers-heated", ("temperature", HEAT, {k / 1.28: f"{k:g}" for k in (0, 0.2, 0.4, 0.6, 0.8, 1, 1.2)}))


def slot() -> None:
    """Air on both sides of a wall with a slot; the wall stands upright between the two halves."""
    far = np.arccosh(4)
    turn = np.linspace(0, 2 * np.pi, 721)
    edge = Outline(np.column_stack([np.sinh(far) / 2 * np.cos(turn), 2 * np.sin(turn)]))

    def values() -> dict:
        s = load(DOCS / "slot_convection.pmo", degree=24)

        def look(name):
            def f(x, y):
                w = np.arcsinh(2 * (x + 1j * y))
                return s(xi=np.clip(w.real, -far, far), eta=np.clip(w.imag, -np.pi / 2, np.pi / 2))[name]

            return f

        a, b = (on_part(edge, look(n), 900) for n in ("T", "psi"))
        return {**a, "psi": b["z"]}

    v = kept("slot", values)
    stage = Stage(eye=(-1.9, -6.6, 6.6), at=(0, -0.1, 0.12), view=25)
    stage.add(cut(v, edge, SIGNED, 0, 1, 0.3, np.linspace(-0.68, -0.02, 12), 0.6, other=v["psi"]), "gloss", rough=0.2)
    for side in (-1, 1):
        lo, hi = sorted((side * 0.5, side * 2.0))
        wall = Outline(np.array([(-0.03, lo), (0.03, lo), (0.03, hi), (-0.03, hi), (-0.03, lo)]))
        stage.add(plate(wall, np.ones((2, 2, 3)) * 0.82, (-1, 1, -3, 3), 0.62, 0.012, side="#c8ced8"), "metal", rough=0.35)
    stage.still("slot-convection")
    legend("slot-convection", ("temperature", SIGNED, {0: "cold", 1: "warm"}))


def rod() -> None:
    """The whole bent rod with the stress on its skin, and its first shape beside it."""
    around, along = 181, 500

    def values() -> dict:
        s = load(ELMER / "hook.pmo", tol=5e-3, max_seconds=1500)
        turn = np.linspace(0, np.pi, around)[:, None]
        a, b = np.broadcast_to(0.3 * np.cos(turn), (around, along)), np.broadcast_to(0.3 * np.sin(turn), (around, along))
        out = []
        for name, load_, ends in (("u", "P", (0, 1)), ("v", "Q", (1, 1 + np.pi / 2))):
            place = {"a": a, "b": b, "s": np.broadcast_to(np.linspace(*ends, along), (around, along))}
            angle = np.maximum(place["s"] - 1, 0)
            outward, forward = (np.cos(angle), np.sin(angle)), (-np.sin(angle), np.cos(angle))
            x, y = (1 + a) * outward[0], (1 + a) * outward[1] + np.minimum(place["s"] - 1, 0)
            moved = [s.evaluate(f"{name}[{k}]", **place) for k in (1, 2, 3)]
            after = [o + moved[0] * p + moved[2] * q for o, p, q in zip((x, y), outward, forward)]
            out.append((x, y, b, *after, b + moved[1], s.evaluate(f"{load_}[3,3]", **place)))
        # The stresses of the two parts differ a little where they meet; the picture shares this out over 0.1 cm, and the page says so.
        (arm, bend), s_arm, s_bend = (o[6] for o in out), np.linspace(0, 1, along), np.linspace(0, np.pi / 2, along)
        jump = bend[:, :1] - arm[:, -1:]
        print("largest jump of the stress:", np.abs(jump).max(), "of", np.abs(bend).max())
        out[0] = (*out[0][:6], arm + 0.5 * jump * np.exp(-(((1 - s_arm) / 0.1) ** 2)))
        out[1] = (*out[1][:6], bend - 0.5 * jump * np.exp(-((s_bend / 0.1) ** 2)))
        return dict(zip(("x", "y", "z", "X", "Y", "Z", "stress"), (np.hstack([v[0][:, :-1], v[1]]) for v in zip(*out))))

    v = kept("rod", values)
    top = 0.16
    print(f"  stress on the skin from {v['stress'].min():.3f} to {v['stress'].max():.3f}")

    def whole(x, y, z, tint):  # the quarter, mirrored twice
        parts = []
        for side in (1, -1):
            rows = [np.vstack([q, w[-2::-1]]) for q, w in ((x, x), (y, y), (z, -z))]
            colour = np.concatenate([tint, tint[-2::-1]])
            skin = relief(side * rows[0], rows[2], rows[1], colour, around=True)
            out = skin.points - np.repeat(skin.points.reshape(*rows[0].shape, 3).mean(axis=0)[None], len(rows[0]), 0).reshape(-1, 3)
            if np.mean(np.sum(out * skin.normals, axis=1)) < 0:
                skin.normals = -skin.normals
            parts.append(skin)
            r = np.linspace(0, 1, 40)[:, None]  # the end of the arm
            ring = np.column_stack([side * rows[0][:, 0], rows[2][:, 0], rows[1][:, 0]])
            centre = ring[:-1].mean(axis=0)
            cap = centre + r[..., None] * (ring - centre)
            parts.append(relief(*np.moveaxis(cap, -1, 0), "#dfe4ea", normals=np.array([0.0, 0.0, -1.0])))
        return parts

    stage = Stage(eye=(-1.2, -11.5, 3.0), at=(0.0, 0, 0.2), view=18.5, ground=-1.0)
    for x, (a, b, c), tint in ((-1.68, "xyz", 0 * v["stress"]), (1.68, "XYZ", v["stress"])):
        colour = SIGNED(0.5 + 0.5 * tint / top)[..., :3]
        stage.add([q.moved((x, 0, 0)) for q in whole(v[a], v[b], v[c], colour)], "satin", rough=0.25)
    stage.still("bent-rod")
    legend("bent-rod", ("axial stress / Young's modulus", SIGNED, {0.5 + 0.5 * k / top: f"{k:g}" for k in (-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15)}))


ALL = {f.__name__: f for f in (blade, quarter, hole, plates, pipes, sandwich, slot, rod)}

if __name__ == "__main__":
    for name in sys.argv[1:] or ALL:
        ALL[name]()
