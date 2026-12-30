"""A wing rib with a web of Voronoi cells: which pattern carries the lift with the least weight?

    python docs/tools/rib.py          # writes rib_results.json and the models of the best web of either kind

Every strut is a beam. Its stretch is one polynomial of degree 1 and its deflection one of degree 3, which is exact, so
the model has no mesh. In every step the struts that store more energy per weight get wider and the others narrower,
at constant weight. The textbook formulas look through 20 patterns; the best zigzag web and the best Voronoi web are
then solved with the library in every step.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import checkout  # noqa: F401
import numpy as np
from pdae_asymp import TaylorConfig, parse_modelica_file, solve
from scipy.spatial import Voronoi
import shapely
from shapely.geometry import LineString, Point, Polygon

HERE = Path(__file__).parent
DOCS = HERE.parent / "modules/ROOT/attachments"
SPAR, HOLE = np.array([0.30, 0.018]), 0.042  # the tube that carries the rib; lengths / chord
THIN, WIDE = 0.0016, 0.016  # smallest and largest width of a strut
WEIGHT = 0.026  # area of all struts together


def airfoil(n: int = 60) -> np.ndarray:
    """NACA 2415, from the trailing edge over the top to the nose and back."""
    x = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    m, p, t = 0.02, 0.4, 0.15
    half = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    line = np.where(x < p, m / p**2 * (2 * p * x - x * x), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x * x))
    top, low = np.column_stack([x, line + half]), np.column_stack([x, line - half])
    return np.vstack([top[::-1], low[1:-1]])


SHAPE = Polygon(airfoil())
INNER = SHAPE.difference(Point(*SPAR).buffer(HOLE, 64))


def spread(count: int, weight, rng: np.random.Generator, rounds: int = 60) -> np.ndarray:
    """Seeds whose cells hold equal shares of `weight` (Lloyd's method on many random points)."""
    lo, hi = np.array(INNER.bounds[:2]), np.array(INNER.bounds[2:])
    cloud = rng.uniform(lo, hi, (60000, 2))
    cloud = cloud[shapely.contains_xy(INNER, *cloud.T)]
    w = weight(cloud)
    seeds = cloud[rng.choice(len(cloud), count, replace=False, p=w / w.sum())]
    for _ in range(rounds):
        near = np.argmin(((cloud[:, None] - seeds[None]) ** 2).sum(axis=2), axis=1)
        total = np.bincount(near, w, count)
        seeds = np.column_stack([np.bincount(near, w * c, count) / np.maximum(total, 1e-30) for c in cloud.T])
    return seeds


def frame(lines: list[LineString]) -> tuple[np.ndarray, list[tuple[int, int]], set[int], np.ndarray]:
    """Nodes and struts from the lines of the web, the skin and the ring around the spar."""
    skin = SHAPE.exterior
    web = [part for q in lines for part in getattr(q.intersection(INNER), "geoms", [q.intersection(INNER)]) if part.length > 1e-9]
    ends = np.array([c for q in web for c in (q.coords[0], q.coords[-1])])
    points: list[np.ndarray] = []

    def node(p) -> int:
        p = np.asarray(p, float)
        if points:
            gap = np.linalg.norm(np.array(points) - p, axis=1)
            if gap.min() < 0.006:
                return int(gap.argmin())
        points.append(p)
        return len(points) - 1

    for p in ((1.0, 0.0), (0.0, 0.0), (0.012, 0.0265), (0.012, -0.018)):  # the tail and a rounder nose
        node(p)
    struts = set()
    for a, b in zip(ends[::2], ends[1::2]):
        i, j = node(a), node(b)
        if i != j:
            struts.add((min(i, j), max(i, j)))
    where = np.array(points)
    on_skin = [k for k, p in enumerate(where) if skin.distance(Point(p)) < 2e-3]
    on_ring = [k for k, p in enumerate(where) if abs(np.hypot(*(p - SPAR)) - HOLE) < 4e-3]
    order = sorted(on_skin, key=lambda k: skin.project(Point(where[k])))
    for i, j in zip(order, order[1:] + order[:1]):
        struts.add((min(i, j), max(i, j)))
    used = {k for s in struts for k in s}
    keep = sorted(used)
    new = {k: n for n, k in enumerate(keep)}
    held = {new[k] for k in on_ring if k in new}
    return where[keep], sorted((new[i], new[j]) for i, j in struts), held, np.array([new[k] for k in order if k in new])


def voronoi(seeds: np.ndarray) -> list[LineString]:
    far = np.array([[-9, -9], [9, -9], [9, 9], [-9, 9], [0, 9], [0, -9], [9, 0], [-9, 0]])
    v = Voronoi(np.vstack([seeds, far]))
    return [LineString(v.vertices[list(r)]) for r in v.ridge_vertices if -1 not in r]


def lift(points: np.ndarray, skin: np.ndarray) -> dict[int, tuple[float, float]]:
    """Lift of 1 in all, on the upper side, most of it near the nose, as the pressure over a wing."""
    top = [k for k in skin if points[k, 1] > np.interp(points[k, 0], [0, 0.4, 1], [0.0, 0.02, 0.0]) and points[k, 0] < 0.995]
    top.sort(key=lambda k: points[k, 0])
    x = points[top, 0]
    edges = np.r_[0, (x[1:] + x[:-1]) / 2, 1]
    share = lambda q: 2 / np.pi * (np.arcsin(np.sqrt(q)) + np.sqrt(q * (1 - q)))  # noqa: E731, a flat plate in the wind
    return {k: (0.0, float(share(b) - share(a))) for k, a, b in zip(top, edges[:-1], edges[1:])}


def model(points, struts, width, held, load) -> str:
    n = len(struts)
    free = [i for i in range(len(points)) if i not in held]
    out = ['model Rib "Wing rib of struts, each one a beam; displacement * Young\'s modulus * depth / lift, lengths / chord"',
           "  // u: stretch, w: deflection of a strut, s runs from its one end to the other.",
           "  // X, Y, Q: movement and turn of a node. At every node the forces and moments of all struts balance the lift.",
           "  domain Real s(start=0, end=1);"]  # fmt: skip
    out += [f"  field Real u{k}(s), w{k}(s);" for k in range(n)] + [f"  Real X{i};  Real Y{i};  Real Q{i};" for i in free]
    out += ["equation"] + [f"  pder(u{k},s,2) = 0;  pder(w{k},s,4) = 0;" for k in range(n)]
    given, joined = ["boundary algorithm"], ["boundary equation"]
    sums = {i: ([], [], []) for i in free}
    for k, (i, j) in enumerate(struts):
        d = points[j] - points[i]
        long = np.hypot(*d)
        c, s = d / long
        area, bend = width[k] / long, width[k] ** 3 / 12
        for at, e, sign in ((i, 0, 1), (j, 1, -1)):
            if at in held:
                given.append(f"  u{k}({e}) := 0;  w{k}({e}) := 0;  pder(w{k},s)({e}) := 0;")
                continue
            joined.append(f"  u{k}({e}) = {c:.12g}*X{at} + {s:.12g}*Y{at};  w{k}({e}) = {-s:.12g}*X{at} + {c:.12g}*Y{at};  pder(w{k},s)({e}) = {long:.12g}*Q{at};")
            pull, push, turn = f"pder(u{k},s)({e})", f"pder(w{k},s,3)({e})", f"pder(w{k},s,2)({e})"
            sums[at][0].append(f"({sign * area * c:.12g})*{pull} + ({sign * bend / long**3 * s:.12g})*{push}")
            sums[at][1].append(f"({sign * area * s:.12g})*{pull} + ({-sign * bend / long**3 * c:.12g})*{push}")
            sums[at][2].append(f"({sign * bend / long**2:.12g})*{turn}")
    for i in free:
        fx, fy = load.get(i, (0.0, 0.0))
        joined += [f"  {' + '.join(sums[i][0])} = {-fx:.12g};", f"  {' + '.join(sums[i][1])} = {-fy:.12g};", f"  {' + '.join(sums[i][2])} = 0;"]
    return "\n".join([*out, *given, *joined, "end Rib;"]).replace("+ -", "- ") + "\n"


def ends(points, struts, move) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Length, change of length, and second derivative of the deflection at both ends (between them it is linear)."""
    i, j = np.array(struts).T
    d = points[j] - points[i]
    long = np.hypot(*d.T)
    c, s = d.T / long
    u, w = (c * move[k, 0] + s * move[k, 1] for k in (i, j)), [-s * move[k, 0] + c * move[k, 1] for k in (i, j)]
    a, b = u
    turn = [long * move[k, 2] for k in (i, j)]
    step = 6 * (w[1] - w[0])
    return long, b - a, step - 4 * turn[0] - 2 * turn[1], -step + 2 * turn[0] + 4 * turn[1]


def energies(points, struts, width, move) -> tuple[np.ndarray, np.ndarray]:
    long, du, first, last = ends(points, struts, move)
    return width / long * du**2 / 2, width**3 / 12 / long**3 * (first**2 + first * last + last**2) / 6


def answer(points, struts, width, held, load, path: Path) -> tuple[np.ndarray, str]:
    """Movement and turn of the nodes, solved by the library."""
    path.write_text(model(points, struts, width, held, load), encoding="utf-8", newline="\n")
    s = solve(parse_modelica_file(path), "polynomial", taylor=TaylorConfig(tol=1e-6, max_seconds=600))
    v = s(s=np.array([0.0]))
    move = np.array([[0.0, 0, 0] if i in held else [float(np.ravel(v[f"{n}{i}"])[0]) for n in "XYQ"] for i in range(len(points))])
    return move, f"{s.status}, estimated error {s.estimated_error:.0e}"


def handbook(points, struts, width, held, load, path=None) -> tuple[np.ndarray, str]:
    """The same from the textbook formulas for beams: fast, to look through many patterns, and a check."""
    total, force = np.zeros((3 * len(points),) * 2), np.zeros(3 * len(points))
    for (i, j), t in zip(struts, width):
        d = points[j] - points[i]
        q = np.hypot(*d)
        c, s = d / q
        stiff = np.zeros((6, 6))
        stiff[np.ix_([0, 3], [0, 3])] = t / q * np.array([[1, -1], [-1, 1]])
        stiff[np.ix_([1, 2, 4, 5], [1, 2, 4, 5])] = t**3 / 12 / q**3 * np.array([[12, 6 * q, -12, 6 * q], [6 * q, 4 * q * q, -6 * q, 2 * q * q], [-12, -6 * q, 12, -6 * q], [6 * q, 2 * q * q, -6 * q, 4 * q * q]])
        turn = np.kron(np.eye(2), np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]))
        at = np.r_[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
        total[np.ix_(at, at)] += turn.T @ stiff @ turn
    for i, f in load.items():
        force[3 * i : 3 * i + 2] = f
    free = np.setdiff1d(np.arange(len(force)), [3 * i + k for i in held for k in range(3)])
    x = np.zeros(len(force))
    x[free] = np.linalg.solve(total[np.ix_(free, free)], force[free])
    return x.reshape(-1, 3), "handbook"


def widths(points, struts, held, load, steps: int, label: str = "", how=handbook, path=None) -> dict:
    long = np.array([np.hypot(*(points[j] - points[i])) for i, j in struts])
    width = np.full(len(struts), WEIGHT / long.sum())
    out = []
    for n in range(steps + 1):
        start = time.time()
        move, note = how(points, struts, width, held, load, path)
        stretch, bending = energies(points, struts, width, move)
        work = sum(f * move[i, 1] for i, (_, f) in load.items())
        out.append({"width": np.round(width, 7).tolist(), "move": np.round(move, 6).tolist(), "work": work})
        if label:
            other = handbook(points, struts, width, held, load)[0]
            print(f"{label} {n}: {len(struts)} struts, work {work:.3f}, twice the energy {2 * (stretch + bending).sum():.3f}, {100 * bending.sum() / (stretch + bending).sum():.0f} % of it bending, "
                  f"handbook differs by {abs(move - other).max() / abs(move).max():.0e}, {note}, {time.time() - start:.0f} s", flush=True)  # fmt: skip
        gain = (stretch + 3 * bending) / (width * long)
        low, high = 1e-12, 1e12
        for _ in range(120):
            level = np.sqrt(low * high)
            new = np.clip(width * np.sqrt(gain / level), np.maximum(THIN, width / 1.6), np.minimum(WIDE, width * 1.6))
            low, high = (level, high) if (new * long).sum() > WEIGHT else (low, level)
        width = new
    return {"points": np.round(points, 6).tolist(), "struts": struts, "held": sorted(held), "load": {str(k): v[1] for k, v in load.items()}, "steps": out}


def zigzag(n: int) -> list[LineString]:
    q = np.column_stack([np.linspace(0.03, 0.97, n), np.where(np.arange(n) % 2, 0.2, -0.2)])
    return [LineString(p) for p in zip(q[:-1], q[1:])]


def main() -> None:
    steps = 12
    patterns = {("truss", n): zigzag(n) for n in range(9, 30, 2)}
    for cells in (26, 34, 42):
        for seed in (4, 5, 6):
            patterns["voronoi", cells, seed] = voronoi(spread(cells, lambda p: np.ones(len(p)), np.random.default_rng(seed)))
    best, found = {}, {}
    for name, lines in patterns.items():
        points, struts, held, skin = frame(lines)
        r = widths(points, struts, held, lift(points, skin), steps)["steps"]
        print(f"{name}: {len(struts)} struts, work {r[0]['work']:.1f} with even widths, {r[-1]['work']:.1f} with the best", flush=True)
        if name[0] not in best or r[-1]["work"] < best[name[0]][0]:
            best[name[0]] = r[-1]["work"], name
    for kind, (_, name) in best.items():
        points, struts, held, skin = frame(patterns[name])
        load, path = lift(points, skin), DOCS / ("wing_rib.pmo" if kind == "voronoi" else "wing_rib_truss.pmo")
        found[kind] = widths(points, struts, held, load, 8, str(name), answer, path)
        goal, low, high = found[kind]["steps"][-1]["work"], 1.0, 9.0
        even = np.full(len(struts), found[kind]["steps"][0]["width"][0])
        for _ in range(50):  # how much heavier must struts of one width be for the same stiffness?
            m = (low + high) / 2
            move = handbook(points, struts, m * even, held, load)[0]
            low, high = (m, high) if sum(f * move[i, 1] for i, (_, f) in load.items()) > goal else (low, m)
        found[kind]["heavier"] = m
        print(f"  with struts of one width it takes {m:.3f} times the weight to be as stiff", flush=True)
        (HERE / "rib_results.json").write_text(json.dumps(found) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
