"""A STEP part as a box in other coordinates: a ring, a sector, a pipe, a ball or a shell.

Every face has to be a surface on which one coordinate is constant. These values divide space into cells, each of
which lies wholly inside or outside the part, so that one point per cell shows whether the part is a box.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from .geometry import StepGeometry
from .jets import NotApplicable
from .polynomial import _patch_quadrature
from .systems import CoordinateSystem

NATURAL = ("polar", "cylindrical", "spherical")  # their whole range is known; for others the user gives the ends


@dataclass
class Box:
    """The part in the coordinates of `system`, and the end of a coordinate that every face is."""

    system: CoordinateSystem
    ends: dict[int, tuple[str, float]]  # by the number of the face in the file

    def places(self, geometry: StepGeometry, selector: str) -> list[tuple[str, float]]:
        """The ends that a selector such as `Part.rim` means; each has to be chosen as a whole."""
        chosen: dict[tuple[str, float], float] = {}
        for patch in geometry.resolve_selector(selector):
            x, _, w = _patch_quadrature(geometry, patch, 24)
            end = self.ends[id(patch)]
            chosen[end] = chosen.get(end, 0.0) + float(np.sum(w))
        for (axis, value), size in chosen.items():
            whole = _size(self.system, {axis: value})
            if abs(size - whole) > 1e-5 * whole:
                raise NotApplicable(
                    f"{geometry.name}.{selector} is only a part of the surface {axis} = {value:.6g} "
                    f"({size:.4g} of {whole:.4g}). Leave out the coordinates, or join the faces."
                )
        return list(chosen)


def _size(system: CoordinateSystem, fixed: dict[str, float]) -> float:
    """Length or area of an end of the box."""
    free = [i for i, n in enumerate(system.names) if n not in fixed and n not in system.hidden]
    x, w = np.polynomial.legendre.leggauss(40)
    half = {i: 0.5 * (system.hi[i] - system.lo[i]) for i in free}
    grids = [(system.lo[i] + half[i] * (x + 1), half[i] * w) for i in free]
    points = {system.names[i]: g.ravel() for i, g in zip(free, np.meshgrid(*(g for g, _ in grids), indexing="ij"))}
    weight = np.prod(np.meshgrid(*(v for _, v in grids), indexing="ij"), axis=0).ravel() if free else np.ones(1)
    points |= {n: np.full(len(weight), v) for n, v in fixed.items()}
    return float(weight @ (system.element(set(fixed))(points) * np.ones(len(weight))))


def whole_range(kind: str, geometry: StepGeometry) -> list[tuple[float, float]]:
    """All values that the coordinates of a known system can have on a part."""
    corners = np.array(list(product(*(geometry.bbox[n] for n in geometry.coord_names))))
    far = 1.001 * float(np.max(np.linalg.norm(corners[:, :2] if kind == "cylindrical" else corners, axis=1)))
    turn = (0.0, 2 * np.pi)
    if kind == "polar":
        return [(0.0, far), turn]
    if kind == "spherical":
        return [(0.0, far), (0.0, np.pi), turn]
    lo, hi = geometry.bbox[geometry.coord_names[2]]
    return [(0.0, far), turn, (lo - 0.01 * (hi - lo), hi + 0.01 * (hi - lo))]


def as_box(geometry: StepGeometry, system: CoordinateSystem) -> Box:
    """The part in coordinates whose ranges in `system` are at least as wide as the part."""
    if geometry.moving_symbols:
        raise NotApplicable(f"{geometry.name} moves; other coordinates are available for parts at rest.")
    dims, ends = len(system.names), {}
    values: list[list[float]] = [[] for _ in range(dims)]
    length = np.subtract(system.hi, system.lo)
    for patch in geometry.patches:
        x = _patch_quadrature(geometry, patch, 12)[0]
        try:
            q = np.column_stack(list(system.from_cartesian(dict(zip(system.cartesian, x.T))).values()))
        except ValueError as exc:
            raise NotApplicable(f"{geometry.name}.{patch.name}: {exc} Give the ends of the coordinates.") from None
        found = []
        for i, name in enumerate(system.names):
            value = q[:, i]
            if name in system.periodic:  # 0 and 2 pi are the same
                value = value[0] + (value - value[0] + 0.5 * length[i]) % length[i] - 0.5 * length[i]
            if np.ptp(value) < 1e-7 * length[i]:
                found.append((i, float(np.mean(value))))
        if len(found) != 1:
            names = ", ".join(system.names)
            raise NotApplicable(
                f"{geometry.name}.{patch.name} (#{patch.entity_id}) is no surface on which one of the coordinates {names} is "
                f"constant, so the part is no box in them. Leave out the line with the coordinates."
            )
        i, value = found[0]
        if system.names[i] in system.periodic:
            value = system.lo[i] + (value - system.lo[i]) % length[i]
            value = system.lo[i] if system.lo[i] + length[i] - value < 1e-7 * length[i] else value
        near = [v for v in values[i] if abs(v - value) < 1e-7 * length[i]]
        value = near[0] if near else value
        if not near:
            values[i].append(value)
        ends[id(patch)] = system.names[i], value

    marks = []
    for i, name in enumerate(system.names):
        own = sorted(values[i])
        if name in system.periodic and own:  # start at the first face and go round once
            marks.append([*own, own[0] + length[i]])
        else:
            outer = [e for e in (system.lo[i], system.hi[i]) if all(abs(e - v) > 1e-7 * length[i] for v in own)]
            marks.append(sorted([*own, *outer]))
    middles = [0.5 * (np.array(m[1:]) + np.array(m[:-1])) for m in marks]
    grid = np.meshgrid(*middles, indexing="ij")
    place = system.to_cartesian({n: g.ravel() for n, g in zip(system.names, grid)})
    inside = np.asarray(geometry.contains(dict(zip(geometry.coord_names, (place[n] for n in system.cartesian)))))
    inside = inside.reshape(grid[0].shape)
    if not inside.any():
        raise NotApplicable(f"{geometry.name} was not found in the coordinates {', '.join(system.names)}.")
    lo, hi, box = [], [], np.ones(inside.shape, dtype=bool)
    for i, name in enumerate(system.names):
        used = np.flatnonzero(inside.any(axis=tuple(k for k in range(dims) if k != i)))
        first, last = used[0], used[-1]
        gaps = np.flatnonzero(np.diff(used) > 1)
        if name in system.periodic and len(gaps) == 1 and first == 0 and last == len(marks[i]) - 2:  # across the start
            first, last = used[gaps[0] + 1], used[gaps[0]]
            lo.append(marks[i][first] - length[i])
            hi.append(marks[i][last + 1])
        else:
            lo.append(marks[i][first])
            hi.append(marks[i][last + 1])
        if name in system.periodic and hi[i] > system.hi[i] + 1e-7 * length[i]:  # -30 to 60 degrees, not 330 to 420
            lo[i], hi[i] = lo[i] - length[i], hi[i] - length[i]
        box &= np.isin(np.arange(len(marks[i]) - 1), used).reshape([-1 if k == i else 1 for k in range(dims)])
        if len(gaps) > 1 or len(gaps) == 1 and name not in system.periodic:
            box[:] = True
            inside[:] = False
    if not np.array_equal(box, inside):
        raise NotApplicable(f"{geometry.name} is no box in the coordinates {', '.join(system.names)}. Leave them out.")
    for i, name in enumerate(system.names):
        if name in system.hidden and hi[i] - lo[i] < length[i] * (1 - 1e-7):
            raise NotApplicable(f"{geometry.name} ends in the direction of {name}, so the solution depends on it: declare it.")
        for key, (axis, value) in ends.items():  # faces of a sector: the same angle, one turn further
            if axis == name:
                ends[key] = axis, min((value + k * length[i] * (name in system.periodic) for k in (-1, 0, 1)),
                                      key=lambda v, i=i: min(abs(v - lo[i]), abs(v - hi[i])))  # fmt: skip
    return Box(replace(system, lo=tuple(map(float, lo)), hi=tuple(map(float, hi))), ends)
