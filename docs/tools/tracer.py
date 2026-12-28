"""A small path tracer: light that is followed from the camera into the scene, so that shadows, reflections and
the light between surfaces come out right. It only draws; it knows nothing about equations.

Surfaces are fine sheets of triangles with a direction of their own at every corner, so that no facet shows.
It runs on the processor alone (numba), on `THREADS` threads at low priority. `studio.py` is the friendly side of it.
"""

from __future__ import annotations

import os

THREADS = int(os.environ.get("STUDIO_THREADS", "6"))
os.environ.setdefault("NUMBA_NUM_THREADS", str(THREADS))

import numpy as np  # noqa: E402
from numba import njit, prange  # noqa: E402

FAR = 1e30
FAST = {"nnan", "ninf", "nsz", "contract"}


# ------------------------------------------------------------------------------------ boxes around the triangles


@njit(cache=True)
def _boxes(corners: np.ndarray, faces: np.ndarray):
    n = len(faces)
    lo, hi = np.empty((n, 3), np.float32), np.empty((n, 3), np.float32)
    for i in range(n):
        for a in range(3):
            p, q, r = corners[faces[i, 0], a], corners[faces[i, 1], a], corners[faces[i, 2], a]
            lo[i, a], hi[i, a] = min(p, q, r), max(p, q, r)
    return lo, hi


@njit(cache=True)
def build(corners: np.ndarray, faces: np.ndarray):
    """A tree of boxes; every split goes where rays have the least work (surface area heuristic, 12 bins)."""
    n = len(faces)
    lo, hi = _boxes(corners, faces)
    order = np.arange(n).astype(np.int32)
    nodes = np.empty((max(2 * n, 2), 6), np.float32)
    link = np.empty((max(2 * n, 2), 2), np.int32)  # (first child, 0) or (first triangle, number of triangles)
    stack = np.empty((128, 3), np.int64)
    stack[0] = (0, 0, n)
    top, used, bins = 1, 1, 12
    count = np.empty(bins, np.int64)
    blo, bhi = np.empty((bins, 3)), np.empty((bins, 3))
    right = np.empty(bins)
    while top:
        top -= 1
        node, a, b = stack[top]
        nlo, nhi = np.full(3, 1e30), np.full(3, -1e30)
        clo, chi = np.full(3, 1e30), np.full(3, -1e30)
        for i in range(a, b):
            t = order[i]
            for k in range(3):
                nlo[k], nhi[k] = min(nlo[k], lo[t, k]), max(nhi[k], hi[t, k])
                c = lo[t, k] + hi[t, k]
                clo[k], chi[k] = min(clo[k], c), max(chi[k], c)
        nodes[node, :3], nodes[node, 3:] = nlo, nhi
        size = chi - clo
        axis = int(np.argmax(size))
        if b - a <= 3 or size[axis] < 1e-12:
            if b - a <= 8:
                link[node, 0], link[node, 1] = a, b - a
                continue
            middle = (a + b) // 2
        else:
            count[:] = 0
            blo[:], bhi[:] = 1e30, -1e30
            scale = bins * 0.9999 / size[axis]
            for i in range(a, b):
                t = order[i]
                j = int((lo[t, axis] + hi[t, axis] - clo[axis]) * scale)
                count[j] += 1
                for k in range(3):
                    blo[j, k], bhi[j, k] = min(blo[j, k], lo[t, k]), max(bhi[j, k], hi[t, k])
            glo, ghi, m = np.full(3, 1e30), np.full(3, -1e30), 0
            for j in range(bins - 1, 0, -1):
                m += count[j]
                for k in range(3):
                    glo[k], ghi[k] = min(glo[k], blo[j, k]), max(ghi[k], bhi[j, k])
                d = np.maximum(ghi - glo, 0)
                right[j] = m * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0])
            glo[:], ghi[:], m, best, cut = 1e30, -1e30, 0, 1e300, 1
            for j in range(bins - 1):
                m += count[j]
                for k in range(3):
                    glo[k], ghi[k] = min(glo[k], blo[j, k]), max(ghi[k], bhi[j, k])
                d = np.maximum(ghi - glo, 0)
                cost = m * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0]) + right[j + 1]
                if 0 < m < b - a and cost < best:
                    best, cut = cost, j + 1
            i, j = a, b - 1
            while i <= j:
                t = order[i]
                if int((lo[t, axis] + hi[t, axis] - clo[axis]) * scale) < cut:
                    i += 1
                else:
                    order[i], order[j] = order[j], order[i]
                    j -= 1
            middle = i if a < i < b else (a + b) // 2
        link[node, 0], link[node, 1] = used, 0
        stack[top], stack[top + 1] = (used, a, middle), (used + 1, middle, b)
        used += 2
        top += 2
    return nodes[:used].copy(), link[:used].copy(), order


@njit(cache=True)
def refit(corners: np.ndarray, faces: np.ndarray, nodes: np.ndarray, link: np.ndarray, order: np.ndarray) -> None:
    """The same tree after the corners have moved a little."""
    for node in range(len(nodes) - 1, -1, -1):
        first, m = link[node]
        for k in range(3):
            if m:
                lo, hi = 1e30, -1e30
                for i in range(first, first + m):
                    for c in range(3):
                        v = corners[faces[order[i], c], k]
                        lo, hi = min(lo, v), max(hi, v)
            else:
                lo, hi = min(nodes[first, k], nodes[first + 1, k]), max(nodes[first, k + 3], nodes[first + 1, k + 3])
            nodes[node, k], nodes[node, k + 3] = lo, hi


@njit(cache=True)
def flatten(corners: np.ndarray, faces: np.ndarray, order: np.ndarray) -> np.ndarray:
    out = np.empty((len(faces), 9), np.float32)
    for i in range(len(faces)):
        a, b, c = faces[order[i]]
        for k in range(3):
            out[i, k] = corners[a, k]
            out[i, 3 + k] = corners[b, k] - corners[a, k]
            out[i, 6 + k] = corners[c, k] - corners[a, k]
    return out


# ------------------------------------------------------------------------------------ rays


@njit(cache=True, fastmath=FAST, inline="always")
def _enter(nodes, i, ox, oy, oz, ix, iy, iz, far):
    ax, bx = (nodes[i, 0] - ox) * ix, (nodes[i, 3] - ox) * ix
    ay, by = (nodes[i, 1] - oy) * iy, (nodes[i, 4] - oy) * iy
    az, bz = (nodes[i, 2] - oz) * iz, (nodes[i, 5] - oz) * iz
    near = max(min(ax, bx), min(ay, by), min(az, bz), 0.0)
    end = min(max(ax, bx), max(ay, by), max(az, bz), far)
    return near if near <= end * 1.0000004 else FAR


@njit(cache=True, fastmath=FAST)
def cast(nodes, link, tri, ox, oy, oz, dx, dy, dz, far, anything, desk):
    """The nearest triangle on a ray: (distance, position in `tri` or -1, u, v). With `anything` the first one found."""
    ix = 1 / dx if abs(dx) > 1e-12 else 1e12
    iy = 1 / dy if abs(dy) > 1e-12 else 1e12
    iz = 1 / dz if abs(dz) > 1e-12 else 1e12
    best, bu, bv, t = -1, 0.0, 0.0, far
    node, top = 0, 0
    if _enter(nodes, 0, ox, oy, oz, ix, iy, iz, t) >= FAR:
        return t, best, bu, bv
    while True:
        first, m = link[node, 0], link[node, 1]
        if m:
            for i in range(first, first + m):
                ax, ay, az = tri[i, 3], tri[i, 4], tri[i, 5]
                cx, cy, cz = tri[i, 6], tri[i, 7], tri[i, 8]
                px, py, pz = dy * cz - dz * cy, dz * cx - dx * cz, dx * cy - dy * cx
                det = ax * px + ay * py + az * pz
                if abs(det) < 1e-20:
                    continue
                inv = 1 / det
                sx, sy, sz = ox - tri[i, 0], oy - tri[i, 1], oz - tri[i, 2]
                u = (sx * px + sy * py + sz * pz) * inv
                if u < -1e-6 or u > 1.000001:
                    continue
                qx, qy, qz = sy * az - sz * ay, sz * ax - sx * az, sx * ay - sy * ax
                v = (dx * qx + dy * qy + dz * qz) * inv
                if v < -1e-6 or u + v > 1.000001:
                    continue
                w = (cx * qx + cy * qy + cz * qz) * inv
                if 1e-7 < w < t:
                    t, best, bu, bv = w, i, u, v
                    if anything:
                        return t, best, bu, bv
        else:
            a = _enter(nodes, first, ox, oy, oz, ix, iy, iz, t)
            b = _enter(nodes, first + 1, ox, oy, oz, ix, iy, iz, t)
            if a < FAR or b < FAR:
                if a <= b:
                    node = first
                    if b < FAR:
                        desk[2 * top], desk[2 * top + 1] = first + 1, b
                        top += 1
                else:
                    node = first + 1
                    if a < FAR:
                        desk[2 * top], desk[2 * top + 1] = first, a
                        top += 1
                continue
        while top:
            top -= 1
            if desk[2 * top + 1] < t:
                node = int(desk[2 * top])
                break
        else:
            return t, best, bu, bv


@njit(cache=True, fastmath=FAST, inline="always")
def _unit(x, y, z):
    s = 1 / np.sqrt(max(x * x + y * y + z * z, 1e-36))
    return x * s, y * s, z * s


@njit(cache=True, fastmath=FAST, inline="always")
def _frame(nx, ny, nz):
    s = 1.0 if nz >= 0 else -1.0
    a = -1 / (s + nz)
    b = nx * ny * a
    return 1 + s * nx * nx * a, s * b, -s * nx, b, s + ny * ny * a, -ny


@njit(cache=True, inline="always")
def _draw(state):
    """The next number of the random sequence that belongs to a pixel."""
    x = state[0]
    x ^= x << np.uint64(13)
    x ^= x >> np.uint64(7)
    x ^= x << np.uint64(17)
    state[0] = x
    return (x >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True, fastmath=FAST)
def _sky(sky, lamps, ox, oy, oz, dx, dy, dz, limit, with_lamps):
    """Light from outside the scene in a direction: a smooth sky, and the lamps if the ray may see them."""
    s = 0.5 + 0.5 * dz
    s = s * s * (3 - 2 * s)
    r, g, b = sky[0, 0] + (sky[1, 0] - sky[0, 0]) * s, sky[0, 1] + (sky[1, 1] - sky[0, 1]) * s, sky[0, 2] + (sky[1, 2] - sky[0, 2]) * s
    if with_lamps:
        for i in range(len(lamps)):
            down = dx * lamps[i, 9] + dy * lamps[i, 10] + dz * lamps[i, 11]
            if down >= -1e-6:
                continue
            t = ((lamps[i, 0] - ox) * lamps[i, 9] + (lamps[i, 1] - oy) * lamps[i, 10] + (lamps[i, 2] - oz) * lamps[i, 11]) / down
            if not 1e-6 < t < limit:
                continue
            px, py, pz = ox + t * dx - lamps[i, 0], oy + t * dy - lamps[i, 1], oz + t * dz - lamps[i, 2]
            a = (px * lamps[i, 3] + py * lamps[i, 4] + pz * lamps[i, 5]) / (lamps[i, 3] ** 2 + lamps[i, 4] ** 2 + lamps[i, 5] ** 2)
            q = (px * lamps[i, 6] + py * lamps[i, 7] + pz * lamps[i, 8]) / (lamps[i, 6] ** 2 + lamps[i, 7] ** 2 + lamps[i, 8] ** 2)
            a, q = 1 - abs(a), 1 - abs(q)
            if a > 0 and q > 0:  # lamps in reflections fade towards their edges, over the same length on all sides
                wide = np.sqrt(lamps[i, 3] ** 2 + lamps[i, 4] ** 2 + lamps[i, 5] ** 2)
                high = np.sqrt(lamps[i, 6] ** 2 + lamps[i, 7] ** 2 + lamps[i, 8] ** 2)
                fade = 0.8 * min(wide, high)
                a, q = min(a * wide / fade, 1.0), min(q * high / fade, 1.0)
                soft = a * a * (3 - 2 * a) * q * q * (3 - 2 * q)
                r, g, b = r + lamps[i, 12] * soft, g + lamps[i, 13] * soft, b + lamps[i, 14] * soft
    return r, g, b


@njit(cache=True, fastmath=FAST)
def _surface(scene, hit, u, v, dx, dy, dz):
    """Direction, colour and looks of the surface at a hit, turned towards the ray."""
    (_, _, tri, faces, normals, colours, glows, which, looks, textures, uv, images) = scene
    a, b, c = faces[hit, 0], faces[hit, 1], faces[hit, 2]
    w = 1 - u - v
    nx = w * normals[a, 0] + u * normals[b, 0] + v * normals[c, 0]
    ny = w * normals[a, 1] + u * normals[b, 1] + v * normals[c, 1]
    nz = w * normals[a, 2] + u * normals[b, 2] + v * normals[c, 2]
    nx, ny, nz = _unit(nx, ny, nz)
    ax, ay, az, bx, by, bz = tri[hit, 3], tri[hit, 4], tri[hit, 5], tri[hit, 6], tri[hit, 7], tri[hit, 8]
    gx, gy, gz = _unit(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)
    if gx * dx + gy * dy + gz * dz > 0:
        gx, gy, gz = -gx, -gy, -gz
    if nx * gx + ny * gy + nz * gz < 0:
        nx, ny, nz = -nx, -ny, -nz
    toward = nx * dx + ny * dy + nz * dz
    if toward > -0.02:  # a smooth direction that looks away from the camera is bent back
        k = toward + 0.02
        nx, ny, nz = _unit(nx - k * dx, ny - k * dy, nz - k * dz)
    part = which[hit]
    look = int(looks[part, 7])
    glow = w * glows[a] + u * glows[b] + v * glows[c]
    if look >= 0:
        s = w * uv[a, 0] + u * uv[b, 0] + v * uv[c, 0]
        t = w * uv[a, 1] + u * uv[b, 1] + v * uv[c, 1]
        start, wide, high = textures[look, 0], textures[look, 1], textures[look, 2]
        s = min(max(s * wide - 0.5, 0.0), wide - 1.001)
        t = min(max(t * high - 0.5, 0.0), high - 1.001)
        i, j = int(s), int(t)
        fs, ft = s - i, t - j
        p = start + j * wide + i
        w00, w10, w01, w11 = (1 - fs) * (1 - ft), fs * (1 - ft), (1 - fs) * ft, fs * ft
        r = w00 * images[p, 0] + w10 * images[p + 1, 0] + w01 * images[p + wide, 0] + w11 * images[p + wide + 1, 0]
        g = w00 * images[p, 1] + w10 * images[p + 1, 1] + w01 * images[p + wide, 1] + w11 * images[p + wide + 1, 1]
        bl = w00 * images[p, 2] + w10 * images[p + 1, 2] + w01 * images[p + wide, 2] + w11 * images[p + wide + 1, 2]
        glow *= w00 * images[p, 3] + w10 * images[p + 1, 3] + w01 * images[p + wide, 3] + w11 * images[p + wide + 1, 3]
    else:
        r = w * colours[a, 0] + u * colours[b, 0] + v * colours[c, 0]
        g = w * colours[a, 1] + u * colours[b, 1] + v * colours[c, 1]
        bl = w * colours[a, 2] + u * colours[b, 2] + v * colours[c, 2]
    return nx, ny, nz, gx, gy, gz, r, g, bl, glow, part


@njit(cache=True, fastmath=FAST)
def _direct(scene, lamps, px, py, pz, nx, ny, nz, state, desk, floor):
    """Light of the lamps that falls on a dull surface; (what arrives, what would arrive without the scene)."""
    nodes, link, tri = scene[0], scene[1], scene[2]
    r, g, b = 0.0, 0.0, 0.0
    fr, fg, fb = 0.0, 0.0, 0.0
    for i in range(len(lamps)):
        a, q = 2 * _draw(state) - 1, 2 * _draw(state) - 1
        lx = lamps[i, 0] + a * lamps[i, 3] + q * lamps[i, 6] - px
        ly = lamps[i, 1] + a * lamps[i, 4] + q * lamps[i, 7] - py
        lz = lamps[i, 2] + a * lamps[i, 5] + q * lamps[i, 8] - pz
        far = np.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / far, ly / far, lz / far
        here = lx * nx + ly * ny + lz * nz
        there = -(lx * lamps[i, 9] + ly * lamps[i, 10] + lz * lamps[i, 11])
        if here <= 0 or there <= 0:
            continue
        w = here * there * lamps[i, 15] / (np.pi * far * far)
        fr, fg, fb = fr + w * lamps[i, 12], fg + w * lamps[i, 13], fb + w * lamps[i, 14]
        if floor < FAR and lz < 0 and (floor - pz) / lz < far:
            continue
        if cast(nodes, link, tri, px, py, pz, lx, ly, lz, far * 0.999, True, desk)[1] < 0:
            r, g, b = r + w * lamps[i, 12], g + w * lamps[i, 13], b + w * lamps[i, 14]
    return r, g, b, fr, fg, fb


@njit(cache=True, fastmath=FAST, inline="always")
def _dull(nx, ny, nz, a, b):
    """A direction for light scattered by a dull surface."""
    tx, ty, tz, sx, sy, sz = _frame(nx, ny, nz)
    r, phi = np.sqrt(a), 2 * np.pi * b
    x, y, z = r * np.cos(phi), r * np.sin(phi), np.sqrt(max(1 - a, 1e-6))
    return _unit(x * tx + y * sx + z * nx, x * ty + y * sy + z * ny, x * tz + y * sz + z * nz)


@njit(cache=True, fastmath=FAST, inline="always")
def _mirror(dx, dy, dz, nx, ny, nz, rough, a, b):
    """The mirrored ray; a rough surface tilts its little mirrors (GGX)."""
    if rough > 0.01:
        alpha = rough * rough
        cos = np.sqrt((1 - a) / (1 + (alpha * alpha - 1) * a))
        sin, phi = np.sqrt(max(1 - cos * cos, 1e-20)), 2 * np.pi * b
        tx, ty, tz, sx, sy, sz = _frame(nx, ny, nz)
        x, y = sin * np.cos(phi), sin * np.sin(phi)
        nx, ny, nz = x * tx + y * sx + cos * nx, x * ty + y * sy + cos * ny, x * tz + y * sz + cos * nz
    k = 2 * (dx * nx + dy * ny + dz * nz)
    return _unit(dx - k * nx, dy - k * ny, dz - k * nz)


@njit(cache=True, fastmath=FAST, inline="always")
def _fresnel(cos, base):
    m = min(max(1 - cos, 0.0), 1.0)
    return base + (1 - base) * m * m * m * m * m


@njit(cache=True, fastmath=FAST)
def _light(scene, sky, lamps, ground, ox, oy, oz, dx, dy, dz, sees, bounces, eps, state, desk):
    """The light that comes back along a ray. `sees`: the ray may see the lamps (after a mirror, not after a dull surface)."""
    r, g, b = 0.0, 0.0, 0.0
    wr, wg, wb = 1.0, 1.0, 1.0
    looks = scene[8]
    for _bounce in range(bounces):
        t, hit, u, v = cast(scene[0], scene[1], scene[2], ox, oy, oz, dx, dy, dz, FAR, False, desk)
        floor = FAR
        if ground[0] and dz < -1e-6 and oz > ground[1]:
            floor = (ground[1] - oz) / dz
        if hit < 0 or floor < t:
            limit = floor
            cr, cg, cb = _sky(sky, lamps, ox, oy, oz, dx, dy, dz, limit, sees)
            if floor < FAR:  # the ground: dull, in one colour
                px, py = ox + floor * dx, oy + floor * dy
                lr, lg, lb = _direct(scene, lamps, px, py, ground[1] + eps, 0.0, 0.0, 1.0, state, desk, FAR)[:3]
                cr, cg, cb = (lr + sky[1, 0]) * ground[2], (lg + sky[1, 1]) * ground[3], (lb + sky[1, 2]) * ground[4]
            return r + wr * cr, g + wg * cg, b + wb * cb
        nx, ny, nz, gx, gy, gz, cr, cg, cb, glow, part = _surface(scene, hit, u, v, dx, dy, dz)
        px, py, pz = ox + t * dx + eps * gx, oy + t * dy + eps * gy, oz + t * dz + eps * gz
        if glow > 0:
            r, g, b = r + wr * cr * glow, g + wg * cg * glow, b + wb * cb * glow
        cos = -(nx * dx + ny * dy + nz * dz)
        share = min(_fresnel(cos, 0.04) * looks[part, 0], 1.0)
        if looks[part, 2] > 0.5:  # metal
            dx, dy, dz = _mirror(dx, dy, dz, nx, ny, nz, looks[part, 3], _draw(state), _draw(state))
            if dx * gx + dy * gy + dz * gz <= 0:
                break
            wr, wg, wb = wr * cr, wg * cg, wb * cb
            sees = True
        elif _draw(state) < share:
            dx, dy, dz = _mirror(dx, dy, dz, nx, ny, nz, looks[part, 1], _draw(state), _draw(state))
            if dx * gx + dy * gy + dz * gz <= 0:
                break
            sees = True
        else:
            wr, wg, wb = wr * cr, wg * cg, wb * cb
            lr, lg, lb = _direct(scene, lamps, px, py, pz, nx, ny, nz, state, desk, ground[1] if ground[0] else FAR)[:3]
            r, g, b = r + wr * lr, g + wg * lg, b + wb * lb
            dx, dy, dz = _dull(nx, ny, nz, _draw(state), _draw(state))
            sees = False
        ox, oy, oz = px, py, pz
        if max(wr, wg, wb) < 0.01:
            break
    return r, g, b


@njit(cache=True, fastmath=FAST, parallel=True)
def render(scene, sky, lamps, ground, camera, wide: int, high: int, samples: int, bounces: int, eps: float, seed: int):
    """Layers of the picture: colour of the surface, light on it, mirrored light and glow, cover, direction, distance."""
    colour, light = np.zeros((high, wide, 3), np.float32), np.zeros((high, wide, 3), np.float32)
    shine, cover = np.zeros((high, wide, 3), np.float32), np.zeros((high, wide, 2), np.float32)
    shape = np.zeros((high, wide, 4), np.float32)
    eye, right, up, ahead = camera[0], camera[1], camera[2], camera[3]
    lens, focus = camera[4, 0], camera[4, 1]
    looks = scene[8]
    for row in prange(high):
        state, desk = np.empty(1, np.uint64), np.empty(160)
        for col in range(wide):
            state[0] = np.uint64((row * 73856093) ^ (col * 19349663) ^ (seed * 83492791)) * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            for _ in range(4):
                _draw(state)
            for n in range(samples):
                a = (col + (n + _draw(state)) / samples) / wide * 2 - 1
                q = 1 - (row + _draw(state)) / high * 2
                dx = ahead[0] + a * right[0] + q * up[0]
                dy = ahead[1] + a * right[1] + q * up[1]
                dz = ahead[2] + a * right[2] + q * up[2]
                ox, oy, oz = eye[0], eye[1], eye[2]
                if lens > 0:
                    rad, phi = lens * np.sqrt(_draw(state)), 2 * np.pi * _draw(state)
                    la, lb = rad * np.cos(phi), rad * np.sin(phi)
                    ra, ua = 1 / np.sqrt(right[0] ** 2 + right[1] ** 2 + right[2] ** 2), 1 / np.sqrt(up[0] ** 2 + up[1] ** 2 + up[2] ** 2)
                    mx, my, mz = la * ra * right[0] + lb * ua * up[0], la * ra * right[1] + lb * ua * up[1], la * ra * right[2] + lb * ua * up[2]
                    ox, oy, oz = ox + mx, oy + my, oz + mz
                    dx, dy, dz = dx * focus - mx, dy * focus - my, dz * focus - mz
                dx, dy, dz = _unit(dx, dy, dz)
                wr, wg, wb = 1.0, 1.0, 1.0
                for _layer in range(8):  # through glass, straight on
                    t, hit, u, v = cast(scene[0], scene[1], scene[2], ox, oy, oz, dx, dy, dz, FAR, False, desk)
                    floor = FAR
                    if ground[0] and dz < -1e-6 and oz > ground[1]:
                        floor = (ground[1] - oz) / dz
                    if floor < t:
                        px, py, pz = ox + floor * dx, oy + floor * dy, ground[1] + eps
                        lr, lg, lb, fr, fg, fb = _direct(scene, lamps, px, py, pz, 0.0, 0.0, 1.0, state, desk, FAR)
                        sx, sy, sz = _dull(0.0, 0.0, 1.0, _draw(state), _draw(state))
                        er, eg, eb = _light(scene, sky, lamps, ground, px, py, pz, sx, sy, sz, False, 2, eps, state, desk)
                        kr, kg, kb = _sky(sky, lamps, px, py, pz, sx, sy, sz, FAR, False)
                        free = 0.299 * (fr + kr) + 0.587 * (fg + kg) + 0.114 * (fb + kb)
                        got = 0.299 * (lr + min(er, kr)) + 0.587 * (lg + min(eg, kg)) + 0.114 * (lb + min(eb, kb))
                        shade = got / max(free, 1e-9)
                        cover[row, col, 1] += min(1 - shade, 1.0)
                        # light of glowing things on the ground
                        light[row, col, 0] += wr * ground[7] * max(er - kr, 0.0)
                        light[row, col, 1] += wg * ground[7] * max(eg - kg, 0.0)
                        light[row, col, 2] += wb * ground[7] * max(eb - kb, 0.0)
                        colour[row, col, 0] += ground[2]
                        colour[row, col, 1] += ground[3]
                        colour[row, col, 2] += ground[4]
                        shape[row, col, 2] += 1
                        shape[row, col, 3] += floor
                        if ground[5] > 0:
                            fz = _fresnel(-dz, 0.04) * ground[5]
                            mx, my, mz = _mirror(dx, dy, dz, 0.0, 0.0, 1.0, ground[6], _draw(state), _draw(state))
                            if mz > 0:
                                er, eg, eb = _light(scene, sky, lamps, ground, px, py, pz, mx, my, mz, False, 3, eps, state, desk)
                                kr, kg, kb = _sky(sky, lamps, px, py, pz, mx, my, mz, FAR, False)
                                shine[row, col, 0] += wr * fz * max(er - kr, 0.0)
                                shine[row, col, 1] += wg * fz * max(eg - kg, 0.0)
                                shine[row, col, 2] += wb * fz * max(eb - kb, 0.0)
                        break
                    if hit < 0:
                        shape[row, col, 3] += 1e4
                        break
                    nx, ny, nz, gx, gy, gz, cr, cg, cb, glow, part = _surface(scene, hit, u, v, dx, dy, dz)
                    px, py, pz = ox + t * dx + eps * gx, oy + t * dy + eps * gy, oz + t * dz + eps * gz
                    cos = -(nx * dx + ny * dy + nz * dz)
                    coat = min(_fresnel(cos, 0.04) * looks[part, 0], 1.0)
                    if coat > 0:
                        mx, my, mz = _mirror(dx, dy, dz, nx, ny, nz, looks[part, 1], _draw(state), _draw(state))
                        if mx * gx + my * gy + mz * gz > 0:
                            er, eg, eb = _light(scene, sky, lamps, ground, px, py, pz, mx, my, mz, True, 3, eps, state, desk)
                            shine[row, col, 0] += wr * coat * min(er, 12.0)
                            shine[row, col, 1] += wg * coat * min(eg, 12.0)
                            shine[row, col, 2] += wb * coat * min(eb, 12.0)
                    clear = looks[part, 4]
                    if clear > 0:  # a thin clear skin: tinted, and thicker where it is seen from the side
                        body = 1 - (1 - looks[part, 5]) ** (1 / max(cos, 0.12))
                        lr, lg, lb = _direct(scene, lamps, px, py, pz, nx, ny, nz, state, desk, ground[1] if ground[0] else FAR)[:3]
                        shine[row, col, 0] += wr * body * cr * (lr + sky[1, 0])
                        shine[row, col, 1] += wg * body * cg * (lg + sky[1, 1])
                        shine[row, col, 2] += wb * body * cb * (lb + sky[1, 2])
                        k = (1 - body) * (1 - coat)
                        cover[row, col, 0] += (1 - k) * (wr + wg + wb) / 3
                        wr, wg, wb = wr * k, wg * k, wb * k
                        ox, oy, oz = ox + t * dx - eps * gx, oy + t * dy - eps * gy, oz + t * dz - eps * gz
                        continue
                    if glow > 0:
                        shine[row, col, 0] += wr * cr * glow
                        shine[row, col, 1] += wg * cg * glow
                        shine[row, col, 2] += wb * cb * glow
                    if looks[part, 2] > 0.5:
                        mx, my, mz = _mirror(dx, dy, dz, nx, ny, nz, looks[part, 3], _draw(state), _draw(state))
                        er, eg, eb = 0.0, 0.0, 0.0
                        if mx * gx + my * gy + mz * gz > 0:
                            er, eg, eb = _light(scene, sky, lamps, ground, px, py, pz, mx, my, mz, True, bounces, eps, state, desk)
                        lr, lg, lb = min(er, 12.0), min(eg, 12.0), min(eb, 12.0)
                    else:
                        lr, lg, lb = _direct(scene, lamps, px, py, pz, nx, ny, nz, state, desk, ground[1] if ground[0] else FAR)[:3]
                        mx, my, mz = _dull(nx, ny, nz, _draw(state), _draw(state))
                        if mx * gx + my * gy + mz * gz > 0:
                            er, eg, eb = _light(scene, sky, lamps, ground, px, py, pz, mx, my, mz, False, bounces, eps, state, desk)
                            lr, lg, lb = lr + min(er, 8.0), lg + min(eg, 8.0), lb + min(eb, 8.0)
                    k = 1 - coat
                    light[row, col, 0] += wr * k * lr
                    light[row, col, 1] += wg * k * lg
                    light[row, col, 2] += wb * k * lb
                    colour[row, col, 0] += cr
                    colour[row, col, 1] += cg
                    colour[row, col, 2] += cb
                    cover[row, col, 0] += (wr + wg + wb) / 3
                    shape[row, col, 0] += nx
                    shape[row, col, 1] += ny
                    shape[row, col, 2] += nz
                    shape[row, col, 3] += t
                    break
            for k in range(3):
                colour[row, col, k] /= samples
                light[row, col, k] /= samples
                shine[row, col, k] /= samples
            for k in range(4):
                shape[row, col, k] /= samples
            cover[row, col, 0] /= samples
            cover[row, col, 1] /= samples
    return colour, light, shine, cover, shape


@njit(cache=True, fastmath=FAST, parallel=True)
def smooth(values, shape, solid, step: int, keen: int, guide, strength: float):
    """One pass of a smoothing that stops at edges of the shapes, for the grain that few samples leave in the light."""
    high, wide, n = values.shape
    out = np.empty_like(values)
    reach = -1 / (0.012 * step)
    kernel = (0.0625, 0.25, 0.375, 0.25, 0.0625)
    for row in prange(high):
        total = np.empty(n)
        for col in range(wide):
            total[:] = 0
            weight = 0.0
            nx, ny, nz, far = shape[row, col, 0], shape[row, col, 1], shape[row, col, 2], shape[row, col, 3]
            own, level = solid[row, col], guide[row, col]
            if far > 9e3:  # nothing here
                out[row, col] = values[row, col]
                continue
            for i in range(5):
                r = row + (i - 2) * step
                if r < 0 or r >= high:
                    continue
                for j in range(5):
                    c = col + (j - 2) * step
                    if c < 0 or c >= wide:
                        continue
                    w = kernel[i] * kernel[j]
                    if i != 2 or j != 2:
                        d = nx * shape[r, c, 0] + ny * shape[r, c, 1] + nz * shape[r, c, 2]
                        d = max(d, 0.0)
                        for _ in range(keen):  # squared again and again
                            d *= d
                        w *= d
                        e = reach * abs(shape[r, c, 3] - far) / (abs(far) + 1e-6)
                        e -= 8 * abs(solid[r, c] - own)
                        if strength > 0:
                            e -= abs(guide[r, c] - level) / (strength * (level + 0.05))
                        if e < -30:
                            continue
                        w *= np.exp(e)
                    weight += w
                    for k in range(n):
                        total[k] += w * values[r, c, k]
            for k in range(n):
                out[row, col, k] = total[k] / max(weight, 1e-12)
    return out
