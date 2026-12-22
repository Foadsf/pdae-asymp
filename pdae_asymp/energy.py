"""Ritz's method: one polynomial per unknown that balances forces or fluxes in the mean.

Many steady equations of physics are the conditions for a minimum (or stationary point) of an energy. The boundary
least squares of `polynomial` weigh a small error of a load on a long side against a large one of the stress in a
sharp corner, which spoils the bending of slender bodies. The energy gives both their proper weight: the residual
of the equations and of all flux conditions is orthogonal to every admissible change of the unknowns.

No divergence form is needed from the user. With L u = f in the domain and flux conditions B_c u = g_c on its faces,

    K[v, u] = -(v, L u) + sum_c sum_i s_ci <v_i, B_c u>

is symmetric for the right factors s_ci only, and that is how they are found. If none exist, there is no energy.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
import scipy.linalg as sla

from .tps import total_degree


def owners(fields: list[str], equations: list) -> dict[str, int] | None:
    """For every unknown the equation that determines it: the one with its highest derivative in one direction."""
    out: dict[str, int] = {}
    for k, e in enumerate(equations):
        order = {f: max((sum(j.orders) for j in e.jets.values() if j.field == f), default=-1) for f in fields}
        top = max(order.values(), default=-1)
        weights = {
            f: sum(1 for j in e.jets.values() if j.field == f and max(j.orders) == top)
            for f in fields
            if order[f] == top and f not in out
        }
        weights = {f: w for f, w in weights.items() if w}
        if not weights:
            return None
        out[max(weights, key=weights.get)] = k
    return out if len(out) == len(fields) else None


def orthonormal(s, a) -> np.ndarray:
    """Coefficients of polynomials that are orthonormal (in the mean) over the domain, for one unknown."""
    from .polynomial import _to_legendre

    dims = len(s.names)
    size = int((total_degree(dims, a.degree) <= a.degree).sum())
    legendre = sparse.identity(size, format="csr")
    for change in _to_legendre(dims, a.degree):
        legendre = change @ legendre
    square = legendre.toarray()
    if not s.geometry:
        return np.linalg.inv(square)
    _, values, v = sla.svd(s.part_weight(a.degree) @ square, full_matrices=False)
    good = values > 1e-9 * values[0]
    return v[good].T / values[good]


def spread(s, a, shape: np.ndarray, fields: list[str]) -> np.ndarray:
    """The same polynomials for every unknown in `fields`, as columns of coefficients of the whole ansatz."""
    order = total_degree(len(s.names), a.degree)
    place = np.full(order.shape, -1)
    place[order <= a.degree] = np.arange(shape.shape[0])
    count = shape.shape[1]
    full = np.zeros((a.n, count * len(fields)))
    for k, f in enumerate(fields):
        rows = a.members(f)
        full[rows, k * count : (k + 1) * count] = shape[place[tuple(a.exps[rows].T)]]
    return full


def mean_product(s, a, field: str, tests: np.ndarray, residual: np.ndarray, n: int) -> np.ndarray:
    """Mean over the domain of (unknown `field` of every test function) x (polynomial residual of degree n)."""
    from .polynomial import _to_legendre

    dims = len(s.names)
    powers = np.argwhere(total_degree(dims, n) <= n)
    number = np.full((n + 1,) * dims, -1)
    number[tuple(powers.T)] = np.arange(len(powers))
    rows = a.members(field)
    test = np.zeros((len(powers), tests.shape[1]))
    test[number[tuple(a.exps[rows].T)]] = tests[rows]
    for change in _to_legendre(dims, n):
        residual, test = change @ residual, change @ test
    if s.geometry:
        weight = s.part_weight(n)
        residual, test = weight @ residual, weight @ test
    return test.T @ residual


def vanishes_inside(s, equation) -> bool:
    """Whether a prescribed value on a face would fix the polynomial inside the part too.

    A polynomial that is zero on an edge is zero on the whole line. If that line runs on through the part, as at an
    inward corner, admissible polynomials cannot approach the solution, and the result would settle at a wrong value.
    """
    from .polynomial import _inside_points

    ref = equation.spec.manifold_ref
    if ref is None:
        return False
    owner = next((p for p in s.parts if p.gdecl.name == ref.geometry_name), s)
    named = {j.field for j in equation.jets.values()}
    touched = [p for p in s.parts if named & set(p.fields)] or [s]
    for patch in owner.geometry.resolve_selector(ref.selector):
        if patch.implicit_eq is None:
            return True
        import sympy as sp

        side = sp.lambdify(owner.geometry.coord_symbols, patch.implicit_eq, modules="numpy")
        for p in touched:
            x = _inside_points(p, 300)[:, [p.names.index(c) for c in owner.geometry.coord_names]]
            v = np.broadcast_to(np.asarray(side(*x.T), dtype=float), (len(x),))
            if v.min() < 0 < v.max():
                return True
    return False


def volume(s) -> float:
    from .polynomial import _area_quadrature, _volume_quadrature

    if not s.geometry:
        return float(np.prod(s.hi - s.lo))
    if len(s.names) == 2:
        found = _area_quadrature(s.geometry, 8)
    else:
        found = _volume_quadrature(s.geometry, 12)
    return float(found[1].sum())


def balance(s, a, block, c: np.ndarray) -> np.ndarray | None:
    """Coefficients of the unknowns of one block from the stationary energy, or None if the equations have none."""
    from .polynomial import CUT

    found = system(s, a, block, c)
    if found is None:
        return None
    space, lift, stiff, load = found
    weight = 1 / np.sqrt(np.maximum(np.abs(np.diag(stiff)), 1e-300))
    values, vectors = np.linalg.eigh(stiff * weight[:, None] * weight)
    good = np.abs(values) > 100 * CUT * np.abs(values).max()
    solution = weight * (vectors[:, good] @ (vectors[:, good].T @ (weight * load) / values[good]))
    return lift + space @ solution


def modes(s, a) -> tuple[np.ndarray, np.ndarray] | None:
    """Eigenvalues for which the energy is stationary, with the coefficients of the modes as columns."""
    if any(j.field in s.eigen for e in s.conditions for j in e.jets.values()) or len(s.blocks) != 1:
        return None

    def at(value: float):
        s.eigenvalue = value
        return system(s, a, s.blocks[0], np.zeros(a.n))

    start, one = at(0.0), at(1.0)
    if start is None or one is None:
        return None
    space, _, stiff, _ = start
    # The mass follows from differences. With a value that makes it as large as the stiffness, rounding does not hide it.
    size = np.linalg.norm(stiff) / max(np.linalg.norm(one[2] - stiff), 1e-300)
    size = float(np.clip(size, 1.0, 1e12))
    plus, minus = at(size), at(-size)
    if plus is None or minus is None:
        return None
    mass, bend = (minus[2] - plus[2]) / (2 * size), (0.5 * (plus[2] + minus[2]) - stiff) / size
    if np.linalg.norm(bend) > 1e-6 * np.linalg.norm(mass):
        return None  # not linear in the eigenvalue
    sizes, vectors = np.linalg.eigh(mass)
    if sizes[-1] <= 0:
        sizes, stiff = -sizes, -stiff
    good = sizes > 1e-11 * np.abs(sizes).max()
    if not good.all() and sizes.min() < -1e-9 * np.abs(sizes).max():
        return None  # the mean square of a mode must be positive
    unit = vectors[:, good] / np.sqrt(sizes[good])
    values, q = np.linalg.eigh(unit.T @ stiff @ unit)
    return values, space @ (unit @ q)


def system(s, a, block, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Admissible functions (columns), one that satisfies the given values, and the matrix and load of the energy."""
    from .polynomial import Laurent, _boundary, _coefficient_equations, _condition_rows

    parts = list(zip(s.parts, a.parts, a.ranges)) if s.parts else [(s, a, slice(0, a.n))]
    fields = [f for f in s.fields if f in block.fields]
    if not block.linear or s.clock is not None or s.layers:
        return None
    if any(s.model.fields[f].domain_args != tuple(s.names) for f in fields):
        return None
    columns, volumes = [], []
    raw_of, owner_of = [], []
    for p, b, place in parts:
        own = [f for f in p.fields if f in fields]
        if not own:
            continue
        if p.geometry and not p.on_part:
            return None
        inside = [e for e in block.interior if any(e is q for q in p.interior)]
        owner = owners(own, inside)
        if owner is None or any(e.order != 2 for e in inside):
            return None
        part_block = p.blocks[0] if s.parts else block
        raw: list = []
        _coefficient_equations(b, c[place], part_block, raw)
        if len(raw) != len(own):
            return None
        local = spread(p, b, orthonormal(p, b), own)
        full = np.zeros((a.n, local.shape[1]))
        full[place] = local
        columns.append(full)
        raw_of.append((p, b, place, own, raw))
        owner_of.append(owner)
        volumes.append(volume(p))
    values_only = [e for e in block.conditions if max(sum(j.orders) for j in e.jets.values() if j.field in fields) == 0]
    if any(vanishes_inside(s, e) for e in values_only):
        return None
    basis = np.hstack(columns)
    none = Laurent(s, 0) if not s.parts else None
    if none is None:
        from .polynomial import _JointLaurent

        none = _JointLaurent(s, 0)

    essential, natural = [], []
    for piece in _boundary(s, a.degree):
        if not any(piece.eq is e for e in block.conditions):
            continue
        order = max(sum(j.orders) for j in piece.eq.jets.values() if j.field in fields)
        if order > 1:
            return None
        main, _, f = _condition_rows(piece, a, none, c, np.zeros(0), normalise=False, fields=block.fields)
        (natural if order else essential).append((piece, main, f))

    # Admissible functions: those that satisfy the conditions on the values.
    lift = np.zeros(a.n)
    if essential:
        rows = np.vstack([piece.project(main) for piece, main, _ in essential]) @ basis
        given = np.concatenate([piece.project(f) for piece, _, f in essential])
        u, sizes, right = sla.svd(rows, full_matrices=True)
        keep = sizes > 1e-9 * sizes[0]
        rank = int(keep.sum())
        lift = basis @ (right[:rank].T @ (u[:, :rank].T @ given / sizes[:rank]))
        space = basis @ right[rank:].T
    else:
        space = basis
    if space.shape[1] == 0:
        return None

    size = space.shape[1]
    stiff, load = np.zeros((size, size)), np.zeros(size)
    for (p, b, place, own, raw), owner, whole in zip(raw_of, owner_of, volumes):
        for f in own:
            matrix, n, value = raw[owner[f]]
            joint = np.column_stack([matrix @ space[place], value + matrix @ lift[place]])
            product = whole * mean_product(p, b, f, space[place], joint, n)
            stiff -= product[:, :-1]
            load += product[:, -1]
    # Work of every flux condition on every unknown that lives on its face.
    works = []
    groups: dict[tuple[int, str], list] = {}
    axes = {f: s.space.field_axes(f) for f in fields}
    from .jets import Jet

    for piece, main, f in natural:
        here = s.model.geometries[piece.eq.spec.manifold_ref.geometry_name].name if piece.eq.spec.manifold_ref else None
        flux = np.column_stack([main @ space, main @ lift - f])
        for name in fields:
            if s.parts and s.model.fields[name].geometry != here:
                continue
            value = a.jet_matrix(Jet(name, (0,) * len(axes[name]), axes[name]), piece.x) @ space
            entry = groups.setdefault((id(piece.eq), name), [0.0])
            entry[0] = entry[0] + (value * piece.w[:, None]).T @ flux
    works = [g[0] for g in groups.values()]
    if works:
        # The factors that make the energy symmetric.
        rng = np.random.default_rng(3)
        probe = rng.standard_normal((size, min(size, 60)))
        skew = lambda m: (lambda t: (t - t.T)[np.triu_indices(len(t), 1)])(probe.T @ m @ probe)  # noqa: E731
        table = np.column_stack([skew(w[:, :-1]) for w in works])
        scale = np.linalg.norm(table, axis=0)
        used = scale > 1e-13 * max(np.linalg.norm(probe.T @ w[:, :-1] @ probe) for w in works)
        factors = np.zeros(len(works))
        factors[used] = sla.lstsq(table[:, used] / scale[used], -skew(stiff), cond=1e-10)[0] / scale[used]
        for factor, w in zip(factors, works):
            stiff += factor * w[:, :-1]
            load -= factor * w[:, -1]
    if np.linalg.norm(stiff - stiff.T) > 1e-5 * np.linalg.norm(stiff):
        return None
    return space, lift, 0.5 * (stiff + stiff.T), load
