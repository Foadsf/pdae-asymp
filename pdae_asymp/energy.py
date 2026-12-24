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
import scipy.linalg as sla
import sympy as sp

from .lambdas import lambdify
from .tps import total_degree
from .watch import tick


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


def _derivative(n: int) -> np.ndarray:
    """Matrix of d/dx for coefficients of the Legendre polynomials that are orthonormal on [-1, 1] (mean value)."""
    j = np.arange(n + 1)
    size = np.sqrt(2 * j + 1.0)
    return np.where((j[None, :] > j[:, None]) & ((j[None, :] + j[:, None]) % 2 == 1), np.outer(size, size), 0.0)


class _InLegendre:
    """The ansatz with products of orthonormal Legendre polynomials in the place of the powers of the coordinates.

    Powers of high degree nearly depend on each other, and the rounding errors of the energy would grow like
    2.4^degree. Those of Legendre polynomials do not grow.
    """

    def __init__(self, a) -> None:
        from .polynomial import _legendre

        self.a, self.s, self.n, self.degree, self.exps, self.owner = a, a.s, a.n, a.degree, a.exps, a.owner
        self.members, self.full_orders = a.members, a.full_orders
        chain = [np.eye(a.degree + 1), _derivative(a.degree)]
        self.derivatives = [*chain, chain[1] @ chain[1], chain[1] @ chain[1] @ chain[1], np.linalg.matrix_power(chain[1], 4)]
        self._table, self._changes = _legendre(a.degree), {}

    def change(self, field: str) -> np.ndarray:
        """Coefficients of Legendre polynomials from those of powers, for one unknown."""
        if field not in self._changes:
            powers = self.exps[self.members(field)].T
            self._changes[field] = np.prod([self._table[np.ix_(p, p)] for p in powers], axis=0)
        return self._changes[field]

    def from_powers(self, c: np.ndarray) -> np.ndarray:
        out = c.copy()
        for f in self.s.fields:
            out[self.members(f)] = self.change(f) @ c[self.members(f)]
        return out

    def to_powers(self, c: np.ndarray) -> np.ndarray:
        out, done = c.copy(), {}
        for f in self.s.fields:
            key = self.exps[self.members(f)].tobytes()
            if key not in done:
                order = np.argsort(self.exps[self.members(f)].sum(axis=1), kind="stable")  # triangular in this order
                done[key] = order, sla.lu_factor(self.change(f)[np.ix_(order, order)], check_finite=False)
            order, factors = done[key]
            rows = self.members(f)[order]
            out[rows] = sla.lu_solve(factors, c[rows], check_finite=False)
        return out

    def jet_matrix(self, jet, x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), self.n))
        if jet.field in self.s.eigen:
            return out
        rows, args = self.members(jet.field), self.s.model.fields[jet.field].domain_args
        part = np.ones((len(x), len(rows)))
        for k, (name, o) in enumerate(zip(self.s.names, self.full_orders(jet))):
            if name not in args:
                continue
            p = jet.point[args.index(name)]
            at = x[:, k] if p == self.s.symbols[k] else np.full(len(x), float(p))
            table = np.polynomial.legendre.legvander((at - self.s.centre[k]) / self.s.half[k], self.degree)
            table = table * np.sqrt(2 * np.arange(self.degree + 1) + 1) @ self.derivatives[o] / self.s.half[k] ** o
            part *= table[:, self.exps[rows, k]]
        out[:, rows] = part
        return out

    def operators(self, block, c: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """For every equation: powers, and its matrix and its value for the known unknowns in Legendre polynomials."""
        from .polynomial import _coefficient_equations, _to_legendre

        s, a, raw, out = self.s, self.a, [], []
        dims = len(s.names)
        _coefficient_equations(a, c, block, raw)
        for eq, (matrix, n, value) in zip(block.interior, raw):
            powers = np.argwhere(total_degree(dims, n) <= n)
            for change in _to_legendre(dims, n):
                value = change @ value
            if eq.constant:
                if np.any(s.cost != 1):
                    keep = powers @ s.cost <= n
                    powers, value = powers[keep], value[keep]
                found = np.zeros((len(powers), self.n))
                for symbol, jet in eq.jets.items():
                    if jet.field not in block.fields:
                        continue
                    rows, orders = self.members(jet.field), self.full_orders(jet)
                    factor = float(eq.partials[symbol].subs({q: s.eigenvalue for q, j in eq.jets.items() if j.field in s.eigen}))
                    parts = [self.derivatives[o][np.ix_(powers[:, k], self.exps[rows, k])] for k, o in enumerate(orders)]
                    found[:, rows] += factor / np.prod(s.half ** np.array(orders)) * np.prod(parts, axis=0)
            else:
                found = matrix.toarray()
                for change in _to_legendre(dims, n):
                    found = change @ found
                for f in block.fields & set(s.fields):
                    rows = self.members(f)
                    found[:, rows] = np.linalg.solve(self.change(f).T, found[:, rows].T).T
            out.append((powers, found, value))
        return out


class Line(_InLegendre):
    """The ansatz of a linear equation in one coordinate, of so high a degree that powers would lose all digits.

    Its coefficients belong to Legendre polynomials from the start to the end; `powers` gives those of the powers.
    """

    @staticmethod
    def suits(s, degree: int) -> bool:
        return (
            len(s.names) == 1
            and degree >= 38
            and s.linear
            and not s.eigen
            and not any(b.homogeneous for b in s.blocks)
            and all(e.growth <= 20 and max(max(j.orders) for j in e.jets.values()) <= 4 for e in s.interior)
        )

    def __init__(self, a) -> None:
        super().__init__(a)
        self.index, self.start = a.index, a.start

    def equations(self, block) -> tuple[np.ndarray, np.ndarray]:
        """Rows whose sum of squares is the mean square of the residual, and their right-hand side."""
        from .polynomial import _to_legendre
        from .tps import Series, compile_series

        s, rows, given = self.s, [], []
        for e in block.interior:
            n = self.degree + e.growth
            k = np.arange(1, n + 1)
            beside = k / np.sqrt(4.0 * k**2 - 1)
            times_x = np.diag(beside, 1) + np.diag(beside, -1)  # multiplies by the scaled coordinate
            x = Series(np.zeros(n + 1), n)
            x.c[:2] = s.centre[0], s.half[0]
            symbols = list(e.jets)
            values = compile_series(s.symbols, [e.row.expr.subs(dict.fromkeys(symbols, 0)), *(e.partials[q] for q in symbols)])(x)
            series = [v.c if isinstance(v, Series) else np.append(float(v), np.zeros(n)) for v in values]
            matrix, scale = np.zeros((n + 1, self.n)), 0.0
            for (_, jet), g in zip(e.jets.items(), series[1:]):
                o = jet.orders[0]
                part = np.zeros((n + 1, self.degree + 1))
                part[: self.degree + 1] = self.derivatives[o] / s.half[0] ** o
                out = np.zeros_like(part)
                for v in g[e.growth :: -1]:
                    out = times_x @ out + v * part
                matrix[:, self.members(jet.field)] += out[:, self.exps[self.members(jet.field), 0]]
                scale += np.abs(np.polynomial.polynomial.polyval(np.linspace(-1, 1, 21), g)).max() / s.half[0] ** o
            rows.append(matrix / scale)
            given.append(-(_to_legendre(1, n)[0] @ series[0]) / scale)
        return np.vstack(rows), np.concatenate(given)

    def powers(self, c: np.ndarray, digits: int) -> list:
        """Coefficients of the powers of the scaled coordinate, as numbers with so many digits."""
        import sympy as sp

        before, now = [sp.Integer(1)], [sp.Integer(0), sp.Integer(1)]
        out = [sp.Float(0, digits)] * (self.degree + 1)
        for k, v in enumerate(c):
            for m, q in enumerate(before):
                if q:
                    out[m] += sp.Float(v, digits) * sp.sqrt(sp.Float(2 * k + 1, digits)) * q
            following = [sp.Integer(0)] + [q * sp.Rational(2 * k + 3, k + 2) for q in now]
            for m, q in enumerate(before):
                following[m] -= q * sp.Rational(k + 1, k + 2)
            before, now = now, following
        return out


class _JointInLegendre:
    """The same for several parts."""

    def __init__(self, a) -> None:
        self.degree = a.degree
        self.a, self.s, self.n, self.ranges, self.home = a, a.s, a.n, a.ranges, a.home
        self.parts = [_InLegendre(p) for p in a.parts]

    def from_powers(self, c: np.ndarray) -> np.ndarray:
        return np.concatenate([p.from_powers(c[r]) for p, r in zip(self.parts, self.ranges)])

    def to_powers(self, c: np.ndarray) -> np.ndarray:
        return np.concatenate([p.to_powers(c[r]) for p, r in zip(self.parts, self.ranges)])

    def jet_matrix(self, jet, x: np.ndarray) -> np.ndarray:
        out, k = np.zeros((len(x), self.n)), self.home[jet.field]
        out[:, self.ranges[k]] = self.parts[k].jet_matrix(jet, x)
        return out


def orthonormal(s, a) -> np.ndarray:
    """Polynomials that are orthonormal (in the mean) over the domain, for one unknown, as sums of Legendre polynomials."""
    powers = a.exps[a.members(s.fields[0])]
    if not s.geometry:
        return np.eye(len(powers))
    number = np.full((a.degree + 1,) * len(s.names), -1)
    inside = total_degree(len(s.names), a.degree) <= a.degree
    number[inside] = np.arange(len(powers))
    _, values, v = sla.svd(s.part_weight(a.degree)[:, number[tuple(powers.T)]], full_matrices=False)
    good = values > 1e-9 * values[0]
    return v[good].T / values[good]


def spread(s, a, shape: np.ndarray, fields: list[str]) -> np.ndarray:
    """The same polynomials for every unknown in `fields`, as columns of coefficients of the whole ansatz."""
    count = shape.shape[1]
    full = np.zeros((a.n, count * len(fields)))
    for k, f in enumerate(fields):
        full[a.members(f), k * count : (k + 1) * count] = shape
    return full


def mean_product(s, a, field: str, tests: np.ndarray, residual: np.ndarray, powers: np.ndarray) -> np.ndarray:
    """Mean over the domain of (unknown `field` of every test function) x (residual); all in Legendre polynomials."""
    n = int(powers.max())
    number = np.full((n + 1,) * len(s.names), -1)
    number[tuple(powers.T)] = np.arange(len(powers))
    rows = a.members(field)
    test = np.zeros((len(powers), tests.shape[1]))
    test[number[tuple(a.exps[rows].T)]] = tests[rows]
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

        side = lambdify(owner.geometry.coord_symbols, patch.implicit_eq, modules="numpy")
        for p in touched:
            x = _inside_points(p, 300)[:, [p.names.index(c) for c in owner.geometry.coord_names]]
            v = np.broadcast_to(np.asarray(side(*x.T), dtype=float), (len(x),))
            if v.min() < 0 < v.max():
                return True
    return False


def _continues(s, equation, given: list) -> bool:
    """Whether a value is prescribed on a piece of a line, circle or plane of which another piece is left without it.

    A polynomial with this value on the piece has it on the whole line. All admissible functions would be wrong on
    the rest, and the energy would settle on a wrong solution without any sign of it. Where two parts touch, the value is
    not given but common to both, which takes nothing away.
    """
    ref = equation.spec.manifold_ref
    if ref is None or not s.geometry or any(j.field not in s.fields for j in equation.jets.values()):
        return False
    own, x = s.geometry.resolve_selector(ref.selector), s.geometry.coord_symbols
    same = [e for e in given if e.spec.manifold_ref is not None and sp.expand(e.row.expr - equation.row.expr) == 0]
    covered = [p for e in same for p in s.geometry.resolve_selector(e.spec.manifold_ref.selector)]
    others = [p for p in s.geometry.patches if not any(p is q for q in covered)]
    near = 1e-7 * max(hi - lo for lo, hi in s.geometry.bbox.values())
    for patch in own:
        if patch.implicit_eq is None:
            continue
        distance = patch.implicit_eq / sp.sqrt(sum(sp.diff(patch.implicit_eq, v) ** 2 for v in x))
        for other in others:
            inner = np.meshgrid(*(np.linspace(lo, hi, 5)[1:4] for lo, hi in other.param_ranges))
            points = other.evaluate(np.column_stack([v.ravel() for v in inner]))[0]
            if all(abs(float(distance.subs(dict(zip(x, map(float, point)))))) < near for point in points):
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


def _eliminate(rows: np.ndarray, given: np.ndarray, degrees: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Functions with rows @ c = 0 and one with rows @ c = given, where a few functions of low degree serve all others.

    Bending of a slender body is softer than its other deformations by many orders of magnitude. That is visible only
    if every admissible function consists of one polynomial and those few; mixtures of all would hide it in rounding.
    """
    active = np.flatnonzero(basis.any(axis=1))
    weight = 1.0 / (1.0 + degrees[active]) ** 2
    q, r, order = sla.qr(rows[:, active] * weight, mode="economic", pivoting=True, check_finite=False)
    size = np.abs(np.diag(r))
    rank = int((size > 1e-11 * size[0]).sum())
    r = r / weight[order]
    few, others = active[order[:rank]], active[order[rank:]]
    space, lift = np.zeros((len(basis), len(others))), np.zeros(len(basis))
    space[others, np.arange(len(others))] = 1.0
    space[few] = -sla.solve_triangular(r[:rank, :rank], r[:rank, rank:], check_finite=False)
    lift[few] = sla.solve_triangular(r[:rank, :rank], q[:, :rank].T @ given, check_finite=False)
    return space, lift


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
    s.minimum = getattr(s, "minimum", True) and bool(values[good].min() > 0 or values[good].max() < 0)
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


def possible(s) -> bool:
    """Whether the equations look like those of a stationary energy; only `system` can tell for certain."""
    if s.clock is not None or s.layers or s.whole:
        return False
    return all(b.linear and all(e.order == 2 for e in b.interior) for b in s.blocks)


def system(s, a, block, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Admissible functions (columns), one that satisfies the given values, and the matrix and load of the energy."""
    from .polynomial import Laurent, _boundary, _condition_rows

    a = _JointInLegendre(a) if s.parts else _InLegendre(a)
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
        part_block = block.within(p) if s.parts else block
        raw = b.operators(part_block, c[place])
        if len(raw) != len(own):
            return None
        tick()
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
    if any(_continues(p, e, values_only) for p, *_ in parts for e in values_only if any(e is q for q in p.conditions)):
        return None
    basis = np.hstack(columns)
    none = Laurent(s, 0) if not s.parts else None
    if none is None:
        from .polynomial import _JointLaurent

        none = _JointLaurent(s, 0)

    essential, natural, known = [], [], a.from_powers(c)
    for piece in _boundary(s, a.degree):
        if not any(piece.eq is e for e in block.conditions):
            continue
        order = max(sum(j.orders) for j in piece.eq.jets.values() if j.field in fields)
        if order > 1:
            return None
        tick()
        main, _, f = _condition_rows(piece, a, none, known, np.zeros(0), normalise=False, fields=block.fields)
        (natural if order else essential).append((piece, main, f))

    # Admissible functions: those that satisfy the conditions on the values.
    lift = np.zeros(a.n)
    if essential:
        rows = np.vstack([piece.project(main) for piece, main, _ in essential]) @ basis
        given = np.concatenate([piece.project(f) for piece, _, f in essential])
        if s.geometry or s.parts:
            q, rows = sla.qr(rows, mode="economic", check_finite=False)
            u, sizes, right = sla.svd(rows, full_matrices=True)
            given, rank = q.T @ given, int((sizes > 1e-9 * sizes[0]).sum())
            lift = basis @ (right[:rank].T @ (u[:, :rank].T @ given / sizes[:rank]))
            space = basis @ right[rank:].T
        else:
            space, lift = _eliminate(rows @ basis.T, given, a.exps @ s.cost, basis)
    else:
        space = basis
    if space.shape[1] == 0:
        return None

    single = np.flatnonzero(np.count_nonzero(space, axis=1) == 1)  # rows that only pick one function
    picks, first = np.unique(np.argmax(space[single] != 0, axis=1), return_index=True)
    single = single[first]
    many = np.setdiff1d(np.flatnonzero(space.any(axis=1)), single)
    factor_of = space[single, picks]

    def times(matrix: np.ndarray, place: slice = slice(None)) -> np.ndarray:
        """matrix @ space, or with the rows `place` of it; most rows of `space` hold a single number."""
        if len(single) < 0.5 * len(space) or place != slice(None):
            return matrix @ space[place]
        out = matrix[:, many] @ space[many]
        out[:, picks] += matrix[:, single] * factor_of
        return out

    size = space.shape[1]
    shares = []
    for (p, b, place, own, raw), owner, whole in zip(raw_of, owner_of, volumes):
        stiff, load = np.zeros((size, size)), np.zeros(size)
        shares.append((stiff, load))
        for f in own:
            powers, matrix, value = raw[owner[f]]
            joint = np.column_stack([times(matrix, place if s.parts else slice(None)), value + matrix @ lift[place]])
            product = whole * mean_product(p, b, f, space[place], joint, powers)
            stiff -= product[:, :-1]
            load += product[:, -1]
    stiff, load = sum(m for m, _ in shares), sum(v for _, v in shares)
    # Work of every flux condition on every unknown that lives on its face.
    works = []
    groups: dict[tuple[int, str], list] = {}
    axes = {f: s.space.field_axes(f) for f in fields}
    from .jets import Jet

    for piece, main, f in natural:
        here = s.model.geometries[piece.eq.spec.manifold_ref.geometry_name].name if piece.eq.spec.manifold_ref else None
        flux = np.column_stack([times(main), main @ lift - f])
        for name in fields:
            if s.parts and s.model.fields[name].geometry != here:
                continue
            value = a.jet_matrix(Jet(name, (0,) * len(axes[name]), axes[name]), piece.x)
            value = times(value)
            entry = groups.setdefault((id(piece.eq), name), [np.zeros((size, size + 1))])
            left, right = np.flatnonzero(value.any(axis=0)), np.flatnonzero(flux.any(axis=0))
            entry[0][np.ix_(left, right)] += (value[:, left] * piece.w[:, None]).T @ flux[:, right]
    works = [g[0] for g in groups.values()]
    if works:
        # The factors that make the energy symmetric.
        rng = np.random.default_rng(3)
        rough = np.abs(np.diag(stiff)) + sum(np.abs(np.diag(w[:, :-1])) for w in works)
        probe = rng.standard_normal((size, min(size, 60))) / np.sqrt(np.maximum(rough, 1e-12 * rough.max()))[:, None]
        skew = lambda m: (lambda t: (t - t.T)[np.triu_indices(len(t), 1)])(probe.T @ m @ probe)  # noqa: E731
        table = np.column_stack([skew(w[:, :-1]) for w in works])
        scale = np.linalg.norm(table, axis=0)
        used = scale > 1e-13 * max(np.linalg.norm(probe.T @ w[:, :-1] @ probe) for w in works)
        factors = np.zeros(len(works))
        left = -skew(stiff)
        for _ in range(3):  # the later rounds remove what rounding left of the first
            factors[used] += sla.lstsq(table[:, used] / scale[used], left, cond=1e-10)[0] / scale[used]
            left = -skew(stiff) - table @ factors
        weights = np.ones(len(shares))
        if len(shares) > 1 and np.linalg.norm(left) > 1e-5 * np.linalg.norm(skew(np.triu(stiff))):
            # The equations of the parts need factors as well, such as conductivities by which the user divided them.
            all_ = np.column_stack([*(skew(m) for m, _ in shares), table[:, used]])
            size_of = np.append([np.linalg.norm(skew(np.triu(m))) for m, _ in shares], scale[used])
            _, values, right = sla.svd(all_ / size_of, full_matrices=False)
            free = right[values < max(1e-7 * values[0], 3 * values[-1])]
            wanted = np.append(size_of[: len(shares)], np.zeros(used.sum()))
            found = free.T @ (free @ wanted) / size_of
            weights, factors = found[: len(shares)], np.zeros(len(works))
            factors[used] = found[len(shares) :]
            stiff, load = sum(c * m for c, (m, _) in zip(weights, shares)), sum(c * v for c, (_, v) in zip(weights, shares))
        for factor, w in zip(factors, works):
            stiff = stiff + factor * w[:, :-1]
            load = load - factor * w[:, -1]
    if np.linalg.norm(stiff - stiff.T) > 1e-5 * np.linalg.norm(stiff):
        return None
    return a.to_powers(space), a.to_powers(lift), 0.5 * (stiff + stiff.T), load
