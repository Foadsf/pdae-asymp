"""Ritz's method: one polynomial per unknown that balances forces or fluxes in the mean.

Many steady equations of physics are the conditions for a minimum (or stationary point) of an energy. The boundary
least squares of `polynomial` weigh a small error of a load on a long side against a large one of the stress in a
sharp corner, which spoils the bending of slender bodies. The energy gives both their proper weight: the residual
of the equations and of all flux conditions is orthogonal to every admissible change of the unknowns.

No divergence form is needed from the user. With L u = f in the domain and flux conditions B_c u = g_c on its faces,

    K[v, u] = -(v, L u) + sum_c sum_i s_ci <v_i, B_c u>

is symmetric for the right factors s_ci only, and that is how they are found. If none exist, there is no energy.

In an equation of fourth order, as for the bending of a plate, a moment does work on the slope of v across the edge and a
shear force on v itself, so every condition is tried with both. Values and slopes that are given restrict v. In a corner
between two free edges the twisting moments leave a single force, which is zero unless the model gives it.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain

import numpy as np
import scipy.linalg as sla
import sympy as sp

from .lambdas import lambdify
from .tps import total_degree
from .watch import tick


def owners(fields: list[str], equations: list, factor=None) -> dict[str, int] | None:
    """For every unknown the equation that determines it: the one with its highest derivative in one direction.

    A nonlinear equation may contain those of all unknowns; then their factors for small unknowns decide.
    """
    out: dict[str, int] = {}
    for k, e in enumerate(equations):
        order = {f: max((sum(j.orders) for j in e.jets.values() if j.field == f), default=-1) for f in fields}
        top = max(order.values(), default=-1)
        weights = {
            f: sum(1 if factor is None else factor(e, s) for s, j in e.jets.items() if j.field == f and max(j.orders) == top)
            for f in fields
            if order[f] == top and f not in out
        }
        weights = {f: w for f, w in weights.items() if w}
        if not weights:
            return None
        out[max(weights, key=weights.get)] = k
    return out if len(out) == len(fields) else None


class DegreeTooLow(Exception):
    """No polynomial of this degree satisfies the conditions on the values, as for a clamped plate below degree 8."""


def half_orders(owner: dict[str, int], equations: list) -> dict[str, int] | None:
    """Half the order of the equation of every unknown: 1 for heat or a stretched body, 2 for the bending of a plate.

    The energy contains derivatives up to this order, and conditions on lower ones restrict the admissible functions.
    """
    out = {f: max(sum(j.orders) for j in equations[k].jets.values() if j.field == f) for f, k in owner.items()}
    return {f: n // 2 for f, n in out.items()} if set(out.values()) <= {2, 4} else None


def excess(equation, half: dict[str, int]) -> int:
    """By how much the derivatives in a condition exceed those that may be prescribed: below 0 it restricts the unknowns."""
    return max((sum(j.orders) - half[j.field] for j in equation.jets.values() if j.field in half), default=0)


def restricting(s) -> list:
    """The conditions that every admissible function satisfies: those on values, and for a plate also those on slopes."""
    half: dict[str, int] = {}
    for p in s.parts or [s]:
        owner = owners(p.fields, p.interior)
        half |= (half_orders(owner, p.interior) if owner else None) or dict.fromkeys(p.fields, 1)
    return [e for e in s.conditions if not e.spec.whole and excess(e, half) < 0]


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
        if jet.field not in self.s.eigen:
            out[:, self.members(jet.field)] = self.own_columns(jet, x)
        return out

    def own_columns(self, jet, x: np.ndarray) -> np.ndarray:
        """The derivative at the points for the coefficients of its own unknown."""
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
        return part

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
            and not any(b.homogeneous and all(e.load is None for e in b.interior) for b in s.blocks)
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
            load = e.closest_load(s, n) if e.load is not None else None
            given.append(-(_to_legendre(1, n)[0] @ series[0] if load is None else load) / scale)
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

    def columns(self, jets: list) -> np.ndarray:
        return self.a.columns(jets)

    def jet_matrix(self, jet, x: np.ndarray, columns: np.ndarray | None = None) -> np.ndarray:
        k = self.home[jet.field]
        return self.a.place(self.parts[k].jet_matrix(jet, x), k, columns)


def svd(matrix: np.ndarray, **options) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Singular values and vectors. The fast method of LAPACK fails now and then, and the slow one does not."""
    try:
        return sla.svd(matrix, **options)
    except np.linalg.LinAlgError:
        return sla.svd(matrix, lapack_driver="gesvd", **options)


def orthonormal(s, a) -> np.ndarray:
    """Polynomials that are orthonormal (in the mean) over the domain, for one unknown, as sums of Legendre polynomials."""
    powers = a.exps[a.members(s.fields[0])]
    if not s.geometry:
        return np.eye(len(powers))
    number = np.full((a.degree + 1,) * len(s.names), -1)
    inside = total_degree(len(s.names), a.degree) <= a.degree
    number[inside] = np.arange(len(powers))
    _, values, v = svd(s.part_weight(a.degree, sharp=True)[:, number[tuple(powers.T)]], full_matrices=False)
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
        weight = s.part_weight(n, sharp=True)
        residual, test = weight @ residual, weight @ test
    return test.T @ residual


def _inside(p, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Points and weights for means over a part or a box: exact for products of two polynomials of degree n - 1."""
    from .polynomial import _area_quadrature, _gauss, _volume_quadrature

    if p.geometry:
        return (_area_quadrature if len(p.names) == 2 else _volume_quadrature)(p.geometry, n)
    lines = [_gauss(lo, hi, n) for lo, hi in zip(p.lo, p.hi)]
    x, w = (np.meshgrid(*q, indexing="ij") for q in zip(*lines))
    return np.column_stack([v.ravel() for v in x]), np.prod(w, axis=0).ravel()


def _means_at_points(p, b, wanted: list[tuple], block, tests: np.ndarray, known: np.ndarray, lift: np.ndarray) -> list:
    """`mean_product` for pairs of an unknown and an equation, for the test functions and for `lift`.

    The equations are linearised about `known`. Unknowns of the same coordinates have the same derivatives of their
    functions, which are therefore evaluated only once. The means are taken of orthonormal polynomials. In a part that
    does not fill its box these have coefficients as large as 1e9 in Legendre polynomials, so sums over products of
    the latter would leave nothing but rounding.
    """
    from .jets import Jet

    x, w = _inside(p, 2 * b.degree + 4)
    own = orthonormal(p, b)
    back = own.T / np.sum(own**2, axis=0)[:, None]  # the inverse, as the columns are orthogonal
    others = sorted(block.fields & set(p.fields))
    many = own.shape[1]
    sums = [np.zeros((many, many * len(others) + 1)) for _ in wanted]
    for start in range(0, len(x), 4000):
        tick()
        at, share = x[start : start + 4000], w[start : start + 4000] / w.sum()
        made: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

        def derivative(jet, at=at, made=made) -> tuple[np.ndarray, np.ndarray]:
            """Of the Legendre polynomials and of the orthonormal ones."""
            key = p.model.fields[jet.field].domain_args, jet.orders, jet.point
            if key not in made:
                plain = b.own_columns(jet, at)
                made[key] = plain, plain @ own
            return made[key]

        for (field, equation), total in zip(wanted, sums):
            jets = list(equation.jets.values())
            now = [
                np.full(len(at), p.eigenvalue) if j.field in p.eigen else derivative(j)[0] @ known[b.members(j.field)]
                for j in jets
            ]
            value, partials = equation.at(at, np.zeros((len(at), 3)), now)
            axes = p.space.field_axes(field)
            test = derivative(Jet(field, (0,) * len(axes), axes))[1] * share[:, None]
            for k, other in enumerate(others):
                mine = [(g, j) for g, j in zip(partials, jets) if j.field == other and np.any(g)]
                if mine:
                    total[:, k * many : (k + 1) * many] += test.T @ sum(g[:, None] * derivative(j)[1] for g, j in mine)
            total[:, -1] += test.T @ value
    tested = {f: back @ tests[b.members(f)] for f in others}
    all_tests, all_lift = np.vstack([tested[f] for f in others]), np.concatenate([back @ lift[b.members(f)] for f in others])
    out = []
    for (field, _), total in zip(wanted, sums):
        rows = np.column_stack([total[:, :-1] @ all_tests, total[:, -1] + total[:, :-1] @ all_lift])
        out.append(tested[field].T @ rows)
    return out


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
    """Change of the coefficients to those of the stationary energy, or None if the equations have none.

    If the energy is not quadratic, as in large deformations, Newton's method finds the place where it is stationary.
    It starts from the coefficients of a lower degree or of the fit.
    """
    from .polynomial import SolveFailure

    if block.linear:
        return _step(s, a, block, c)
    now, last = c, np.inf
    for _ in range(25):
        step = _step(s, a, block, now)
        if step is None:
            return None
        now, size = now + step, float(np.linalg.norm(step) / max(np.linalg.norm(now + step), 1e-300))
        if size < 1e-9 or size < 1e-6 and size > 0.3 * last:
            return now - c
        if not np.isfinite(size) or size > 1e3:
            break
        last = size
    raise SolveFailure("Newton's method did not find a state in which the energy is stationary")


def _step(s, a, block, c: np.ndarray) -> np.ndarray | None:
    """The whole way to the stationary energy if it is quadratic, otherwise one step of Newton's method."""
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


def modes(s, a) -> tuple[np.ndarray, np.ndarray, _InLegendre] | None:
    """Eigenvalues for which the energy is stationary, with the coefficients of the modes as columns, and their functions."""
    if any(j.field in s.eigen for e in s.conditions for j in e.jets.values()) or len(s.blocks) != 1:
        return None

    def at(value: float):
        s.eigenvalue = value
        return system(s, a, s.blocks[0], np.zeros(a.n), as_powers=False)

    try:
        start, one = at(0.0), at(1.0)
    except DegreeTooLow:
        return None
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
        sizes, stiff, mass = -sizes, -stiff, -mass
    good = sizes > 1e-11 * np.abs(sizes).max()
    if not good.all() and sizes.min() < -1e-9 * np.abs(sizes).max():
        return None  # the mean square of a mode must be positive
    unit = vectors[:, good] / np.sqrt(sizes[good])
    values, q = np.linalg.eigh(unit.T @ stiff @ unit)
    # Rounding moves every eigenvalue by a share of the largest one, which for a bent body may be 1e10 times the first.
    # The quotient of both energies of a mode has an error of second order only.
    shapes = unit @ q
    values = np.einsum("ij,ij->j", shapes, stiff @ shapes) / np.einsum("ij,ij->j", shapes, mass @ shapes)
    return values, space @ shapes, _InLegendre(a)


def possible(s) -> bool:
    """Whether the equations look like those of a stationary energy; only `system` can tell for certain."""
    if s.clock is not None or s.layers or s.whole:
        return False
    drawn = all(p.geometry for p in s.parts or [s])  # a nonlinear law is integrated at points, which only drawn parts have
    return all((b.linear or drawn) and all(e.order in _orders(s) for e in b.interior) for b in s.blocks)


def _orders(s) -> tuple[int, ...]:
    """The orders of equations whose energy can be used. In a body, edges would add their own terms to that of order 4."""
    return (2, 4) if len(s.names) <= 2 else (2,)


@dataclass
class _Share:
    """What one equation or condition adds to the energy: a block of its matrix, and minus the load."""

    left: np.ndarray
    right: np.ndarray
    matrix: np.ndarray
    load: np.ndarray


def fewer(rows: np.ndarray, given: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same condition as few rows: at many points of a face it only names the polynomials on that face."""
    some = np.flatnonzero(rows.any(axis=0))
    if not len(some):
        return rows[:0], given[:0]
    q, r = sla.qr(rows[:, some], mode="economic", check_finite=False)
    u, sizes, right = svd(r, full_matrices=False, check_finite=False)
    rank = int((sizes > 1e-12 * sizes[0]).sum())
    out = np.zeros((rank, rows.shape[1]))
    out[:, some] = sizes[:rank, None] * right[:rank]
    return out, u[:, :rank].T @ (q.T @ given)


class Product:
    """matrix @ functions, where many rows of `functions` hold a single number and many columns of the matrix none."""

    def __init__(self, functions: np.ndarray) -> None:
        self.functions = functions
        single = np.flatnonzero(np.count_nonzero(functions, axis=1) == 1)  # rows that only pick one function
        self.picks, first = np.unique(np.argmax(functions[single] != 0, axis=1), return_index=True)
        self.single = single[first]
        self.many = np.setdiff1d(np.flatnonzero(functions.any(axis=1)), self.single)
        self.factor = functions[self.single, self.picks]

    def __call__(self, matrix: np.ndarray, columns: np.ndarray | slice = slice(None)) -> np.ndarray:
        """The product for a matrix of which only some `columns` are given."""
        if not isinstance(columns, slice):
            functions = self.functions[columns]
            used = np.flatnonzero(functions.any(axis=0))
            out = np.zeros((len(matrix), functions.shape[1]))
            out[:, used] = matrix @ functions[:, used]
            return out
        if len(self.single) < 0.5 * len(self.functions):
            some = np.flatnonzero(matrix.any(axis=0))
            return matrix[:, some] @ self.functions[some]
        out = matrix[:, self.many] @ self.functions[self.many]
        out[:, self.picks] += matrix[:, self.single] * self.factor
        return out


def _across(s, a, piece, jet) -> np.ndarray:
    """The derivative of an unknown across the face of a condition, at its points."""
    from .jets import Jet

    slope = lambda k: a.jet_matrix(Jet(jet.field, tuple(int(q == k) for q in range(len(jet.orders))), jet.point), piece.x)  # noqa: E731
    args = s.model.fields[jet.field].domain_args
    if (ref := piece.eq.spec.manifold_ref) is not None:
        coordinates = s.model.geometries[ref.geometry_name].geometry.coord_names
        return sum(piece.normals[:, [k]] * slope(args.index(n)) for k, n in enumerate(coordinates))
    fixed = [k for k, n in enumerate(args) if n in piece.eq.row.fixed]
    return slope(fixed[0]) if len(fixed) == 1 else np.zeros((len(piece.x), a.n))


def _free_corners(s, name: str, natural: list) -> list[np.ndarray]:
    """The corners of the domain of an unknown, except those where the model gives the force itself."""
    part = next((p for p in s.parts if name in p.fields), s)
    if part.geometry:
        place = [part.names.index(n) for n in part.geometry.coord_names]
        found = [np.array([v.at.real, v.at.imag])[place] for v in part._vertices() if abs(v.angle - np.pi) > 1e-6]
    else:
        found = [[x, y] for x in (part.lo[0], part.hi[0]) for y in (part.lo[1], part.hi[1])]
    taken = [p.x[0] for p in natural if len(p.x) == 1 and any(j.field == name for j in p.eq.jets.values())]
    near = 1e-9 * np.max(part.half)
    return [np.array([at]) for at in found if not any(np.abs(at - q).max() < near for q in taken)]


def system(s, a, block, c: np.ndarray, as_powers: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Admissible functions (columns), one that satisfies the given values, and the matrix and load of the energy.

    The functions are given by their coefficients of powers, or else of Legendre polynomials.
    """
    from .polynomial import Laurent, _Block, _boundary, _condition_rows

    a = _JointInLegendre(a) if s.parts else _InLegendre(a)
    parts = list(zip(s.parts, a.parts, a.ranges)) if s.parts else [(s, a, slice(0, a.n))]
    fields = [f for f in s.fields if f in block.fields]
    if s.clock is not None or s.layers:
        return None
    if any(s.model.fields[f].domain_args != tuple(s.names) for f in fields):
        return None
    columns, volumes = [], []
    raw_of, owner_of, local_of, half = [], [], [], {}
    for p, b, place in parts:
        own = [f for f in p.fields if f in fields]
        if not own:
            continue
        if p.geometry and not p.on_part:
            return None
        inside = [e for e in block.interior if any(e is q for q in p.interior)]
        bent = [not block.is_linear(e) for e in inside]
        if any(bent) and not p.geometry:
            return None
        owner = owners(own, inside, p.factor if any(bent) else None)
        orders = half_orders(owner, inside) if owner is not None else None
        if orders is None or any(e.order not in _orders(p) for e in inside):
            return None
        half |= orders
        # A load that is no polynomial of the degree of the series would be cut off there, such as one that follows a
        # curved law of a temperature. Near a pole the cut series even grows with the degree, and the energy would settle
        # on the solution for another load. Only the mean of the load with every test function is needed.
        curved = [q or not e.fits(b, b.degree + min(e.growth, b.degree)) for e, q in zip(inside, bent)]
        part_block = block.within(p) if s.parts else block
        if any(curved):
            part_block = _Block(part_block.fields, [e for e, q in zip(inside, curved) if not q], part_block.conditions)
        found = iter(b.operators(part_block, c[place]) if part_block.interior else ())
        raw = [e if q else next(found, None) for e, q in zip(inside, curved)]
        if len(raw) != len(own) or any(r is None for r in raw):
            return None
        tick()
        local = spread(p, b, orthonormal(p, b), own)
        full = np.zeros((a.n, local.shape[1]))
        full[place] = local
        columns.append(full)
        local_of.append(slice(sum(c.shape[1] for c in columns[:-1]), sum(c.shape[1] for c in columns)))
        raw_of.append((p, b, place, own, raw))
        owner_of.append(owner)
        volumes.append(volume(p))
    given_ones = [e for e in block.conditions if excess(e, half) < 0]
    if any(vanishes_inside(s, e) or not block.is_linear(e) for e in given_ones):
        return None
    if any(_continues(p, e, given_ones) for p, *_ in parts for e in given_ones if any(e is q for q in p.conditions)):
        return None
    basis = np.hstack(columns)
    none = Laurent(s, 0) if not s.parts else None
    if none is None:
        from .polynomial import _JointLaurent

        none = _JointLaurent(s, 0)

    essential, natural, known, times, noise = [], [], a.from_powers(c), Product(basis), 0.0
    # A stress that is not linear in the unknowns contains products of more than two of them.
    for piece in _boundary(s, a.degree, 0 if block.linear else 2 * a.degree):
        if not any(piece.eq is e for e in block.conditions):
            continue
        if any(sum(j.orders) >= 2 * half[j.field] for j in piece.eq.jets.values() if j.field in fields):
            return None
        tick()
        main, _, f = _condition_rows(piece, a, none, known, np.zeros(0), normalise=False, fields=block.fields)
        piece.basis = None  # there is no second step that would need the derivatives again
        if excess(piece.eq, half) >= 0:
            some = np.flatnonzero(main.any(axis=0)) if s.parts else slice(None)  # a condition names few of many parts
            natural.append((piece, some, main[:, some], f))
        else:
            main, given = piece.project(main), piece.project(f)
            rows = times(main)
            if s.geometry or s.parts:
                noise = np.hypot(noise, np.finfo(float).eps * np.linalg.norm(Product(np.abs(basis))(np.abs(main))))
            essential.append(fewer(rows, given) if s.geometry or s.parts else (rows, given))

    # Admissible functions: those that satisfy the conditions on the values.
    lift, inside = np.zeros(a.n), None
    if essential:
        rows = np.vstack([main for main, _ in essential])
        given = np.concatenate([f for _, f in essential])
        if s.geometry or s.parts:
            u, sizes, right = svd(rows, full_matrices=True, check_finite=False)
            # On a curved edge the powers of high degree depend on each other, so that some rows vanish but for rounding.
            # Taken for conditions they are wrong ones, and force the solution away from the edge into a spike.
            rank = int((sizes > max(1e-9 * sizes[0], noise)).sum())
            lift = basis @ (right[:rank].T @ (u[:, :rank].T @ given / sizes[:rank]))
            inside = right[rank:].T
            space = basis @ inside
        else:
            space, lift = _eliminate(rows @ basis.T, given, a.exps @ s.cost, basis)
    else:
        space = basis
    if space.shape[1] == 0:
        raise DegreeTooLow

    # A condition couples a few unknowns only. In joined parts the matrices are therefore made for the functions of the
    # parts, where they are small blocks, and `inside` turns their sum into that for the admissible functions.
    functions, inside = (basis, inside) if s.parts else (space, None)
    times = Product(functions)
    size = functions.shape[1]
    shares = []
    for (p, b, place, own, raw), owner, whole, mine in zip(raw_of, owner_of, volumes, local_of):
        here = mine if s.parts else slice(0, size)
        tests = functions[place, here]
        drawn = [(f, raw[owner[f]]) for f in own if not isinstance(raw[owner[f]], tuple)]
        means = iter(_means_at_points(p, b, drawn, block, tests, known[place], lift[place]) if drawn else ())
        for f in own:
            index = np.arange(size)[here]
            if not isinstance(raw[owner[f]], tuple):
                found = -whole * next(means)
                shares.append(_Share(index, index, found[:, :-1], found[:, -1]))
                continue
            powers, matrix, value = raw[owner[f]]
            joint = np.column_stack([matrix @ tests if s.parts else times(matrix), value + matrix @ lift[place]])
            found = -whole * mean_product(p, b, f, tests, joint, powers)
            shares.append(_Share(index, index, found[:, :-1], found[:, -1]))
    # Work of every flux condition on every unknown that lives on its face.
    groups: dict[tuple, list[_Share]] = {}
    axes = {f: s.space.field_axes(f) for f in fields}
    from .jets import Jet

    for piece, some, main, f in natural:
        here = s.model.geometries[piece.eq.spec.manifold_ref.geometry_name].name if piece.eq.spec.manifold_ref else None
        flux, given = times(main, some), main @ lift[some] - f
        right = np.flatnonzero(flux.any(axis=0))
        for name in fields:
            if s.parts and s.model.fields[name].geometry != here:
                continue
            for across in range(half[name]):
                plain = Jet(name, (0,) * len(axes[name]), axes[name])
                value = times(_across(s, a, piece, plain) if across else a.jet_matrix(plain, piece.x))
                left = np.flatnonzero(value.any(axis=0))
                if not len(left):
                    continue
                value = (value[:, left] * piece.w[:, None]).T
                share = _Share(left, right, value @ flux[:, right], value @ given)
                groups.setdefault((id(piece.eq), name, across), []).append(share)
    for name in fields:
        if half[name] == 2 and len(axes[name]) == 2:
            for key, at in enumerate(_free_corners(s, name, [piece for piece, *_ in natural])):
                value = times(a.jet_matrix(Jet(name, (0, 0), axes[name]), at))
                # Where the edges hold the corner, only rounding is left of the values. No other work may be there to compare
                # it with, and factors found from rounding would add a large false load.
                moved = np.abs(value if inside is None else value @ inside)[0]
                typical = 1.0 if s.geometry or s.parts else np.linalg.norm(functions, axis=0)  # root mean square
                if np.max(moved / typical, initial=0.0) < 1e-6:
                    continue
                left = np.flatnonzero(value.any(axis=0))
                for orders in ((1, 1), (2, 0), (0, 2)) if len(left) else ():
                    rows = a.jet_matrix(Jet(name, orders, axes[name]), at)
                    twist = times(rows)
                    right = np.flatnonzero(twist.any(axis=0))
                    share = _Share(left, right, value[:, left].T @ twist[:, right], value[:, left].T @ (rows @ lift))
                    groups[key, name, orders] = [share]
    works = list(groups.values())
    shares = [[m] for m in shares]
    weights, factors = np.ones(len(shares)), np.zeros(len(works))
    if works:
        # The factors that make the energy symmetric.
        rng = np.random.default_rng(3)
        admissible = np.eye(size) if inside is None else inside
        rough = np.zeros(size)
        for part in chain(*shares, *works):
            both, i, j = np.intersect1d(part.left, part.right, return_indices=True)
            rough[both] += np.abs(part.matrix[i, j])
        rough = rough if inside is None else inside.T**2 @ rough
        probe = rng.standard_normal((len(rough), min(len(rough), 60))) / np.sqrt(np.maximum(rough, 1e-12 * rough.max()))[:, None]
        probe = admissible @ probe
        upper = np.triu_indices(probe.shape[1], 1)
        tried = lambda group: sum(probe[m.left].T @ m.matrix @ probe[m.right] for m in group)  # noqa: E731
        skew = lambda t: (t - t.T)[upper]  # noqa: E731
        of_shares, of_works = [tried(g) for g in shares], [tried(g) for g in works]
        table = np.column_stack([skew(w) for w in of_works])
        scale = np.linalg.norm(table, axis=0)
        used = scale > 1e-13 * max(np.linalg.norm(w) for w in of_works)

        def fitting(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """Factors of the conditions for those of the equations, and what stays unsymmetric."""
            whole = skew(sum(c * m for c, m in zip(weights, of_shares)))
            factors, left = np.zeros(len(works)), -whole
            for _ in range(3):  # the later rounds remove what rounding left of the first
                factors[used] += sla.lstsq(table[:, used] / scale[used], left, cond=1e-10)[0] / scale[used]
                left = -whole - table @ factors
            return factors, left

        factors, left = fitting(weights)
        if len(shares) > 1 and np.linalg.norm(left) > 1e-5 * np.linalg.norm(sum(of_shares)[upper]):
            # The equations need factors as well, such as conductivities by which the user divided those of a part, or
            # -1 for one of two unknowns that stand for the real and the imaginary part of a wave.
            all_ = np.column_stack([*(skew(m) for m in of_shares), table[:, used]])
            size_of = np.append([np.linalg.norm(m[upper]) for m in of_shares], scale[used])
            _, values, right = svd(all_ / size_of, full_matrices=False)
            free = right[values < max(1e-7 * values[0], 3 * values[-1])]
            wanted = np.append(size_of[: len(shares)], np.zeros(used.sum()))
            found = free.T @ (free @ wanted) / size_of
            if len(free) and np.abs(found[: len(shares)]).min() < 0.1:  # not all of them can be positive
                first = np.argmax(np.linalg.norm(free[:, : len(shares)], axis=0))
                signs = np.where(free.T @ free[:, first] < 0, -1.0, 1.0)
                found = free.T @ (free @ (signs * wanted)) / size_of
            weights = found[: len(shares)]
            if np.abs(weights).min() < 1e-8 * np.abs(weights).max():
                return None  # an energy must contain every equation
            factors, _ = fitting(weights)
    stiff, load = np.zeros((size, size)), np.zeros(size)
    for factor, group in chain(zip(weights, shares), zip(factors, works)):
        for m in group:
            stiff[np.ix_(m.left, m.right)] += factor * m.matrix
            load[m.left] -= factor * m.load
    if inside is not None:
        stiff, load = inside.T @ (stiff @ inside), inside.T @ load
    if np.linalg.norm(stiff - stiff.T) > 1e-5 * np.linalg.norm(stiff):
        return None
    given = a.to_powers if as_powers else np.asarray
    return given(space), given(lift), 0.5 * (stiff + stiff.T), load
