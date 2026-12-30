"""Quantities computed from a solution: integrals over faces and parts, smallest and largest values."""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import sympy as sp

from .jets import Jet, JetSpace, NotApplicable
from .lambdas import lambdify
from .polynomial import _boundary, _Equation, _outside, solve_polynomial
from .problem import _classify
from .results import PolynomialResult, projected, rate, relative_change

_FINER = ContextVar("finer", default=8)  # further points per short piece of an integral next to a corner; 0 for a comparison
_ORDERS: ContextVar[list[int] | None] = ContextVar("orders", default=None)  # derivatives in the expressions that were read


def _note_orders(jets) -> None:
    if (seen := _ORDERS.get()) is not None:
        seen += [sum(j.orders) for _, j in jets]


def _fits(solution) -> list:
    """The polynomials of the solution: one set, or one for every stretch of time."""
    if not isinstance(solution.raw, PolynomialResult) and solution.model.domains:  # an exact series was found instead
        solution.raw = solve_polynomial(solution.model)
    raw = solution.raw
    fits = getattr(raw, "chain", None) or [f for f in (getattr(raw, "fit", None),) if f is not None]
    if not fits or solution.model.metadata.get("reader") is None:
        raise NotApplicable("Integrals and ranges are not available for this solution.")
    return fits


def _pieces(solution, text: str, sharp: bool = False):
    """What `_prepare` returns for every stretch that the expression touches."""
    fits, out = _fits(solution), []
    for k, fit in enumerate(fits):
        found = _prepare(solution, fit, text, sharp)
        if len(fits) > 1:
            s, fixed = fit.ansatz.s, found[1].row.fixed
            time = solution.raw.problem.time
            i = s.names.index(time)
            if any(not s.lo[i] <= float(v) <= s.hi[i] or float(v) == s.hi[i] and k + 1 < len(fits) for v in fixed.get(time, [])):
                continue
        out.append(found)
    return out


def _prepare(solution, fit, text: str, sharp: bool = False):
    """The expression as an equation of the part to which it belongs, and points with weights where it is wanted.

    With `sharp` the weights also suit an expression that is infinite in corners.
    """
    spec = solution.model.metadata["reader"](text)
    used, factor = _coordinates(solution, spec)
    shared = getattr(solution.raw, "shared", None)
    if shared:
        spec = shared.equation(spec)
    whole = fit.ansatz.s
    row = _row(whole.space, spec)
    home = whole
    if whole.parts:
        fields = {j.field for _, j in whole.space.jets_in(row.expr)}
        name = spec.manifold_ref.geometry_name if spec.manifold_ref else None
        home = next((p for p in whole.parts if (p.gdecl.name == name if name else fields <= set(p.fields))), None)
        if home is None:
            raise NotApplicable(f"{text!r} mixes unknowns of different parts.")
        row = _row(home.space, spec)
    if spec.manifold_ref is None:  # without a face the quantity belongs to all places on which it depends
        here = {shared.new_name(n) for n in used} if shared else used
        row.free = frozenset(here) - set(row.fixed)
        if shared and len(here) < len(used):
            raise NotApplicable(f"{text!r} depends on {', '.join(sorted(used))}, which the solution treats one at a time.")
    eq = _Equation(home, row)
    shared = ("geometry", "names", "clock", "lo", "hi", "centre", "half", "holes", "layers", "onset", "corners", "outline")
    place = SimpleNamespace(**{k: getattr(home, k) for k in shared})
    place.parts, place.conditions, place.poles, place.moment = [], [eq], home.poles, home.moment
    place._holds_on, place.sharp, place.finer = home._holds_on, sharp, _FINER.get()
    place.edges = fit.ansatz.s.edges
    pieces = _boundary(place, max(fit.ansatz.degree, 20) - (0 if place.finer else 4))
    system = solution.model.metadata.get("system")
    for b in pieces:
        b.w = b.w * factor
        if system and spec.manifold_ref is None and set(system.names) & {*used, *row.fixed}:  # true lengths, areas, volumes
            fixed = set(system.names) & set(row.fixed)
            b.w = b.w * system.element(fixed)({n: b.x[:, k] for k, n in enumerate(home.names)})
    return fit, eq, pieces


def _row(space: JetSpace, spec):
    """The expression with its place, also if it contains no unknown, such as the length at(x = 0): 1."""
    row, names = _classify(space, spec), {x: n for n, x in space.axes.items()}
    _note_orders(space.jets_in(row.expr))
    for part in spec.residual.atoms(sp.Subs):
        for x, value in zip(part.variables, part.point):
            if names.get(x) not in (None, *row.free, *row.fixed):
                row.fixed[names[x]] = [value]
    return row


def _coordinates(solution, spec) -> tuple[set[str], float]:
    """The coordinates over which an expression varies, and the ratio of their lengths to those in the solution."""
    model = solution.model
    row = _row(JetSpace(model), spec)
    used = set(row.free) or set(model.domains) - set(row.fixed)
    for g in model.geometries.values():
        if used & set(g.coord_names):
            used |= set(g.coord_names) - set(row.fixed)
    if (system := model.metadata.get("system")) and used & set(system.names):  # over the whole domain in space
        used |= set(system.names) - system.hidden - set(row.fixed)
    shared = getattr(solution.raw, "shared", None)
    lines = shared.lines if shared else {}
    return used, float(np.prod([float(lines[n][1]) for n in used if n in lines]))


def _values(fit, eq: _Equation, x: np.ndarray, normals: np.ndarray) -> np.ndarray:
    out = np.empty(len(x))
    for start in range(0, len(x), 3000):
        part = slice(start, start + 3000)
        jets = []
        for jet in eq.jets.values():
            value = fit.ansatz.jet_matrix(jet, x[part]) @ fit.c
            jets.append(value + fit.extra.matrix(jet, x[part]) @ fit.q if fit.extra.n else value)
        out[part] = eq.at(x[part], normals[part], jets)[0]
    return out


def evaluate(solution, text: str, coordinates: Mapping[str, np.ndarray]) -> np.ndarray:
    """Values of an expression, which may contain derivatives and values at fixed places, at many points."""
    model = solution.model
    system = model.metadata.get("system")
    if system and set(system.cartesian) <= set(coordinates) and not set(system.cartesian) <= set(model.domains):
        arrays = dict(zip(coordinates, np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in coordinates.values()))))
        found = system.from_cartesian({n: arrays[n] for n in system.cartesian})
        shape = next(iter(arrays.values())).shape
        coordinates = {n: v for n, v in arrays.items() if n not in system.cartesian}
        coordinates |= {n: v.reshape(shape) for n, v in found.items() if n not in system.hidden}
    if model.metadata.get("reader") is None:
        raise NotApplicable("Expressions can be evaluated for models that were read from text.")
    if unknown := sorted(set(coordinates) - set(model.domains)):
        raise ValueError(f"Unknown coordinates {unknown}; the model has {list(model.domains)}.")
    spec, space = model.metadata["reader"](text), JetSpace(model)
    if spec.manifold_ref is not None:
        raise NotApplicable("Values are given at points, not on faces; use `integral` or `extremes` for on(...).")
    expr = space.lower(spec.residual)
    jets, axes = space.jets_in(expr), space.axes
    _note_orders(jets)
    needed = {n for n, x in axes.items() if x in expr.free_symbols or any(x in j.point for _, j in jets)}
    if missing := sorted(needed - set(coordinates)):
        raise ValueError(f"{text!r} also needs {', '.join(missing)}.")
    arrays = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in coordinates.values())) if coordinates else []
    shape = arrays[0].shape if arrays else ()
    points = {n: _into(model.domains[n], a.ravel()) for n, a in zip(coordinates, arrays)}
    size = arrays[0].size if arrays else 1
    values = []
    for _, jet in jets:
        args = model.fields[jet.field].domain_args
        place = {a: points[a] if p == axes[a] else np.full(size, float(p)) for a, p in zip(args, jet.point)}
        values.append(_jet_values(solution, jet.field, dict(zip(args, jet.orders)), place, size))
    given = [n for n in axes if n in points]
    f = lambdify([*(axes[n] for n in given), *(s for s, _ in jets)], expr, modules=["numpy", "scipy"])
    with np.errstate(all="ignore"):
        out = np.asarray(f(*(points[n] for n in given), *values))
    return np.broadcast_to(out, (size,)).reshape(shape).copy()


def _into(domain, values: np.ndarray) -> np.ndarray:
    """Points that rounding has put just outside the domain, moved to its edge."""
    slack = 1e-9 * (domain.end - domain.start)
    if np.any(values < domain.start - slack) or np.any(values > domain.end + slack):
        raise ValueError(f"{domain.name} must lie in [{domain.start:g}, {domain.end:g}]; a solution must not be extrapolated.")
    return np.clip(values, domain.start, domain.end)


def _jet_values(solution, field: str, orders: dict[str, int], place: dict[str, np.ndarray], size: int) -> np.ndarray:
    """A derivative of one unknown at points of its own coordinates."""
    model, raw = solution.model, solution.raw
    if not isinstance(raw, PolynomialResult):
        expr = solution.expressions[field]
        for name, order in orders.items():
            expr = expr.diff(model.domains[name].symbol, order) if order else expr
        f = lambdify([model.domains[n].symbol for n in place], expr, modules=["numpy", "scipy"])
        with np.errstate(all="ignore"):
            return np.broadcast_to(np.asarray(f(*place.values())), (size,))
    if raw.eigenvalues:
        raise NotApplicable("Derivatives of modes are not available yet.")
    if not raw.pieces and raw.fit is None and not raw.chain:  # numbers only
        return np.broadcast_to(raw.evaluate({})[field], (size,))
    factor, home = 1.0, {}
    for name, values in place.items():
        if raw.shared and name in raw.shared.lines:
            new, slope, shift = raw.shared.lines[name]
            factor /= float(slope) ** orders[name]
            home[new] = (values - float(shift)) / float(slope), orders[name]
        else:
            home[name] = values, orders[name]
    if raw.pieces:
        t, order = home.get(raw.problem.time, (np.zeros(size), 0))
        starts = np.array([p[0] for p in raw.pieces])

        def on(k: int, here: np.ndarray) -> np.ndarray:
            c = np.polynomial.polynomial.polyder(raw.pieces[k][2][field], order)
            return np.polynomial.polynomial.polyval(t[here] - starts[k], c)
    else:
        fits = raw.chain or [raw.fit]
        s = fits[0].ansatz.s
        t = np.zeros(size)
        starts = np.zeros(1)
        if len(fits) > 1:
            i = s.names.index(raw.problem.time)
            starts = np.array([f.ansatz.s.lo[i] for f in fits])
            t = home[raw.problem.time][0] if raw.problem.time in home else np.full(size, starts[0])

        def on(k: int, here: np.ndarray) -> np.ndarray:
            s = fits[k].ansatz.s
            args = s.model.fields[field].domain_args
            centre = [np.mean([s.model.domains[n].start, s.model.domains[n].end]) for n in s.names]  # where nothing depends on it
            x = np.column_stack([home[n][0][here] if n in home else np.full(int(here.sum()), c) for n, c in zip(s.names, centre)])
            out = fits[k].derivative(Jet(field, tuple(home[n][1] for n in args), s.space.field_axes(field)), x)
            for p in s.parts or [s]:
                if p.geometry and p.clock is None and field in p.fields:
                    out[_outside(p, x)] = np.nan
            return out

    which = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(starts) - 1)
    out = np.empty(size)
    for k in np.unique(which):
        out[which == k] = on(k, which == k)
    return factor * out


def _in_time(solution, text: str):
    """For ODEs and DAEs: the expression as a function on each expansion, `[(start, length, f)]`; None for PDEs."""
    if len(solution.model.domains) != 1 or solution.model.metadata.get("reader") is None:
        return None
    if not isinstance(solution.raw, PolynomialResult):
        solution.raw = solve_polynomial(solution.model)
    raw = solution.raw
    if not raw.pieces:
        return None
    space = raw.problem.space
    expr = _classify(space, solution.model.metadata["reader"](text)).expr
    axis = raw.problem.time_symbol
    jets = space.jets_in(expr)
    f = lambdify([axis, *(s for s, _ in jets)], expr, modules=["numpy", "scipy"])

    def value(jet, t: np.ndarray, piece) -> np.ndarray:
        if jet.point[0] != axis:  # a value at a fixed time
            when = float(jet.point[0])
            piece = next((p for p in reversed(raw.pieces) if p[0] <= when), raw.pieces[0])
            t = np.full_like(t, when)
        c = np.polynomial.polynomial.polyder(piece[2][jet.field], raw.problem.time_order(jet))
        return np.polynomial.polynomial.polyval(t - piece[0], c)

    def on(piece):
        return lambda t: np.broadcast_to(np.asarray(f(t, *(value(j, t, piece) for _, j in jets)), dtype=float), t.shape)

    return [(piece[0], piece[1], on(piece)) for piece in raw.pieces]


def _integral_in_time(pieces) -> float:
    """Every expansion is halved until two Gauss formulas agree, as an `if` or a root may hide in the expression."""
    nodes = [np.polynomial.legendre.leggauss(n) for n in (24, 32)]

    def part(f, a: float, b: float, depth: int = 0) -> float:
        low, high = (0.5 * (b - a) * float(w @ f(0.5 * (a + b) + 0.5 * (b - a) * x)) for x, w in nodes)
        if abs(high - low) <= 1e-13 * max(abs(high), 1e-300) or depth == 30 or abs(high - low) <= 1e-15 * size:
            return high
        return part(f, a, 0.5 * (a + b), depth + 1) + part(f, 0.5 * (a + b), b, depth + 1)

    x, w = nodes[0]
    size = sum(0.5 * h * float(w @ np.abs(f(t + 0.5 * h * (x + 1)))) for t, h, f in pieces)
    return sum(part(f, t, t + h) for t, h, f in pieces)


def _extremes_in_time(pieces, axis: str) -> tuple[tuple[float, dict[str, float]], tuple[float, dict[str, float]]]:
    from scipy.optimize import minimize_scalar

    grids = [t + h * np.linspace(0, 1, 65) for t, h, _ in pieces]
    values = [f(x) for x, (_, _, f) in zip(grids, pieces)]
    spread = max(float(np.nanmax(v)) for v in values) - min(float(np.nanmin(v)) for v in values)
    out = []
    for sign in (1.0, -1.0):
        k = min(range(len(pieces)), key=lambda i: float(np.nanmin(sign * values[i])))
        best = int(np.nanargmin(sign * values[k]))
        x, value = grids[k], float(values[k][best])
        at = float(x[best])
        f = pieces[k][2]
        lo, hi = float(x[max(best - 1, 0)]), float(x[min(best + 1, len(x) - 1)])

        def cost(z: float, f=f, sign: float = sign) -> float:
            return sign * float(f(np.array([z]))[0])

        found = minimize_scalar(cost, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
        if found.fun < sign * value - 1e-12 * spread:
            value, at = sign * float(found.fun), float(found.x)
        out.append((value, {axis: at}))
    return out[0], out[1]


def _pace(results: list[PolynomialResult], fine: list[float]) -> tuple[float, float]:
    """How fast the unknowns settle: their last change as a share of the one before, and the power of the degree."""
    if any(r.fit is None or r.fit.ansatz.s is not results[0].fit.ansatz.s for r in results):
        return 0.25, 0.0
    values, same = [r.fit.at_probes() for r in results][::-1], results[0].fit.ansatz.s.same
    changes = [relative_change(a, b, same) for a, b in zip(values, values[1:])]
    last, previous = max(changes[-1].values()), max(changes[-2].values())
    rates = [rate(fine, [c[n] for c in changes]) for n in changes[-1] if changes[-1][n] > 1e-12]
    return min(1.0, last / previous) if previous > 0 else 1.0, min((r or 0.0 for r in rates), default=0.0)


def error_of(solution, quantity) -> float | None:
    """The estimated error of whatever the function `quantity` computes from a solution, in its own unit.

    A stress or a flux contains derivatives, which are less accurate than the unknowns, and an integral may be more
    accurate. The quantity is therefore taken from the results of lower degree as well, and what all higher degrees would still
    add is projected in the same way as for the unknowns. None if there is no other result to compare with.
    """
    found = errors_of(solution, quantity, each=False)
    return None if found is None else float(found)


def errors_of(solution, quantity, each: bool = True) -> np.ndarray | None:
    """The same for every number of `quantity` by itself, or for all of them together."""
    if not isinstance(solution.raw, PolynomialResult):
        return None
    results = [solution.raw, *solution.raw.earlier]
    if len(results) < 2:
        return None
    orders = _ORDERS.set([])
    try:
        values = [np.asarray(quantity(replace(solution, raw=r)), dtype=float) for r in results][::-1]
        order = max(_ORDERS.get(), default=1)
    finally:
        _ORDERS.reset(orders)
    size = float(np.nanmax(np.abs(values[-1]), initial=0.0)) or 1.0
    differ = lambda a, b: gap if (gap := np.nan_to_num(np.abs(b - a)) / size).ndim and each else np.max(gap, initial=0.0)  # noqa: E731
    changes = [dict(np.ndenumerate(differ(a, b))) for a, b in zip(values, values[1:])]
    fine = [r.size for r in results][::-1]
    pace, least = _pace(results, fine) if len(changes) > 1 else (1.0, 0.0)
    # Markov's inequality: the derivative of a polynomial is at most n^2 times as large as the polynomial, so every
    # derivative costs at most two powers of the degree.
    found = projected(fine, changes, least - 2 * max(order, 1))
    if len(changes) > 1:
        # One number can agree with the last one by chance. It is not taken to settle faster than the unknowns do.
        earlier = projected(fine[:-1], changes[:-1])
        found = {k: max(v, pace * earlier[k]) for k, v in found.items()}
    out = np.array(list(found.values())).reshape(np.shape(differ(values[-1], values[-1])))
    if solution.raw.fit is not None and any(getattr(solution.raw.fit.ansatz.s, k) for k in ("corners", "holes", "edges")):
        # All degrees share the error of the integral itself, next to corners, edges and holes; fewer points show it.
        usual = _FINER.set(0)
        try:
            out = np.maximum(out, differ(np.asarray(quantity(solution), dtype=float), values[-1]))
        finally:
            _FINER.reset(usual)
    return size * np.maximum(out, solution.raw.estimated_error)  # nor is it taken to be more accurate than the unknowns


def integral(solution, text: str) -> float:
    """Integral of an expression, such as "on(Plate.hole): pder(T, n)" or "0.5*(u^2 + v^2)"."""
    if pieces := _in_time(solution, text):
        system, (axis,) = solution.model.metadata.get("system"), solution.model.domains
        if system and axis in system.names:  # a radius, for example, on which everything depends
            size = system.element(set())
            pieces = [(a, h, lambda t, f=f: f(t) * size({axis: np.ravel(t)}).reshape(np.shape(t))) for a, h, f in pieces]
        return _integral_in_time(pieces)
    return float(sum(b.w @ _values(fit, eq, b.x, b.normals) for fit, eq, pieces in _pieces(solution, text, True) for b in pieces))


def extremes(solution, text: str) -> tuple[tuple[float, dict[str, float]], tuple[float, dict[str, float]]]:
    """Smallest and largest value of an expression, each with its place."""
    if pieces := _in_time(solution, text):
        return _extremes_in_time(pieces, next(iter(solution.model.domains)))
    found = [_extremes(*piece) for piece in _pieces(solution, text)]
    ends = min((low for low, _ in found), key=lambda e: e[0]), max((high for _, high in found), key=lambda e: e[0])
    spec = solution.model.metadata["reader"](text)
    row = _row(JetSpace(solution.model), spec)
    used = _coordinates(solution, spec)[0] | set(row.fixed)
    if spec.manifold_ref is not None:
        used |= set(solution.model.geometries[spec.manifold_ref.geometry_name].coord_names)
    if solution.raw.shared:
        return tuple((v, solution.raw.shared.place(at, used)) for v, at in ends)
    return tuple((v, {n: x for n, x in at.items() if n in used}) for v, at in ends)


def _curves(s, eq: _Equation) -> list[tuple]:
    """The edge on which an expression is wanted, or the outline of a flat face, with its ends.

    Each is a function that gives places and normals for the parameter of the curve and the coordinates that are no
    lengths, with the ranges of these numbers.
    """
    if not s.geometry or s.clock is not None:
        return []
    ks = [s.names.index(c) for c in s.geometry.coord_names]
    free = [k for k, n in enumerate(s.names) if n in eq.row.free and k not in ks]
    out = []
    for face in s.geometry.resolve_selector(eq.spec.manifold_ref.selector):
        for line in [face] if len(face.param_ranges) == 1 else face.outline:

            def curve(p: np.ndarray, face=face, line=line) -> tuple[np.ndarray, np.ndarray]:
                found, normal = line.evaluate(p[:, :1])
                if line is not face:
                    found, normal = face.evaluate(found)
                x = np.tile(s.centre, (len(p), 1))
                x[:, ks], x[:, free] = found, p[:, 1:]
                for name, values in eq.row.fixed.items():
                    x[:, s.names.index(name)] = float(values[0])
                return x, np.pad(normal, ((0, 0), (0, 3 - normal.shape[1])))

            out.append((curve, [line.param_ranges[0], *((s.lo[k], s.hi[k]) for k in free)]))
    return out


def _extremes(fit, eq: _Equation, pieces: list) -> tuple[tuple[float, dict[str, float]], tuple[float, dict[str, float]]]:
    from scipy.optimize import minimize

    s = fit.ansatz.s
    surface = eq.spec.manifold_ref is not None
    home = next(
        (p for p in s.parts if surface and p.gdecl is not None and p.gdecl.name == eq.spec.manifold_ref.geometry_name),
        next((p for p in s.parts if any(e in p.fields for e in {j.field for j in eq.jets.values()})), s),
    )
    x, normals = np.vstack([b.x for b in pieces]), np.vstack([b.normals for b in pieces])
    if not surface:  # the outline as well, where extremes often are
        from .polynomial import _patch_quadrature

        ks = [s.names.index(c) for c in home.geometry.coord_names] if home.geometry and home.clock is None else []
        if len(ks) == len(s.names):
            for patch in home.geometry.patches:
                more = _patch_quadrature(home.geometry, patch, 40)[0]
                x, normals = np.vstack([x, more]), np.vstack([normals, np.zeros((len(more), 3))])
        elif not ks:
            corners = np.array(np.meshgrid(*([a, 0.5 * (a + b), b] for a, b in zip(s.lo, s.hi)))).reshape(len(s.names), -1).T
            x, normals = np.vstack([x, corners]), np.vstack([normals, np.zeros((len(corners), 3))])
    values = _values(fit, eq, x, normals)
    spread = float(np.nanmax(values) - np.nanmin(values))
    curves = _curves(home, eq) if surface else []
    out = []
    for sign in (1.0, -1.0):
        best = int(np.nanargmin(sign * values))
        value, at = float(values[best]), x[best]
        for curve, bounds in curves:

            def along(p: np.ndarray, sign: float = sign, curve=curve) -> np.ndarray:
                found = sign * _values(fit, eq, *curve(p))
                return np.where(np.isfinite(found), found, np.inf)

            lo, hi = np.array(bounds, dtype=float).T
            grid = np.meshgrid(*(np.linspace(a, b, 9 if k else 65) for k, (a, b) in enumerate(bounds)), indexing="ij")
            p = np.column_stack([g.ravel() for g in grid])
            first = along(p)
            start, step = p[int(first.argmin())], (hi - lo) / 64
            simplex = np.vstack([start, start + np.diag(np.where(start + step < hi, step, -step))])
            found = minimize(
                lambda z, along=along, lo=lo, hi=hi: float(along(np.clip(z, lo, hi)[None])[0]),
                start,
                method="Nelder-Mead",
                options={"initial_simplex": simplex, "xatol": 1e-9, "fatol": 1e-13},
            )
            # Of two equal values the one on the lattice counts, as the ends of the curve belong to it.
            least, z = (found.fun, np.clip(found.x, lo, hi)) if found.fun < first.min() - 1e-11 * spread else (first.min(), start)
            if least < sign * value - 1e-11 * spread:
                value, at = sign * float(least), curve(z[None])[0][0]
        if not surface:

            def cost(z: np.ndarray, sign: float = sign) -> float:
                if np.any(z < home.lo) or np.any(z > home.hi):
                    return np.inf
                if home.geometry:
                    ks = [s.names.index(c) for c in home.geometry.coord_names]
                    if not home.geometry.contains_points(z[None, ks], tol=0.0)[0]:
                        return np.inf
                return sign * float(_values(fit, eq, z[None, :], np.zeros((1, 3)))[0])

            step = 0.02 * home.half
            simplex = np.vstack([at, at + np.diag(np.where(at + step < home.hi, step, -step))])
            found = minimize(cost, at, method="Nelder-Mead", options={"initial_simplex": simplex, "xatol": 1e-9, "fatol": 1e-13})
            if found.fun < sign * value - 1e-11 * spread:  # rounding must not move an extreme away from its place
                value, at = sign * float(found.fun), found.x
        place = dict(zip(s.names, map(float, at)))
        out.append((value, place | {n: float(v[0]) for n, v in eq.row.fixed.items() if len(v) == 1}))
    return out[0], out[1]
