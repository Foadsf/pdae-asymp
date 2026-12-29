"""The kernel for computers without a compiler: written by tools/kernel_to_python.py from _kernel.c, never by hand.

Source: 746c05e5ba1ee65d925aa37694fdec9b1720bf809c38ad7b73fa857635b046d8
"""
# fmt: off
# ruff: noqa

import math

from ._fallback import (  # eval0, evalk and series stand there as well
    _acos, _acosh, _asin, _at, _atanh, _ceil, _clear, _copy, _cos, _cosh, _div, _exp, _floor, _fmax, _fmin, _grow, _int, _log,
    _log10, _more, _moved, _number, _pow, _room, _sin, _sinh, _sqrt, _step, _tan, eval0, evalk,
    series,
)


class Curve:
    __slots__ = ('n', 'extrapolation', 'constant', 'start', 'shift', 'period', 'breaks', 'coeffs', 'n_breaks',)

    def __init__(self):
        self.n = 0
        self.extrapolation = 0
        self.constant = 0
        self.start = 0.0
        self.shift = 0.0
        self.period = 0.0
        self.breaks = None
        self.coeffs = None
        self.n_breaks = 0


class Factor:
    __slots__ = ('n', 'ready', 'row_of', 'col_of', 'start', 'diag', 'col', 'val', 'where', 'work', 'dense', 'rank', 'dense_row', 'dense_col',)

    def __init__(self):
        self.n = 0
        self.ready = 0
        self.row_of = None
        self.col_of = None
        self.start = None
        self.diag = None
        self.col = None
        self.val = None
        self.where = None
        self.work = None
        self.dense = None
        self.rank = 0
        self.dense_row = None
        self.dense_col = None


class Block:
    __slots__ = ('n', 'nnz', 'is_linear', 'unknown', 'residual', 'row', 'col', 'entry', 'n0', 'nj', 'nk', 'nd', 'ops0', 'opsj', 'opsk', 'opsd', 'nominal', 'f', 'du', 'keep', 'good', 'last', 'wide', 'sweep', 'lu',)

    def __init__(self):
        self.n = 0
        self.nnz = 0
        self.is_linear = 0
        self.unknown = None
        self.residual = None
        self.row = None
        self.col = None
        self.entry = None
        self.n0 = 0
        self.nj = 0
        self.nk = 0
        self.nd = 0
        self.ops0 = None
        self.opsj = None
        self.opsk = None
        self.opsd = None
        self.nominal = None
        self.f = None
        self.du = None
        self.keep = None
        self.good = None
        self.last = None
        self.wide = None
        self.sweep = 0
        self.lu = Factor()


class Constraint:
    __slots__ = ('n', 'm', 'nnz', 'state', 'residual', 'row', 'col', 'entry', 'n0', 'nj', 'ops0', 'opsj', 'weight', 'a', 'f', 'chosen', 'swap', 'limit',)

    def __init__(self):
        self.n = 0
        self.m = 0
        self.nnz = 0
        self.state = None
        self.residual = None
        self.row = None
        self.col = None
        self.entry = None
        self.n0 = 0
        self.nj = 0
        self.ops0 = None
        self.opsj = None
        self.weight = None
        self.a = None
        self.f = None
        self.chosen = None
        self.swap = None
        self.limit = 0.0


class Plan:
    __slots__ = ('steps', 'kind', 'arg', 'list0', 'len0', 'listk', 'lenk', 'core', 'tail',)

    def __init__(self):
        self.steps = 0
        self.kind = None
        self.arg = None
        self.list0 = None
        self.len0 = None
        self.listk = None
        self.lenk = None
        self.core = 0
        self.tail = 0


class Loop:
    __slots__ = ('plan', 'n', 'var', 'follows', 'early', 'logical', 'old', 'other', 'keep',)

    def __init__(self):
        self.plan = 0
        self.n = 0
        self.var = None
        self.follows = None
        self.early = 0
        self.logical = None
        self.old = None
        self.other = None
        self.keep = None


class History:
    __slots__ = ('source', 'n', 'room', 'first', 'begin', 'origin', 'coef', 'steady', 'before', 'until', 'once', 'apart',)

    def __init__(self):
        self.source = 0
        self.n = 0
        self.room = 0
        self.first = 0.0
        self.begin = None
        self.origin = None
        self.coef = None
        self.steady = 0
        self.before = 0
        self.until = 0.0
        self.once = 0.0
        self.apart = 0


class Belt:
    __slots__ = ('track', 'inlet', 'outlet', 'far', 'n_place', 'place', 'content', 'out', 'from_where', 'leg', 'load', 'ticket', 'edge',)

    def __init__(self):
        self.track = 0
        self.inlet = 0
        self.outlet = 0
        self.far = 0
        self.n_place = 0
        self.place = None
        self.content = None
        self.out = 0
        self.from_where = 0
        self.leg = 0
        self.load = 0
        self.ticket = 0.0
        self.edge = 0.0


class Link:
    __slots__ = ('sub', 'plan', 'n', 'here', 'there', 'n_fixed', 'fixed', 'n_tests', 'tests', 'n_results', 'results', 'value', 'expected', 'when', 'next', 'beyond', 'order', 'loud',)

    def __init__(self):
        self.sub = None
        self.plan = 0
        self.n = 0
        self.here = None
        self.there = None
        self.n_fixed = 0
        self.fixed = None
        self.n_tests = 0
        self.tests = None
        self.n_results = 0
        self.results = None
        self.value = None
        self.expected = None
        self.when = None
        self.next = None
        self.beyond = 0.0
        self.order = 0
        self.loud = 0


class Model:
    __slots__ = ('slots', 'orders', 'c', 'n_ops', 'op', 'out', 'a', 'b', 'x', 'y', 'n_rel', 'hint', 'mode', 'scale', 'noise', 'quiet', 'rel_op', 'live', 'clock', 'full', 'base', 'unit', 'attempt', 'unsettled', 'loose', 'n_curves', 'curves', 'n_blocks', 'blocks', 'n_constraints', 'lenient', 'tries', 'constraints', 'n_plans', 'plans', 'n_loops', 'loops', 'n_history', 'history', 'n_belts', 'brief', 'belts', 'n_chain', 'chain_x', 'chain_d', 'abs_tol', 'n_watch', 'watch', 'size', 'floor_', 'rest', 'guess', 'left', 'off', 'shown', 'terms', 'term', 'slope_of', 'haze', 'slaved', 'jumps', 'watch_tol', 'coarse', 'last_cut', 'usual', 'loud', 'hazy', 'doubts', 'last_h', 'shrunk', 'first_slope', 'call', 'n_links', 'frozen', 'link_of', 'part_of', 'links', 'failed', 'singular', 'poly', 'cache',)

    def __init__(self):
        self.slots = 0
        self.orders = 0
        self.c = None
        self.n_ops = 0
        self.op = None
        self.out = None
        self.a = None
        self.b = None
        self.x = None
        self.y = None
        self.n_rel = 0
        self.hint = None
        self.mode = None
        self.scale = None
        self.noise = None
        self.quiet = None
        self.rel_op = None
        self.live = 0
        self.clock = 0
        self.full = 0
        self.base = 0.0
        self.unit = 0.0
        self.attempt = 0
        self.unsettled = 0
        self.loose = 0.0
        self.n_curves = 0
        self.curves = []
        self.n_blocks = 0
        self.blocks = []
        self.n_constraints = 0
        self.lenient = 0
        self.tries = 0
        self.constraints = []
        self.n_plans = 0
        self.plans = []
        self.n_loops = 0
        self.loops = []
        self.n_history = 0
        self.history = []
        self.n_belts = 0
        self.brief = 0.0
        self.belts = []
        self.n_chain = 0
        self.chain_x = None
        self.chain_d = None
        self.abs_tol = None
        self.n_watch = 0
        self.watch = None
        self.size = None
        self.floor_ = None
        self.rest = None
        self.guess = None
        self.left = None
        self.off = None
        self.shown = None
        self.terms = None
        self.term = None
        self.slope_of = None
        self.haze = None
        self.slaved = None
        self.jumps = None
        self.watch_tol = 0.0
        self.coarse = 0.0
        self.last_cut = 0.0
        self.usual = 0.0
        self.loud = 0
        self.hazy = 0
        self.doubts = 0
        self.last_h = 0.0
        self.shrunk = 0
        self.first_slope = None
        self.call = None
        self.n_links = 0
        self.frozen = 0
        self.link_of = None
        self.part_of = None
        self.links = []
        self.failed = 0
        self.singular = 0
        self.poly = None
        self.cache = {}


class Row:
    __slots__ = ('n', 'room', 'col', 'val',)

    def __init__(self):
        self.n = 0
        self.room = 0
        self.col = None
        self.val = None


class Stiff:
    __slots__ = ('s', 'top', 'n', 'all', 'free', 'slope', 'state', 'usual', 'seen', 'project', 'full', 'last', 'abs', 'kind', 'value', 'vectors', 'back', 'jac', 'lu', 'pivot', 'have_jac', 'lu_h', 'a', 'coef', 'f', 'r', 'w', 'start', 'before', 'last_coef', 'unit', 'tmp', 'noise', 'shift', 'stuck', 'same', 'wait', 'probe', 'first', 'shortened', 'short_which', 'short_half', 'short_worst', 'last_middle', 'last_half', 'tried', 'taken', 'rounds', 'jacobians',)

    def __init__(self):
        self.s = 0
        self.top = 0
        self.n = 0
        self.all = 0
        self.free = None
        self.slope = None
        self.state = None
        self.usual = None
        self.seen = None
        self.project = None
        self.full = None
        self.last = None
        self.abs = None
        self.kind = None
        self.value = None
        self.vectors = None
        self.back = None
        self.jac = None
        self.lu = None
        self.pivot = None
        self.have_jac = 0
        self.lu_h = 0.0
        self.a = None
        self.coef = None
        self.f = None
        self.r = None
        self.w = None
        self.start = None
        self.before = None
        self.last_coef = None
        self.unit = None
        self.tmp = None
        self.noise = None
        self.shift = None
        self.stuck = 0
        self.same = 0
        self.wait = 0
        self.probe = 0.0
        self.first = 0.0
        self.shortened = 0
        self.short_which = 0
        self.short_half = 0.0
        self.short_worst = 0.0
        self.last_middle = 0.0
        self.last_half = 0.0
        self.tried = 0
        self.taken = 0
        self.rounds = 0
        self.jacobians = 0


def ints(p, n):
    q = _room((n if (n > 0) else 1), 'i')
    if ((n > 0) and q is not None):
        _copy(q, p, n)
    return q


def reals(p, n):
    q = _room((n if (n > 0) else 1), 'd')
    if (((n > 0) and p is not None) and q is not None):
        _copy(q, p, n)
    return q


def pm_new(slots, orders, n_ops, op, out, a, b, x, y, n_rel, quiet, call):
    m = Model()
    if (not m is not None):
        return None
    m.slots = slots
    m.orders = orders
    m.c = _room((slots * orders), 'd')
    m.n_ops = n_ops
    m.op = ints(op, n_ops)
    m.out = ints(out, n_ops)
    m.a = ints(a, n_ops)
    m.b = ints(b, n_ops)
    m.x = ints(x, n_ops)
    m.y = ints(y, n_ops)
    m.n_rel = n_rel
    m.hint = _room((n_rel + 1), 'd')
    m.mode = _room((n_rel + 1), 'd')
    m.scale = _room((n_rel + 1), 'd')
    m.noise = _room((n_rel + 1), 'd')
    m.quiet = ints(quiet, n_rel)
    m.rel_op = _room((n_rel + 1), 'i')
    m.link_of = _room((n_ops + 1), 'i')
    m.part_of = _room((n_ops + 1), 'i')
    m.poly = _room(((4 * orders) + 8), 'd')
    for i in range(n_rel):
        m.rel_op[0][m.rel_op[1] + i] = (-1)
    for i in range(n_ops):
        if (((op[0][op[1] + i] >= 30) and (((((op[0][op[1] + i] <= 35) or (op[0][op[1] + i] == 39)) or (op[0][op[1] + i] == 40)) or (op[0][op[1] + i] == 43)) or (op[0][op[1] + i] == 44))) and (y[0][y[1] + i] >= 0)):
            m.rel_op[0][m.rel_op[1] + y[0][y[1] + i]] = i
    m.call = call
    for i in range(n_ops):
        m.link_of[0][m.link_of[1] + i] = (-1)
    m.failed = (-1)
    m.unit = 1.0
    m.base = m.unit
    m.loose = m.base
    return m


def clear_link(l):
    pass


def freeze(s, on):
    for r in range(s.n_rel):
        s.hint[0][s.hint[1] + r] = (s.mode[0][s.mode[1] + r] if on else math.nan)
    s.live = (not on)


def pm_link(m, number, sub, plan, n, from_, to, n_fixed, fixed, value, n_tests, tests, expected, n_results, results):
    while (number >= m.n_links):
        _grow(m.links, Link)
        m.links[m.n_links].__init__()
        m.n_links += 1
    l = m.links[number]
    clear_link(l)
    n_rel = (sub.n_rel if sub is not None else 0)
    l.sub = sub
    l.plan = plan
    l.n = n
    l.n_fixed = n_fixed
    l.n_tests = n_tests
    l.n_results = n_results
    l.here = ints(from_, n)
    l.there = ints(to, n)
    l.fixed = ints(fixed, n_fixed)
    l.tests = ints(tests, n_tests)
    l.results = ints(results, n_results)
    l.value = reals(value, n_fixed)
    l.expected = reals(expected, n_tests)
    l.when = _room((n_rel + 1), 'd')
    l.next = _room((n_rel + 1), 'd')
    l.order = 0
    l.beyond = 0.0
    if (sub is not None and m.frozen):
        freeze(sub, 1)


def pm_loud(m, number):
    m.links[number].loud = 1


def pm_link_call(m, call, number, part):
    m.link_of[0][m.link_of[1] + call] = number
    m.part_of[0][m.part_of[1] + call] = part


def started(m, l):
    s = l.sub
    if (not s is not None):
        return 0
    for i in range(l.n_fixed):
        if (m.c[0][m.c[1] + ((l.fixed[0][l.fixed[1] + i] * m.orders))] != l.value[0][l.value[1] + i]):
            return 0
    same = (l.order >= 0)
    for i in range(l.n):
        v = m.c[0][m.c[1] + ((l.here[0][l.here[1] + i] * m.orders))]
        x = (s.c[0], s.c[1] + (l.there[0][l.there[1] + i] * s.orders))
        if (not math.isfinite(v)):
            return 0
        if (x[0][x[1]] != v):
            same = 0
        x[0][x[1]] = v
    if same:
        return 1
    l.order = (-1)
    if (not m.frozen):
        freeze(s, 0)
    if pm_values_from(s, l.plan, 0):
        return 0
    if (not m.frozen):
        for i in range(l.n_tests):
            if (s.c[0][s.c[1] + ((l.tests[0][l.tests[1] + i] * s.orders))] != l.expected[0][l.expected[1] + i]):
                return 0
    l.order = 0
    return 1


def call0(m, x, out, guard):
    if ((guard >= 0) and (m.c[0][m.c[1] + ((guard * m.orders))] == 0.0)):
        m.c[0][m.c[1] + ((out * m.orders))] = math.nan
        return
    i = m.link_of[0][m.link_of[1] + x]
    if (i >= 0):
        l = m.links[i]
        if ((m.part_of[0][m.part_of[1] + x] < l.n_results) and started(m, l)):
            m.c[0][m.c[1] + ((out * m.orders))] = l.sub.c[0][l.sub.c[1] + ((l.results[0][l.results[1] + m.part_of[0][m.part_of[1] + x]] * l.sub.orders))]
            return
    m.call(x)


def callk(m, x, out, k):
    i = m.link_of[0][m.link_of[1] + x]
    if ((((i < 0) or (not m.links[i].sub is not None)) or (m.links[i].order < 0)) or (m.part_of[0][m.part_of[1] + x] >= m.links[i].n_results)):
        m.c[0][m.c[1] + ((out * m.orders)) + k] = math.nan
        return
    l = m.links[i]
    s = l.sub
    same = (l.order >= k)
    for j in range(l.n):
        v = m.c[0][m.c[1] + ((l.here[0][l.here[1] + j] * m.orders)) + k]
        a = (s.c[0], s.c[1] + (l.there[0][l.there[1] + j] * s.orders))
        if (a[0][a[1] + k] != v):
            same = 0
        a[0][a[1] + k] = v
    if (not same):
        one_order(s, s.plans[l.plan], k)
        l.order = k
    m.c[0][m.c[1] + ((out * m.orders)) + k] = s.c[0][s.c[1] + (((l.results[0][l.results[1] + m.part_of[0][m.part_of[1] + x]] * s.orders) + k))]


def freeze_links(m, on):
    m.frozen = on
    for i in range(m.n_links):
        if m.links[i].sub is not None:
            freeze(m.links[i].sub, on)


def pm_coefficients(m):
    return m.c


def pm_hint(m):
    return m.hint


def pm_mode(m):
    return m.mode


def pm_scale(m):
    return m.scale


def pm_noise(m):
    return m.noise


def pm_unit(m, unit):
    m.unit = unit


def pm_loosen(m, factor):
    m.base = factor
    m.loose = m.base


def pm_lenient(m, on):
    m.lenient = on


def pm_live(m, live):
    m.live = live


def pm_failed(m):
    return m.failed


def pm_singular(m):
    return m.singular


def pm_curve(m, n, n_breaks, breaks, coeffs, extrapolation, constant, start, shift, period):
    _grow(m.curves, Curve)
    c = m.curves[_step(m, 'n_curves', +1)]
    c.n = n
    c.n_breaks = n_breaks
    c.extrapolation = extrapolation
    c.constant = constant
    c.start = start
    c.shift = shift
    c.period = period
    c.breaks = reals(breaks, n_breaks)
    c.coeffs = reals(coeffs, (4 * n))


def pm_block(m, n, unknown, residual_, nnz, row, col, entry, n0, ops0, nj, opsj, nk, opsk, nd, opsd, is_linear, nominal, sweep):
    _grow(m.blocks, Block)
    b = m.blocks[m.n_blocks]
    b.__init__()
    b.n = n
    b.nnz = nnz
    b.is_linear = is_linear
    b.unknown = ints(unknown, n)
    b.residual = ints(residual_, n)
    b.row = ints(row, nnz)
    b.col = ints(col, nnz)
    b.entry = ints(entry, nnz)
    b.n0 = n0
    b.nj = nj
    b.nk = nk
    b.nd = nd
    b.ops0 = ints(ops0, n0)
    b.opsj = ints(opsj, nj)
    b.opsk = ints(opsk, nk)
    b.opsd = ints(opsd, nd)
    b.nominal = reals(nominal, n)
    b.f = _room(n, 'd')
    b.du = _room(n, 'd')
    b.keep = _room(n, 'd')
    b.good = _room(n, 'd')
    b.last = _room((nnz + 1), 'd')
    b.wide = _room((n * m.orders), 'd')
    b.lu.n = n
    b.sweep = sweep
    return _step(m, 'n_blocks', +1)


def pm_constraint(m, count, n, state, residual_, nnz, row, col, entry, n0, ops0, nj, opsj, weight):
    _grow(m.constraints, Constraint)
    q = m.constraints[m.n_constraints]
    q.__init__()
    q.n = n
    q.m = count
    q.nnz = nnz
    q.state = ints(state, n)
    q.residual = ints(residual_, count)
    q.row = ints(row, nnz)
    q.col = ints(col, nnz)
    q.entry = ints(entry, nnz)
    q.n0 = n0
    q.nj = nj
    q.ops0 = ints(ops0, n0)
    q.opsj = ints(opsj, nj)
    q.weight = reals(weight, n)
    q.a = _room((count * (count + n)), 'd')
    q.f = _room(count, 'd')
    q.swap = _room(((count * n) + 1), 'd')
    q.chosen = None
    q.limit = 0.0
    return _step(m, 'n_constraints', +1)


def pm_choice(m, number, n, chosen):
    q = m.constraints[number]
    q.chosen = (ints(chosen, n) if n else None)
    q.limit = 0.0


def leverage(q):
    n = q.n
    r = q.m
    a = q.swap
    most = 0.0
    _copy(a, (q.a[0], q.a[1] + (r * r)), (r * n))
    for i in range(r):
        c = q.chosen[0][q.chosen[1] + i]
        p = i
        for l in range((i + 1), r):
            if (abs(a[0][a[1] + (((l * n) + c))]) > abs(a[0][a[1] + (((p * n) + c))])):
                p = l
        v = a[0][a[1] + (((p * n) + c))]
        if (not (abs(v) > 1e-14)):
            return math.inf
        for k in range(n):
            t = a[0][a[1] + (((p * n) + k))]
            a[0][a[1] + (((p * n) + k))] = a[0][a[1] + (((i * n) + k))]
            a[0][a[1] + (((i * n) + k))] = _div(t, v)
        for l in range(r):
            f = a[0][a[1] + (((l * n) + c))]
            if ((l == i) or (f == 0.0)):
                continue
            for k in range(n):
                a[0][a[1] + (((l * n) + k))] -= (f * a[0][a[1] + (((i * n) + k))])
    for i in range((r * n)):
        if (abs(a[0][a[1] + i]) > most):
            most = abs(a[0][a[1] + i])
    return most


def worn(m):
    for g in range(m.n_constraints):
        q = m.constraints[g]
        if ((not q.chosen is not None) or (not q.nj)):
            continue
        now = leverage(q)
        if (q.limit == 0.0):
            q.limit = (8.0 * (now if (now > 1.0) else 1.0))
        elif (now > q.limit):
            return 1
    return 0


def pm_history(m, source, steady):
    _grow(m.history, History)
    h = m.history[m.n_history]
    h.__init__()
    h.source = source
    h.steady = steady
    return _step(m, 'n_history', +1)


def pm_history_clear(m):
    for i in range(m.n_history):
        m.history[i].n = 0
        m.history[i].first = m.c[0][m.c[1] + ((m.history[i].source * m.orders))]
        m.history[i].once = m.c[0][m.c[1] + ((m.clock * m.orders))]
        m.history[i].until = m.history[i].once
    for i in range(m.n_belts):
        m.belts[i].ticket = math.nan


def pm_belt(m, track, inlet, outlet, far, n, place, content):
    _grow(m.belts, Belt)
    w = m.belts[m.n_belts]
    w.__init__()
    w.track = track
    w.inlet = inlet
    w.outlet = outlet
    w.far = far
    w.n_place = n
    w.place = reals(place, n)
    w.content = reals(content, n)
    w.ticket = math.nan
    m.history[track].apart = 1
    return _step(m, 'n_belts', +1)


def incline(p, n, s):
    r = 0.0
    k = (n - 1)
    while (k >= 1):
        r = ((r * s) + (k * p[0][p[1] + k]))
        k -= 1
    return r


def remember(m, begin, origin, end):
    K = m.orders
    for i in range(m.n_history):
        h = m.history[i]
        h.before = h.n
        h.once = h.until
        h.until = end
        c = (m.c[0], m.c[1] + (h.source * m.orders))
        alone = (h.n == 0)
        if ((not alone) and h.apart):
            l = (h.n - 1)
            alone = (not ((incline((h.coef[0], h.coef[1] + (l * K)), K, (h.begin[0][h.begin[1] + l] - h.origin[0][h.origin[1] + l])) * incline(c, K, (end - origin))) > 0.0))
        if (not alone):
            p = m.poly
            reach = _fmax(abs((end - origin)), abs((begin - origin)))
            diff = 0.0
            size = 0.0
            f = 1.0
            _copy(p, (h.coef[0], h.coef[1] + ((h.n - 1) * K)), K)
            displace(p, K, (origin - h.origin[0][h.origin[1] + ((h.n - 1))]))
            k = 0
            while (k < K):
                diff += (abs((p[0][p[1] + k] - c[0][c[1] + k])) * f)
                size += (abs(c[0][c[1] + k]) * f)
                k += 1
                f *= reach
            if (diff <= (1e-13 * size)):
                continue
        if (h.n == h.room):
            room = ((2 * h.room) + 64)
            a = _more(h.begin, room, 'd')
            if a is not None:
                h.begin = a
            if (b := _more(h.origin, room, 'd')):
                h.origin = b
            if (d := _more(h.coef, (room * m.orders), 'd')):
                h.coef = d
            if (((not a is not None) or (not b is not None)) or (not d is not None)):
                m.full = 1
                return
            h.room = room
        h.begin[0][h.begin[1] + h.n] = begin
        h.origin[0][h.origin[1] + h.n] = origin
        _copy((h.coef[0], h.coef[1] + (h.n * m.orders)), (m.c[0], m.c[1] + (h.source * m.orders)), m.orders)
        h.n += 1


def pm_loop(m, plan, n, var, follows, early, logical):
    _grow(m.loops, Loop)
    l = m.loops[m.n_loops]
    l.plan = plan
    l.n = n
    l.var = ints(var, n)
    l.follows = ints(follows, (n * n))
    l.old = _room(((3 * n) + 3), 'd')
    l.early = early
    l.logical = ints(logical, n)
    m.n_loops += 1
    l.other = (l.old[0], l.old[1] + n + 1)
    l.keep = (l.other[0], l.other[1] + n + 1)
    return (m.n_loops - 1)


def pm_plan(m, steps, kind, arg, from0, len0, fromk, lenk, pool):
    _grow(m.plans, Plan)
    p = m.plans[m.n_plans]
    p.steps = 0
    p.tail = (-1)
    p.core = p.tail
    p.kind = ints(kind, steps)
    p.arg = ints(arg, steps)
    p.len0 = ints(len0, steps)
    p.lenk = ints(lenk, steps)
    p.list0 = _room((steps + 1), 'p')
    p.listk = _room((steps + 1), 'p')
    m.n_plans += 1
    p.steps = steps
    for i in range(steps):
        p.list0[0][p.list0[1] + i] = ints((pool[0], pool[1] + from0[0][from0[1] + i]), (len0[0][len0[1] + i] if (kind[0][kind[1] + i] == 0) else 0))
        p.listk[0][p.listk[1] + i] = ints((pool[0], pool[1] + fromk[0][fromk[1] + i]), (lenk[0][lenk[1] + i] if (kind[0][kind[1] + i] == 0) else 0))
        if (kind[0][kind[1] + i] == 1):
            p.list0[0][p.list0[1] + i][0][p.list0[0][p.list0[1] + i][1]] = from0[0][from0[1] + i]
    return (m.n_plans - 1)


def pm_split(m, plan, core, tail):
    m.plans[plan].core = core
    m.plans[plan].tail = tail


def pm_chain(m, n, x, d, abs_tol):
    m.n_chain = n
    m.chain_x = ints(x, n)
    m.chain_d = ints(d, n)
    m.abs_tol = reals(abs_tol, n)


def pm_watch(m, n, slots, floors, shown, slope_of, terms, term, tol):
    m.shown = ints(shown, n)
    m.slope_of = ints(slope_of, n)
    m.terms = ints(terms, (n + 1))
    m.term = ints(term, terms[0][terms[1] + n])
    m.n_watch = n
    m.watch = ints(slots, n)
    m.floor_ = reals(floors, n)
    m.rest = reals(floors, n)
    m.watch_tol = tol
    m.size = _room((n + 1), 'd')
    m.jumps = _room((n + 1), 'i')
    m.off = _room((n + 1), 'd')
    m.haze = _room((n + 1), 'd')
    m.slaved = _room((n + 1), 'i')
    m.guess = _room((n + 1), 'd')
    m.left = _room((m.n_chain + 1), 'd')
    m.first_slope = _room((m.n_chain + 1), 'd')
    for i in range(n):
        m.floor_[0][m.floor_[1] + i] = abs(floors[0][floors[1] + i])


def lu_free(f):
    f.dense = None
    f.dense_col = None
    f.dense_row = f.dense_col
    f.where = None
    f.col = f.where
    f.diag = f.col
    f.start = f.diag
    f.col_of = f.start
    f.row_of = f.col_of
    f.work = None
    f.val = f.work
    f.ready = 0


def pm_free(m):
    if (not m is not None):
        return
    for i in range(m.n_blocks):
        b = m.blocks[i]
        lu_free(b.lu)
    for i in range(m.n_constraints):
        q = m.constraints[i]
    for i in range(m.n_plans):
        p = m.plans[i]
        for k in range(p.steps):
            pass
    for i in range(m.n_loops):
        pass
    for i in range(m.n_history):
        pass
    for i in range(m.n_belts):
        pass
    for i in range(m.n_curves):
        pass
    for i in range(m.n_links):
        clear_link(m.links[i])


def upper(x, n, u):
    lo = 0
    hi = n
    while (lo < hi):
        mid = ((lo + hi) // 2)
        if (x[0][x[1] + mid] <= u):
            lo = (mid + 1)
        else:
            hi = mid
    return lo


def curve_piece(c, u):
    if (u < c.start):
        return ((-2.0) - 1e9)
    u -= c.shift
    first = c.breaks[0][c.breaks[1]]
    last = c.breaks[0][c.breaks[1] + ((c.n_breaks - 1))]
    if ((c.extrapolation == 3) and (c.period > 0)):
        turns = _floor(_div((u - first), c.period))
        u -= (turns * c.period)
        k = (upper(c.breaks, c.n_breaks, u) - 1)
        if (k > (c.n - 1)):
            k = (c.n - 1)
        if (k < 0):
            k = 0
        return (k + (turns * c.n))
    if (u < first):
        return (-1.0)
    if (u >= last):
        return c.n
    return (upper(c.breaks, c.n_breaks, u) - 1)


def curve_data(c, k, lo, hi, origin, p):
    p[0][p[1] + 3] = 0.0
    p[0][p[1] + 2] = p[0][p[1] + 3]
    p[0][p[1] + 1] = p[0][p[1] + 2]
    p[0][p[1]] = p[0][p[1] + 1]
    lo[0][lo[1]] = (-math.inf)
    hi[0][hi[1]] = math.inf
    origin[0][origin[1]] = 0.0
    if (k < (-1e8)):
        hi[0][hi[1]] = c.start
        return
    if ((c.extrapolation == 3) and (c.period > 0)):
        turns = _floor(_div(k, c.n))
        base = ((turns * c.period) + c.shift)
        i = _int((k - (turns * c.n)))
        _copy(p, (c.coeffs[0], c.coeffs[1] + (4 * i)), 4)
        origin[0][origin[1]] = (c.breaks[0][c.breaks[1] + i] + base)
        lo[0][lo[1]] = (origin[0][origin[1]] if (origin[0][origin[1]] > c.start) else c.start)
        hi[0][hi[1]] = (c.breaks[0][c.breaks[1] + (((i + 1) if ((i + 1) < c.n_breaks) else (c.n_breaks - 1)))] + base)
        return
    if ((k >= 0) and (k < c.n)):
        i = _int(k)
        _copy(p, (c.coeffs[0], c.coeffs[1] + (4 * i)), 4)
        lo[0][lo[1]] = (c.breaks[0][c.breaks[1] + i] + c.shift)
        origin[0][origin[1]] = lo[0][lo[1]]
        hi[0][hi[1]] = (c.breaks[0][c.breaks[1] + (((i + 1) if ((i + 1) < c.n_breaks) else (c.n_breaks - 1)))] + c.shift)
    else:
        if (k < 0):
            hi[0][hi[1]] = (c.breaks[0][c.breaks[1]] + c.shift)
            origin[0][origin[1]] = hi[0][hi[1]]
            p[0][p[1]] = c.coeffs[0][c.coeffs[1]]
            slope_ = c.coeffs[0][c.coeffs[1] + 1]
        else:
            q = (c.coeffs[0], c.coeffs[1] + (4 * (c.n - 1)))
            last = c.breaks[0][c.breaks[1] + ((c.n_breaks - 1))]
            h = ((last - c.breaks[0][c.breaks[1] + ((c.n - 1))]) if (c.n_breaks > c.n) else 0.0)
            lo[0][lo[1]] = (last + c.shift)
            origin[0][origin[1]] = lo[0][lo[1]]
            p[0][p[1]] = (q[0][q[1]] + (h * (q[0][q[1] + 1] + (h * (q[0][q[1] + 2] + (h * q[0][q[1] + 3]))))))
            slope_ = (q[0][q[1] + 1] + (h * ((2 * q[0][q[1] + 2]) + ((3 * h) * q[0][q[1] + 3]))))
        p[0][p[1] + 1] = (0.0 if ((c.extrapolation == 1) or c.constant) else slope_)
        if (c.extrapolation == 4):
            p[0][p[1]] = math.nan
    if (lo[0][lo[1]] < c.start):
        lo[0][lo[1]] = c.start


def history_borders(h, k, lo, hi):
    lo[0][lo[1]] = ((-math.inf) if (k < 0) else h.begin[0][h.begin[1] + k])
    hi[0][hi[1]] = (h.begin[0][h.begin[1] + ((k + 1))] if ((k + 1) < h.n) else math.inf)


def compares(op, a, b):
    v = ((a < b) if (op == 30) else ((a <= b) if (op == 31) else ((a > b) if (op == 32) else ((a >= b) if (op == 33) else ((a == b) if (op == 34) else (a != b))))))
    if (abs((a - b)) <= (4.5e-16 * abs(a))):
        v = (((op == 31) or (op == 33)) or (op == 34))
    return v


def relation(m, op, a, b, r):
    if (r >= 0):
        if (not m.live):
            m.mode[0][m.mode[1] + r] = m.hint[0][m.hint[1] + r]
            return m.mode[0][m.mode[1] + r]
        d = abs((a - b))
        s = m.scale[0][m.scale[1] + r]
        if (((m.noise[0][m.noise[1] + r] >= 0.0) and ((d <= ((1e-12 * s) * m.loose)) or (d <= (m.noise[0][m.noise[1] + r] * m.loose)))) and (m.hint[0][m.hint[1] + r] >= 0)):
            m.mode[0][m.mode[1] + r] = m.hint[0][m.hint[1] + r]
            return m.mode[0][m.mode[1] + r]
    if (r < 0):
        return ((a < b) if (op == 30) else ((a <= b) if (op == 31) else ((a > b) if (op == 32) else ((a >= b) if (op == 33) else ((a == b) if (op == 34) else (a != b))))))
    m.mode[0][m.mode[1] + r] = compares(op, a, b)
    return m.mode[0][m.mode[1] + r]


def integral0(code, a):
    if code == 1:
        return math.atan(a)
    elif code == 2:
        return _asin(a)
    elif code == 3:
        return _acos(a)
    elif code == 4:
        return math.asinh(a)
    elif code == 5:
        return _acosh(a)
    elif code == 6:
        return _atanh(a)
    elif code == 7:
        return math.erf(a)
    elif code == 8:
        return math.erfc(a)
    elif code == 9:
        return _log10(a)
    return math.nan


def tie_of(m, u, y):
    tie = (1e-12 * m.scale[0][m.scale[1] + y])
    return _fmax(tie, _fmin((tie * m.loose), (1e-9 * (1.0 + abs(u)))))


def floor0(m, u, y):
    r = _floor(u)
    if (y >= 0):
        h = m.hint[0][m.hint[1] + y]
        tol = tie_of(m, u, y)
        if (((not m.live) or (abs((u - h)) <= tol)) or (abs(((u - h) - 1.0)) <= tol)):
            r = h
        m.mode[0][m.mode[1] + y] = r
    return r


def curve0(m, u, x, y, to):
    w = m.curves[x]
    lo = _room(1, 'd')
    hi = _room(1, 'd')
    origin = _room(1, 'd')
    p = _room(4, 'd')
    if m.live:
        k = curve_piece(w, u)
        h = m.hint[0][m.hint[1] + y]
        tol = tie_of(m, u, y)
        if ((k != h) and (h == h)):
            curve_data(w, h, lo, hi, origin, p)
            if ((abs((u - lo[0][0])) <= tol) or (abs((u - hi[0][0])) <= tol)):
                k = h
    else:
        k = m.hint[0][m.hint[1] + y]
    m.mode[0][m.mode[1] + y] = k
    curve_data(w, k, lo, hi, origin, p)
    for j in range(4):
        to[0][to[1] + ((j * m.orders))] = p[0][p[1] + j]
    return origin[0][0]


def history0(m, u, x, y, to):
    K = m.orders
    w = m.history[x]
    lo = _room(1, 'd')
    hi = _room(1, 'd')
    k = ((-1) if math.isnan(m.hint[0][m.hint[1] + y]) else _int(m.hint[0][m.hint[1] + y]))
    if m.live:
        k = (upper(w.begin, w.n, u) - 1)
        if (((not math.isnan(m.hint[0][m.hint[1] + y])) and (m.hint[0][m.hint[1] + y] != k)) and (m.hint[0][m.hint[1] + y] < w.n)):
            history_borders(w, _int(m.hint[0][m.hint[1] + y]), lo, hi)
            tol = tie_of(m, u, y)
            if ((abs((u - lo[0][0])) <= tol) or (abs((u - hi[0][0])) <= tol)):
                k = _int(m.hint[0][m.hint[1] + y])
    if (k >= w.n):
        k = (w.n - 1)
    m.mode[0][m.mode[1] + y] = k
    for j in range(K):
        to[0][to[1] + ((j * K))] = ((w.first if (j == 0) else 0.0) if (k < 0) else w.coef[0][w.coef[1] + (((k * K) + j))])
    return (0.0 if (k < 0) else w.origin[0][w.origin[1] + k])


def belt_borders(m, w, lo, hi):
    lo[0][lo[1]] = (-math.inf)
    hi[0][hi[1]] = math.inf
    if (w.from_where == 0):
        lo[0][lo[1]] = w.place[0][w.place[1] + w.load]
        hi[0][hi[1]] = w.place[0][w.place[1] + ((w.load + 1))]
    if ((w.from_where == 1) or (w.from_where == 2)):
        l = _room(1, 'd')
        h = _room(1, 'd')
        history_borders(m.history[w.track], w.leg, lo, hi)
        history_borders(m.history[(w.inlet if (w.from_where == 1) else w.outlet)], w.load, l, h)
        lo[0][lo[1]] = _fmax(lo[0][lo[1]], l[0][0])
        hi[0][hi[1]] = _fmin(hi[0][hi[1]], h[0][0])


def belt_place(m, w, last):
    K = m.orders
    lo = _room(1, 'd')
    hi = _room(1, 'd')
    value = 0.0
    belt_borders(m, w, lo, hi)
    q = (m.c[0], m.c[1] + (((w.out + 3) + K) * m.orders))
    if w.from_where:
        hi[0][0] = _fmin(hi[0][0], m.history[w.track].until)
    u = ((hi[0][0] if last else lo[0][0]) - m.c[0][m.c[1] + ((((w.out + 2) + K) * m.orders))])
    k = (K - 1)
    while (k >= 0):
        value = ((value * u) + q[0][q[1] + ((k * K))])
        k -= 1
    return value


def belt_search(m, w, x, now, tol, tie):
    K = m.orders
    h = m.history[w.track]
    sign = (1.0 if w.far else (-1.0))
    p = m.poly
    room = (p[0], p[1] + K)
    end = now
    most = 0.0
    k = (h.n - 1)
    while (k >= 0):
        w.edge = (x + (sign * (1.0 - most)))
        b = h.begin[0][h.begin[1] + k]
        long_ = (end - b)
        slack = (tie * (m.unit + abs(end)))
        if (long_ > 0.0):
            _copy(p, (h.coef[0], h.coef[1] + (k * K)), K)
            displace(p, K, (end - h.origin[0][h.origin[1] + k]))
            f = (-sign)
            j = 0
            while (j < K):
                p[0][p[1] + j] *= f
                j += 1
                f *= (-long_)
            p[0][p[1]] += (sign * x)
            back = leaves(p, K, tol, room)
            last = horner(p, K, 1.0)
            for j in range(K):
                p[0][p[1] + j] = (-p[0][p[1] + j])
            p[0][p[1]] += 1.0
            over = leaves(p, K, tol, room)
            if (((over > 1.0) and (back > 1.0)) and (last >= (1.0 - _fmax(tie, 1e-11)))):
                over = 1.0
            if ((over <= 1.0) and (over <= back)):
                s = (end - (over * long_))
                w.from_where = (1 if w.far else 2)
                w.leg = k
                if (((end - s) <= slack) and ((k + 1) < h.n)):
                    w.leg = (k + 1)
                    s = end
                v = m.history[(w.inlet if (w.from_where == 1) else w.outlet)]
                w.load = (upper(v.begin, v.n, (s + slack)) - 1)
                if (w.load >= 0):
                    s = _fmax(s, v.begin[0][v.begin[1] + w.load])
                return s
            if ((back <= 1.0) and (((end - (back * long_)) - b) > slack)):
                s = (end - (back * long_))
                w.from_where = (2 if w.far else 1)
                w.leg = k
                v = m.history[(w.inlet if (w.from_where == 1) else w.outlet)]
                w.load = (upper(v.begin, v.n, (s - slack)) - 1)
                if ((w.load + 1) < v.n):
                    s = _fmin(s, v.begin[0][v.begin[1] + ((w.load + 1))])
                return s
            most = _fmax(most, last)
        end = b
        k -= 1
    w.edge = (x + (sign * (1.0 - most)))
    at = ((h.first - x) + (1.0 if w.far else 0.0))
    if ((h.n > 0) and ((at <= _fmax(tie, 1e-11)) if w.far else (at >= (1.0 - _fmax(tie, 1e-11))))):
        w.from_where = (1 if w.far else 2)
        w.load = 0
        w.leg = w.load
        return h.begin[0][h.begin[1]]
    at = _fmin(_fmax(at, w.place[0][w.place[1]]), w.place[0][w.place[1] + ((w.n_place - 1))])
    w.from_where = 0
    w.leg = 0
    if w.far:
        w.load = (w.n_place - 2)
        while ((w.load > 0) and (not ((w.place[0][w.place[1] + w.load] < (at - tol)) and (w.place[0][w.place[1] + w.load] < w.place[0][w.place[1] + ((w.load + 1))])))):
            w.load -= 1
    else:
        w.load = 0
        while ((w.load < (w.n_place - 2)) and (not ((w.place[0][w.place[1] + ((w.load + 1))] > (at + tol)) and (w.place[0][w.place[1] + w.load] < w.place[0][w.place[1] + ((w.load + 1))])))):
            w.load += 1
    return at


def belt0(m, number, y, a, b, out):
    K = m.orders
    w = m.belts[number]
    w.out = out
    x = m.c[0][m.c[1] + ((a * m.orders))]
    now = m.c[0][m.c[1] + ((m.clock * m.orders))]
    tol = (1e-13 * (1.0 + abs(x)))
    r = m.c[0][m.c[1] + ((out * m.orders))]
    again = ((m.live or (w.ticket != w.ticket)) or (w.ticket != m.hint[0][m.hint[1] + y]))
    if (((m.c[0][m.c[1] + ((b * m.orders))] != 0.0) and w.from_where) and (not again)):
        again = ((w.leg >= m.history[w.track].n) or (w.load >= m.history[(w.inlet if (w.from_where == 1) else w.outlet)].n))
    if again:
        from_where = w.from_where
        leg = w.leg
        load = w.load
        known = (w.ticket == w.ticket)
        if (m.c[0][m.c[1] + ((b * m.orders))] == 0.0):
            w.from_where = 3
            w.load = 0
            w.leg = w.load
            r = 0.0
        else:
            r = belt_search(m, w, x, now, tol, (1e-9 if (known and (m.hint[0][m.hint[1] + y] != w.ticket)) else 1e-13))
        if ((not known) or ((m.hint[0][m.hint[1] + y] == m.hint[0][m.hint[1] + y]) and (m.hint[0][m.hint[1] + y] != w.ticket))):
            w.ticket = (m.hint[0][m.hint[1] + y] if (m.hint[0][m.hint[1] + y] == m.hint[0][m.hint[1] + y]) else 0.0)
        elif (((from_where != w.from_where) or (leg != w.leg)) or (load != w.load)):
            w.ticket += 1.0
    m.mode[0][m.mode[1] + y] = w.ticket
    s = (m.c[0], m.c[1] + ((out + 2) * m.orders))
    q = (m.c[0], m.c[1] + (((out + 3) + K) * m.orders))
    for j in range(K):
        s[0][s[1] + ((j * K))] = 0.0
        q[0][q[1] + ((j * K))] = 0.0
    m.c[0][m.c[1] + (((out + 1) * m.orders))] = 0.0
    m.c[0][m.c[1] + ((((out + 2) + K) * m.orders))] = 0.0
    if (w.from_where == 3):
        return r
    if (w.from_where == 0):
        lo = _room(1, 'd')
        lo[0][0] = w.place[0][w.place[1] + w.load]
        hi = _room(1, 'd')
        hi[0][0] = w.place[0][w.place[1] + ((w.load + 1))]
        v = w.content[0][w.content[1] + w.load]
        m.c[0][m.c[1] + (((out + 1) * m.orders))] = lo[0][0]
        s[0][s[1]] = v
        s[0][s[1] + K] = (_div((w.content[0][w.content[1] + ((w.load + 1))] - v), (hi[0][0] - lo[0][0])) if (hi[0][0] > lo[0][0]) else 0.0)
        q[0][q[1]] = (m.history[w.track].first + (1.0 if w.far else 0.0))
        q[0][q[1] + K] = (-1.0)
        return (q[0][q[1]] - x)
    h = m.history[w.track]
    v = m.history[(w.inlet if (w.from_where == 1) else w.outlet)]
    t = (h.coef[0], h.coef[1] + (w.leg * K))
    u = (v.coef[0], v.coef[1] + ((0 if (w.load < 0) else w.load) * K))
    for j in range(K):
        q[0][q[1] + ((j * K))] = t[0][t[1] + j]
        s[0][s[1] + ((j * K))] = ((v.first if (j == 0) else 0.0) if (w.load < 0) else u[0][u[1] + j])
    if (w.far and (w.from_where == 1)):
        q[0][q[1]] += 1.0
    if ((not w.far) and (w.from_where == 2)):
        q[0][q[1]] -= 1.0
    middle = h.origin[0][h.origin[1] + w.leg]
    m.c[0][m.c[1] + (((out + 1) * m.orders))] = (0.0 if (w.load < 0) else v.origin[0][v.origin[1] + w.load])
    m.c[0][m.c[1] + ((((out + 2) + K) * m.orders))] = middle
    if (not again):
        lo = _room(1, 'd')
        hi = _room(1, 'd')
        low = 0.0
        high = 0.0
        belt_borders(m, w, lo, hi)
        hi[0][0] = _fmin(hi[0][0], h.until)
        k = (K - 1)
        while (k >= 0):
            low = ((low * (lo[0][0] - middle)) + q[0][q[1] + ((k * K))])
            high = ((high * (hi[0][0] - middle)) + q[0][q[1] + ((k * K))])
            k -= 1
        within = ((low <= x) != (high <= x))
        least = lo[0][0]
        most = hi[0][0]
        if (not within):
            r = (lo[0][0] if (abs((low - x)) < abs((high - x))) else hi[0][0])
        near = _fmin(abs((low - x)), abs((high - x)))
        j = 0
        while ((j < 100) and (within or (near > (1e3 * tol)))):
            value = 0.0
            slope_ = 0.0
            k = (K - 1)
            while (k >= 0):
                slope_ = ((slope_ * (r - middle)) + value)
                value = ((value * (r - middle)) + q[0][q[1] + ((k * K))])
                k -= 1
            if within:
                if ((value <= x) == (low <= x)):
                    least = r
                else:
                    most = r
            next = ((r + _div((x - value), slope_)) if (slope_ != 0.0) else (math.nan if (within and (value != x)) else r))
            if (within and (not ((next >= least) and (next <= most)))):
                next = (0.5 * (least + most))
            if (not within):
                far = (hi[0][0] - lo[0][0])
                next = (_fmin(_fmax(next, (lo[0][0] - far)), (hi[0][0] + far)) if math.isfinite(next) else r)
            d = abs((next - r))
            r = next
            if (not (d > (1e-15 * (m.unit + abs(r))))):
                break
            j += 1
    return r


def beltk(m, a, out, k):
    K = m.orders
    r = (m.c[0], m.c[1] + (out * m.orders))
    x = (m.c[0], m.c[1] + (a * m.orders))
    q = (m.c[0], m.c[1] + (((out + 3) + K) * m.orders))
    u = (r[0][r[1]] - m.c[0][m.c[1] + ((((out + 2) + K) * m.orders))])
    sum = m.poly
    slope_ = 0.0
    first = 0.0
    for i in range(k + 1):
        sum[0][sum[1] + i] = 0.0
    j = (K - 1)
    while (j >= 0):
        slope_ = ((slope_ * u) + first)
        first = ((first * u) + q[0][q[1] + ((j * K))])
        i = k
        while (i >= 0):
            v = (sum[0][sum[1] + i] * u)
            l = 1
            while ((l < k) and (l <= i)):
                v += (sum[0][sum[1] + ((i - l))] * r[0][r[1] + l])
                l += 1
            sum[0][sum[1] + i] = v
            i -= 1
        sum[0][sum[1]] += q[0][q[1] + ((j * K))]
        j -= 1
    bend = 0.0
    j = (K - 1)
    while (j >= 2):
        bend = ((1e-8 * m.unit) * (bend + (j * abs(q[0][q[1] + ((j * K))]))))
        j -= 1
    if ((bend > 0.0) and (abs(slope_) <= bend)):
        now = (abs(x[0][x[1] + 1]) <= bend)
        m.brief = _fmin(m.brief, ((1e-6 if now else 1e-10) * m.unit))
        return ((-1.0) if (now and (k == 1)) else 0.0)
    rest = (x[0][x[1] + k] - sum[0][sum[1] + k])
    return (0.0 if (rest == 0.0) else _div(rest, slope_))


def conv(a, b, from_, to, k):
    s = 0.0
    for j in range(from_, to + 1):
        s += (a[0][a[1] + j] * b[0][b[1] + ((k - j))])
    return s


def slope(a, g, k):
    s = 0.0
    for j in range(1, k + 1):
        s += ((j * a[0][a[1] + j]) * g[0][g[1] + ((k - j))])
    if (s != s):
        j = 1
        while ((j <= k) and (a[0][a[1] + j] == 0.0)):
            j += 1
        if (j > k):
            return 0.0
    return s


def is_zero(a, k):
    for j in range(k + 1):
        if (a[0][a[1] + j] != 0.0):
            return 0
    return 1


def row_find(r, col):
    lo = 0
    hi = r.n
    while (lo < hi):
        mid = ((lo + hi) // 2)
        if (r.col[0][r.col[1] + mid] < col):
            lo = (mid + 1)
        else:
            hi = mid
    return ((r.val[0], r.val[1] + lo) if ((lo < r.n) and (r.col[0][r.col[1] + lo] == col)) else None)


def row_put(r, col, v):
    lo = 0
    hi = r.n
    while (lo < hi):
        mid = ((lo + hi) // 2)
        if (r.col[0][r.col[1] + mid] < col):
            lo = (mid + 1)
        else:
            hi = mid
    if ((lo < r.n) and (r.col[0][r.col[1] + lo] == col)):
        r.val[0][r.val[1] + lo] += v
        return
    if (r.n == r.room):
        room = ((2 * r.room) + 8)
        c = _more(r.col, room, 'i')
        if c is not None:
            r.col = c
        d = _more(r.val, room, 'd')
        if d is not None:
            r.val = d
        if ((not c is not None) or (not d is not None)):
            return
        r.room = room
    _copy((r.col[0], r.col[1] + lo + 1), (r.col[0], r.col[1] + lo), (r.n - lo))
    _copy((r.val[0], r.val[1] + lo + 1), (r.val[0], r.val[1] + lo), (r.n - lo))
    r.col[0][r.col[1] + lo] = col
    r.val[0][r.val[1] + lo] = v
    r.n += 1


def lu_order(f, nnz, row, col, value, rows, low, count, used, biggest):
    n = f.n
    bad = 0
    for i in range(nnz):
        row_put(rows[row[0][row[1] + i]], col[0][col[1] + i], value[0][value[1] + i])
    for i in range(n):
        for j in range(rows[i].n):
            count[0][count[1] + rows[i].col[0][rows[i].col[1] + j]] += 1
            if (abs(rows[i].val[0][rows[i].val[1] + j]) > biggest[0][biggest[1] + i]):
                biggest[0][biggest[1] + i] = abs(rows[i].val[0][rows[i].val[1] + j])
    step = 0
    while ((step < n) and (not bad)):
        best = (-1)
        at = (-1)
        cost = math.inf
        size = 0.0
        len_ = 1
        seen = 0
        while ((len_ <= n) and (seen < 4)):
            if (((float((len_ - 1)) * (len_ - 1)) > cost) and (best >= 0)):
                break
            more = 0
            for i in range(n):
                if (used[0][used[1] + i] or (rows[i].n > len_)):
                    if (not used[0][used[1] + i]):
                        more = 1
                    continue
                if (rows[i].n != len_):
                    continue
                top = 0.0
                for j in range(len_):
                    if (abs(rows[i].val[0][rows[i].val[1] + j]) > top):
                        top = abs(rows[i].val[0][rows[i].val[1] + j])
                if ((not (top > (1e-14 * biggest[0][biggest[1] + i]))) or (not math.isfinite(top))):
                    bad = 1
                    break
                for j in range(len_):
                    v = abs(rows[i].val[0][rows[i].val[1] + j])
                    if (v < (0.1 * top)):
                        continue
                    now = (float((len_ - 1)) * (count[0][count[1] + rows[i].col[0][rows[i].col[1] + j]] - 1))
                    if ((now < cost) or ((now == cost) and (_div(v, top) > size))):
                        cost = now
                        best = i
                        at = j
                        size = _div(v, top)
                seen += 1
                if (cost == 0.0):
                    break
            if ((bad or (cost == 0.0)) or ((not more) and (best >= 0))):
                break
            len_ += 1
        if (bad or (best < 0)):
            bad = 1
            break
        p = rows[best]
        pc = p.col[0][p.col[1] + at]
        pivot = p.val[0][p.val[1] + at]
        used[0][used[1] + best] = 1
        f.row_of[0][f.row_of[1] + step] = best
        f.col_of[0][f.col_of[1] + step] = pc
        for j in range(p.n):
            count[0][count[1] + p.col[0][p.col[1] + j]] -= 1
        for i in range(n):
            if used[0][used[1] + i]:
                continue
            r = rows[i]
            v = row_find(r, pc)
            if (not v is not None):
                continue
            l = _div(v[0][v[1]], pivot)
            pos = (v[1] - r.val[1])
            _copy((r.col[0], r.col[1] + pos), (r.col[0], r.col[1] + pos + 1), ((r.n - pos) - 1))
            _copy((r.val[0], r.val[1] + pos), (r.val[0], r.val[1] + pos + 1), ((r.n - pos) - 1))
            r.n -= 1
            row_put(low[i], step, l)
            for j in range(p.n):
                if (p.col[0][p.col[1] + j] == pc):
                    continue
                before = r.n
                row_put(r, p.col[0][p.col[1] + j], ((-l) * p.val[0][p.val[1] + j]))
                count[0][count[1] + p.col[0][p.col[1] + j]] += (r.n - before)
        step += 1
    return (bad or False)


def lu_pattern(f, nnz, row, col, rows, low, place, back):
    n = f.n
    total = 0
    pos = 0
    for i in range(n):
        total += (rows[i].n + low[i].n)
    f.start = _room((n + 1), 'i')
    f.diag = _room(n, 'i')
    f.col = _room((total + 1), 'i')
    f.val = _room((total + 1), 'd')
    f.work = _room(((2 * n) + 1), 'd')
    f.where = _room((nnz + 1), 'i')
    for i in range(n):
        place[0][place[1] + f.col_of[0][f.col_of[1] + i]] = i
        back[0][back[1] + f.row_of[0][f.row_of[1] + i]] = i
    for i in range(n):
        u = rows[f.row_of[0][f.row_of[1] + i]]
        l = low[f.row_of[0][f.row_of[1] + i]]
        f.start[0][f.start[1] + i] = pos
        for j in range(l.n):
            f.col[0][f.col[1] + (((pos := pos + 1) - 1))] = l.col[0][l.col[1] + j]
        f.diag[0][f.diag[1] + i] = pos
        f.col[0][f.col[1] + (((pos := pos + 1) - 1))] = i
        for j in range(u.n):
            if (place[0][place[1] + u.col[0][u.col[1] + j]] != i):
                f.col[0][f.col[1] + (((pos := pos + 1) - 1))] = place[0][place[1] + u.col[0][u.col[1] + j]]
    f.start[0][f.start[1] + n] = pos
    for e in range(nnz):
        i = back[0][back[1] + row[0][row[1] + e]]
        j = place[0][place[1] + col[0][col[1] + e]]
        for k in range(f.start[0][f.start[1] + i], f.start[0][f.start[1] + ((i + 1))]):
            if (f.col[0][f.col[1] + k] == j):
                f.where[0][f.where[1] + e] = k
    f.ready = 1
    return 0


def rows_free(rows, n):
    if rows is not None:
        for i in range(n):
            pass


def lu_analyse(f, nnz, row, col, value):
    n = f.n
    lu_free(f)
    rows = [Row() for _ in range(n)]
    low = [Row() for _ in range(n)]
    count = _room(n, 'i')
    used = _room(n, 'i')
    biggest = _room(n, 'd')
    f.row_of = _room(n, 'i')
    f.col_of = _room(n, 'i')
    bad = (False or lu_order(f, nnz, row, col, value, rows, low, count, used, biggest))
    if (not bad):
        bad = lu_pattern(f, nnz, row, col, rows, low, count, used)
    rows_free(rows, n)
    rows_free(low, n)
    return bad


def lu_refactor(f, nnz, value):
    n = f.n
    w = f.work
    _clear(f.val, f.start[0][f.start[1] + n])
    for e in range(nnz):
        f.val[0][f.val[1] + f.where[0][f.where[1] + e]] += value[0][value[1] + e]
    for i in range(n):
        top = 0.0
        for k in range(f.start[0][f.start[1] + i], f.start[0][f.start[1] + ((i + 1))]):
            w[0][w[1] + f.col[0][f.col[1] + k]] = f.val[0][f.val[1] + k]
        for k in range(f.start[0][f.start[1] + i], f.diag[0][f.diag[1] + i]):
            p = f.col[0][f.col[1] + k]
            l = _div(w[0][w[1] + p], f.val[0][f.val[1] + f.diag[0][f.diag[1] + p]])
            w[0][w[1] + p] = l
            if (l != 0.0):
                for j in range((f.diag[0][f.diag[1] + p] + 1), f.start[0][f.start[1] + ((p + 1))]):
                    w[0][w[1] + f.col[0][f.col[1] + j]] -= (l * f.val[0][f.val[1] + j])
        for k in range(f.start[0][f.start[1] + i], f.start[0][f.start[1] + ((i + 1))]):
            f.val[0][f.val[1] + k] = w[0][w[1] + f.col[0][f.col[1] + k]]
            if ((k >= f.diag[0][f.diag[1] + i]) and (abs(f.val[0][f.val[1] + k]) > top)):
                top = abs(f.val[0][f.val[1] + k])
            w[0][w[1] + f.col[0][f.col[1] + k]] = 0.0
        if ((not (abs(f.val[0][f.val[1] + f.diag[0][f.diag[1] + i]]) > (1e-3 * top))) or (not math.isfinite(top))):
            return 1
    return 0


def dense_factor(f, nnz, row, col, value):
    n = f.n
    lu_free(f)
    f.dense = _room(((n * n) + 1), 'd')
    a = f.dense
    f.dense_row = _room((n + 1), 'i')
    f.dense_col = _room((n + 1), 'i')
    f.work = _room(((2 * n) + 1), 'd')
    for e in range(nnz):
        if (not math.isfinite(value[0][value[1] + e])):
            return 1
        a[0][a[1] + (((row[0][row[1] + e] * n) + col[0][col[1] + e]))] += value[0][value[1] + e]
    for i in range(n):
        top = 0.0
        for j in range(n):
            top = _fmax(top, abs(a[0][a[1] + (((i * n) + j))]))
        f.work[0][f.work[1] + i] = (_div(1.0, top) if (top > 0.0) else 1.0)
        for j in range(n):
            a[0][a[1] + (((i * n) + j))] *= f.work[0][f.work[1] + i]
        f.dense_row[0][f.dense_row[1] + i] = i
        f.dense_col[0][f.dense_col[1] + i] = i
    for k in range(n):
        p = k
        q = k
        top = 0.0
        for i in range(k, n):
            for j in range(k, n):
                if (abs(a[0][a[1] + (((i * n) + j))]) > top):
                    top = abs(a[0][a[1] + (((i * n) + j))])
                    p = i
                    q = j
        if (top < 1e-10):
            break
        if (p != k):
            for j in range(n):
                t = a[0][a[1] + (((k * n) + j))]
                a[0][a[1] + (((k * n) + j))] = a[0][a[1] + (((p * n) + j))]
                a[0][a[1] + (((p * n) + j))] = t
            t = f.dense_row[0][f.dense_row[1] + k]
            f.dense_row[0][f.dense_row[1] + k] = f.dense_row[0][f.dense_row[1] + p]
            f.dense_row[0][f.dense_row[1] + p] = t
        if (q != k):
            for i in range(n):
                t = a[0][a[1] + (((i * n) + k))]
                a[0][a[1] + (((i * n) + k))] = a[0][a[1] + (((i * n) + q))]
                a[0][a[1] + (((i * n) + q))] = t
            t = f.dense_col[0][f.dense_col[1] + k]
            f.dense_col[0][f.dense_col[1] + k] = f.dense_col[0][f.dense_col[1] + q]
            f.dense_col[0][f.dense_col[1] + q] = t
        for i in range((k + 1), n):
            a[0][a[1] + (((i * n) + k))] = _div(a[0][a[1] + (((i * n) + k))], a[0][a[1] + (((k * n) + k))])
            l = a[0][a[1] + (((i * n) + k))]
            if (l != 0.0):
                for j in range((k + 1), n):
                    a[0][a[1] + (((i * n) + j))] -= (l * a[0][a[1] + (((k * n) + j))])
        f.rank = (k + 1)
    f.ready = 2
    return 0


def lu_factor(f, nnz, row, col, value):
    if ((f.ready == 1) and (not lu_refactor(f, nnz, value))):
        return 0
    if ((not lu_analyse(f, nnz, row, col, value)) and (not lu_refactor(f, nnz, value))):
        return 0
    f.rank = 0
    return dense_factor(f, nnz, row, col, value)


def lu_solve(f, rhs, x):
    n = f.n
    if (f.ready == 2):
        w = (f.work[0], f.work[1] + n)
        a = f.dense
        r = f.rank
        for i in range(r):
            s = (rhs[0][rhs[1] + f.dense_row[0][f.dense_row[1] + i]] * f.work[0][f.work[1] + f.dense_row[0][f.dense_row[1] + i]])
            for k in range(i):
                s -= (a[0][a[1] + (((i * n) + k))] * w[0][w[1] + k])
            w[0][w[1] + i] = s
        i = (r - 1)
        while (i >= 0):
            s = w[0][w[1] + i]
            for k in range((i + 1), r):
                s -= (a[0][a[1] + (((i * n) + k))] * w[0][w[1] + k])
            w[0][w[1] + i] = _div(s, a[0][a[1] + (((i * n) + i))])
            i -= 1
        for i in range(n):
            x[0][x[1] + f.dense_col[0][f.dense_col[1] + i]] = (w[0][w[1] + i] if (i < r) else 0.0)
        return
    w = (f.work[0], f.work[1] + n)
    for i in range(n):
        s = rhs[0][rhs[1] + f.row_of[0][f.row_of[1] + i]]
        for k in range(f.start[0][f.start[1] + i], f.diag[0][f.diag[1] + i]):
            s -= (f.val[0][f.val[1] + k] * w[0][w[1] + f.col[0][f.col[1] + k]])
        w[0][w[1] + i] = s
    i = (n - 1)
    while (i >= 0):
        s = w[0][w[1] + i]
        for k in range((f.diag[0][f.diag[1] + i] + 1), f.start[0][f.start[1] + ((i + 1))]):
            s -= (f.val[0][f.val[1] + k] * w[0][w[1] + f.col[0][f.col[1] + k]])
        w[0][w[1] + i] = _div(s, f.val[0][f.val[1] + f.diag[0][f.diag[1] + i]])
        i -= 1
    for i in range(n):
        x[0][x[1] + f.col_of[0][f.col_of[1] + i]] = w[0][w[1] + i]


def pm_sparse_solve(n, nnz, row, col, value, rhs, x):
    f = Factor()
    f.__init__()
    f.n = n
    bad = lu_factor(f, nnz, row, col, value)
    if (not bad):
        lu_solve(f, rhs, x)
    fill = ((-1) if (bad or (f.ready == 2)) else f.start[0][f.start[1] + n])
    lu_free(f)
    return fill


def residual(m, b, row_max):
    worst = 0.0
    if (b.sweep >= 0):
        p = m.plans[b.sweep]
        for i in range(p.steps):
            if (p.kind[0][p.kind[1] + i] == 0):
                eval0(m, p.list0[0][p.list0[1] + i], p.len0[0][p.len0[1] + i])
            else:
                m.c[0][m.c[1] + ((p.arg[0][p.arg[1] + i] * m.orders))] = m.c[0][m.c[1] + ((p.list0[0][p.list0[1] + i][0][p.list0[0][p.list0[1] + i][1]] * m.orders))]
    eval0(m, b.ops0, b.n0)
    for i in range(b.n):
        r = m.c[0][m.c[1] + ((b.residual[0][b.residual[1] + i] * m.orders))]
        b.f[0][b.f[1] + i] = r
        r = _div(abs(r), (row_max[0][row_max[1] + i] if (row_max is not None and (row_max[0][row_max[1] + i] > 0)) else 1.0))
        if (not (r <= worst)):
            worst = r
    return worst


def solve0(m, b):
    n = b.n
    value = _room((b.nnz + n), 'd')
    if (not value is not None):
        m.failed = _number(m.blocks, b)
        return 1
    row_max = (value[0], value[1] + b.nnz)
    before = math.inf
    norm = residual(m, b, None)
    bad = 1
    for it in range(60):
        if ((it == 0) or (not b.is_linear)):
            eval0(m, b.opsj, b.nj)
            for i in range(n):
                row_max[0][row_max[1] + i] = 0.0
            for e in range(b.nnz):
                value[0][value[1] + e] = m.c[0][m.c[1] + ((b.entry[0][b.entry[1] + e] * m.orders))]
                i = b.row[0][b.row[1] + e]
                effect = (abs(value[0][value[1] + e]) * b.nominal[0][b.nominal[1] + b.col[0][b.col[1] + e]])
                if (effect > row_max[0][row_max[1] + i]):
                    row_max[0][row_max[1] + i] = effect
            same = (b.is_linear and b.lu.ready)
            e = 0
            while ((e < b.nnz) and same):
                same = (value[0][value[1] + e] == b.last[0][b.last[1] + e])
                e += 1
            if (not same):
                if lu_factor(b.lu, b.nnz, b.row, b.col, value):
                    b.lu.ready = 0
                    break
                _copy(b.last, value, b.nnz)
        norm = 0.0
        for i in range(n):
            r = _div(abs(b.f[0][b.f[1] + i]), (row_max[0][row_max[1] + i] if (row_max[0][row_max[1] + i] > 0) else 1.0))
            if (not (r <= norm)):
                norm = r
        if (not math.isfinite(norm)):
            break
        lu_solve(b.lu, b.f, b.du)
        size = 0.0
        for i in range(n):
            u = (m.c[0], m.c[1] + (b.unknown[0][b.unknown[1] + i] * m.orders))
            b.keep[0][b.keep[1] + i] = u[0][u[1]]
            r = _div(abs(b.du[0][b.du[1] + i]), (abs(u[0][u[1]]) + b.nominal[0][b.nominal[1] + i]))
            if (not (r <= size)):
                size = r
        if (not math.isfinite(size)):
            break
        part = 1.0
        now = 0.0
        better = 0
        half = 0
        while (half < 12):
            for i in range(n):
                m.c[0][m.c[1] + ((b.unknown[0][b.unknown[1] + i] * m.orders))] = (b.keep[0][b.keep[1] + i] - (part * b.du[0][b.du[1] + i]))
            now = residual(m, b, row_max)
            better = (math.isfinite(now) and (now <= (norm * (1.0 - (0.1 * part)))))
            if (better or (math.isfinite(now) and ((size < 1e-9) or b.is_linear))):
                break
            half += 1
            part *= 0.5
        if ((((not better) and (size < 1e-7)) and (size >= 1e-9)) and (not b.is_linear)):
            for i in range(n):
                m.c[0][m.c[1] + ((b.unknown[0][b.unknown[1] + i] * m.orders))] = (b.keep[0][b.keep[1] + i] - b.du[0][b.du[1] + i])
            now = residual(m, b, row_max)
        if (not math.isfinite(now)):
            break
        if ((b.lu.ready == 2) and (size < 1e-9)):
            bad = (not (now < (1e-9 * (1.0 + b.n))))
            if (not bad):
                m.singular += 1
            break
        if (((size <= 4e-16) or (((size < 1e-7) and (size >= (0.2 * before))) and ((not better) or (part == 1.0)))) or ((size < 1e-9) and (not b.is_linear))):
            bad = 0
            break
        before = size
        if (b.is_linear and (it >= 4)):
            bad = (size > 1e-6)
            break
    if bad:
        m.failed = _number(m.blocks, b)
    return bad


def solvek(m, b, k):
    n = b.n
    for i in range(n):
        m.c[0][m.c[1] + ((b.unknown[0][b.unknown[1] + i] * m.orders)) + k] = 0.0
    evalk(m, b.opsk, b.nk, k)
    for i in range(n):
        b.f[0][b.f[1] + i] = m.c[0][m.c[1] + ((b.residual[0][b.residual[1] + i] * m.orders)) + k]
    lu_solve(b.lu, b.f, b.du)
    for i in range(n):
        m.c[0][m.c[1] + ((b.unknown[0][b.unknown[1] + i] * m.orders)) + k] = (-b.du[0][b.du[1] + i])
    evalk(m, b.opsd, b.nd, k)
    return 0


def other_than(a, b):
    return ((a != b) and (not (math.isnan(a) and math.isnan(b))))


def try_all(m, l, q, free_, before):
    all = (m.slots * m.orders)
    loose = ((1.0, 0.0, 1e3, 1e6,), 0)
    for g in range(4):
        m.loose = (loose[0][loose[1] + g] if ((loose[0][loose[1] + g] > m.base) or (g == 1)) else m.base)
        for mask in range((1 << q)):
            for i in range(q):
                m.c[0][m.c[1] + ((l.var[0][l.var[1] + free_[0][free_[1] + i]] * m.orders))] = (l.other[0][l.other[1] + free_[0][free_[1] + i]] if ((mask >> i) & 1) else l.keep[0][l.keep[1] + free_[0][free_[1] + i]])
            for round in range(4):
                for i in range(l.n):
                    l.old[0][l.old[1] + i] = m.c[0][m.c[1] + ((l.var[0][l.var[1] + i] * m.orders))]
                if pm_values_from(m, l.plan, 0):
                    _copy(m.c, before, all)
                    break
                changed = 0
                free_changed = 0
                for i in range(l.n):
                    changed += other_than(l.old[0][l.old[1] + i], m.c[0][m.c[1] + ((l.var[0][l.var[1] + i] * m.orders))])
                if (not changed):
                    return 0
                for i in range(q):
                    free_changed += other_than(l.old[0][l.old[1] + free_[0][free_[1] + i]], m.c[0][m.c[1] + ((l.var[0][l.var[1] + free_[0][free_[1] + i]] * m.orders))])
                if free_changed:
                    break
    return 1


def solve_loop(m, l):
    free_ = _room(10, 'i')
    q = 0
    many = 0
    failed = 0
    all = (m.slots * m.orders)
    for i in range(l.n):
        l.other[0][l.other[1] + i] = math.nan
    before = None
    for it in range(13):
        changed = 0
        for i in range(l.n):
            l.old[0][l.old[1] + i] = m.c[0][m.c[1] + ((l.var[0][l.var[1] + i] * m.orders))]
        if ((not before is not None) and (it > 3)):
            before = _room(all, 'd')
            if (not before is not None):
                return 1
            _copy(before, m.c, all)
        if pm_values_from(m, l.plan, 0):
            failed = 1
            break
        for i in range(l.n):
            v = m.c[0][m.c[1] + ((l.var[0][l.var[1] + i] * m.orders))]
            if (not other_than(v, l.old[0][l.old[1] + i])):
                continue
            changed = 1
            if ((it > 3) and (i >= l.early)):
                l.other[0][l.other[1] + i] = v
                l.keep[0][l.keep[1] + i] = l.old[0][l.old[1] + i]
        if (not changed):
            return 0
    for i in range(l.early, l.n):
        if (failed and l.logical[0][l.logical[1] + i]):
            l.keep[0][l.keep[1] + i] = l.old[0][l.old[1] + i]
            l.other[0][l.other[1] + i] = (l.old[0][l.old[1] + i] == 0.0)
        if ((not math.isnan(l.other[0][l.other[1] + i])) or (failed and l.logical[0][l.logical[1] + i])):
            if (q < 10):
                free_[0][free_[1] + (((q := q + 1) - 1))] = i
            else:
                many = 1
    bad = 1
    if (q and (not many)):
        if (not before is not None):
            before = _room(all, 'd')
            if (not before is not None):
                return 1
            _copy(before, m.c, all)
        bad = try_all(m, l, q, free_, before)
        m.loose = m.base
        if bad:
            _copy(m.c, before, all)
    if (not bad):
        return 0
    most = ((64 + (4 * l.n)) + (m.attempt & 1))
    for it in range(most):
        for i in range(l.n):
            l.old[0][l.old[1] + i] = m.c[0][m.c[1] + ((l.var[0][l.var[1] + i] * m.orders))]
        if pm_values_from(m, l.plan, 0):
            break
        if ((it == (most - 1)) and m.attempt):
            bad = (-1)
        first = (-1)
        for i in range(l.n):
            v = (m.c[0], m.c[1] + (l.var[0][l.var[1] + i] * m.orders))
            o = l.old[0][l.old[1] + i]
            if ((v[0][v[1]] == o) or (math.isnan(v[0][v[1]]) and math.isnan(o))):
                continue
            if (first < 0):
                first = i
            elif ((it > 12) and (not l.follows[0][l.follows[1] + (((first * l.n) + i))])):
                v[0][v[1]] = o
        if (first < 0):
            bad = 0
            break
        if (it == 16):
            m.loose = 0.0
        elif (it == 28):
            m.loose = (2.0 * m.base)
        elif ((it > 28) and (m.loose < 1e6)):
            m.loose *= 2.0
    m.loose = m.base
    return bad


def pm_values_from(m, plan, first):
    p = m.plans[plan]
    for i in range(first, p.steps):
        kind = p.kind[0][p.kind[1] + i]
        if (kind == 0):
            eval0(m, p.list0[0][p.list0[1] + i], p.len0[0][p.len0[1] + i])
        elif (kind == 1):
            m.c[0][m.c[1] + ((p.arg[0][p.arg[1] + i] * m.orders))] = m.c[0][m.c[1] + ((p.list0[0][p.list0[1] + i][0][p.list0[0][p.list0[1] + i][1]] * m.orders))]
        elif (kind == 2):
            if solve0(m, m.blocks[p.arg[0][p.arg[1] + i]]):
                return (i + 1)
        else:
            bad = solve_loop(m, m.loops[p.arg[0][p.arg[1] + i]])
            if (bad > 0):
                return (i + 1)
            if (bad < 0):
                m.unsettled = (i + 1)
    return 0


def pm_values(m, plan):
    return pm_values_from(m, plan, 0)


def pm_residual(m, block, f, jacobian):
    b = m.blocks[block]
    sweep = b.sweep
    b.sweep = (-1)
    residual(m, b, None)
    b.sweep = sweep
    _copy(f, b.f, b.n)
    if (not jacobian is not None):
        return
    eval0(m, b.opsj, b.nj)
    _clear(jacobian, (b.n * b.n))
    for e in range(b.nnz):
        jacobian[0][jacobian[1] + (((b.row[0][b.row[1] + e] * b.n) + b.col[0][b.col[1] + e]))] += m.c[0][m.c[1] + ((b.entry[0][b.entry[1] + e] * m.orders))]


def pm_event(m, plan, n_pre, pre, now, n_reinit, active, state, value, n_flags, flags, rounds):
    fresh = _room((n_reinit + 1), 'd')
    bad = 0
    rounds[0][rounds[1]] = 1
    if (not fresh is not None):
        return 1
    rounds[0][rounds[1]] = 1
    while True:
        m.attempt = rounds[0][rounds[1]]
        m.unsettled = 0
        if (bad := pm_values_from(m, plan, 0)):
            break
        changed = m.unsettled
        for i in range(n_reinit):
            fresh[0][fresh[1] + i] = m.c[0][m.c[1] + ((value[0][value[1] + i] * m.orders))]
        for i in range(n_reinit):
            x = (m.c[0], m.c[1] + (state[0][state[1] + i] * m.orders))
            if (((m.c[0][m.c[1] + ((active[0][active[1] + i] * m.orders))] == 0.0) or (x[0][x[1]] == fresh[0][fresh[1] + i])) or (math.isnan(x[0][x[1]]) and math.isnan(fresh[0][fresh[1] + i]))):
                continue
            x[0][x[1]] = fresh[0][fresh[1] + i]
            changed = 1
        for i in range(n_pre):
            p = (m.c[0], m.c[1] + (pre[0][pre[1] + i] * m.orders))
            v = m.c[0][m.c[1] + ((now[0][now[1] + i] * m.orders))]
            if ((p[0][p[1]] != v) and (not (math.isnan(p[0][p[1]]) and math.isnan(v)))):
                p[0][p[1]] = v
                changed = 1
        for i in range(n_flags):
            f = (m.c[0], m.c[1] + (flags[0][flags[1] + i] * m.orders))
            if (f[0][f[1]] != 0.0):
                f[0][f[1]] = 0.0
                changed = 1
        if (not changed):
            break
        if (rounds[0][rounds[1]] > (20 if m.unsettled else 200)):
            bad = (m.unsettled if m.unsettled else (-1))
            break
        rounds[0][rounds[1]] += 1
    m.attempt = 0
    return bad


def integrate(m, k):
    r = _div(1.0, (k + 1))
    for i in range(m.n_chain):
        m.c[0][m.c[1] + ((m.chain_x[0][m.chain_x[1] + i] * m.orders)) + ((k + 1))] = (m.c[0][m.c[1] + ((m.chain_d[0][m.chain_d[1] + i] * m.orders)) + k] * r)


def solve_orders(m, b, top):
    f = b.lu
    n = b.n
    K = m.orders
    w = b.wide
    for i in range(n):
        u = (m.c[0], m.c[1] + (b.unknown[0][b.unknown[1] + i] * m.orders))
        for k in range(1, top + 1):
            u[0][u[1] + k] = 0.0
    series(m, b.opsk, b.nk, top)
    for i in range(n):
        x = (w[0], w[1] + (i * K))
        r = (m.c[0], m.c[1] + (b.residual[0][b.residual[1] + f.row_of[0][f.row_of[1] + i]] * m.orders))
        for k in range(1, top + 1):
            x[0][x[1] + k] = r[0][r[1] + k]
        for e in range(f.start[0][f.start[1] + i], f.diag[0][f.diag[1] + i]):
            v = f.val[0][f.val[1] + e]
            y = (w[0], w[1] + (f.col[0][f.col[1] + e] * K))
            for k in range(1, top + 1):
                x[0][x[1] + k] -= (v * y[0][y[1] + k])
    i = (n - 1)
    while (i >= 0):
        x = (w[0], w[1] + (i * K))
        u = (m.c[0], m.c[1] + (b.unknown[0][b.unknown[1] + f.col_of[0][f.col_of[1] + i]] * m.orders))
        for e in range((f.diag[0][f.diag[1] + i] + 1), f.start[0][f.start[1] + ((i + 1))]):
            v = f.val[0][f.val[1] + e]
            y = (w[0], w[1] + (f.col[0][f.col[1] + e] * K))
            for k in range(1, top + 1):
                x[0][x[1] + k] -= (v * y[0][y[1] + k])
        d = f.val[0][f.val[1] + f.diag[0][f.diag[1] + i]]
        for k in range(1, top + 1):
            x[0][x[1] + k] = _div(x[0][x[1] + k], d)
        for k in range(1, top + 1):
            u[0][u[1] + k] = (-x[0][x[1] + k])
        i -= 1
    series(m, b.opsd, b.nd, top)


def higher(m, p, top):
    for i in range(p.steps):
        if (p.kind[0][p.kind[1] + i] == 0):
            series(m, p.listk[0][p.listk[1] + i], p.lenk[0][p.lenk[1] + i], top)
        elif (p.kind[0][p.kind[1] + i] == 1):
            y = (m.c[0], m.c[1] + (p.arg[0][p.arg[1] + i] * m.orders))
            x = (m.c[0], m.c[1] + (p.list0[0][p.list0[1] + i][0][p.list0[0][p.list0[1] + i][1]] * m.orders))
            for k in range(1, top + 1):
                y[0][y[1] + k] = x[0][x[1] + k]
        else:
            b = m.blocks[p.arg[0][p.arg[1] + i]]
            if ((b.is_linear == 2) and (b.lu.ready == 1)):
                solve_orders(m, b, top)
            else:
                for k in range(1, top + 1):
                    solvek(m, b, k)


def pm_expand(m, plan, top):
    all = m.plans[plan]
    p = (all if (all.core < 0) else m.plans[all.core])
    if (top > 0):
        integrate(m, 0)
    for k in range(1, top + 1):
        for i in range(p.steps):
            if (p.kind[0][p.kind[1] + i] == 0):
                evalk(m, p.listk[0][p.listk[1] + i], p.lenk[0][p.lenk[1] + i], k)
            elif (p.kind[0][p.kind[1] + i] == 1):
                m.c[0][m.c[1] + ((p.arg[0][p.arg[1] + i] * m.orders)) + k] = m.c[0][m.c[1] + ((p.list0[0][p.list0[1] + i][0][p.list0[0][p.list0[1] + i][1]] * m.orders)) + k]
            else:
                solvek(m, m.blocks[p.arg[0][p.arg[1] + i]], k)
        if (k < top):
            integrate(m, k)
    if (all.core >= 0):
        higher(m, m.plans[all.tail], top)
    return 0


def pm_given(m, plan, top):
    bad = pm_values_from(m, plan, 0)
    if bad:
        return bad
    higher(m, m.plans[plan], top)
    return 0


def one_order(m, p, k):
    for i in range(p.steps):
        if (p.kind[0][p.kind[1] + i] == 0):
            evalk(m, p.listk[0][p.listk[1] + i], p.lenk[0][p.lenk[1] + i], k)
        elif (p.kind[0][p.kind[1] + i] == 1):
            m.c[0][m.c[1] + ((p.arg[0][p.arg[1] + i] * m.orders)) + k] = m.c[0][m.c[1] + ((p.list0[0][p.list0[1] + i][0][p.list0[0][p.list0[1] + i][1]] * m.orders)) + k]
        else:
            solvek(m, m.blocks[p.arg[0][p.arg[1] + i]], k)


def pm_order(m, plan, k):
    one_order(m, m.plans[plan], k)


def pm_jacobian(m, plan, n, x, d, out):
    p = m.plans[(plan if (m.plans[plan].core < 0) else m.plans[plan].core)]
    base = _room((n + 1), 'd')
    if (not base is not None):
        return
    for i in range(n):
        m.c[0][m.c[1] + ((x[0][x[1] + i] * m.orders)) + 1] = 0.0
    one_order(m, p, 1)
    for i in range(n):
        base[0][base[1] + i] = m.c[0][m.c[1] + ((d[0][d[1] + i] * m.orders)) + 1]
    for j in range(n):
        m.c[0][m.c[1] + ((x[0][x[1] + j] * m.orders)) + 1] = 1.0
        one_order(m, p, 1)
        for i in range(n):
            out[0][out[1] + (((i * n) + j))] = (m.c[0][m.c[1] + ((d[0][d[1] + i] * m.orders)) + 1] - base[0][base[1] + i])
        m.c[0][m.c[1] + ((x[0][x[1] + j] * m.orders)) + 1] = 0.0


def pm_project(m, most):
    for g in range(m.n_constraints):
        q = m.constraints[g]
        n = q.n
        r = q.m
        j = (q.a[0], q.a[1] + (r * r))
        before = math.inf
        for it in range(most):
            eval0(m, q.ops0, q.n0)
            eval0(m, q.opsj, q.nj)
            _clear(q.a, (r * (r + n)))
            for e in range(q.nnz):
                j[0][j[1] + (((q.row[0][q.row[1] + e] * n) + q.col[0][q.col[1] + e]))] += (m.c[0][m.c[1] + ((q.entry[0][q.entry[1] + e] * m.orders))] * q.weight[0][q.weight[1] + q.col[0][q.col[1] + e]])
            worst = 0.0
            for i in range(r):
                top = 0.0
                size = 0.0
                q.f[0][q.f[1] + i] = m.c[0][m.c[1] + ((q.residual[0][q.residual[1] + i] * m.orders))]
                for k in range(n):
                    v = abs(j[0][j[1] + (((i * n) + k))])
                    s = _div((v * abs(m.c[0][m.c[1] + ((q.state[0][q.state[1] + k] * m.orders))])), q.weight[0][q.weight[1] + k])
                    if (v > top):
                        top = v
                    if (s > size):
                        size = s
                if (top == 0.0):
                    return 1
                for k in range(n):
                    j[0][j[1] + (((i * n) + k))] = _div(j[0][j[1] + (((i * n) + k))], top)
                q.f[0][q.f[1] + i] = _div(q.f[0][q.f[1] + i], top)
                v = _div(abs(q.f[0][q.f[1] + i]), (_div(size, top) + 1e-3))
                if (not (v <= worst)):
                    worst = v
            if (not math.isfinite(worst)):
                return 1
            if ((worst < 2e-16) or (worst >= (0.5 * before))):
                break
            before = worst
            for i in range(r):
                for k in range(i + 1):
                    s = 0.0
                    for l in range(n):
                        s += (j[0][j[1] + (((i * n) + l))] * j[0][j[1] + (((k * n) + l))])
                    q.a[0][q.a[1] + (((i * r) + k))] = s
            for i in range(r):
                for k in range(i + 1):
                    s = q.a[0][q.a[1] + (((i * r) + k))]
                    for l in range(k):
                        s -= (q.a[0][q.a[1] + (((i * r) + l))] * q.a[0][q.a[1] + (((k * r) + l))])
                    if (i == k):
                        q.a[0][q.a[1] + (((i * r) + i))] = (_sqrt(s) if (s > 1e-13) else math.inf)
                    else:
                        q.a[0][q.a[1] + (((i * r) + k))] = _div(s, q.a[0][q.a[1] + (((k * r) + k))])
            for i in range(r):
                s = q.f[0][q.f[1] + i]
                for k in range(i):
                    s -= (q.a[0][q.a[1] + (((i * r) + k))] * q.f[0][q.f[1] + k])
                q.f[0][q.f[1] + i] = _div(s, q.a[0][q.a[1] + (((i * r) + i))])
            i = (r - 1)
            while (i >= 0):
                s = q.f[0][q.f[1] + i]
                for k in range((i + 1), r):
                    s -= (q.a[0][q.a[1] + (((k * r) + i))] * q.f[0][q.f[1] + k])
                q.f[0][q.f[1] + i] = _div(s, q.a[0][q.a[1] + (((i * r) + i))])
                i -= 1
            for l in range(n):
                s = 0.0
                for i in range(r):
                    s += (j[0][j[1] + (((i * n) + l))] * q.f[0][q.f[1] + i])
                m.c[0][m.c[1] + ((q.state[0][q.state[1] + l] * m.orders))] -= (s * q.weight[0][q.weight[1] + l])
    return 0


def horner(p, n, s):
    v = 0.0
    k = (n - 1)
    while (k >= 0):
        v = ((v * s) + p[0][p[1] + k])
        k -= 1
    return v


def below(p, n, lo, hi, tol, depth, room, patience):
    patience[0][patience[1]] -= 1
    if (patience[0][patience[1]] < 0):
        return 2.0
    mid = (0.5 * (lo + hi))
    half = (0.5 * (hi - lo))
    q = room
    _copy(q, p, n)
    for i in range((n - 1)):
        k = (n - 2)
        while (k >= i):
            q[0][q[1] + k] += (mid * q[0][q[1] + ((k + 1))])
            k -= 1
    spread = 0.0
    f = half
    k = 1
    while (k < n):
        spread += (abs(q[0][q[1] + k]) * f)
        k += 1
        f *= half
    if ((q[0][q[1]] - spread) >= (-tol)):
        return 2.0
    v = horner(p, n, lo)
    if (v < (-tol)):
        return lo
    if (depth == 0):
        return (hi if (horner(p, n, hi) < (-tol)) else 2.0)
    r = below(p, n, lo, mid, tol, (depth - 1), room, patience)
    if (r <= 1.0):
        return r
    return below(p, n, mid, hi, tol, (depth - 1), room, patience)


def leaves(p, n, tol, room):
    rest = 0.0
    for k in range(1, n):
        rest += abs(p[0][p[1] + k])
    if ((p[0][p[1]] - rest) >= (-tol)):
        return 2.0
    from_ = 0.0
    if ((((p[0][p[1]] < 0.0) and (p[0][p[1]] > ((-(1e-6)) * rest))) and (n > 1)) and (p[0][p[1] + 1] > 0.0)):
        s = _div(((-2.0) * p[0][p[1]]), p[0][p[1] + 1])
        if ((s < 1e-3) and (horner(p, n, s) > 0.0)):
            from_ = s
    patience = _room(1, 'i')
    patience[0][0] = 4000
    hi = below(p, n, from_, 1.0, tol, 40, room, patience)
    if (hi > 1.0):
        return 2.0
    lo = from_
    if (horner(p, n, from_) <= 0.0):
        probe = hi
        up = 0
        i = 0
        while ((i < 40) and (not up)):
            probe *= 0.5
            if (horner(p, n, probe) > 0.0):
                up = 1
            i += 1
        if (not up):
            return 0.0
        lo = probe
    i = 0
    while ((i < 100) and ((hi - lo) > (1e-16 * hi))):
        mid = (0.5 * (lo + hi))
        if (horner(p, n, mid) >= 0.0):
            lo = mid
        else:
            hi = mid
        i += 1
    return hi


def displace(p, n, shift):
    if (shift == 0.0):
        return
    for i in range((n - 1)):
        k = (n - 2)
        while (k >= i):
            p[0][p[1] + k] += (shift * p[0][p[1] + ((k + 1))])
            k -= 1


def pm_crossing(m, top, h, back, when, next):
    shift = _div((-back), h)
    now = _div((abs(m.c[0][m.c[1] + ((m.clock * m.orders))]) * 2.220446049250313e-16), (h if (h > 0.0) else 1.0))
    n = (top + 1)
    first = 2.0
    p = m.poly
    room = (p[0], p[1] + n)
    for r in range(m.n_rel):
        when[0][when[1] + r] = 2.0
        i = m.rel_op[0][m.rel_op[1] + r]
        if ((i < 0) or (m.quiet[0][m.quiet[1] + r] == 2)):
            continue
        op = m.op[0][m.op[1] + i]
        a = (m.c[0], m.c[1] + (m.a[0][m.a[1] + i] * m.orders))
        b = (m.c[0], m.c[1] + (m.b[0][m.b[1] + i] * m.orders))
        if (not math.isnan(m.hint[0][m.hint[1] + r])):
            m.mode[0][m.mode[1] + r] = m.hint[0][m.hint[1] + r]
        f = 1.0
        big = 0.0
        moving = 0.0
        if ((((op == 39) or (op == 40)) or (op == 43)) or (op == 44)):
            lo = _room(1, 'd')
            hi = _room(1, 'd')
            origin = _room(1, 'd')
            q = _room(4, 'd')
            k = 0
            while (k < n):
                p[0][p[1] + k] = (a[0][a[1] + k] * f)
                big += abs(p[0][p[1] + k])
                if k:
                    moving += abs(p[0][p[1] + k])
                k += 1
                f *= h
            displace(p, n, shift)
            if (big < ((4e12 * now) * moving)):
                big = ((4e12 * now) * moving)
            m.scale[0][m.scale[1] + r] = big
            mode = m.mode[0][m.mode[1] + r]
            if (op == 39):
                lo[0][0] = mode
                hi[0][0] = (mode + 1.0)
            elif (op == 43):
                w = m.history[m.x[0][m.x[1] + i]]
                history_borders(w, _int(mode), lo, hi)
                if ((mode >= (w.n - 1)) and (not ((w.steady and w.n) and (w.coef[0][w.coef[1] + (((w.n - 1) * m.orders))] == m.c[0][m.c[1] + ((w.source * m.orders))])))):
                    hi[0][0] = (m.c[0][m.c[1] + ((m.b[0][m.b[1] + i] * m.orders))] - back)
            elif (op == 44):
                w = m.belts[m.x[0][m.x[1] + i]]
                lo[0][0] = (-math.inf)
                hi[0][0] = math.inf
                if (w.from_where < 3):
                    one = belt_place(m, w, 0)
                    two = belt_place(m, w, 1)
                    if w.far:
                        hi[0][0] = _fmin(_fmax(one, two), w.edge)
                    else:
                        lo[0][0] = _fmax(_fmin(one, two), w.edge)
            else:
                curve_data(m.curves[m.x[0][m.x[1] + i]], mode, lo, hi, origin, q)
            keep = p[0][p[1]]
            up = 2.0
            down = 2.0
            tol = _fmax((1e-13 * big), (m.noise[0][m.noise[1] + r] * m.loose))
            if math.isfinite(lo[0][0]):
                p[0][p[1]] = (keep - lo[0][0])
                down = leaves(p, n, tol, room)
            if math.isfinite(hi[0][0]):
                for k in range(1, n):
                    p[0][p[1] + k] = (-p[0][p[1] + k])
                p[0][p[1]] = (hi[0][0] - keep)
                up = leaves(p, n, tol, room)
                if (((((up > 1.0) and (abs(p[0][p[1]]) <= (1e-13 * big))) and (n > 1)) and (p[0][p[1] + 1] == 0.0)) and (op == 40)):
                    up = 2.0
            when[0][when[1] + r] = (up if (up < down) else down)
            if (when[0][when[1] + r] <= 1.0):
                if (op == 44):
                    next[0][next[1] + r] = (mode + 1.0)
                elif ((op == 39) or (op == 43)):
                    next[0][next[1] + r] = ((mode + 1.0) if (up < down) else (mode - 1.0))
                elif (up < down):
                    next[0][next[1] + r] = curve_piece(m.curves[m.x[0][m.x[1] + i]], hi[0][0])
                else:
                    w = m.curves[m.x[0][m.x[1] + i]]
                    k = (mode - 1.0)
                    l = _room(1, 'd')
                    u = _room(1, 'd')
                    o = _room(1, 'd')
                    if (lo[0][0] <= w.start):
                        k = ((-2.0) - 1e9)
                    else:
                        for t in range(3):
                            curve_data(w, k, l, u, o, q)
                            if (u[0][0] > l[0][0]):
                                break
                            k -= 1.0
                    next[0][next[1] + r] = k
        else:
            if (m.noise[0][m.noise[1] + r] < 0.0):
                v = compares(op, a[0][a[1]], b[0][b[1]])
                m.scale[0][m.scale[1] + r] = (abs(a[0][a[1]]) + abs(b[0][b[1]]))
                if (v != m.mode[0][m.mode[1] + r]):
                    first = 0.0
                    when[0][when[1] + r] = first
                    next[0][next[1] + r] = v
                continue
            sign = (1.0 if ((op == 30) or (op == 31)) else (-1.0))
            if (m.mode[0][m.mode[1] + r] == 0.0):
                sign = (-sign)
            sum = 0.0
            k = 0
            while (k < n):
                p[0][p[1] + k] = ((sign * (b[0][b[1] + k] - a[0][a[1] + k])) * f)
                sum += abs(p[0][p[1] + k])
                if k:
                    moving += abs(p[0][p[1] + k])
                big += ((abs(a[0][a[1] + k]) + abs(b[0][b[1] + k])) * f)
                k += 1
                f *= h
            displace(p, n, shift)
            moving *= now
            if (big < (4e12 * moving)):
                big = (4e12 * moving)
            m.scale[0][m.scale[1] + r] = big
            least = ((1e-13 * sum) + (1e-15 * big))
            if ((op == 34) or (op == 35)):
                change = 0.0
                for k in range(1, n):
                    change += abs(p[0][p[1] + k])
                if ((((m.mode[0][m.mode[1] + r] != 0.0) == (op == 34)) and (change > least)) and (change > m.noise[0][m.noise[1] + r])):
                    first = 0.0
                    when[0][when[1] + r] = first
                    next[0][next[1] + r] = (op == 35)
                continue
            if (least < m.noise[0][m.noise[1] + r]):
                least = m.noise[0][m.noise[1] + r]
            if (least < (2.0 * moving)):
                least = (2.0 * moving)
            when[0][when[1] + r] = leaves(p, n, least, room)
            next[0][next[1] + r] = (m.mode[0][m.mode[1] + r] == 0.0)
        if (when[0][when[1] + r] < first):
            first = when[0][when[1] + r]
    return first


def is_noise(x, top, s, most):
    f = 1.0
    low = 0.0
    high = 0.0
    for k in range(1, top + 1):
        f *= s
        if ((k >= (top - 5)) and (k < (top - 1))):
            low = _fmax(low, (abs(x[0][x[1] + k]) * f))
        if (k >= (top - 1)):
            high = _fmax(high, (abs(x[0][x[1] + k]) * f))
    return (((top > 6) and (low <= (10.0 * high))) and (high <= most))


def is_nothing(m, i, top, s):
    x = (m.c[0], m.c[1] + (m.watch[0][m.watch[1] + i] * m.orders))
    most = (1e-9 * abs(m.rest[0][m.rest[1] + i]))
    if (((not (abs(x[0][x[1]]) <= most)) or (not ((abs(x[0][x[1] + 1]) * s) <= most))) or (not (((abs(x[0][x[1] + 2]) * s) * s) <= most))):
        return 0
    if ((not is_noise(x, top, s, math.inf)) or (not is_noise(x, top, (s / 64.0), math.inf))):
        return 0
    for k in range(1, top + 1):
        x[0][x[1] + k] = 0.0
    return 1


def step_size(m, top, tol, cap, whole):
    h = cap
    for i in range(m.n_chain):
        x = (m.c[0], m.c[1] + (m.chain_x[0][m.chain_x[1] + i] * m.orders))
        allow = (tol * (abs(x[0][x[1]]) + m.abs_tol[0][m.abs_tol[1] + i]))
        for k in range((top - 1), top + 1):
            v = abs(x[0][x[1] + k])
            if math.isnan(v):
                return math.nan
            if ((v > 0.0) and (k > 0)):
                s = _pow(_div(allow, v), _div(1.0, k))
                if (s < h):
                    h = s
    most = h
    brief = h
    for i in range(m.n_watch):
        x = (m.c[0], m.c[1] + (m.watch[0][m.watch[1] + i] * m.orders))
        v = abs(x[0][x[1]])
        if ((v > m.size[0][m.size[1] + i]) and math.isfinite(v)):
            m.size[0][m.size[1] + i] = v
        allow = ((m.watch_tol * (m.size[0][m.size[1] + i] + m.floor_[0][m.floor_[1] + i])) + m.haze[0][m.haze[1] + i])
        k = (top - 1)
        while ((k <= top) and (k > 0)):
            v = abs(x[0][x[1] + k])
            if ((math.isnan(v) and math.isfinite(x[0][x[1]])) and (not m.lenient)):
                return math.nan
            if ((v > 0.0) and math.isfinite(v)):
                now = (brief if m.shown[0][m.shown[1] + i] else h)
                p = v
                limit = allow
                for j in range(k):
                    p *= now
                if (p > limit):
                    if is_nothing(m, i, top, now):
                        break
                    s = _pow(_div(allow, v), _div(1.0, k))
                    if (s < now):
                        if m.shown[0][m.shown[1] + i]:
                            brief = s
                        else:
                            h = s
            k += 1
    m.usual = h
    if (brief < (0.01 * h)):
        brief = (0.01 * h)
    if (brief < h):
        h = brief
        for i in range(m.n_watch):
            if m.shown[0][m.shown[1] + i]:
                x = (m.c[0], m.c[1] + (m.watch[0][m.watch[1] + i] * m.orders))
                v = 0.0
                f = 1.0
                for k in range(1, top + 1):
                    f *= h
                    v = _fmax(v, (0.0 if (k < (top - 1)) else (abs(x[0][x[1] + k]) * f)))
                if (not (v <= (((1e2 * m.watch_tol) * (m.size[0][m.size[1] + i] + m.floor_[0][m.floor_[1] + i])) + m.haze[0][m.haze[1] + i]))):
                    for k in range(1, top + 1):
                        x[0][x[1] + k] = 0.0
    if (h > (1e-3 * most)):
        m.last_cut = 0.0
        m.coarse = m.last_cut
        return h
    if (h < (2.0 * m.last_cut)):
        m.coarse = (1e-9 if (m.coarse == 0.0) else ((30.0 * m.coarse) if (m.coarse < 1e-4) else 1e-3))
    if (h < (m.coarse * whole)):
        h = _fmin((m.coarse * whole), cap)
    least = (4e-15 * (m.unit + abs(m.c[0][m.c[1] + ((m.clock * m.orders))])))
    if (h < least):
        h = (least if (least < (1e-3 * most)) else (1e-3 * most))
    m.last_cut = h
    return h


def watched(m, top, half, which):
    worst = 0.0
    which[0][which[1]] = (-1)
    for i in range(m.n_watch):
        x = (m.c[0], m.c[1] + (m.watch[0][m.watch[1] + i] * m.orders))
        v = abs(x[0][x[1]])
        f = 1.0
        if ((v > m.size[0][m.size[1] + i]) and math.isfinite(v)):
            m.size[0][m.size[1] + i] = v
        large = m.size[0][m.size[1] + i]
        for k in range(m.terms[0][m.terms[1] + i], m.terms[0][m.terms[1] + ((i + 1))]):
            large = _fmax(large, abs(m.c[0][m.c[1] + ((m.term[0][m.term[1] + k] * m.orders))]))
        for k in range(1, top):
            f *= half
        v = ((abs(x[0][x[1] + ((top - 1))]) * f) + ((abs(x[0][x[1] + top]) * f) * half))
        allow = ((m.watch_tol * (large + m.floor_[0][m.floor_[1] + i])) + m.haze[0][m.haze[1] + i])
        if (m.slope_of[0][m.slope_of[1] + i] >= 0):
            allow += _div((1e-12 * abs(m.c[0][m.c[1] + ((m.slope_of[0][m.slope_of[1] + i] * m.orders))])), half)
        v = _div(v, allow)
        if ((v > 1.0) and is_nothing(m, i, top, half)):
            continue
        if (m.slaved[0][m.slaved[1] + i] and (m.rest[0][m.rest[1] + i] > 0.0)):
            continue
        if (math.isfinite(v) and (v > worst)):
            worst = v
            which[0][which[1]] = i
    return ((0.9 * _pow(worst, _div((-1.0), top))) if (worst > 0.0) else 10.0)


def move(m, top, h):
    for i in range(m.n_chain):
        x = (m.c[0], m.c[1] + (m.chain_x[0][m.chain_x[1] + i] * m.orders))
        x[0][x[1]] = horner(x, (top + 1), h)


def pm_move(m, top, h):
    move(m, top, h)


def pm_step_size(m, top, tol, cap):
    return step_size(m, top, tol, cap, cap)


def foresee(m, top, s):
    for i in range(m.n_watch):
        m.guess[0][m.guess[1] + i] = horner((m.c[0], m.c[1] + (m.watch[0][m.watch[1] + i] * m.orders)), (top + 1), s)


def surprised(m, plan, length):
    last = (m.tries >= 8)
    found = 0
    m.hazy = 0
    for i in range(m.n_watch):
        if (not math.isfinite(m.guess[0][m.guess[1] + i])):
            return 0
    if pm_values_from(m, plan, 0):
        m.tries = 0
        return m.tries
    for i in range(m.n_watch):
        v = m.c[0][m.c[1] + ((m.watch[0][m.watch[1] + i] * m.orders))]
        d = abs((v - m.guess[0][m.guess[1] + i]))
        most = (1e3 * m.watch_tol)
        if (not (d <= (most * (_fmax(m.size[0][m.size[1] + i], abs(v)) + m.floor_[0][m.floor_[1] + i])))):
            m.hazy = 1
        if (math.isfinite(v) and (d <= ((most * (_fmax(m.size[0][m.size[1] + i], abs(v)) + m.floor_[0][m.floor_[1] + i])) + m.haze[0][m.haze[1] + i]))):
            if (m.haze[0][m.haze[1] + i] > 0.0):
                m.jumps[0][m.jumps[1] + i] = (0 if (d > (1e-3 * m.haze[0][m.haze[1] + i])) else (m.jumps[0][m.jumps[1] + i] + 1))
                m.haze[0][m.haze[1] + i] *= (0.98 if (m.jumps[0][m.jumps[1] + i] < 10) else (0.1 if (m.haze[0][m.haze[1] + i] > (1e-3 * m.watch_tol)) else 0.0))
            continue
        if m.shown[0][m.shown[1] + i]:
            if ((m.tries >= 4) and math.isfinite(d)):
                m.haze[0][m.haze[1] + i] = _fmax(m.haze[0][m.haze[1] + i], (8.0 * d))
            if ((m.tries >= 4) or (length <= (0.04 * m.usual))):
                continue
        found = 1
        if (math.isfinite(d) and (d > m.off[0][m.off[1] + i])):
            m.off[0][m.off[1] + i] = d
        if (not last):
            break
        m.jumps[0][m.jumps[1] + i] = (m.jumps[0][m.jumps[1] + i] + 1)
        if (math.isfinite(d) and (((m.rest[0][m.rest[1] + i] > 0.0) or (d <= (1e-3 * m.size[0][m.size[1] + i]))) or (m.jumps[0][m.jumps[1] + i] > 3))):
            m.floor_[0][m.floor_[1] + i] += _div((4.0 * m.off[0][m.off[1] + i]), most)
    if ((not found) or last):
        if m.tries:
            _clear(m.off, m.n_watch)
        m.tries = 0
        return m.tries
    m.tries += 1
    return 1


def untimely(m, when, next, first):
    for r in range(m.n_rel):
        i = m.rel_op[0][m.rel_op[1] + r]
        if ((i < 0) or (not (when[0][when[1] + r] <= (first + 1e-12)))):
            continue
        op = m.op[0][m.op[1] + i]
        a = m.c[0][m.c[1] + ((m.a[0][m.a[1] + i] * m.orders))]
        mode = m.mode[0][m.mode[1] + r]
        size = abs(a)
        if (op == 39):
            left = (((mode + 1.0) - a) if (next[0][next[1] + r] > mode) else (a - mode))
        elif ((((op == 30) or (op == 31)) or (op == 32)) or (op == 33)):
            b = m.c[0][m.c[1] + ((m.b[0][m.b[1] + i] * m.orders))]
            left = ((b - a) if (((op == 30) or (op == 31)) == (mode != 0.0)) else (a - b))
            size += abs(b)
        else:
            continue
        if (left > ((1e-12 * size) + m.noise[0][m.noise[1] + r])):
            return 1
    return 0


def forget_last(m):
    for i in range(m.n_history):
        m.history[i].n = m.history[i].before
        m.history[i].until = m.history[i].once


def course(m, top, h, back, least):
    s = h
    m.loud = 0
    for i in range(m.n_links):
        l = m.links[i]
        if (((not l.sub is not None) or (l.order < 1)) or (not l.sub.n_rel)):
            continue
        first = pm_crossing(l.sub, l.order, h, back, l.when, l.next)
        if (first <= 1.0):
            l.beyond = (((32.0 * l.beyond) if (l.beyond > 0.0) else 1e-9) if (first <= 1e-9) else 0.0)
            t = ((first + (l.beyond if (l.beyond > 0.0) else 1e-13)) * h)
            if (t < s):
                s = t
                m.loud = l.loud
        else:
            l.beyond = 0.0
    for i in range(m.n_belts):
        w = m.belts[i]
        if ((w.from_where != 1) and (w.from_where != 2)):
            continue
        r = (m.c[0], m.c[1] + (w.out * m.orders))
        for k in range((top - 1), top + 1):
            t = (_pow(_div((1e-11 * (m.unit + abs(r[0][r[1]]))), abs(r[0][r[1] + k])), _div(1.0, k)) + back)
            if (t < s):
                s = t
                m.loud = 0
    return (least if (s < least) else s)


def across(m, top, h):
    for i in range(m.n_chain):
        x = (m.c[0], m.c[1] + (m.chain_x[0][m.chain_x[1] + i] * m.orders))
        if (not (((abs(x[0][x[1] + 1]) * h) <= (1e-7 * (abs(x[0][x[1]]) + m.abs_tol[0][m.abs_tol[1] + i]))) or (abs(x[0][x[1] + 1]) <= (1.5 * abs(m.first_slope[0][m.first_slope[1] + i]))))):
            return 0
    for i in range(m.n_chain):
        m.left[0][m.left[1] + i] = m.c[0][m.c[1] + ((m.chain_x[0][m.chain_x[1] + i] * m.orders)) + 1]
    for i in range(m.n_watch):
        x = (m.c[0], m.c[1] + (m.watch[0][m.watch[1] + i] * m.orders))
        for k in range(1, top + 1):
            x[0][x[1] + k] = 0.0
    for i in range(m.n_chain):
        x = (m.c[0], m.c[1] + (m.chain_x[0][m.chain_x[1] + i] * m.orders))
        x[0][x[1] + 1] = m.left[0][m.left[1] + i]
        for k in range(2, top + 1):
            x[0][x[1] + k] = 0.0
    return 1


def pm_run(m, plan, clock, stop, top, tol, cap, least, most, n_keep, keep, begin, length, store, when, next, why):
    done = 0
    t = (m.c[0], m.c[1] + (clock * m.orders))
    limit = math.inf
    m.clock = clock
    for k in range(1, m.orders):
        t[0][t[1] + k] = (k == 1)
    why[0][why[1]] = 2
    while (done < most):
        if m.full:
            why[0][why[1]] = 5
            break
        left = (stop - t[0][t[1]])
        if (left <= 0.0):
            why[0][why[1]] = 0
            break
        if pm_values(m, plan):
            why[0][why[1]] = 3
            break
        m.brief = math.inf
        pm_expand(m, plan, top)
        h = step_size(m, top, tol, _fmin(_fmin(cap, limit), left), _fmin(cap, left))
        if math.isnan(h):
            why[0][why[1]] = 6
            break
        m.shrunk = ((m.shrunk + 1) if ((h < (0.8 * m.last_h)) and (h < (1e-10 * (m.unit + abs(t[0][t[1]]))))) else 0)
        m.last_h = h
        if (m.shrunk == 1):
            for i in range(m.n_chain):
                m.first_slope[0][m.first_slope[1] + i] = m.c[0][m.c[1] + ((m.chain_x[0][m.chain_x[1] + i] * m.orders)) + 1]
        jump = (1e-10 * (m.unit + abs(t[0][t[1]])))
        over = (((m.shrunk >= 5) and (jump < left)) and across(m, top, jump))
        if over:
            h = jump
            m.shrunk = 0
        if ((not (h > (least * (m.unit + abs(t[0][t[1]]))))) and (h < left)):
            why[0][why[1]] = 4
            break
        if ((left - h) < (0.02 * h)):
            h = left
        cut = over
        m.loud = 0
        if (m.brief < h):
            h = m.brief
            cut = 1
        if ((m.n_links + m.n_belts) and (not over)):
            s = course(m, top, h, 0.0, (4e-16 * (m.unit + abs(t[0][t[1]]))))
            if (s < h):
                h = s
                cut = 1
        first = (2.0 if over else pm_crossing(m, top, h, 0.0, when, next))
        hit = (first <= 1.0)
        taken = ((first * h) if hit else h)
        begin[0][begin[1] + done] = t[0][t[1]]
        length[0][length[1] + done] = taken
        for i in range(n_keep):
            _copy((store[0], store[1] + (((done * n_keep) + i) * (top + 1))), (m.c[0], m.c[1] + (keep[0][keep[1] + i] * m.orders)), (top + 1))
        if hit:
            for r in range(m.n_rel):
                when[0][when[1] + r] = (1.0 if (when[0][when[1] + r] <= (first + 1e-12)) else 0.0)
        done += 1
        if (taken > 0.0):
            remember(m, t[0][t[1]], t[0][t[1]], (t[0][t[1]] + taken))
        tiny = ((100.0 * least) * (m.unit + abs(t[0][t[1]])))
        check = (((not cut) and (taken > tiny)) and ((taken > (1e-9 * cap)) or (hit and (m.coarse > 0.0))))
        if check:
            foresee(m, top, taken)
        for i in range(m.n_chain):
            m.left[0][m.left[1] + i] = m.c[0][m.c[1] + ((m.chain_x[0][m.chain_x[1] + i] * m.orders))]
        move(m, top, taken)
        t[0][t[1]] = (stop if ((not hit) and (h == left)) else (t[0][t[1]] + taken))
        if (((not hit) and m.n_constraints) and pm_project(m, 4)):
            why[0][why[1]] = 3
            break
        wrong = (check and surprised(m, plan, taken))
        if (hit and (not wrong)):
            why[0][why[1]] = 1
            break
        if wrong:
            done -= 1
            for i in range(m.n_chain):
                m.c[0][m.c[1] + ((m.chain_x[0][m.chain_x[1] + i] * m.orders))] = m.left[0][m.left[1] + i]
            t[0][t[1]] = begin[0][begin[1] + done]
            limit = _fmax((0.25 * taken), tiny)
            forget_last(m)
        else:
            limit *= 4.0
        if ((cut and (not wrong)) and m.loud):
            why[0][why[1]] = 8
            break
    return done


def pm_stiff_new(s, top, n, free_, slope_, all, state, usual, abs_, project, full, last, kind, value, vectors, back):
    q = Stiff()
    if (not q is not None):
        return None
    q.s = s
    q.top = top
    q.n = n
    q.all = all
    q.free = ints(free_, n)
    q.slope = ints(slope_, n)
    q.state = ints(state, all)
    q.usual = reals(usual, all)
    q.abs = reals(abs_, n)
    q.project = reals(project, (s * (top + 1)))
    q.full = reals(full, (s * (top + 1)))
    q.last = reals(last, (top + 1))
    q.kind = ints(kind, s)
    q.value = reals(value, (2 * s))
    q.vectors = reals(vectors, ((2 * s) * s))
    q.back = reals(back, ((2 * s) * s))
    q.jac = _room(((n * n) + 1), 'd')
    q.lu = _room(((((2 * s) * n) * n) + 1), 'd')
    q.pivot = _room(((s * n) + 1), 'i')
    m = (top + 1)
    q.a = _room(((s * n) + 1), 'd')
    q.coef = _room(((m * n) + 1), 'd')
    q.f = _room(((m * n) + 1), 'd')
    q.r = _room(((s * n) + 1), 'd')
    q.w = _room((((2 * s) * n) + 1), 'd')
    q.start = _room((n + 1), 'd')
    q.before = _room((all + 1), 'd')
    q.last_coef = _room(((m * n) + 1), 'd')
    q.unit = _room((m + 1), 'd')
    q.tmp = _room((((4 * n) + m) + 1), 'd')
    q.noise = _room((n + 1), 'd')
    q.shift = _room((n + 1), 'd')
    q.lu_h = (-1.0)
    q.wait = 3
    q.seen = None
    return q


def pm_stiff_free(q):
    if (not q is not None):
        return


def pm_stiff_forget(q):
    q.have_jac = 0
    q.last_half = 0.0
    q.lu_h = (-1.0)


def pm_stiff_counts(q, out):
    out[0][out[1]] = q.tried
    out[0][out[1] + 1] = q.taken
    out[0][out[1] + 2] = q.rounds
    out[0][out[1] + 3] = q.jacobians


def complex_factor(a, pivot, n):
    for k in range(n):
        p = k
        top = (-1.0)
        for i in range(k, n):
            v = (abs(a[0][a[1] + ((2 * ((i * n) + k)))]) + abs(a[0][a[1] + (((2 * ((i * n) + k)) + 1))]))
            if (v > top):
                top = v
                p = i
        pivot[0][pivot[1] + k] = p
        if ((not (top > 0.0)) or (not math.isfinite(top))):
            return 1
        if (p != k):
            for j in range((2 * n)):
                t = a[0][a[1] + ((((2 * k) * n) + j))]
                a[0][a[1] + ((((2 * k) * n) + j))] = a[0][a[1] + ((((2 * p) * n) + j))]
                a[0][a[1] + ((((2 * p) * n) + j))] = t
        re = a[0][a[1] + ((2 * ((k * n) + k)))]
        im = a[0][a[1] + (((2 * ((k * n) + k)) + 1))]
        d = ((re * re) + (im * im))
        ir = _div(re, d)
        ii = _div((-im), d)
        for i in range((k + 1), n):
            row = (a[0], a[1] + ((2 * i) * n))
            up = (a[0], a[1] + ((2 * k) * n))
            x = row[0][row[1] + ((2 * k))]
            y = row[0][row[1] + (((2 * k) + 1))]
            if ((x == 0.0) and (y == 0.0)):
                continue
            lr = ((x * ir) - (y * ii))
            li = ((x * ii) + (y * ir))
            row[0][row[1] + ((2 * k))] = lr
            row[0][row[1] + (((2 * k) + 1))] = li
            for j in range((k + 1), n):
                row[0][row[1] + ((2 * j))] -= ((lr * up[0][up[1] + ((2 * j))]) - (li * up[0][up[1] + (((2 * j) + 1))]))
                row[0][row[1] + (((2 * j) + 1))] -= ((lr * up[0][up[1] + (((2 * j) + 1))]) + (li * up[0][up[1] + ((2 * j))]))
    return 0


def complex_solve(a, pivot, n, x):
    for k in range(n):
        if (pivot[0][pivot[1] + k] != k):
            p = pivot[0][pivot[1] + k]
            r = x[0][x[1] + ((2 * k))]
            i = x[0][x[1] + (((2 * k) + 1))]
            x[0][x[1] + ((2 * k))] = x[0][x[1] + ((2 * p))]
            x[0][x[1] + (((2 * k) + 1))] = x[0][x[1] + (((2 * p) + 1))]
            x[0][x[1] + ((2 * p))] = r
            x[0][x[1] + (((2 * p) + 1))] = i
    for i in range(n):
        r = x[0][x[1] + ((2 * i))]
        m = x[0][x[1] + (((2 * i) + 1))]
        row = (a[0], a[1] + ((2 * i) * n))
        for j in range(i):
            r -= ((row[0][row[1] + ((2 * j))] * x[0][x[1] + ((2 * j))]) - (row[0][row[1] + (((2 * j) + 1))] * x[0][x[1] + (((2 * j) + 1))]))
            m -= ((row[0][row[1] + ((2 * j))] * x[0][x[1] + (((2 * j) + 1))]) + (row[0][row[1] + (((2 * j) + 1))] * x[0][x[1] + ((2 * j))]))
        x[0][x[1] + ((2 * i))] = r
        x[0][x[1] + (((2 * i) + 1))] = m
    i = (n - 1)
    while (i >= 0):
        r = x[0][x[1] + ((2 * i))]
        m = x[0][x[1] + (((2 * i) + 1))]
        row = (a[0], a[1] + ((2 * i) * n))
        for j in range((i + 1), n):
            r -= ((row[0][row[1] + ((2 * j))] * x[0][x[1] + ((2 * j))]) - (row[0][row[1] + (((2 * j) + 1))] * x[0][x[1] + (((2 * j) + 1))]))
            m -= ((row[0][row[1] + ((2 * j))] * x[0][x[1] + (((2 * j) + 1))]) + (row[0][row[1] + (((2 * j) + 1))] * x[0][x[1] + ((2 * j))]))
        re = row[0][row[1] + ((2 * i))]
        im = row[0][row[1] + (((2 * i) + 1))]
        d = ((re * re) + (im * im))
        x[0][x[1] + ((2 * i))] = _div(((r * re) + (m * im)), d)
        x[0][x[1] + (((2 * i) + 1))] = _div(((m * re) - (r * im)), d)
        i -= 1


def stiff_factor(q, half):
    n = q.n
    for e in range(q.s):
        if (q.kind[0][q.kind[1] + e] == 2):
            continue
        a = (q.lu[0], q.lu[1] + (((2 * e) * n) * n))
        re = (half * q.value[0][q.value[1] + ((2 * e))])
        im = (half * q.value[0][q.value[1] + (((2 * e) + 1))])
        for i in range((n * n)):
            a[0][a[1] + ((2 * i))] = ((-re) * q.jac[0][q.jac[1] + i])
            a[0][a[1] + (((2 * i) + 1))] = ((-im) * q.jac[0][q.jac[1] + i])
        for i in range(n):
            a[0][a[1] + ((2 * ((i * n) + i)))] += 1.0
        if complex_factor(a, (q.pivot[0], q.pivot[1] + (e * n)), n):
            return 1
    return 0


def stiff_series(m, q, plan):
    n = q.n
    K = (q.top + 1)
    s = q.s
    for i in range(n):
        x = (m.c[0], m.c[1] + (q.free[0][q.free[1] + i] * m.orders))
        for k in range(K):
            v = (q.start[0][q.start[1] + i] if (k == 0) else 0.0)
            for j in range(s):
                v += (q.full[0][q.full[1] + (((k * s) + j))] * q.a[0][q.a[1] + (((j * n) + i))])
            q.coef[0][q.coef[1] + (((k * n) + i))] = v
            x[0][x[1] + k] = _div(v, q.unit[0][q.unit[1] + k])
    if pm_given(m, (plan if (m.plans[plan].core < 0) else m.plans[plan].core), q.top):
        return 1
    for i in range(n):
        d = (m.c[0], m.c[1] + (q.slope[0][q.slope[1] + i] * m.orders))
        for k in range(K):
            v = (d[0][d[1] + k] * q.unit[0][q.unit[1] + k])
            if (not math.isfinite(v)):
                return 2
            q.f[0][q.f[1] + (((k * n) + i))] = v
    return 0


def stiff_restore(m, q, clock, t):
    for i in range(q.all):
        x = (m.c[0], m.c[1] + (q.state[0][q.state[1] + i] * m.orders))
        _clear(x, m.orders)
        x[0][x[1]] = q.before[0][q.before[1] + i]
    for i in range(m.n_blocks):
        b = m.blocks[i]
        for k in range(b.n):
            m.c[0][m.c[1] + ((b.unknown[0][b.unknown[1] + k] * m.orders))] = b.good[0][b.good[1] + k]
    m.c[0][m.c[1] + ((clock * m.orders))] = t


def keep_unknowns(m):
    for i in range(m.n_blocks):
        b = m.blocks[i]
        for k in range(b.n):
            b.good[0][b.good[1] + k] = m.c[0][m.c[1] + ((b.unknown[0][b.unknown[1] + k] * m.orders))]


def joined(m, q, half, tol):
    for i in range(q.all):
        d = abs((horner((m.c[0], m.c[1] + (q.state[0][q.state[1] + i] * m.orders)), (q.top + 1), (-half)) - q.before[0][q.before[1] + i]))
        if (not (d <= ((1e5 * tol) * (abs(q.before[0][q.before[1] + i]) + q.usual[0][q.usual[1] + i])))):
            return 0
    return 1


def stiff_step(m, q, plan, clock, t, h, tol, proposal):
    n = q.n
    s = q.s
    K = (q.top + 1)
    half = (0.5 * h)
    q.tried += 1
    scale = q.tmp
    for i in range(n):
        q.start[0][q.start[1] + i] = m.c[0][m.c[1] + ((q.free[0][q.free[1] + i] * m.orders))]
        scale[0][scale[1] + i] = (tol * (abs(q.start[0][q.start[1] + i]) + q.abs[0][q.abs[1] + i]))
        if (q.noise[0][q.noise[1] + i] > 0.0):
            scale[0][scale[1] + i] += (q.noise[0][q.noise[1] + i] if (q.noise[0][q.noise[1] + i] < (1e3 * scale[0][scale[1] + i])) else (1e3 * scale[0][scale[1] + i]))
    for i in range(q.all):
        q.before[0][q.before[1] + i] = m.c[0][m.c[1] + ((q.state[0][q.state[1] + i] * m.orders))]
    q.unit[0][q.unit[1]] = 1.0
    for k in range(1, K):
        q.unit[0][q.unit[1] + k] = (q.unit[0][q.unit[1] + ((k - 1))] * half)
    _clear(q.a, (s * n))
    if (((q.last_half > 0.0) and (abs(((q.last_middle + q.last_half) - t)) <= (1e-9 * h))) and (h <= (6.0 * q.last_half))):
        shift = _div(((t + half) - q.last_middle), q.last_half)
        ratio = _div(half, q.last_half)
        p = (scale[0], scale[1] + n)
        for i in range(n):
            for k in range(s + 1):
                p[0][p[1] + k] = q.last_coef[0][q.last_coef[1] + (((k * n) + i))]
            displace(p, (s + 1), shift)
            f = ratio
            k = 1
            while (k <= s):
                q.a[0][q.a[1] + ((((k - 1) * n) + i))] = (p[0][p[1] + k] * f)
                k += 1
                f *= ratio
    m.c[0][m.c[1] + ((clock * m.orders))] = (t + half)
    before = math.inf
    fresh = 0
    slow = 0
    why = 2
    still = 0
    stray = 0
    for round in range(12):
        q.rounds += 1
        if (bad := stiff_series(m, q, plan)):
            why = (3 if (bad == 1) else 2)
            break
        if ((not q.have_jac) or ((slow >= 2) and (not fresh))):
            pm_jacobian(m, plan, n, q.free, q.slope, q.jac)
            q.jacobians += 1
            fresh = 1
            slow = 0
            q.lu_h = (-1.0)
            q.have_jac = 1
            stray = ((2 * ((before * tol) > 1e-2)) if round else (q.last_half > 0.0))
            for i in range((n * n)):
                if (not math.isfinite(q.jac[0][q.jac[1] + i])):
                    q.have_jac = 0
            if (not q.have_jac):
                break
        if (q.lu_h != h):
            if stiff_factor(q, half):
                q.lu_h = (-1.0)
                break
            q.lu_h = h
        for e in range(s):
            for i in range(n):
                v = 0.0
                for k in range(K):
                    v += (q.project[0][q.project[1] + (((e * K) + k))] * q.f[0][q.f[1] + (((k * n) + i))])
                q.r[0][q.r[1] + (((e * n) + i))] = ((half * v) - q.a[0][q.a[1] + (((e * n) + i))])
        for e in range(s):
            w = (q.w[0], q.w[1] + ((2 * e) * n))
            if (q.kind[0][q.kind[1] + e] == 2):
                for i in range(n):
                    w[0][w[1] + ((2 * i))] = w[0][w[1] + ((2 * (i - n)))]
                    w[0][w[1] + (((2 * i) + 1))] = (-w[0][w[1] + (((2 * (i - n)) + 1))])
                continue
            for i in range(n):
                x = 0.0
                y = 0.0
                for j in range(s):
                    x += (q.back[0][q.back[1] + ((2 * ((e * s) + j)))] * q.r[0][q.r[1] + (((j * n) + i))])
                    y += (q.back[0][q.back[1] + (((2 * ((e * s) + j)) + 1))] * q.r[0][q.r[1] + (((j * n) + i))])
                w[0][w[1] + ((2 * i))] = x
                w[0][w[1] + (((2 * i) + 1))] = y
            complex_solve((q.lu[0], q.lu[1] + (((2 * e) * n) * n)), (q.pivot[0], q.pivot[1] + (e * n)), n, w)
        size = 0.0
        for i in range(n):
            sum = 0.0
            for e in range(s):
                v = 0.0
                for j in range(s):
                    v += ((q.vectors[0][q.vectors[1] + ((2 * ((e * s) + j)))] * q.w[0][q.w[1] + ((2 * ((j * n) + i)))]) - (q.vectors[0][q.vectors[1] + (((2 * ((e * s) + j)) + 1))] * q.w[0][q.w[1] + (((2 * ((j * n) + i)) + 1))]))
                q.a[0][q.a[1] + (((e * n) + i))] += v
                sum += abs(v)
            q.shift[0][q.shift[1] + i] = sum
            sum = _div(sum, scale[0][scale[1] + i])
            if (not (sum <= size)):
                size = sum
        if ((not math.isfinite(size)) or ((size > (100.0 * before)) and ((size * tol) > 1.0))):
            break
        if (size < 1e-4):
            why = (-1)
            break
        if ((size < 0.3) and ((((size * _div(size, before)) < 1e-3) and (before < math.inf)) or (size > (0.3 * before)))):
            why = 0
            break
        if (size > (0.3 * before)):
            slow += 1
            if (((slow > 3) and (size < 30.0)) and (before < 30.0)):
                still = 1
            if (((size > (2.0 * before)) and fresh) or (slow > 3)):
                break
        before = size
    if (why > 0):
        stiff_restore(m, q, clock, t)
        if still:
            q.stuck += 2
        if (still and (q.stuck >= 4)):
            for i in range(n):
                if ((q.shift[0][q.shift[1] + i] > (0.1 * scale[0][scale[1] + i])) and ((5.0 * q.shift[0][q.shift[1] + i]) > q.noise[0][q.noise[1] + i])):
                    q.noise[0][q.noise[1] + i] = (5.0 * q.shift[0][q.shift[1] + i])
            q.stuck = 0
            proposal[0][proposal[1]] = h
            return why
        if ((not fresh) and q.have_jac):
            q.have_jac = 0
            proposal[0][proposal[1]] = h
        else:
            if stray:
                q.have_jac = 0
            proposal[0][proposal[1]] = (0.25 * h)
        return why
    if (stray == 2):
        q.have_jac = 0
    if ((why == 0) and (bad := stiff_series(m, q, plan))):
        stiff_restore(m, q, clock, t)
        proposal[0][proposal[1]] = (0.25 * h)
        return (3 if (bad == 1) else 2)
    size = 0.0
    w = (scale[0], scale[1] + n)
    real = (-1)
    for e in range(s):
        if (q.kind[0][q.kind[1] + e] == 0):
            real = e
    for part in range(2):
        for i in range(n):
            v = 0.0
            if part:
                v = (half * q.f[0][q.f[1] + (((q.top * n) + i))])
            else:
                for k in range(K):
                    v += (q.last[0][q.last[1] + k] * q.f[0][q.f[1] + (((k * n) + i))])
                v *= _div(h, s)
            w[0][w[1] + ((2 * i))] = v
            w[0][w[1] + (((2 * i) + 1))] = 0.0
        if (real >= 0):
            complex_solve((q.lu[0], q.lu[1] + (((2 * real) * n) * n)), (q.pivot[0], q.pivot[1] + (real * n)), n, w)
        for i in range(n):
            v = _div(math.hypot(w[0][w[1] + ((2 * i))], w[0][w[1] + (((2 * i) + 1))]), scale[0][scale[1] + i])
            if (not (v <= size)):
                size = v
            if (part and (q.seen[0][q.seen[1] + i] >= 0)):
                m.slaved[0][m.slaved[1] + q.seen[0][q.seen[1] + i]] = ((real >= 0) and (((1e3 * v) * scale[0][scale[1] + i]) < (half * abs(q.f[0][q.f[1] + (((q.top * n) + i))]))))
    factor = (0.85 * _pow(_div(1.0, (size if (size > 1e-12) else 1e-12)), _div(1.0, (s + 1))))
    if ((not math.isfinite(size)) or (size > 1.0)):
        stiff_restore(m, q, clock, t)
        if (not (factor > 0.1)):
            factor = 0.1
        proposal[0][proposal[1]] = (h * (factor if (factor < 0.8) else 0.8))
        return 1
    if ((m.plans[plan].core >= 0) and pm_given(m, m.plans[plan].tail, q.top)):
        stiff_restore(m, q, clock, t)
        proposal[0][proposal[1]] = (0.25 * h)
        return 3
    if ((q.n < q.all) and (not joined(m, q, half, tol))):
        stiff_restore(m, q, clock, t)
        q.have_jac = 0
        q.last_half = 0.0
        proposal[0][proposal[1]] = (0.25 * h)
        return 2
    which = _room(1, 'i')
    shorter = watched(m, q.top, half, which)
    round = 0
    while ((round < 100) and (shorter < 1.3)):
        part = (1e-7 if (m.rest[0][m.rest[1] + (which[0][0])] < 0.0) else (1e-6 if (q.shortened < 8) else math.inf))
        if (not is_noise((m.c[0], m.c[1] + (m.watch[0][m.watch[1] + (which[0][0])] * m.orders)), q.top, half, (part * (m.size[0][m.size[1] + (which[0][0])] + abs(m.rest[0][m.rest[1] + (which[0][0])]))))):
            break
        x = (m.c[0], m.c[1] + (m.watch[0][m.watch[1] + (which[0][0])] * m.orders))
        f = 1.0
        for k in range(1, q.top):
            f *= half
        m.floor_[0][m.floor_[1] + (which[0][0])] += _div(((10.0 * f) * (abs(x[0][x[1] + ((q.top - 1))]) + (half * abs(x[0][x[1] + q.top])))), m.watch_tol)
        shorter = watched(m, q.top, half, which)
        round += 1
    round = 0
    while (((round < 20) and (shorter < 0.9)) and q.shortened):
        worst = _pow(_div(0.9, shorter), q.top)
        ratio = _div(half, q.short_half)
        if ((which[0][0] != q.short_which) or (not (worst > (((q.short_worst * ratio) * ratio) * ratio)))):
            break
        m.floor_[0][m.floor_[1] + (which[0][0])] += ((3.0 * worst) * (m.size[0][m.size[1] + (which[0][0])] + m.floor_[0][m.floor_[1] + (which[0][0])]))
        shorter = watched(m, q.top, half, which)
        round += 1
    if ((shorter < 0.9) and (q.shortened < (3 if m.shown[0][m.shown[1] + (which[0][0])] else 8))):
        q.shortened += 1
        q.short_half = half
        q.short_which = which[0][0]
        q.short_worst = _pow(_div(0.9, shorter), q.top)
        stiff_restore(m, q, clock, t)
        proposal[0][proposal[1]] = (h * (shorter if (shorter > 0.1) else 0.1))
        return 1
    q.shortened = 0
    if (q.stuck > 0):
        q.stuck -= 1
    if (shorter < factor):
        factor = (shorter if (shorter > 0.9) else 0.9)
    _copy(q.last_coef, q.coef, ((s + 1) * n))
    q.last_middle = (t + half)
    q.last_half = half
    q.taken += 1
    proposal[0][proposal[1]] = (h * (factor if (factor < 10.0) else 10.0))
    if ((proposal[0][proposal[1]] > h) and (proposal[0][proposal[1]] < (1.3 * h))):
        proposal[0][proposal[1]] = h
    if (q.probe > 0.0):
        q.wait = (3 if (h > (3.0 * q.probe)) else ((4 * q.wait) if (q.wait < 300) else 1000))
        q.probe = 0.0
    if ((proposal[0][proposal[1]] < (1.3 * h)) and (shorter > 1.3)):
        q.same += 1
        if (q.same > q.wait):
            proposal[0][proposal[1]] = (100.0 * h)
            q.same = 0
            q.probe = h
    else:
        q.same = 0
    return 0


def find_slopes(m, q):
    q.seen = _room((q.n + 1), 'i')
    if (not q.seen is not None):
        return
    for i in range(q.n):
        q.seen[0][q.seen[1] + i] = (-1)
        for j in range(m.n_watch):
            if (m.watch[0][m.watch[1] + j] == q.slope[0][q.slope[1] + i]):
                q.seen[0][q.seen[1] + i] = j


def pm_stiff_run(m, q, plan, clock, stop, tol, next_h, most, n_keep, keep, begin, length, whole, store, when, next, why):
    K = (q.top + 1)
    done = 0
    failures = 0
    t = (m.c[0], m.c[1] + (clock * m.orders))
    m.clock = clock
    why[0][why[1]] = 2
    if (not q.seen is not None):
        find_slopes(m, q)
    if (not q.seen is not None):
        return 0
    while (done < most):
        if m.full:
            why[0][why[1]] = 5
            break
        now = t[0][t[1]]
        left = (stop - now)
        proposal = _room(1, 'd')
        if (left <= 0.0):
            why[0][why[1]] = 0
            break
        again = (q.last_half == 0.0)
        if (((again and (not failures)) and (q.first > 0.0)) and (next_h[0][next_h[1]] > (100.0 * q.first))):
            next_h[0][next_h[1]] = (100.0 * q.first)
        h = (next_h[0][next_h[1]] if (next_h[0][next_h[1]] < left) else left)
        if ((left - h) < (0.1 * h)):
            h = left
        if (m.n_links and (not failures)):
            freeze_links(m, 0)
            if pm_values_from(m, plan, 0):
                why[0][why[1]] = 3
                break
            freeze_links(m, 1)
        if (not failures):
            keep_unknowns(m)
        bad = stiff_step(m, q, plan, clock, now, h, tol, proposal)
        if bad:
            next_h[0][next_h[1]] = proposal[0][0]
            if ((((failures := failures + 1)) > 60) or (proposal[0][0] < (1e-15 * ((1e-9 * m.unit) + abs(now))))):
                why[0][why[1]] = (3 if (bad == 3) else 4)
                break
            continue
        failures = 0
        if again:
            q.first = h
        first = pm_crossing(m, q.top, h, (0.5 * h), when, next)
        hit = (first <= 1.0)
        cut = 0
        taken = ((first * h) if hit else h)
        if (m.n_links + m.n_belts):
            s = course(m, q.top, h, (0.5 * h), (4e-16 * (m.unit + abs(now))))
            if (s < taken):
                taken = s
                hit = 0
                cut = 1
                q.last_half = 0.0
        begin[0][begin[1] + done] = now
        length[0][length[1] + done] = taken
        whole[0][whole[1] + done] = h
        out = (store[0], store[1] + ((done * n_keep) * m.orders))
        _clear(out, (n_keep * m.orders))
        for i in range(n_keep):
            _copy((out[0], out[1] + (i * m.orders)), (m.c[0], m.c[1] + (keep[0][keep[1] + i] * m.orders)), K)
        done += 1
        if (taken > 0.0):
            remember(m, now, (now + (0.5 * h)), (now + taken))
        foresee(m, q.top, (taken - (0.5 * h)))
        for i in range(q.all):
            x = (m.c[0], m.c[1] + (q.state[0][q.state[1] + i] * m.orders))
            v = horner(x, K, (taken - (0.5 * h)))
            _clear(x, m.orders)
            x[0][x[1]] = v
        t[0][t[1]] = (stop if (((not hit) and (not cut)) and (h == left)) else (now + taken))
        if ((not ((h == left) and (proposal[0][0] > h))) or (proposal[0][0] > next_h[0][next_h[1]])):
            next_h[0][next_h[1]] = proposal[0][0]
        wrong = ((hit and (h > (1e-13 * (m.unit + abs(now))))) and surprised(m, plan, math.inf))
        if (((hit and (not wrong)) and (m.doubts < 24)) and (m.hazy or ((taken <= (1e-6 * h)) and untimely(m, when, next, first)))):
            wrong = 1
            m.doubts += 1
        if (not wrong):
            m.doubts = 0
        if wrong:
            done -= 1
            stiff_restore(m, q, clock, now)
            q.last_half = 0.0
            next_h[0][next_h[1]] = (0.25 * h)
            forget_last(m)
            continue
        if hit:
            for r in range(m.n_rel):
                when[0][when[1] + r] = (1.0 if (when[0][when[1] + r] <= (first + 1e-12)) else 0.0)
            q.last_half = 0.0
            why[0][why[1]] = 1
            break
        if (m.n_constraints and pm_project(m, 4)):
            why[0][why[1]] = 3
            break
        if (((not cut) and (taken > (1e-9 * left))) and surprised(m, plan, math.inf)):
            done -= 1
            stiff_restore(m, q, clock, now)
            q.last_half = 0.0
            next_h[0][next_h[1]] = (0.25 * taken)
            forget_last(m)
            continue
        if (m.n_constraints and worn(m)):
            why[0][why[1]] = 7
            break
        if (cut and m.loud):
            why[0][why[1]] = 8
            break
    if m.n_links:
        freeze_links(m, 0)
    return done


def pm_plan_after(m, plan, n, blocks):
    core = ((-1) if (m.plans[plan].core < 0) else pm_plan_after(m, m.plans[plan].core, n, blocks))
    _grow(m.plans, Plan)
    p = m.plans[m.n_plans]
    q = m.plans[plan]
    steps = (q.steps + n)
    p.steps = 0
    p.core = core
    p.tail = q.tail
    p.kind = _room((steps + 1), 'i')
    p.arg = _room((steps + 1), 'i')
    p.len0 = _room((steps + 1), 'i')
    p.lenk = _room((steps + 1), 'i')
    p.list0 = _room((steps + 1), 'p')
    p.listk = _room((steps + 1), 'p')
    m.n_plans += 1
    p.steps = steps
    for i in range(n):
        p.kind[0][p.kind[1] + i] = 2
        p.arg[0][p.arg[1] + i] = blocks[0][blocks[1] + i]
        p.list0[0][p.list0[1] + i] = ints(None, 0)
        p.listk[0][p.listk[1] + i] = ints(None, 0)
    for i in range(q.steps):
        j = (i + n)
        p.kind[0][p.kind[1] + j] = q.kind[0][q.kind[1] + i]
        p.arg[0][p.arg[1] + j] = q.arg[0][q.arg[1] + i]
        p.len0[0][p.len0[1] + j] = q.len0[0][q.len0[1] + i]
        p.lenk[0][p.lenk[1] + j] = q.lenk[0][q.lenk[1] + i]
        p.list0[0][p.list0[1] + j] = ints(q.list0[0][q.list0[1] + i], (1 if (q.kind[0][q.kind[1] + i] == 1) else q.len0[0][q.len0[1] + i]))
        p.listk[0][p.listk[1] + j] = ints(q.listk[0][q.listk[1] + i], q.lenk[0][q.lenk[1] + i])
    return (m.n_plans - 1)


def pm_version():
    return 12

