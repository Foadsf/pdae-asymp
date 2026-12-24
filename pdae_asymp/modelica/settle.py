"""Loops that repeat a step until nothing changes any more.

Many functions, above all those for the properties of fluids, search a value by iteration, for example with Newton's method.
Written out, such a loop is a very long formula, although its result does not depend on the way: it is the point that the step
leaves where it is, x = G(x). When a function is run with symbols (`trace.py`), such a loop therefore becomes one pass of its
body and the equations x = G(x), which the kernel solves like any others. The loop is first run with numbers, as it is written.
The equations take its place only if the step pulls the values towards this point, if the point agrees with the result of the
loop, and if nothing else depends on the number of passes. Otherwise the loop is written out.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from . import graph as g, syntax as s
from .graph import ModelError, Node, Var
from .values import Rec, array, elements

if TYPE_CHECKING:
    from .evaluate import Env, Evaluator

FEW = 4  # passes that are written out as they are
MOST = 6  # unknowns of one loop
AGREE = 1e-6  # relative distance between the fixed point and the result of the loop
PULL = 0.99  # the largest factor by which a pass may shorten the distance to the point


class _Literal(Exception):
    """The loop has to be written out."""


def _leaves(v: Any, out: list[Any]) -> list[Any]:
    if isinstance(v, np.ndarray):
        for x in elements(v):
            _leaves(x, out)
    elif isinstance(v, Rec):
        for x in v.fields.values():
            _leaves(x, out)
    else:
        out.append(v)
    return out


def _mapped(v: Any, f: Any) -> Any:
    """The same structure with other leaves."""
    if isinstance(v, np.ndarray):
        return array([_mapped(x, f) for x in elements(v)], v.shape) if v.size else v
    if isinstance(v, Rec):
        return Rec(v.type, {k: _mapped(x, f) for k, x in v.fields.items()})
    return f(v)


def _names(tree: Any, assigned: dict[str, int], used: dict[str, int]) -> None:
    """Count how often the statements assign and read each name."""
    if isinstance(tree, (list, tuple)):
        for x in tree:
            _names(x, assigned, used)
    elif isinstance(tree, s.Assign):
        for target in tree.left.items if isinstance(tree.left, s.Tuple) else (tree.left,):
            if isinstance(target, s.Ref):
                assigned[target.parts[0][0]] = assigned.get(target.parts[0][0], 0) + 1
                _names([subs for _, subs in target.parts if subs], assigned, used)
        _names(tree.right, assigned, used)
    elif isinstance(tree, s.Ref):
        used[tree.parts[0][0]] = used.get(tree.parts[0][0], 0) + 1
        _names([subs for _, subs in tree.parts if subs], assigned, used)
    elif isinstance(tree, s.Tree):
        _names([getattr(tree, k, None) for k in type(tree).__slots__], assigned, used)


def _outside(name: str, st: s.While, frame: Any) -> bool:
    """Whether a name is read after the loop, or anywhere else than in it."""
    everywhere: dict[str, int] = {}
    here: dict[str, int] = {}
    _names(frame.body, {}, everywhere)
    _names(st, {}, here)
    return name in frame.results or everywhere.get(name, 0) != here.get(name, 0)


def _counts(name: str, st: s.While, frame: Any) -> bool:
    """Whether an integer that changes in each pass matters for more than the end of the loop."""
    if name in frame.results:
        return True
    everywhere: dict[str, int] = {}
    test: dict[str, int] = {}
    _names(frame.body, {}, everywhere)
    _names(st.test, {}, test)
    own: dict[str, int] = {}

    def steps(tree: Any) -> None:
        if isinstance(tree, (list, tuple)):
            for x in tree:
                steps(x)
        elif isinstance(tree, s.Assign):
            if isinstance(tree.left, s.Ref) and tree.left.parts[0][0] == name:
                _names(tree.right, {}, own)
        elif isinstance(tree, s.Tree):
            steps([getattr(tree, k, None) for k in type(tree).__slots__])

    steps(st.body)
    return everywhere.get(name, 0) != test.get(name, 0) + own.get(name, 0)


def settle(ev: Evaluator, st: s.While, env: Env) -> bool:
    """Put the equations of the fixed point in the place of a loop; false if the loop has to be written out."""
    from .evaluate import Opaque, TimeLimit

    frame, oracle = env.frame, ev.oracle
    if frame.body is None or frame.done is not False or frame.broke is not False or ev.unsettled.get(id(st), 0) > 2:
        return False
    if not any(isinstance(x, Node) for v in frame.values.values() for x in _leaves(v, [])):
        return False
    known, decisions, solved = dict(oracle.values), dict(oracle.decisions), len(oracle.solved)
    warnings, mark = len(ev.warnings), ev.noted()
    try:
        new = _settled(ev, st, env, known)
    except (ModelError, Opaque, _Literal, ArithmeticError, np.linalg.LinAlgError) as exc:
        if isinstance(exc, TimeLimit):
            raise
        ev.unsettled[id(st)] = ev.unsettled.get(id(st), 0) + 1
        new = None
    finally:
        ev.oracle = oracle
        del ev.warnings[warnings:]
        ev.forget(mark)
    if new is None:
        oracle.values.clear()
        oracle.values.update(known)
        oracle.decisions.clear()
        oracle.decisions.update(decisions)
        del oracle.solved[solved:]
        return False
    frame.values.update(new)
    return True


def _numbers(ev: Evaluator, st: s.While, env: Env) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run the loop with numbers: the values before it, before its last pass and after it."""
    from .evaluate import Env, Frame

    oracle, frame = ev.oracle, Frame()
    frame.values = {k: _mapped(v, oracle.value) for k, v in env.frame.values.items()}
    frame.types = env.frame.types
    inner = Env(env.scope, {k: _mapped(v, oracle.value) for k, v in env.names.items()}, False, frame)
    first, last, passes = dict(frame.values), {}, 0
    ev.oracle = None
    try:
        while True:
            c = ev.decided(ev.ev(st.test, inner))
            if not isinstance(c, bool):
                raise _Literal
            if not c:
                break
            ev._count(frame)
            last = dict(frame.values)
            if ev.execute(st.body, inner):
                raise _Literal  # left by break or return
            passes += 1
    finally:
        ev.oracle = oracle
    if passes < FEW:
        raise _Literal
    return first, last, frame.values


def _settled(ev: Evaluator, st: s.While, env: Env, known: dict[int, Any]) -> dict[str, Any]:
    oracle = ev.oracle
    first, last, after = _numbers(ev, st, env)
    changed = [k for k, v in after.items() if v is not first[k]]
    for name in changed:
        a, b = _leaves(last[name], []), _leaves(after[name], [])
        if len(a) != len(b):
            raise _Literal
        if any(type(y) is int and x != y for x, y in zip(a, b)) and _counts(name, st, env.frame):
            raise _Literal
    decisions, solved = dict(oracle.decisions), len(oracle.solved)
    begin = [x for k in changed for x in _leaves(after[k], [])]
    for _ in range(3):
        found = _pass(ev, st, env, known, changed, last, after, begin)
        if isinstance(found, dict):
            return found
        # Some decisions are others at the fixed point than at the end of the loop: once more from there.
        begin = found
        oracle.values.clear()
        oracle.values.update(known)
        oracle.decisions.clear()
        oracle.decisions.update(decisions)
        del oracle.solved[solved:]
    raise _Literal


def _pass(
    ev: Evaluator, st: s.While, env: Env, known: dict[int, Any], changed: list[str], last: dict, after: dict, begin: list[Any]
) -> dict[str, Any] | list[Any]:
    """One pass with symbols from the values `begin`. The result is what the loop leaves behind, or better values to begin."""
    from .evaluate import Env, Frame

    oracle = ev.oracle
    places: list[Var | None] = []
    values = iter(begin)

    def leaf(old: Any) -> Any:
        x = next(values)
        places.append(Var("x") if isinstance(x, float) else None)
        return old if places[-1] is None else places[-1]

    frame = Frame()
    frame.values = env.frame.values | {k: _mapped(last[k], leaf) for k in changed}
    frame.types = env.frame.types
    unknown = {u.id: (k, x) for k, (u, x) in enumerate(zip(places, begin)) if u is not None}
    if len(unknown) > 200:
        raise _Literal
    oracle.values.update({i: x for i, (_, x) in unknown.items()})
    before = set(oracle.decisions)
    inner = Env(env.scope, env.names, False, frame)
    if ev.execute(st.body, inner) or ev.decided(ev.ev(st.test, inner)) is not False:
        raise _Literal
    tests = [(n, v) for i, (n, v) in oracle.decisions.items() if i not in before]

    # The unknowns on which a pass depends, and what the pass makes of them.
    new = {k: _leaves(frame.values[k], []) for k in changed}
    flat = [x for k in changed for x in new[k]]
    if len(flat) != len(places):
        raise _Literal
    needed = {n.id for n in g.walk(flat) if n.id in unknown}
    solved = [(u, x) for u, x in zip(places, flat) if u is not None and u.id in needed]
    if len(solved) > MOST:
        raise _Literal
    # Conditions may read what the pass before has left; at the fixed point that is what this one makes of it.
    others = {u.id: x for u, x in zip(places, flat) if u is not None and u.id not in needed}
    done: dict[int, Any] = {}
    for k, (n, v) in enumerate(tests):
        del oracle.decisions[n.id]
        (new_n,) = g.substitute([n], others, done)
        tests[k] = new_n, v
        if isinstance(new_n, Node):
            oracle.decisions[new_n.id] = new_n, v
    if solved:
        us = [u for u, _ in solved]
        rests = [g.sub(u, x) for u, x in solved]
        slopes = [g.forward(rests, lambda n, u=u: float(n is u) if n.op == "var" else None, {}) for u in us]
        numbers = [unknown[u.id][0] for u in us]
        ends = [x for k in changed for x in _leaves(after[k], [])]

        def place(at: np.ndarray) -> None:
            oracle.values.clear()
            oracle.values.update(known)
            oracle.values.update({i: x for i, (_, x) in unknown.items()})
            oracle.values.update({u.id: float(x) for u, x in zip(us, at)})

        there = _solve(oracle, np.array([begin[k] for k in numbers]), rests, slopes, place)
        end = np.array([ends[k] for k in numbers])
        if np.any(np.abs(there - end) > AGREE * np.maximum(np.abs(end), np.abs(there))):
            raise _Literal
        place(there)
        if any(oracle.value(n) != v for n, v in tests):
            better = list(begin)
            for k, u in enumerate(places):
                if u is not None:
                    better[k] = float(oracle.value(u if u.id in needed else flat[k]))
            return better
        for shift in (1e-12, -1e-12, 0.0):  # a decision on the edge would change all the time
            place(there * (1.0 + shift))
            if any(oracle.value(n) != v for n, v in tests):
                raise _Literal
        oracle.solved.append((us, rests, there.tolist()))
    for name in changed:
        if any(not isinstance(y, float) and oracle.value(x) != y for x, y in zip(new[name], _leaves(after[name], []))):
            if _outside(name, st, env.frame):
                raise _Literal
    keep = iter(places)

    def finish(x: Any) -> Any:
        u = next(keep)
        return u if u is not None and u.id in needed else x

    return {k: _mapped(frame.values[k], finish) for k in changed}


def _solve(oracle: Any, x: np.ndarray, rests: list[Any], slopes: list[list[Any]], place: Any) -> np.ndarray:
    """The fixed point near `x` by Newton's method."""
    for _ in range(8):
        place(x)
        r = np.array([oracle.value(e) for e in rests], dtype=float)
        a = np.array([[oracle.value(e) for e in column] for column in slopes], dtype=float).T
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(a))):
            raise _Literal
        if np.max(np.abs(np.linalg.eigvals(np.eye(len(x)) - a))) > PULL:
            raise _Literal  # it does not come to rest there, or it depends on where it began
        step = np.linalg.solve(a, r)
        x = x - step
        if np.all(np.abs(step) <= 1e-12 * np.abs(x)):
            return x
    raise _Literal


__all__ = ["settle"]
