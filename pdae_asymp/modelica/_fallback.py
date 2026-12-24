"""What the kernel in Python (`_kernel_py.py`) needs beside the text translated from C: memory, functions that give NaN and
infinity as C does, and the lists of operations, which become Python functions the first time they are used.

A pointer is a pair (buffer, offset); buffers are memoryviews, which NumPy shares, or lists of pointers.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from operator import mul
from typing import Any

Pointer = tuple[Any, int]
_INF, _NAN = math.inf, math.nan
_SIZE = {"d": 8, "i": 4}


def _room(n: int, kind: str) -> Pointer:
    if kind == "p":
        return [None] * max(n, 1), 0
    return memoryview(bytearray(max(n, 1) * _SIZE[kind])).cast(kind), 0  # type: ignore[call-overload]


def _more(p: Pointer | None, n: int, kind: str) -> Pointer:
    new = _room(n, kind)
    if p is not None:
        k = min(len(p[0]) - p[1], n)
        new[0][:k] = p[0][p[1] : p[1] + k]
    return new


def _grow(items: list, kind: type) -> None:
    items.append(kind())


def _step(x: Any, name: str, by: int) -> int:
    before = getattr(x, name)
    setattr(x, name, before + by)
    return before


def _copy(to: Pointer, of: Pointer, n: int) -> None:
    if n > 0:
        # The way over bytes or a list allows both to overlap.
        part = of[0][of[1] : of[1] + n]
        if isinstance(part, memoryview) and part.obj is getattr(to[0], "obj", None):
            part = memoryview(part.tobytes()).cast(part.format)  # type: ignore[call-overload]
        to[0][to[1] : to[1] + n] = part


def _clear(p: Pointer, n: int) -> None:
    if n > 0:
        b, o = p
        b[o : o + n] = memoryview(bytes(n * b.itemsize)).cast(b.format)


def _at(p: Pointer, k: int) -> Any:
    return p[0][p[1] + k]


def _moved(p: Pointer, k: int) -> Pointer:
    return p[0], p[1] + k


def _number(items: list, x: Any) -> int:
    return next(i for i, y in enumerate(items) if y is x)


# ------------------------------------------------------------------------------------------------ arithmetic as in C


def _div(a: float, b: float) -> float:
    try:
        return a / b
    except ZeroDivisionError:
        if a != a or a == 0.0:
            return _NAN
        return math.copysign(_INF, a) * math.copysign(1.0, b)


def _int(x: float) -> int:
    try:
        return int(x)
    except (ValueError, OverflowError):
        return -(2**31)


def _guarded(f: Callable, above: float = _NAN) -> Callable:
    """`above` for results that are too large, NaN where the function has no value."""

    def g(x: float) -> float:
        try:
            return f(x)
        except ValueError:
            return _NAN
        except OverflowError:
            return above

    return g


_sqrt, _sin, _cos, _tan = _guarded(math.sqrt), _guarded(math.sin), _guarded(math.cos), _guarded(math.tan)
_asin, _acos, _acosh = _guarded(math.asin), _guarded(math.acos), _guarded(math.acosh)
_exp, _cosh = _guarded(math.exp, _INF), _guarded(math.cosh, _INF)


def _sinh(x: float) -> float:
    try:
        return math.sinh(x)
    except OverflowError:
        return math.copysign(_INF, x)


def _atanh(x: float) -> float:
    return math.copysign(_INF, x) if abs(x) == 1.0 else _guarded(math.atanh)(x)


def _log(x: float) -> float:
    return math.log(x) if x > 0.0 else -_INF if x == 0.0 else _NAN


def _log10(x: float) -> float:
    return math.log10(x) if x > 0.0 else -_INF if x == 0.0 else _NAN


def _pow(x: float, y: float) -> float:
    try:
        return math.pow(x, y)
    except ValueError:  # 0 to a negative power, or a negative number to a broken one
        return _NAN if x != 0.0 else math.copysign(_INF, x) if y % 2.0 == 1.0 else _INF
    except OverflowError:
        return -_INF if x < 0.0 and y % 2.0 == 1.0 else _INF


def _floor(x: float) -> float:
    return float(math.floor(x)) if math.isfinite(x) else x


def _ceil(x: float) -> float:
    return float(math.ceil(x)) if math.isfinite(x) else x


def _fmax(a: float, b: float) -> float:
    return b if a != a or a < b else a


def _fmin(a: float, b: float) -> float:
    return b if a != a or a > b else a


# ----------------------------------------------------------------------------------------------- lists of operations

(ADD, SUB, NEG, MUL, SCALE, DIV, SQR, SQRT, POWC, EXP, LOG, SINCOS, SINHCOSH, TAN, TANH, INTEG, IF, COPY, ATAN2, DIVS, ATAN2N) = (
    range(1, 22)
)
(LT, LE, GT, GE, EQ, NE, NOT, AND, OR, FLOOR, CURVE, CALL, POW, HISTORY, BELT) = range(30, 45)
_INTEGRAL = {
    1: math.atan, 2: _asin, 3: _acos, 4: math.asinh, 5: _acosh, 6: _atanh, 7: math.erf, 8: math.erfc, 9: _log10,
}  # fmt: skip


def _product(a: float, b: float) -> float:
    r = a * b
    return 0.0 if r != r and (a == 0.0 or b == 0.0) else r


def _conv(c: Any, a: int, b: int, k: int) -> float:
    """sum of a[j] b[k - j] for j = 0..k"""
    return sum(map(mul, c[a : a + k + 1], c[b : b + k + 1][::-1]))


def _slope(c: Any, a: int, g: int, k: int) -> float:
    """sum of j a[j] g[k - j] for j = 1..k"""
    s = sum(map(mul, map(mul, range(1, k + 1), c[a + 1 : a + k + 1]), c[g : g + k][::-1]))
    return s if s == s or any(c[a + 1 : a + k + 1]) else 0.0  # what does not change needs no derivative


def _zero(c: Any, a: int, k: int) -> bool:
    return not any(c[a : a + k + 1])


def _root(c: Any, y: int, a: int, k: int) -> float:
    if c[y] == 0.0:
        return 0.0 if _zero(c, a, k) else _NAN
    part = sum(map(mul, c[y + 1 : y + k], c[y + 1 : y + k][::-1]))
    return _div(c[a + k] - part, 2.0 * c[y])


def _power(c: Any, y: int, a: int, b: int, k: int) -> float:
    p = c[b]
    if c[a] == 0.0:
        return 0.0 if _zero(c, a, k) or p > k else _NAN
    s = 0.0
    for j in range(k):
        s += (p * (k - j) - j) * c[a + k - j] * c[y + j]
    return s / (k * c[a])


def _code(m: Any, items: list[int], higher: bool) -> Callable:
    """A function of (c, m) for the values, or of (c, m, k) for the coefficients of order k."""
    K = m.orders
    ops, outs, first, second, third, fourth = (getattr(m, x)[0] for x in ("op", "out", "a", "b", "x", "y"))
    lines = []
    for i in items:
        op, out, a, b, x, y = ops[i], outs[i] * K, first[i] * K, second[i] * K, third[i], fourth[i]
        if higher:
            z = out + K
            text = {
                ADD: f"c[{out}+k]=c[{a}+k]+c[{b}+k]",
                SUB: f"c[{out}+k]=c[{a}+k]-c[{b}+k]",
                NEG: f"c[{out}+k]=-c[{a}+k]",
                COPY: f"c[{out}+k]=c[{a}+k]",
                SCALE: f"c[{out}+k]=c[{a}]*c[{b}+k]",
                MUL: f"c[{out}+k]=conv(c,{a},{b},k)",
                SQR: f"c[{out}+k]=conv(c,{a},{a},k)",
                DIV: f"c[{out}+k]=0.0;c[{out}+k]=div(c[{a}+k]-conv(c,{out},{b},k),c[{b}])",
                DIVS: f"c[{out}+k]=div(c[{a}+k],c[{b}])",
                SQRT: f"c[{out}+k]=root(c,{out},{a},k)",
                POWC: f"c[{out}+k]=power(c,{out},{a},{b},k)",
                EXP: f"c[{out}+k]=slope(c,{a},{out},k)/k",
                LOG: f"c[{out}+k]=0.0;c[{out}+k]=div(c[{a}+k]-slope(c,{out},{a},k)/k,c[{a}])",
                SINCOS: f"c[{out}+k],c[{z}+k]=slope(c,{a},{z},k)/k,-slope(c,{a},{out},k)/k",
                SINHCOSH: f"c[{out}+k],c[{z}+k]=slope(c,{a},{z},k)/k,slope(c,{a},{out},k)/k",
                TAN: f"c[{out}+k]=slope(c,{a},{z},k)/k;c[{z}+k]=conv(c,{out},{out},k)",
                TANH: f"c[{out}+k]=slope(c,{a},{z},k)/k;c[{z}+k]=-conv(c,{out},{out},k)",
                INTEG: f"c[{out}+k]=slope(c,{a},{b},k)/k",
                IF: f"c[{out}+k]=c[{b}+k] if c[{a}]!=0.0 else c[{x * K}+k]",
                CALL: f"kernel.callk(m,{x},{outs[i]},k)",
                BELT: f"c[{out}+k]=0.0;c[{out}+k]=kernel.beltk(m,{first[i]},{outs[i]},k)",
            }.get(op)
            if op in (ATAN2, ATAN2N):
                text = f"c[{out}+k]=(slope(c,{a},{x * K},k)-slope(c,{b},{y * K},k))/k"
            if text:
                lines.append(text)
            continue
        name = {LT: "<", LE: "<=", GT: ">", GE: ">=", EQ: "==", NE: "!="}.get(op)
        text = {
            ADD: f"c[{out}]=c[{a}]+c[{b}]",
            SUB: f"c[{out}]=c[{a}]-c[{b}]",
            NEG: f"c[{out}]=-c[{a}]",
            MUL: f"c[{out}]=product(c[{a}],c[{b}])",
            SCALE: f"c[{out}]=product(c[{a}],c[{b}])",
            DIV: f"c[{out}]=div(c[{a}],c[{b}])",
            DIVS: f"c[{out}]=div(c[{a}],c[{b}])",
            SQR: f"c[{out}]=c[{a}]*c[{a}]",
            SQRT: f"c[{out}]=sqrt(c[{a}])",
            POWC: f"c[{out}]=pow(c[{a}],c[{b}])",
            POW: f"c[{out}]={'atan2' if x else 'pow'}(c[{a}],c[{b}])",
            EXP: f"c[{out}]=exp(c[{a}])",
            LOG: f"c[{out}]=log(c[{a}])",
            SINCOS: f"u=c[{a}];c[{out + K}]=cos(u);c[{out}]=sin(u)",
            SINHCOSH: f"u=c[{a}];c[{out + K}]=cosh(u);c[{out}]=sinh(u)",
            TAN: f"u=tan(c[{a}]);c[{out}]=u;c[{out + K}]=1.0+u*u",
            TANH: f"u=tanh(c[{a}]);c[{out}]=u;c[{out + K}]=1.0-u*u",
            INTEG: f"c[{out}]=integral[{x}](c[{a}])",
            ATAN2: f"u=c[{a}];c[{out}]=atan2(u if u>0.0 else 0.0,c[{b}])",
            ATAN2N: f"u=c[{a}];c[{out}]=atan2(u if u<0.0 else -0.0,c[{b}])",
            IF: f"c[{out}]=c[{b}] if c[{a}]!=0.0 else c[{x * K}]",
            COPY: f"c[{out}]=c[{a}]",
            NOT: f"c[{out}]=c[{a}]==0.0",
            AND: f"c[{out}]=c[{a}]!=0.0 and c[{b}]!=0.0",
            OR: f"c[{out}]=c[{a}]!=0.0 or c[{b}]!=0.0",
            FLOOR: f"c[{out}]=kernel.floor0(m,c[{a}],{y})",
            CURVE: f"c[{out}]=kernel.curve0(m,c[{a}],{x},{y},(c,{out + K}))",
            HISTORY: f"c[{out}]=kernel.history0(m,c[{a}],{x},{y},(c,{out + K}))",
            BELT: f"c[{out}]=kernel.belt0(m,{x},{y},{first[i]},{second[i]},{outs[i]})",
            CALL: f"kernel.call0(m,{x},{outs[i]},{y})",
        }.get(op, f"c[{out}]=nan")
        if name:
            text = f"c[{out}]=c[{a}]{name}c[{b}]" if y < 0 else f"c[{out}]=kernel.relation(m,{op},c[{a}],c[{b}],{y})"
        lines.append(text)
    from . import _kernel_py

    space: dict[str, Any] = {
        "conv": _conv, "slope": _slope, "div": _div, "root": _root, "power": _power, "product": _product, "sqrt": _sqrt,
        "pow": _pow,
        "exp": _exp, "log": _log, "sin": _sin, "cos": _cos, "sinh": _sinh, "cosh": _cosh, "tan": _tan, "tanh": math.tanh,
        "atan2": math.atan2, "integral": _INTEGRAL, "nan": _NAN, "kernel": _kernel_py,
    }  # fmt: skip
    exec(f"def f(c, m{', k' if higher else ''}):\n  " + "\n  ".join(lines or ["pass"]), space)
    return space["f"]


def _of(m: Any, items: Pointer, n: int, higher: bool) -> Callable:
    key = id(items[0]), items[1], n, higher
    found = m.cache.get(key)
    if found is None:
        found = m.cache[key] = _code(m, items[0][items[1] : items[1] + n].tolist(), higher), items[0]  # keeps the list alive
    return found[0]


def eval0(m: Any, items: Pointer, n: int) -> None:
    if n:
        _of(m, items, n, False)(m.c[0], m)


def evalk(m: Any, items: Pointer, n: int, k: int) -> None:
    if n:
        _of(m, items, n, True)(m.c[0], m, k)


def series(m: Any, items: Pointer, n: int, top: int) -> None:
    if n:
        code = _of(m, items, n, True)
        for k in range(1, top + 1):
            code(m.c[0], m, k)
