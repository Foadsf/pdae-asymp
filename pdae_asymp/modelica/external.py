"""External functions of the Modelica Standard Library, written anew in Python.

A model names functions of C libraries. The functions listed here are computed with NumPy, SciPy and the Python standard
library instead. All others are refused with their name, unless the user allows foreign code, see `foreign.py`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from . import graph as g
from .graph import ModelError, Node
from .values import array, plain

if TYPE_CHECKING:
    from .evaluate import Env, Evaluator, FunctionType

REGISTRY: dict[str, Callable] = {}


def provides(*names: str) -> Callable:
    """Register a function under its names in C. It gets the input values and returns the results in order."""

    def keep(f: Callable) -> Callable:
        for n in names:
            REGISTRY[n] = f
        return f

    return keep


def call_external(ev: Evaluator, t: FunctionType, env: Env) -> Any:
    from .evaluate import Effect, Opaque

    ext = t.external
    name = ext.function or t.elem.tree.name
    if ext.language.lower() == "builtin":
        args = [ev.ev(a, env) for a in ext.args] if ext.args or ext.function else [env.frame.values[i.name] for i in t.inputs]
        from .evaluate import BUILTIN

        if name not in BUILTIN and name in g.FUNCTIONS:
            return g.function(name, *args)
        if name not in BUILTIN:
            raise ModelError(f"The built-in function {name!r} is not known.")
        return BUILTIN[name][0](ev, args, env)
    from . import tables, utilities  # noqa: F401 - they register their functions

    if getattr(ev, "in_when", False) and name in EFFECTS:
        raise Effect
    f = REGISTRY.get(name)
    values = [env.frame.values[i.name] for i in t.inputs]
    if f is None and ev.foreign:
        if any(_depends(v) for v in values):
            raise Opaque
        from . import foreign

        return foreign.call(ev, t, env)
    if f is None:
        raise ModelError(
            f"The external function {name!r} ({ext.language}) of {t.elem.path!r} is foreign code, which is run only "
            "if you allow it: foreign=True or --foreign-code."
        )
    if getattr(f, "symbolic", False):
        return f(ev, t, values)
    if any(_depends(v) for v in values):
        raise Opaque
    out = f(*values)
    results = out if isinstance(out, tuple) else (out,)
    if len(results) != len(t.outputs) and t.outputs:
        raise ModelError(f"{name!r} gives {len(results)} value(s) for {len(t.outputs)} output(s).")
    # C knows enumerations as integers.
    results = tuple(
        g.Literal(i.enum, int(v)) if i.kind == "E" and isinstance(v, (int, np.integer)) and i.enum is not None else v
        for i, v in zip(t.outputs, results)
    )
    fixed = tuple(ev.typed(i, _tidy(v), env) if v is not None else v for i, v in zip(t.outputs, results))
    return fixed if len(fixed) != 1 else fixed[0]


# What these do is seen outside of the model, so in a when clause they wait until it is active.
EFFECTS = {
    "ModelicaInternal_print", "ModelicaIO_writeRealMatrix", "ModelicaInternal_mkdir", "ModelicaInternal_rmdir",
    "ModelicaInternal_removeFile", "ModelicaInternal_rename", "ModelicaInternal_copyFile", "ModelicaError",
    "ModelicaInternal_getTime", "ModelicaInternal_temporaryFileName",
}  # fmt: skip


def _depends(v: Any) -> bool:
    return isinstance(v, Node) or isinstance(v, np.ndarray) and v.dtype == object and any(isinstance(x, Node) for x in v.flat)


def _tidy(v: Any) -> Any:
    return array(v) if isinstance(v, list) else plain(v)


# ------------------------------------------------------------------------------------------- Modelica.Utilities


@provides("ModelicaStrings_length")
def _length(text: str) -> int:
    return len(text)


@provides("ModelicaStrings_substring")
def _substring(text: str, start: int, end: int) -> str:
    return text[max(start, 1) - 1 : max(end, 0) if end >= start else max(start, 1)]


@provides("ModelicaStrings_compare")
def _compare(a: str, b: str, case: bool) -> Any:
    x, y = (a, b) if case else (a.lower(), b.lower())
    return 1 if x < y else 2 if x == y else 3


@provides("ModelicaStrings_skipWhiteSpace")
def _skip(text: str, start: int) -> int:
    while start <= len(text) and text[start - 1].isspace():
        start += 1
    return start


@provides("ModelicaStrings_hashString")
def _hash(text: str) -> int:
    h = 0xAAAAAAAA  # the hash function of Arash Partow, as in the C library that belongs to the standard library
    for i, c in enumerate(text.encode()):
        h ^= ~((h << 11) + (c ^ h >> 5)) if i % 2 else h << 7 ^ c * (h >> 3)
        h &= 0xFFFFFFFF
    return h - (1 << 32) if h & 0x80000000 else h


@provides("ModelicaInternal_fullPathName")
def _full_path(name: str) -> str:
    return Path(name).absolute().as_posix()


@provides("ModelicaInternal_stat")
def _stat(name: str) -> Any:
    p = Path(name)
    return 3 if p.is_dir() else 2 if p.is_file() else 1


@provides("ModelicaInternal_countLines")
def _count_lines(name: str) -> int:
    return len(_lines(name))


@provides("ModelicaInternal_readLine")
def _read_line(name: str, number: int) -> tuple[str, bool]:
    lines = _lines(name)
    return (lines[number - 1], False) if number <= len(lines) else ("", True)


@provides("ModelicaInternal_getcwd")
def _cwd(*_: Any) -> str:
    return Path.cwd().as_posix()


def _lines(name: str) -> list[str]:
    try:
        return Path(name).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise ModelError(f"The file {name!r} cannot be read: {exc.strerror}.") from None


@provides("ModelicaError")
def _error(text: str) -> None:
    raise ModelError(text)


# ------------------------------------------------------------------------------------- Modelica.Math.Random

_WORD = (1 << 64) - 1


def _words(state: np.ndarray) -> list[int]:
    """Pairs of 32-bit integers as 64-bit numbers without sign."""
    s32 = [int(v) & 0xFFFFFFFF for v in state]
    return [lo | hi << 32 for lo, hi in zip(s32[::2], s32[1::2])]


def _halves(words: list[int]) -> np.ndarray:
    out = [x for w in words for x in (w & 0xFFFFFFFF, w >> 32)]
    return np.array([x - (1 << 32) if x & 0x80000000 else x for x in out], dtype=np.int64)


def _uniform(word: int) -> float:
    return (word - (1 << 64) if word >> 63 else word) * 2.0**-64 + 0.5


@provides("ModelicaRandom_xorshift64star")
def _xorshift64star(state: np.ndarray) -> tuple:
    (x,) = _words(state)
    x ^= x >> 12
    x ^= x << 25 & _WORD
    x ^= x >> 27
    x = x * 2685821657736338717 & _WORD
    return _uniform(x), _halves([x])


@provides("ModelicaRandom_xorshift128plus")
def _xorshift128plus(state: np.ndarray) -> tuple:
    a, b = _words(state)
    a ^= a << 23 & _WORD
    new = (a ^ b ^ a >> 17 ^ b >> 26) + b & _WORD
    return _uniform(new), _halves([b, new])


@provides("ModelicaRandom_xorshift1024star")
def _xorshift1024star(state: np.ndarray) -> tuple:
    s, p = _words(state[:32]), int(state[32]) & 15
    a = s[p]
    p = p + 1 & 15
    b = s[p]
    b ^= b << 31 & _WORD
    b ^= b >> 11
    a ^= a >> 30
    s[p] = a ^ b
    return _uniform(s[p] * 1181783497276652981 & _WORD), np.append(_halves(s), p)


_impure: dict[int, np.ndarray] = {}


@provides("ModelicaRandom_setInternalState_xorshift1024star")
def _set_state(state: np.ndarray, id_: int) -> tuple:
    _impure[id_] = state
    return ()


@provides("ModelicaRandom_impureRandom_xorshift1024star")
def _impure_random(id_: int) -> float:
    if id_ not in _impure:
        raise ModelError("impureRandom(...) is used before initializeImpureRandom(...).")
    y, _impure[id_] = _xorshift1024star(_impure[id_])
    return y


@provides("ModelicaRandom_automaticGlobalSeed")
def _seed(*_: Any) -> int:
    return 20150113  # always the same, so that a run can be repeated


# ------------------------------------------------------------------------------------------- scanning texts


@provides("ModelicaStrings_scanReal")
def _scan_real(text: str, start: int, unsigned: bool = False) -> tuple[int, float]:
    m = re.compile(r"\s*(" + ("" if unsigned else "[+-]?") + r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)").match(text, start - 1)
    return (m.end() + 1, float(m.group(1))) if m else (start, 0.0)


@provides("ModelicaStrings_scanInteger")
def _scan_integer(text: str, start: int, unsigned: bool = False) -> tuple[int, int]:
    m = re.compile(r"\s*(" + ("" if unsigned else "[+-]?") + r"\d+)(?![.eE])").match(text, start - 1)
    return (m.end() + 1, int(m.group(1))) if m else (start, 0)


@provides("ModelicaStrings_scanString")
def _scan_string(text: str, start: int) -> tuple[int, str]:
    m = re.compile(r'\s*"([^"]*)"').match(text, start - 1)
    return (m.end() + 1, m.group(1)) if m else (start, "")


@provides("ModelicaStrings_scanIdentifier")
def _scan_identifier(text: str, start: int) -> tuple[int, str]:
    m = re.compile(r"\s*([A-Za-z_]\w*)").match(text, start - 1)
    return (m.end() + 1, m.group(1)) if m else (start, "")


# --------------------------------------------------------------------------------------- Fourier transform


@provides("ModelicaFFT_kiss_fftr")
def _fft(u: np.ndarray, *_: Any) -> tuple:
    if len(u) % 2:
        return 1, np.zeros(len(u) // 2 + 1), np.zeros(len(u) // 2 + 1)
    f = np.fft.rfft(np.asarray(u, dtype=float))
    return 0, np.abs(f) / len(f), np.angle(f)


# --------------------------------------------------------------------------------------- Modelica.Math.Matrices


def _solution(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, int]:
    """A \\ B for square A; the number is not zero if A is singular."""
    from scipy.linalg import lapack

    _, _, x, info = lapack.dgesv(a.astype(float), b.astype(float).reshape(len(a), -1))
    return x.reshape(b.shape), int(info)


@provides("dgesv")
def _dgesv(a: np.ndarray, b: np.ndarray) -> tuple:
    return _solution(a, b)


@provides("dgesvx")
def _dgesvx(a: np.ndarray, b: np.ndarray, transposed: bool) -> tuple:
    x, info = _solution(a.T if transposed else a, b)
    return x, info, 1.0 / float(np.linalg.cond(a.astype(float), 1)) if not info else 0.0


@provides("dgtsv")
def _dgtsv(up: np.ndarray, mid: np.ndarray, low: np.ndarray, b: np.ndarray) -> tuple:
    return _solution(np.diag(low, -1) + np.diag(mid) + np.diag(up, 1), b)


@provides("dgbsv")
def _dgbsv(n: int, kl: int, ku: int, ab: np.ndarray, b: np.ndarray) -> tuple:
    a = np.zeros((n, n))
    for i in range(n):
        for j in range(max(0, i - kl), min(n, i + ku + 1)):
            a[i, j] = ab[kl + ku + i - j, j]
    return _solution(a, b)


@provides("dgelsy", "dgelsx")
def _dgelsy(a: np.ndarray, b: np.ndarray, rcond: float = 0.0) -> tuple:
    x, _, rank, _ = np.linalg.lstsq(a.astype(float), b.astype(float), rcond=max(rcond, 2.2e-16))
    out = np.zeros((max(a.shape), *b.shape[1:]))
    out[: len(x)] = x
    return out, 0, int(rank)


@provides("dgetrf")
def _dgetrf(a: np.ndarray) -> tuple:
    from scipy.linalg import lapack

    lu, pivots, info = lapack.dgetrf(a.astype(float))
    return lu, pivots.astype(np.int64) + 1, int(info)


@provides("dgetrs")
def _dgetrs(lu: np.ndarray, pivots: np.ndarray, b: np.ndarray) -> tuple:
    from scipy.linalg import lapack

    x, info = lapack.dgetrs(lu.astype(float), pivots.astype(np.int32) - 1, b.astype(float).reshape(len(lu), -1))
    return x.reshape(b.shape), int(info)


@provides("dgetri")
def _dgetri(lu: np.ndarray, pivots: np.ndarray) -> tuple:
    from scipy.linalg import lapack

    inverse, info = lapack.dgetri(lu.astype(float), pivots.astype(np.int32) - 1)
    return inverse, int(info)


@provides("dgeev")
def _dgeev(a: np.ndarray, *_: Any) -> tuple:
    from scipy.linalg import lapack

    real, imaginary, _, vectors, info = lapack.dgeev(a.astype(float))
    return real, imaginary, vectors, int(info)


@provides("dgeevx")
def _dgeevx(a: np.ndarray, *_: Any) -> tuple:
    from scipy.linalg import lapack

    real, imaginary, left, right, info = lapack.dgeev(a.astype(float), compute_vl=1, compute_vr=1)
    return real, imaginary, left, right, a.astype(float), int(info)


@provides("dgesvd")
def _dgesvd(a: np.ndarray, *_: Any) -> tuple:
    u, sigma, vt = np.linalg.svd(a.astype(float))
    return sigma, u, vt, 0


@provides("dgesdd")
def _dgesdd(a: np.ndarray, *_: Any) -> tuple:
    return _dgesvd(a)


@provides("dpotrf")
def _dpotrf(a: np.ndarray, upper: bool = True) -> tuple:
    try:
        low = np.linalg.cholesky(a.astype(float))
    except np.linalg.LinAlgError:
        return a.astype(float), 1
    return (low.T if upper else low), 0


def function_names() -> list[str]:
    """Names of all external functions that are available."""
    return sorted(REGISTRY)


__all__ = ["REGISTRY", "call_external", "function_names", "provides"]
