"""The kernel: compiled (`_kernel.c`) and opened with ctypes, or in Python."""

from __future__ import annotations

import ctypes as ct
from importlib.machinery import EXTENSION_SUFFIXES
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .evaluate import string_of
from .graph import ModelError, Node, inputs
from .program import BlockData, _Cell
from .trace import Traced

VERSION = 12  # of the interface
_int = ct.POINTER(ct.c_int)
_real = ct.POINTER(ct.c_double)
_Callback = ct.CFUNCTYPE(None, ct.c_int)

_SIGNATURES: dict[str, tuple[Any, list]] = {
    "pm_new": (ct.c_void_p, [ct.c_int, ct.c_int, ct.c_int, *[_int] * 6, ct.c_int, _int, _Callback]),
    "pm_free": (None, [ct.c_void_p]),
    "pm_coefficients": (_real, [ct.c_void_p]),
    "pm_hint": (_real, [ct.c_void_p]),
    "pm_mode": (_real, [ct.c_void_p]),
    "pm_scale": (_real, [ct.c_void_p]),
    "pm_noise": (_real, [ct.c_void_p]),
    "pm_link": (
        None,
        [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_int, _int, _int, ct.c_int, _int, _real, ct.c_int, _int, _real,
         ct.c_int, _int],
    ),
    "pm_loud": (None, [ct.c_void_p, ct.c_int]),
    "pm_link_call": (None, [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int]),
    "pm_order": (None, [ct.c_void_p, ct.c_int, ct.c_int]),
    "pm_loosen": (None, [ct.c_void_p, ct.c_double]),
    "pm_unit": (None, [ct.c_void_p, ct.c_double]),
    "pm_live": (None, [ct.c_void_p, ct.c_int]),
    "pm_failed": (ct.c_int, [ct.c_void_p]),
    "pm_singular": (ct.c_longlong, [ct.c_void_p]),
    "pm_curve": (None, [ct.c_void_p, ct.c_int, ct.c_int, _real, _real, ct.c_int, ct.c_int, ct.c_double, ct.c_double,
        ct.c_double]),
    "pm_block": (
        ct.c_int,
        [ct.c_void_p, ct.c_int, _int, _int, ct.c_int, _int, _int, _int, *[ct.c_int, _int] * 4, ct.c_int, _real, ct.c_int],
    ),
    "pm_constraint": (
        ct.c_int,
        [ct.c_void_p, ct.c_int, ct.c_int, _int, _int, ct.c_int, _int, _int, _int, ct.c_int, _int, ct.c_int, _int, _real],
    ),
    "pm_history": (ct.c_int, [ct.c_void_p, ct.c_int, ct.c_int]),
    "pm_history_clear": (None, [ct.c_void_p]),
    "pm_belt": (ct.c_int, [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, _real, _real]),
    "pm_loop": (ct.c_int, [ct.c_void_p, ct.c_int, ct.c_int, _int, _int, ct.c_int, _int]),
    "pm_plan": (ct.c_int, [ct.c_void_p, ct.c_int, *[_int] * 7]),
    "pm_chain": (None, [ct.c_void_p, ct.c_int, _int, _int, _real]),
    "pm_watch": (None, [ct.c_void_p, ct.c_int, _int, _real, _int, _int, _int, _int, ct.c_double]),
    "pm_values_from": (ct.c_int, [ct.c_void_p, ct.c_int, ct.c_int]),
    "pm_residual": (None, [ct.c_void_p, ct.c_int, _real, _real]),
    "pm_event": (
        ct.c_int,
        [ct.c_void_p, ct.c_int, ct.c_int, _int, _int, ct.c_int, _int, _int, _int, ct.c_int, _int, _int],
    ),
    "pm_expand": (ct.c_int, [ct.c_void_p, ct.c_int, ct.c_int]),
    "pm_project": (ct.c_int, [ct.c_void_p, ct.c_int]),
    "pm_split": (None, [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int]),
    "pm_lenient": (None, [ct.c_void_p, ct.c_int]),
    "pm_choice": (None, [ct.c_void_p, ct.c_int, ct.c_int, _int]),
    "pm_crossing": (ct.c_double, [ct.c_void_p, ct.c_int, ct.c_double, ct.c_double, _real, _real]),
    "pm_given": (ct.c_int, [ct.c_void_p, ct.c_int, ct.c_int]),
    "pm_jacobian": (None, [ct.c_void_p, ct.c_int, ct.c_int, _int, _int, _real]),
    "pm_plan_after": (ct.c_int, [ct.c_void_p, ct.c_int, ct.c_int, _int]),
    "pm_move": (None, [ct.c_void_p, ct.c_int, ct.c_double]),
    "pm_step_size": (ct.c_double, [ct.c_void_p, ct.c_int, ct.c_double, ct.c_double]),
    "pm_run": (
        ct.c_int,
        [ct.c_void_p, ct.c_int, ct.c_int, ct.c_double, ct.c_int, ct.c_double, ct.c_double, ct.c_double, ct.c_int, ct.c_int,
         _int, _real, _real, _real, _real, _real, _int],
    ),
    "pm_stiff_new": (
        ct.c_void_p,
        [ct.c_int, ct.c_int, ct.c_int, _int, _int, ct.c_int, _int, _real, _real, _real, _real, _real, _int, _real, _real, _real],
    ),
    "pm_stiff_free": (None, [ct.c_void_p]),
    "pm_stiff_forget": (None, [ct.c_void_p]),
    "pm_stiff_counts": (None, [ct.c_void_p, _real]),
    "pm_stiff_run": (
        ct.c_int,
        [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_double, ct.c_double, _real, ct.c_int, ct.c_int, _int, _real,
            _real, _real,
         _real, _real, _real, _int],
    ),
    "pm_sparse_solve": (ct.c_int, [ct.c_int, ct.c_int, _int, _int, _real, _real, _real]),
    "pm_starved": (ct.c_int, []),
    "pm_version": (ct.c_int, []),
}  # fmt: skip
_WITHOUT_MEMORY = (  # these never ask for memory, or are the ones that tell
    "pm_free", "pm_stiff_free", "pm_coefficients", "pm_hint", "pm_mode", "pm_scale", "pm_noise", "pm_failed", "pm_singular",
    "pm_stiff_counts", "pm_starved", "pm_version",
)  # fmt: skip

_library: Any = None


def _fed(lib: Any) -> Any:
    """What ctypes does after a call: the result, or an exception if the kernel found no memory, since it is wrong then."""

    def checked(result: Any, _function: Any, _arguments: Any) -> Any:
        if lib.pm_starved():
            raise MemoryError("There is not enough memory for this model.")
        return result

    return checked


def library() -> Any:
    """The compiled kernel, or the same in Python where there is none (`_kernel_py.py`)."""
    global _library
    if _library is None:
        names = [f"_kernel{s}" for s in EXTENSION_SUFFIXES] + ["_kernel.dll", "_kernel.so", "_kernel.dylib"]
        paths = [Path(__file__).with_name(n) for n in names]
        wish = os.environ.get("PDAE_ASYMP_KERNEL")  # a path, or "python" for the kernel without compiled code
        if wish:
            paths = [Path(wish)] if wish != "python" else []
        for p in paths:
            if p.is_file():
                try:
                    lib = ct.CDLL(str(p))
                    for name, (result, arguments) in _SIGNATURES.items():
                        f = getattr(lib, name)
                        f.restype, f.argtypes = result, arguments
                        if name not in _WITHOUT_MEMORY:
                            f.errcheck = _fed(lib)
                    if lib.pm_version() == VERSION:
                        _library = lib
                        break
                except (OSError, AttributeError):
                    continue
        else:
            if wish and wish != "python":
                raise ModelError(f"{wish!r} (PDAE_ASYMP_KERNEL) is not a kernel of version {VERSION}.")
            from . import _kernel_py

            _library = _kernel_py
    return _library


def compiled() -> bool:
    """Whether the kernel is machine code; the one in Python gives the same results, but some hundred times slower."""
    return isinstance(library(), ct.CDLL)


def _pointer(values: Any, kind: Any, pointer: Any) -> Any:
    if values is None:
        return pointer() if isinstance(_library, ct.CDLL) else None
    a = np.ascontiguousarray(values, dtype=kind)
    if isinstance(_library, ct.CDLL):
        return a.ctypes.data_as(pointer) if a.size else pointer()
    if not a.size:
        a = np.zeros(1, dtype=kind)
    return memoryview(a.reshape(-1)).cast("B").cast("d" if kind is float else "i"), 0


def ints(values: Any) -> Any:
    """An array for the kernel, which may write into it if it has the right type already."""
    return _pointer(values, np.int32, _int)


def reals(values: Any) -> Any:
    return _pointer(values, float, _real)


def _array(p: Any, shape: tuple[int, ...]) -> np.ndarray:
    """An array of the kernel, not a copy."""
    if isinstance(_library, ct.CDLL):
        return np.ctypeslib.as_array(p, shape)
    return np.frombuffer(p[0], dtype=float)[: math.prod(shape)].reshape(shape)


class Kernel:
    """A program with its values."""

    def __init__(self, program: Any, top: int) -> None:
        lib = library()
        self.lib, self.program, self.top = lib, program, top
        self.error: BaseException | None = None
        self.cache: dict[int, list] = {}
        self.traced: dict[tuple, Traced] = {}
        self.missing: ModelError | None = None  # why a function had no value
        self.moment = 0  # the number of the moment with events: an impure function is called once at each
        self.moment_at = math.nan
        self._pointers: dict[int, tuple[np.ndarray, Any]] = {}
        self._why = np.zeros(1, dtype=np.int32)
        self._callback = _Callback(self._call) if compiled() else self._call
        p = program
        self.handle = lib.pm_new(
            len(p.maker), top + 1, len(p.op), ints(p.op), ints(p.out), ints(p.a), ints(p.b), ints(p.x), ints(p.y),
            len(p.quiet), ints(p.quiet), self._callback,
        )  # fmt: skip
        n = len(p.quiet)
        self.c = _array(lib.pm_coefficients(self.handle), (len(p.maker), top + 1))
        self.hint = _array(lib.pm_hint(self.handle), (n + 1,))
        self.mode = _array(lib.pm_mode(self.handle), (n + 1,))
        self.scale = _array(lib.pm_scale(self.handle), (n + 1,))
        self.noise = _array(lib.pm_noise(self.handle), (n + 1,))[:n]
        self.noise[:] = p.noise
        self.c[:, 0] = p.start
        self.hint[:] = np.nan
        for c in p.curves:
            lib.pm_curve(
                self.handle, len(c.coeffs), len(c.breaks), reals(c.breaks), reals(c.coeffs), int(c.extrapolation),
                int(c.smooth == 3), float(c.start), float(c.shift), float(c.period),
            )  # fmt: skip
        for source in p.histories:
            lib.pm_history(self.handle, source, p.static[source])
        for *numbers, places, contents in p.belts:
            lib.pm_belt(self.handle, *numbers, len(places), reals(places), reals(contents))
        for b in p.blocks:
            after = b.opsk if b.opsd is None else b.opsd
            lib.pm_block(
                self.handle, len(b.unknown), ints(b.unknown), ints(b.residual), len(b.row), ints(b.row), ints(b.col),
                ints(b.entry),
                len(b.ops0), ints(b.ops0), len(b.opsj), ints(b.opsj), len(b.opsk), ints(b.opsk), len(after), ints(after),
                2 if b.linear and all(p.static[s] for s in b.entry) else int(b.linear), reals(b.nominal), b.sweep,
            )  # fmt: skip
        for q in p.constraints:
            lib.pm_constraint(
                self.handle, len(q.residual), len(q.state), ints(q.state), ints(q.residual), len(q.row), ints(q.row), ints(q.col),
                ints(q.entry), len(q.ops0), ints(q.ops0), len(q.opsj), ints(q.opsj), reals(q.weight),
            )  # fmt: skip
        for loop in p.loops:
            lib.pm_loop(self.handle, loop.plan, len(loop.var), ints(loop.var), ints(loop.follows), loop.early, ints(loop.logical))
        for plan in p.plans:
            pool: list[int] = [0]
            kind, arg, from0, len0, fromk, lenk = [], [], [], [], [], []
            for step in plan.steps:
                kind.append(step[0])
                if step[0] == 0:
                    arg.append(0)
                    from0.append(len(pool))
                    len0.append(len(step[1]))
                    pool += step[1]
                    fromk.append(len(pool))
                    lenk.append(len(step[2]))
                    pool += step[2]
                else:
                    arg.append(step[1])
                    from0.append(step[2] if step[0] == 1 else 0)
                    len0.append(0)
                    fromk.append(0)
                    lenk.append(0)
            lib.pm_plan(
                self.handle, len(plan.steps), ints(kind), ints(arg), ints(from0), ints(len0), ints(fromk), ints(lenk), ints(pool)
            )  # fmt: skip

    def __del__(self) -> None:
        if getattr(self, "handle", None):
            self.lib.pm_free(self.handle)
            self.handle = None

    def at(self, a: np.ndarray) -> Any:
        """The pointer to an array of the right type that is used again and again."""
        known = self._pointers.get(id(a))
        if known is None or known[0] is not a:
            known = self._pointers[id(a)] = a, (ints if a.dtype == np.int32 else reals)(a)
        return known[1]

    # ----------------------------------------------------------------------------------- functions in Python

    def _call(self, k: int) -> None:
        n, slots, out = self.program.calls[k]
        if n.op == "all":  # only the calls that share these arguments read them
            return
        try:
            call, part = n.extra if n.op == "call" else (None, 0)
            if (
                call is not None
                and not call.closed
                and (part >= call.count or call.guard is None and not self.program.static[out])
            ):
                self.c[out, 0] = self._traced(k, n, slots[: len(call.args)])
            elif n.op == "call" and call is not None:
                self.c[out, 0] = self._computed(n, call, part, slots)
            else:
                self.c[out, 0] = self._value(k, n, [self.c[s, 0] for s in slots])
        except Exception as exc:  # it cannot pass through the compiled code
            if type(exc) is ModelError:  # wrong only if the value is needed
                self.missing = exc
            else:
                self.error = self.error or exc
            self.c[out, 0] = np.nan

    def _traced(self, k: int, n: Any, slots: list[int]) -> float:
        """The value of a function on its course, which the kernel follows from now on."""
        call, part = n.extra
        key = (id(call), *slots)
        w = self.traced.get(key)
        if w is None:
            w = self.traced[key] = Traced(call, list(n.args[: len(slots)]), slots, self.top, len(self.traced))
        values = [self.c[s, 0] for s in slots]
        now = w.course(self.c, self._decoded(n, values))
        if now is None:
            self.lib.pm_link(
                self.handle, w.number, None, 0, 0, ints([]), ints([]), 0, ints([]), reals([]), 0, ints([]), reals([]), 0, ints([])
            )  # fmt: skip
            return math.nan
        fixed = [s for s, a in zip(slots, n.args) if isinstance(a, Node) and a.type != "R"]
        self.lib.pm_link(
            self.handle, w.number, now.kernel.handle, now.plan, len(w.slots), ints(w.slots), ints(now.inputs), len(fixed),
            ints(fixed), reals([self.c[s, 0] for s in fixed]), len(now.decisions), ints(now.decisions), reals(now.expected),
            len(now.results), ints(now.results),
        )  # fmt: skip
        if id(call) in self.program.loud:
            self.lib.pm_loud(self.handle, w.number)
        self.lib.pm_link_call(self.handle, k, w.number, part)
        return now.kernel.c[now.results[part], 0]

    def _computed(self, n: Any, call: Any, part: int, slots: list[int]) -> float:
        """A result of a function; it is computed again only when an argument has changed."""
        known = self.cache.get(id(call))
        if known is None:
            known = self.cache[id(call)] = [np.array(slots, dtype=int), None, None, call.type.elem.tree.purity == "impure"]
        values = self.c[known[0], 0]
        key = (values.tobytes(), self.moment if known[3] else 0)
        if known[1] != key:
            known[2] = call.compute(self._decoded(n, values.tolist()))
            known[1] = key
        return self.program.encode(known[2][part])

    def _decoded(self, n: Any, values: list[float]) -> list[Any]:
        decode = self.program.decode
        return [decode(v, a.type, getattr(a, "enum", None)) if isinstance(a, Node) else a for v, a in zip(values, inputs(n))]

    @property
    def problem(self) -> str:
        """Why a function had no value, if one had none."""
        found = next((w.problem for w in self.traced.values() if w.problem), "")
        return found or str(self.missing or "")

    def _value(self, k: int, n: Any, values: list[float]) -> float:
        p = self.program
        if isinstance(n, _Cell):
            x, y, c = n.table.polynomial(int(values[0]), int(values[1]))
            if n.part < 2:
                return (x, y)[n.part]
            a, b = divmod(n.part - 2, n.side)
            return float(c[a, b]) if a < c.shape[0] and b < c.shape[1] else 0.0
        args = self._decoded(n, values)
        if n.op == "nextevent":
            return n.extra.table.next_event(args[0])
        if n.op == "join":
            return p.encode(args[0] + args[1])
        if n.op == "string":
            return p.encode(string_of(args[0], dict(n.extra or ())))
        if n.op == "gamma":
            return math.gamma(args[0])
        raise ModelError(f"The operation {n.op!r} cannot be computed.")

    def check(self) -> None:
        if self.error is not None:
            exc, self.error = self.error, None
            raise exc

    # ------------------------------------------------------------------------------------------- the solver

    def chain(self, x: list[int], d: list[int], tolerance: list[float]) -> None:
        self.lib.pm_chain(self.handle, len(x), ints(x), ints(d), reals(tolerance))

    def watch(
        self, slots: list[int], floors: list[float], shown: list[bool], slope_of: list[int], terms: list[list[int]], tol: float
    ) -> None:  # fmt: skip
        """Quantities whose series must hold for the whole step; `shown` tells which of them nothing else needs, and
        `slope_of` where the variable is whose derivative each of them is, or -1; `terms` are the parts of a sum."""
        first = np.cumsum([0, *map(len, terms)], dtype=np.int32)
        self.lib.pm_watch(
            self.handle, len(slots), ints(slots), reals(floors), ints(np.array(shown, dtype=np.int32)), ints(slope_of),
            ints(first), ints([s for x in terms for s in x]), tol,
        )  # fmt: skip

    def forget(self) -> None:
        """The past begins now."""
        self.lib.pm_history_clear(self.handle)

    def live(self, on: bool) -> None:
        self.lib.pm_live(self.handle, int(on))

    def values(self, plan: int, first: int = 0) -> int:
        """All values of a plan; the number of the step without a solution + 1, or 0."""
        bad = self.lib.pm_values_from(self.handle, plan, first)
        self.check()
        return bad

    def singular(self) -> int:
        """How often equations left some unknowns open."""
        return self.lib.pm_singular(self.handle)

    def failed(self) -> int:
        return self.lib.pm_failed(self.handle)

    def residual(self, block: int, jacobian: bool = True) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.program.blocks[block].unknown)
        f, j = np.zeros(n), np.zeros((n, n))
        self.lib.pm_residual(self.handle, block, reals(f), reals(j if jacobian else None))
        self.check()
        return f, j

    def loosen(self, factor: float) -> None:
        """Quantities that differ by up to `factor` times the usual rounding error count as equal in conditions."""
        self.lib.pm_loosen(self.handle, factor)

    def event(self, plan: int, pre: np.ndarray, now: np.ndarray, reinit: tuple[np.ndarray, ...], flags: np.ndarray) -> int:
        at = self.at
        bad = self.lib.pm_event(
            self.handle, plan, len(pre), at(pre), at(now), len(reinit[0]), *map(at, reinit), len(flags), at(flags), at(self._why)
        )
        self.check()
        return bad

    def order(self, plan: int, k: int) -> None:
        """One order, when the lower ones are there."""
        self.lib.pm_order(self.handle, plan, k)
        self.check()

    def expand(self, plan: int, top: int | None = None) -> None:
        self.lib.pm_expand(self.handle, plan, self.top if top is None else top)
        self.check()

    def project(self, most: int = 20) -> bool:
        return not self.lib.pm_project(self.handle, most)

    def given(self, plan: int, top: int) -> int:
        bad = self.lib.pm_given(self.handle, plan, top)
        self.check()
        return bad

    def jacobian(self, plan: int, x: np.ndarray, d: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), len(x)))
        self.lib.pm_jacobian(self.handle, plan, len(x), ints(x), ints(d), reals(out))
        return out

    def crossing(self, top: int, h: float, back: float, when: np.ndarray, following: np.ndarray) -> float:
        return self.lib.pm_crossing(self.handle, top, h, back, reals(when), reals(following))

    def constraint_jacobian(self, number: int) -> np.ndarray:
        q = self.program.constraints[number]
        out = np.zeros((len(q.residual), len(q.state)))
        np.add.at(out, (q.row, q.col), self.c[q.entry, 0])
        return out

    def constrained_plan(self, plan: int, parts: list[tuple[int, list[int]]]) -> int:
        """A plan in which the constraints determine the chosen states before everything else follows."""
        blocks = []
        p = self.program
        for number, chosen in parts:
            q = p.constraints[number]
            place = {k: i for i, k in enumerate(chosen)}
            use = [i for i, c in enumerate(q.col) if c in place]
            row, col = [q.row[i] for i in use], [place[q.col[i]] for i in use]
            entry, unknown = [q.entry[i] for i in use], [q.state[k] for k in chosen]
            higher = [i for i in q.ops0 if not p.static[p.out[i]]]
            names = {slot: n for n, slot in p.slots.items()}
            p.blocks.append(
                BlockData(unknown, q.residual, row, col, entry, q.ops0, q.opsj, higher, False, [q.weight[k] for k in chosen],
                          [str(names.get(u, u)) for u in unknown])
            )  # fmt: skip
            blocks.append(
                self.lib.pm_block(
                    self.handle, len(unknown), ints(unknown), ints(q.residual), len(row), ints(row), ints(col), ints(entry),
                    len(q.ops0), ints(q.ops0), len(q.opsj), ints(q.opsj), len(higher), ints(higher), len(higher), ints(higher),
                    0, reals([q.weight[k] for k in chosen]), -1,
                )
            )  # fmt: skip
        return self.lib.pm_plan_after(self.handle, plan, len(blocks), ints(blocks))

    def run(
        self, plan: int, clock: int, stop: float, tol: float, cap: float, least: float, most: int, keep: np.ndarray,
        begin: np.ndarray, length: np.ndarray, store: np.ndarray, when: np.ndarray, following: np.ndarray,
    ) -> tuple[int, int]:  # fmt: skip
        """At most `most` steps; their beginnings, lengths and series go to the arrays."""
        done = self.lib.pm_run(
            self.handle, plan, clock, stop, self.top, tol, cap, least, most, len(keep),
            *map(self.at, (keep, begin, length, store, when, following, self._why)),
        )  # fmt: skip
        self.check()
        return done, int(self._why[0])
