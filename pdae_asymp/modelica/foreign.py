"""External functions in C (chapter 12.9), only if the user allows foreign code.

The text of the annotation `Include` and a small function that hands over the arguments are translated by a C compiler of
the system into a library of its own, which is then loaded into this process. Such code can do anything that the user can
do, so nothing of this happens without `foreign=True` or `--foreign-code`.
"""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, Any
import weakref

import numpy as np

from . import graph as g
from . import syntax as s
from .evaluate import Env, ExternalValue
from .graph import ModelError
from .values import array

if TYPE_CHECKING:
    from .evaluate import Evaluator, FunctionType, Input

_C = {"R": "double", "I": "int", "B": "int", "E": "int", "S": "const char*", "X": "void*"}
_KINDS = {"R": np.float64, "I": np.intc, "B": np.intc, "E": np.intc}

_HEADER = """#ifndef MODELICA_UTILITIES_H
#define MODELICA_UTILITIES_H
#include <stdarg.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
void ModelicaMessage(const char *text);
void ModelicaFormatMessage(const char *text, ...);
void ModelicaVFormatMessage(const char *text, va_list args);
void ModelicaWarning(const char *text);
void ModelicaFormatWarning(const char *text, ...);
void ModelicaVFormatWarning(const char *text, va_list args);
void ModelicaError(const char *text);
void ModelicaFormatError(const char *text, ...);
void ModelicaVFormatError(const char *text, va_list args);
char *ModelicaAllocateString(size_t length);
char *ModelicaAllocateStringWithErrorReturn(size_t length);
char *ModelicaDuplicateString(const char *text);
char *ModelicaDuplicateStringWithErrorReturn(const char *text);
#ifdef __cplusplus
}
#endif
#endif
"""

_SUPPORT = r"""
#include "ModelicaUtilities.h"
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static jmp_buf pm_way_out;
static char pm_error[2000];
static void *pm_texts[1000];
static int pm_count = 0;
void ModelicaVFormatMessage(const char *text, va_list args) { vprintf(text, args); fflush(stdout); }
void ModelicaMessage(const char *text) { fputs(text, stdout); fflush(stdout); }
void ModelicaFormatMessage(const char *text, ...) { va_list a; va_start(a, text); ModelicaVFormatMessage(text, a); va_end(a); }
void ModelicaVFormatWarning(const char *text, va_list args) { vfprintf(stderr, text, args); }
void ModelicaWarning(const char *text) { fputs(text, stderr); }
void ModelicaFormatWarning(const char *text, ...) { va_list a; va_start(a, text); ModelicaVFormatWarning(text, a); va_end(a); }
void ModelicaVFormatError(const char *text, va_list args) {
    vsnprintf(pm_error, sizeof pm_error, text, args);
    longjmp(pm_way_out, 1);
}
void ModelicaError(const char *text) {
    snprintf(pm_error, sizeof pm_error, "%s", text);
    longjmp(pm_way_out, 1);
}
void ModelicaFormatError(const char *text, ...) { va_list a; va_start(a, text); ModelicaVFormatError(text, a); va_end(a); }
char *ModelicaAllocateStringWithErrorReturn(size_t length) {
    char *text = pm_count < 1000 ? (char *)calloc(length + 1, 1) : NULL;
    if (text) pm_texts[pm_count++] = text;
    return text;
}
char *ModelicaAllocateString(size_t length) {
    char *text = ModelicaAllocateStringWithErrorReturn(length);
    if (!text) ModelicaError("No memory is left for a text.");
    return text;
}
char *ModelicaDuplicateStringWithErrorReturn(const char *text) {
    char *copy = ModelicaAllocateStringWithErrorReturn(strlen(text));
    return copy ? strcpy(copy, text) : NULL;
}
char *ModelicaDuplicateString(const char *text) { return strcpy(ModelicaAllocateString(strlen(text)), text); }
"""

_CALL = r"""
#ifdef _WIN32
__declspec(dllexport)
#endif
const char *pm_call(void **a) {
    while (pm_count) free(pm_texts[--pm_count]);
    if (setjmp(pm_way_out)) return pm_error;
    %s;
    return NULL;
}
"""

_libraries: dict[tuple, Any] = {}
_place: list[Path] = []


def _directory() -> Path:
    if not _place:
        _place.append(Path(tempfile.mkdtemp(prefix="pdae_asymp_")))
        # finalizers run at the end in reverse order: the destructors, which may need the folder, come before this one
        weakref.finalize(_build, shutil.rmtree, _place[0], True)
        (_place[0] / "ModelicaUtilities.h").write_text(_HEADER, encoding="utf-8")
    return _place[0]


def _compilers() -> list[str]:
    asked = os.environ.get("CC")
    return [asked] if asked else [c for c in ("clang", "gcc", "cc") if shutil.which(c)]


def _build(name: str, source: str, options: list[str]) -> Any:
    """Translate and load; a compiler for another kind of processor gives a library that cannot be loaded."""
    key = (source, *options)
    if key in _libraries:
        return _libraries[key]
    where = _directory()
    stem = f"f{len(_libraries)}"
    code = where / f"{stem}.c"
    code.write_text(source, encoding="utf-8")
    problems = []
    for number, compiler in enumerate(_compilers()):
        out = where / f"{stem}_{number}{'.dll' if sys.platform == 'win32' else '.so'}"
        command = [shutil.which(compiler) or compiler, "-shared", "-O2", "-w", "-o", str(out), str(code), f"-I{where}", *options]
        if sys.platform != "win32":
            command += ["-fPIC", "-lm"]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as exc:
            problems.append(f"{compiler}: {exc}")
            continue
        if done.returncode:
            problems.append(f"{compiler}: {(done.stderr or done.stdout).strip()[:600]}")
            continue
        try:
            library = ct.CDLL(str(out))
        except OSError as exc:
            problems.append(f"{compiler}: {exc}")
            continue
        library.pm_call.restype = ct.c_char_p
        library.pm_call.argtypes = [ct.POINTER(ct.c_void_p)]
        _libraries[key] = library
        return library
    if not problems:
        raise ModelError(f"The external function {name!r} needs a C compiler (clang, gcc or cc, or that of the variable CC).")
    raise ModelError(f"The external function {name!r} could not be translated. {' '.join(problems)}")


class Handle(ExternalValue):
    """What the constructor of an external object returned; the destructor runs when nothing uses it any more."""

    def __init__(self, pointer: int | None) -> None:
        self.pointer = pointer


def _texts(annotation: Any, name: str, ev: Evaluator, env: Env) -> list[str]:
    tree = annotation.get(name) if annotation is not None else None
    if tree is None:
        return []
    v = ev.ev(tree, env)
    return [str(x) for x in v.flat] if isinstance(v, np.ndarray) else [str(v)]


def _folders(ev: Evaluator, t: FunctionType, given: list[str], default: str) -> list[Path]:
    from .library import split_name

    out = []
    for uri in given or [f"modelica://{split_name(t.elem.path)[0]}/Resources/{default}"]:
        try:
            place = Path(ev.library.resource(uri))
        except (ModelError, OSError):
            if given:
                raise
            continue
        if place.is_dir():
            out.append(place)
    return out


def call(ev: Evaluator, t: FunctionType, env: Env) -> Any:
    """Run an external function with known arguments; its results in order."""
    ext, name = t.external, t.external.function or t.elem.tree.name
    if ext.language.upper() not in ("C", "C89", "C90", "C99", "C11", "C17", "C18"):
        raise ModelError(f"External functions in {ext.language} cannot be called; {name!r} of {t.elem.path!r} is one.")
    values = env.frame.values
    results = {i.name: i for i in (*t.outputs, *t.locals)}
    boxes: dict[str, Any] = {}  # memory of the outputs and of local arrays

    def box(i: Input) -> Any:
        if i.name not in boxes:
            if i.spec:
                if i.kind not in _KINDS:
                    raise ModelError(f"{i.name!r} of {t.elem.path!r}: only arrays of numbers can be handed to C as a result.")
                boxes[i.name] = np.zeros(ev.local_dims(i, env), dtype=_KINDS[i.kind])
            else:
                kinds = {"R": ct.c_double, "S": ct.c_char_p, "X": ct.c_void_p}
                boxes[i.name] = kinds.get(i.kind, ct.c_int)()
        return boxes[i.name]

    kept: list[Any] = []  # memory that must live as long as the call
    places: list[int] = []

    def place(x: Any) -> int:
        """The number of a place among the arguments of the call."""
        kept.append(x)
        places.append(x.ctypes.data if isinstance(x, np.ndarray) else ct.addressof(x))
        return len(places) - 1

    def by_value(x: Any, kind: str) -> str:
        if kind == "X":
            return f"*(void**)a[{place(ct.c_void_p(x.pointer))}]"
        if kind == "S":
            return f"*(const char**)a[{place(ct.c_char_p(str(x).encode()))}]"
        if kind == "R":
            return f"*(double*)a[{place(ct.c_double(float(x)))}]"
        return f"*(int*)a[{place(ct.c_int(int(g.rank(x))))}]"

    def argument(tree: Any) -> tuple[str, str]:
        """The type and the text of one argument."""
        if isinstance(tree, s.Ref) and len(tree.parts) == 1 and tree.parts[0][1] is None:
            i = results.get(tree.parts[0][0])
            if i is not None:
                known = values.get(i.name)
                if i in t.outputs or known is None or i.spec:
                    kind = _C.get(i.kind) or _refused(i.name, t)
                    return f"{kind}*", f"({kind}*)a[{place(box(i))}]"
        if isinstance(tree, s.Call) and s.dotted(tree.name) == "size":
            return "size_t", f"*(size_t*)a[{place(ct.c_size_t(int(ev.ev(tree, env))))}]"
        v = ev.ev(tree, env)
        if isinstance(v, np.ndarray):
            kind = g.kind(v.flat[0]) if v.size else "R"
            if kind == "S":
                texts = (ct.c_char_p * max(v.size, 1))(*(str(x).encode() for x in v.flat))
                return "const char**", f"(const char**)a[{place(texts)}]"
            data = np.array([g.rank(x) for x in v.flat], dtype=_KINDS[kind]).reshape(v.shape)
            return f"const {_C[kind]}*", f"({_C[kind]}*)a[{place(np.ascontiguousarray(data))}]"
        if isinstance(v, Handle):
            return "void*", by_value(v, "X")
        if not isinstance(v, (bool, int, float, str, g.Literal, np.number)):
            _refused(s.show(tree), t)
        return _C[g.kind(v)], by_value(v, g.kind(v))

    trees = ext.args
    back = s.dotted(ext.output) if ext.output is not None else None
    if not ext.function:  # 12.9.1.1: all inputs and outputs in order, arrays with their sizes; one output is returned
        if len(t.outputs) == 1 and not t.outputs[0].spec:
            back = t.outputs[0].name
        trees = []
        for i in (*t.inputs, *t.outputs):
            if i.name != back:
                ref = s.Ref(((i.name, None),), False, ext.at)
                trees.append(ref)
                size = s.Ref((("size", None),), False, ext.at)
                trees += [s.Call(size, [ref, s.Num(k + 1, None)], [], None, ext.at) for k in range(i.rank)]
    try:
        given = [argument(x) for x in trees]
    except TypeError as exc:
        raise ModelError(f"The arguments of the external function {name!r} are not supported: {exc}") from None
    text = f"{name}({', '.join(x for _, x in given)})"
    kind = "void"
    if back is not None:
        i = results.get(back) or _refused(back, t)
        kind = _C.get(i.kind) or _refused(back, t)
        if i.spec:
            _refused(back, t)
        text = f"*({kind}*)a[{place(box(i))}] = {text}"
    scope = Env(t.external_scope)
    include = "\n".join(_texts(ext.annotation, "Include", ev, scope))
    libraries = _texts(ext.annotation, "Library", ev, scope)
    options = [f"-I{p}" for p in _folders(ev, t, _texts(ext.annotation, "IncludeDirectory", ev, scope), "Include")]
    if libraries:
        for p in _folders(ev, t, _texts(ext.annotation, "LibraryDirectory", ev, scope), "Library"):
            options += [f"-L{q}" for q in (p / _platform(), p) if q.is_dir()]
        options += [f"-l{x}" for x in libraries if x]
    if not include:
        include = f"extern {kind} {name}({', '.join(k for k, _ in given) or 'void'});"
    library = _build(name, "\n".join((_SUPPORT, include, _CALL % text)), options)
    problem = library.pm_call((ct.c_void_p * max(len(places), 1))(*places))
    if problem is not None:
        raise ModelError(f"{t.elem.path!r}: {problem.decode(errors='replace').strip()}")

    def value(i: Input) -> Any:
        x = boxes.get(i.name)
        if x is None:
            raise ModelError(f"The external function {name!r} does not give the output {i.name!r}.")
        if i.spec:
            return array([_known(i, y) for y in x.flat], x.shape)
        if i.kind == "S":
            return (x.value or b"").decode(errors="replace")
        return Handle(x.value) if i.kind == "X" else _known(i, x.value)

    out = tuple(value(i) for i in t.outputs)
    for x in out:
        if isinstance(x, Handle):
            _destroy_later(ev, t, x)
    return out if len(out) != 1 else out[0]


def _known(i: Input, x: Any) -> Any:
    if i.kind == "R":
        return float(x)
    return bool(x) if i.kind == "B" else g.Literal(i.enum, int(x)) if i.kind == "E" else int(x)


def _refused(what: str, t: FunctionType) -> Any:
    raise ModelError(f"{what!r} cannot be handed over to the external function of {t.elem.path!r}.")


def _platform() -> str:
    bits = "64" if sys.maxsize > 2**32 else "32"
    system = {"win32": "win", "darwin": "darwin"}.get(sys.platform, "linux")
    return ("aarch64-linux" if system == "linux" else "aarch64-darwin") if platform.machine().lower() in (
        "arm64", "aarch64"
    ) and system != "win" else system + bits  # fmt: skip


def _destroy_later(ev: Evaluator, t: FunctionType, handle: Handle) -> None:
    """Call the destructor at the end. It gets a second handle, since the first one is gone then."""
    owner = t.elem.up
    destructor = owner.local("destructor") if owner is not None and hasattr(owner, "local") else None
    if destructor is None:
        return
    twin = Handle(handle.pointer)

    def end() -> None:
        try:
            kind = ev.function(destructor)
            ev.run(kind, kind.match([twin], {}))
        except ModelError:
            pass

    weakref.finalize(handle, end)
