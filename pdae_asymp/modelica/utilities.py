"""Modelica.Utilities: files, streams, scanning of text and the system, written anew in Python.

The C functions of the library are described in its documentation; that is all that is used here. A model may read any
file, but write, rename and delete only in the current directory and below. Commands for the shell, another working
directory and changes of environment variables are refused.
"""

from __future__ import annotations

import datetime
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any
import uuid

import numpy as np

from .external import provides
from .graph import ModelError

# ----------------------------------------------------------------------------------------------- Scanning text

_NUMBER = r"\d+(?:\.\d*)?(?:[eE][+-]?\d+)?"
_REAL, _SIGNED_REAL = re.compile(_NUMBER), re.compile("[+-]?" + _NUMBER)
_INTEGER, _SIGNED_INTEGER = re.compile(r"\d+(?![\d.eE])"), re.compile(r"[+-]?\d+(?![\d.eE])")
_STRING = re.compile(r'"((?:[^"\\]|\\.)*)"', re.DOTALL)
_IDENTIFIER = re.compile(r"[A-Za-z]\w*", re.ASCII)


def _scan(pattern: re.Pattern, text: str, start: int, failure: Any, value: Any) -> tuple[int, Any]:
    """The place after the token and its value, or the starting point and a substitute."""
    i = max(start, 1) - 1
    while i < len(text) and text[i].isspace():
        i += 1
    m = pattern.match(text, i)
    return (m.end() + 1, value(m)) if m else (start, failure)


@provides("ModelicaStrings_scanReal")
def _scan_real(text: str, start: int = 1, unsigned: bool = False) -> tuple[int, float]:
    return _scan(_REAL if unsigned else _SIGNED_REAL, text, start, 0.0, lambda m: float(m[0]))


@provides("ModelicaStrings_scanInteger")
def _scan_integer(text: str, start: int = 1, unsigned: bool = False) -> tuple[int, int]:
    return _scan(_INTEGER if unsigned else _SIGNED_INTEGER, text, start, 0, lambda m: int(m[0]))


@provides("ModelicaStrings_scanString")
def _scan_string(text: str, start: int = 1) -> tuple[int, str]:
    return _scan(_STRING, text, start, "", lambda m: m[1])


@provides("ModelicaStrings_scanIdentifier")
def _scan_identifier(text: str, start: int = 1) -> tuple[int, str]:
    return _scan(_IDENTIFIER, text, start, "", lambda m: m[0])


# ------------------------------------------------------------------------------------------- Files and streams


def _own(name: str) -> Path:
    """The path of a file that a model may change."""
    p, here = Path(name).resolve(), Path.cwd().resolve()
    if p == here or here not in p.parents:
        raise ModelError(f"A model may write and delete only below the current directory, which {name!r} is not.")
    return p


def _attempt(what: str, name: str, f: Any) -> Any:
    try:
        return f()
    except OSError as exc:
        raise ModelError(f"{name!r} cannot be {what}: {exc.strerror}.") from None


@provides("ModelicaInternal_print")
def _print(text: str, name: str = "") -> tuple:
    if name in ("", "terminal"):
        print(text, file=sys.stderr)
        return ()

    def append() -> None:
        with _own(name).open("a", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")

    _attempt("written", name, append)
    return ()


@provides("ModelicaStreams_closeFile")
def _close(name: str) -> tuple:
    return ()  # files are never left open


@provides("ModelicaInternal_readFile")
def _read_file(name: str) -> np.ndarray:
    lines = _attempt("read", name, lambda: Path(name).read_text(encoding="utf-8", errors="replace").splitlines())
    return np.array(lines, dtype=object)


@provides("ModelicaIO_writeRealMatrix")
def _write_matrix(name: str, matrix: str, values: np.ndarray, append: bool = False, version: str = "4") -> bool:
    from scipy.io import loadmat, savemat

    if version not in ("4", "6", "7"):
        raise ModelError(f"MATLAB files of version {version!r} are not known; '4', '6' and '7' are.")
    p, a = _own(name), np.atleast_2d(np.asarray(values, dtype=float))
    others = {}
    if append and p.is_file():
        others = {k: v for k, v in loadmat(p).items() if not k.startswith("__")}
    kind = {"format": "4"} if version == "4" else {"format": "5", "do_compression": version == "7"}
    _attempt("written", name, lambda: savemat(p, {**others, matrix: a}, appendmat=False, **kind))
    return True


def _names(directory: str) -> list[str]:
    return _attempt("read", directory, lambda: sorted(os.listdir(directory)))


@provides("ModelicaInternal_getNumberOfFiles")
def _number_of_files(directory: str) -> int:
    return len(_names(directory))


@provides("ModelicaInternal_readDirectory")
def _read_directory(directory: str, number: int) -> np.ndarray:
    return np.array(_names(directory)[:number], dtype=object)


@provides("ModelicaInternal_mkdir")
def _make_directory(name: str) -> tuple:
    _attempt("made", name, lambda: _own(name).mkdir(exist_ok=True))
    return ()


@provides("ModelicaInternal_rmdir")
def _remove_directory(name: str) -> tuple:
    _attempt("removed", name, lambda: _own(name).rmdir())
    return ()


@provides("ModelicaInternal_removeFile")
def _remove_file(name: str) -> tuple:
    _attempt("removed", name, lambda: _own(name).unlink())
    return ()


@provides("ModelicaInternal_rename")
def _rename(old: str, new: str) -> tuple:
    _attempt("renamed", old, lambda: _own(old).rename(_own(new)))
    return ()


@provides("ModelicaInternal_copyFile")
def _copy(old: str, new: str) -> tuple:
    if Path(new).exists():
        raise ModelError(f"{old!r} cannot be copied: {new!r} exists already.")
    _attempt("copied", old, lambda: shutil.copyfile(old, _own(new)))
    return ()


@provides("ModelicaInternal_temporaryFileName")
def _temporary() -> str:
    return (Path(tempfile.gettempdir()) / f"modelica_{uuid.uuid4().hex}").as_posix()


# -------------------------------------------------------------------------------------------------- The system


@provides("ModelicaInternal_getenv")
def _environment(name: str, slashes: bool = False) -> tuple[str, bool]:
    text = os.environ.get(name)
    return ("", False) if text is None else (text.replace("\\", "/") if slashes else text, True)


@provides("ModelicaInternal_getTime")
def _time() -> tuple[int, ...]:
    n = datetime.datetime.now()
    return n.microsecond // 1000, n.second, n.minute, n.hour, n.day, n.month, n.year


@provides("ModelicaInternal_getpid")
def _process() -> int:
    return os.getpid()
