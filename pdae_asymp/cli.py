"""Command-line interface for pdae-asymp."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

from . import __version__

SUFFIXES = (".mo", ".pmo", ".step", ".stp", ".txt")
METHODS = ("auto", "polynomial", "series", "taylor", "frobenius", "wkb", "exact")
TIME_METHODS = ("explicit", "implicit")  # of the engine for models of time only


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pdae-asymp",
        description="Solve systems of algebraic, ordinary and partial differential equations written in PDE-Modelica.",
        epilog=(
            "exit status: 0 solved, 1 invalid input, 2 ill-posed model (contradictory or missing "
            "conditions), 3 not solved to the requested accuracy"
        ),
    )
    p.add_argument("file", help="path to a PDE-Modelica (.pmo / .mo) file, a package, or the name of a class in a library")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument(
        "-m",
        "--method",
        choices=(*METHODS, *TIME_METHODS),
        default="auto",
        help="auto: exact power series if one exists, else Taylor polynomials to the given tolerance (default); "
        "explicit and implicit: steps in time with --engine time",
    )
    p.add_argument("-p", "--param", action="append", metavar="NAME=EXPR", help="override a model parameter (repeatable)")
    p.add_argument("--model", metavar="NAME", help="the model to solve if the file defines several (default: the last one)")
    p.add_argument("--check", action="store_true", help="analyse the model (variables, index, conditions) and exit")

    o = p.add_argument_group("output")
    o.add_argument("--eval", dest="eval_points", action="append", metavar="x=..,t=..", help="evaluate at a point (repeatable)")
    o.add_argument("--compare", action="append", metavar="FIELD=EXPR", help="report the deviation from a known solution")
    o.add_argument("--integral", action="append", metavar="EXPR", help='integrate, e.g. "on(Part.face): pder(T,n)" or "u^2"')
    o.add_argument("--range", action="append", metavar="EXPR", help="smallest and largest value of an expression, with places")
    o.add_argument("--format", choices=("text", "latex", "python", "json"), default="text")
    o.add_argument("-o", "--output", help="write the report to a file")
    o.add_argument("--export-csv", metavar="FILE", help="write the solution on a uniform grid")
    o.add_argument("--grid-points", type=int, default=21, help="points per axis for --export-csv (default 21)")
    o.add_argument("--plot", metavar="FILE", help="save a figure (needs matplotlib)")
    o.add_argument("-v", "--verbose", action="store_true")

    m = p.add_argument_group("models of time only and libraries")
    m.add_argument(
        "--engine",
        choices=("auto", "fields", "time"),
        default="auto",
        help="time: the whole of Modelica for models without fields, also with thousands of variables; fields: equations with "
        "fields as well; auto (default): time for classes of a library and where the other one does not know the language",
    )
    m.add_argument(
        "--library", action="append", metavar="PATH", help="directory with Modelica libraries, or one library (repeatable)"
    )
    m.add_argument("--start", type=float, metavar="T", help="first moment (default: the experiment annotation, else 0)")
    m.add_argument("--stop", type=float, metavar="T", help="last moment (default: the experiment annotation, else 1)")
    m.add_argument(
        "--vary",
        action="append",
        metavar="NAME=VALUES",
        help="simulate once for each value of a parameter, 10,20,50 or FIRST:LAST:NUMBER; several of them change together "
        "(repeatable; the variables are named with --show)",
    )
    m.add_argument("--processes", type=int, default=1, metavar="N", help="processes that share the cases of --vary (default 1)")
    m.add_argument(
        "--foreign-code", action="store_true", help="translate and run external functions in C (only for models that you trust)"
    )
    m.add_argument("--show", action="append", metavar="PATTERN", help='variables for the output, e.g. "motor.*" (repeatable)')

    n = p.add_argument_group("Taylor polynomial over the whole domain")
    n.add_argument(
        "--tol",
        type=float,
        help="relative tolerance; the degree grows until it is met (default 1e-6; 1e-10 per step with --engine time)",
    )
    n.add_argument("--degree", type=int, help="fixed polynomial degree instead of automatic increase")
    n.add_argument(
        "--basis",
        action="append",
        metavar="[x=]SERIES",
        help="series instead of powers for the coordinate x, for an unknown (u=), for one in one coordinate (u.x=) or for "
        "the whole model: chebyshev, fourier, fourier(period=2.5), sine, cosine, sine-cosine, cosine-sine, the waves also "
        "with +powers; exponential for the time, plane-waves for the Helmholtz equation; (terms=12) fixes how many "
        "(repeatable)",
    )
    n.add_argument("--max-time", type=float, default=300.0, metavar="S", help="time limit in seconds (default 300)")
    n.add_argument("--guess", type=float, default=0.0, help="initial guess where no start= is given")
    n.add_argument("--eigenvalues", type=int, default=6, metavar="K", help="number of eigenvalues (default 6)")
    n.add_argument("--near", type=float, default=0.0, metavar="VALUE", help="find eigenvalues closest to VALUE")

    a = p.add_argument_group("series and symbolic solution")
    a.add_argument("-n", "--order", help="truncation order (N, or x=N,t=M)")
    a.add_argument("-c", "--center", help="expansion point; 'inf' with --method frobenius")
    a.add_argument("--perturb", metavar="NAME=ORDER", help="expand in a small parameter up to ORDER")
    a.add_argument("--show-recurrence", action="store_true", help="derive the general coefficient recurrence")
    a.add_argument("--pade", metavar="M,N", help="Pade approximant of a one-variable series")
    a.add_argument("--verify", action="store_true", help="residuals and convergence radii of a series")
    a.add_argument("--truncation", choices=("auto", "total", "tensor", "weighted"), default="auto")
    a.add_argument("--projection", choices=("strict", "full"), default="strict")
    a.add_argument("--solver", choices=("auto", "symbolic", "numeric"), default="auto", help="solver for series coefficients")
    a.add_argument("--overdetermined", choices=("error", "lsq"), default="error", help="lsq: least-squares fit of boundary data")

    g = p.add_argument_group("STEP geometry")
    g.add_argument("--inspect-step", action="store_true", help="print faces, parameters and normals, then exit")
    g.add_argument("--step-param", action="append", default=[], metavar="NAME=EXPR", help="override a STEP parameter")
    g.add_argument("--bc-method", choices=("auto", "pullback", "collocation"), default="auto", help="series boundary projection")
    g.add_argument("--bc-points", type=int, default=8, help="points per face axis with --bc-method collocation")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # legacy Windows consoles cannot print every symbol
            stream.reconfigure(errors="replace")
    args = build_arg_parser().parse_args(argv)
    if args.engine == "time" or args.engine == "auto" and _is_class(args):
        from .modelica.command import execute  # needs no SymPy
    else:
        from .commands import execute  # imports SymPy and SciPy, which `--help` does not need
    return execute(args)


def _file_has_pde(path: Path) -> bool:
    if path.suffix.lower() not in (".mo", ".pmo"):
        return False
    try:
        from .modelica.pde_bridge import source_has_pde

        return source_has_pde(path.read_text(encoding="utf-8-sig"), path.name)
    except (OSError, SyntaxError, ValueError):
        return False


def _is_class(args: argparse.Namespace) -> bool:
    """Whether the engine for models of time only is asked for without its name."""
    path = Path(args.file)
    times = args.start is not None or args.stop is not None
    if args.show or args.vary or args.foreign_code or times or args.method in TIME_METHODS:
        return True
    if path.is_file() and _file_has_pde(path):
        return False
    if args.library:
        return True
    if path.is_dir() or (path.parent / "package.mo").is_file():
        return True
    return (
        not path.exists()
        and re.fullmatch(r"[A-Za-z_]\w*(\.([A-Za-z_]\w*|'[^']+'))+", args.file) is not None
        and path.suffix not in SUFFIXES
    )


if __name__ == "__main__":
    raise SystemExit(main())
