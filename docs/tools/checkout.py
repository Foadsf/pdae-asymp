"""Import this first: the scripts here use the package of their own checkout, not an installed one."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[2]))


def own_errors(solution, functions: list, values: list[float]) -> list[float | None]:
    """The estimated error of every number that a function takes from a solution, as a share of the number.

    None where nothing is known: for exact solutions, for eigenvalues, whose error is that of the solution, and for zero.
    """
    out = []
    for f, value in zip(functions, values):
        found = solution.error_of(lambda s, f=f: float(f(s))) if value else None
        out.append(None if found is None else float(found / abs(value)))
    return out


def shown(error: float | None) -> str:
    """How the tables write an error; a number that is itself a small deviation can have one as large as itself."""
    return "" if error is None else "exact" if error < 1e-13 else "over 100 %" if error > 1 else format(error, ".0e")
