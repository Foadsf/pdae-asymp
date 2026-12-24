"""Taylor polynomial solutions of systems of algebraic, ordinary and partial differential equations."""

__version__ = "0.2.0"

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .analytic import SymbolicResult, exact, frobenius, perturbation_model, taylor_in_time, wkb
    from .api import AsymptoticPdeSolve, Solution, integrate, model_from_sympy, solve, solve_perturbation
    from .errors import ParseError
    from .expressions import parse_expression
    from .geometry import GeometryError
    from .jets import NotApplicable
    from .parser import parse_modelica_file, parse_modelica_source
    from .polynomial import solve_polynomial
    from .problem import IllPosed
    from .results import PolynomialResult, SolveFailure, TaylorConfig
    from .solver import SolveConfig, SolveResult
    from .step_parser import StepParseError
    from .watch import Cancelled, Progress

# SymPy and SciPy take a second or more to import, so a name is loaded when it is first used.
_HOME = {
    "analytic": "SymbolicResult exact frobenius perturbation_model taylor_in_time wkb",
    "api": "AsymptoticPdeSolve Solution integrate model_from_sympy solve solve_perturbation",
    "errors": "ParseError",
    "expressions": "parse_expression",
    "geometry": "GeometryError",
    "jets": "NotApplicable",
    "modelica.api": "simulate",
    "modelica.simulate": "Result",
    "parser": "parse_modelica_file parse_modelica_source",
    "polynomial": "solve_polynomial",
    "problem": "IllPosed",
    "results": "PolynomialResult SolveFailure TaylorConfig",
    "solver": "SolveConfig SolveResult",
    "step_parser": "StepParseError",
    "watch": "Cancelled Progress",
}
_MODULE_OF = {name: module for module, names in _HOME.items() for name in names.split()}


def __getattr__(name: str):
    if name not in _MODULE_OF:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_MODULE_OF[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_MODULE_OF})

__all__ = [
    "AsymptoticPdeSolve",
    "Cancelled",
    "GeometryError",
    "IllPosed",
    "NotApplicable",
    "ParseError",
    "PolynomialResult",
    "Progress",
    "Solution",
    "SolveConfig",
    "SolveFailure",
    "SolveResult",
    "StepParseError",
    "SymbolicResult",
    "TaylorConfig",
    "exact",
    "frobenius",
    "integrate",
    "model_from_sympy",
    "parse_expression",
    "parse_modelica_file",
    "parse_modelica_source",
    "perturbation_model",
    "solve",
    "solve_perturbation",
    "solve_polynomial",
    "taylor_in_time",
    "wkb",
]
