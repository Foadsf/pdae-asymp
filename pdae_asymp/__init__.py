"""Taylor polynomial solutions of systems of algebraic, ordinary and partial differential equations."""

__version__ = "0.2.0"

from .analytic import SymbolicResult, exact, frobenius, perturbation_model, taylor_in_time, wkb
from .api import AsymptoticPdeSolve, Solution, integrate, model_from_sympy, solve, solve_perturbation
from .expressions import ParseError, parse_expression
from .geometry import GeometryError
from .jets import NotApplicable
from .parser import parse_modelica_file, parse_modelica_source
from .polynomial import solve_polynomial
from .problem import IllPosed
from .results import PolynomialResult, SolveFailure, TaylorConfig
from .solver import SolveConfig, SolveResult
from .step_parser import StepParseError

__all__ = [
    "AsymptoticPdeSolve",
    "GeometryError",
    "IllPosed",
    "NotApplicable",
    "ParseError",
    "PolynomialResult",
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
