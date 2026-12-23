"""AST and intermediate representation data structures for PDE-Modelica."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import sympy as sp


class NormalDerivative(sp.Function):
    """Symbolic placeholder for outward normal derivative `pder(u, n)` on a STEP manifold."""

    nargs = 1


class Sample(sp.Function):
    """`sample(start, interval)`: true at the times start + k*interval."""

    nargs = 2


@dataclass(frozen=True)
class EventSpec:
    """A `when` clause: what happens at the moments at which a condition becomes true.

    `values` gives the new value of each variable. In them a variable means its value just before the event,
    and so does the symbol `pre(name)`.
    """

    conditions: tuple[sp.Basic, ...]
    values: dict[str, sp.Expr]
    group: int  # clauses joined by elsewhen; at one moment only the first of them acts
    line: int = 0


@dataclass(frozen=True)
class ParameterDecl:
    """Scalar parameter or constant declaration."""

    name: str
    value: sp.Expr
    description: str = ""


@dataclass(frozen=True)
class DomainDecl:
    """Independent domain coordinate declaration."""

    name: str
    symbol: sp.Symbol
    start: float = 0.0
    end: float = 1.0
    center: sp.Expr = sp.Integer(0)
    order: int | None = None
    description: str = ""


@dataclass
class GeometryDecl:
    """Represents a transcluded native parametric STEP geometry/domain."""

    name: str
    raw_path: str
    resolved_path: Path
    coord_names: tuple[str, ...]
    param_bindings: dict[str, sp.Expr] = field(default_factory=dict)
    center_override: tuple[sp.Expr, ...] | None = None
    order_override: int | None = None
    geometry: Any = None
    description: str = ""


@dataclass(frozen=True)
class ManifoldRef:
    """Selector referencing boundary face(s) or curve(s) on a transcluded geometry."""

    geometry_name: str
    selector: str  # named face/curve, "#42", or "boundary"


@dataclass(frozen=True)
class FieldDecl:
    """Dependent field function or scalar algebraic unknown declaration."""

    name: str
    domain_args: tuple[str, ...]
    symbol_or_func: sp.Symbol | sp.FunctionClass
    is_algebraic_scalar: bool = False
    description: str = ""
    start: sp.Expr | None = None
    fixed: bool = False
    is_eigenvalue: bool = False
    geometry: str | None = None  # the transcluded part on which it is defined


@dataclass(frozen=True)
class EquationSpec:
    """Differential, algebraic, boundary, or initial equation specification."""

    lhs: sp.Expr
    rhs: sp.Expr
    kind: str  # "equation" | "boundary" | "initial" | "start"
    manifold_ref: ManifoldRef | None = None
    raw_text: str = ""
    description: str = ""
    line: int = 0
    whole: bool = False  # whether only the mean of the residual over its place is zero, as in a condition with integral(...)

    @property
    def residual(self) -> sp.Expr:
        """Return `lhs - rhs`."""
        return self.lhs - self.rhs


@dataclass
class ModelSpec:
    """Complete parsed PDE-Modelica model specification."""

    name: str
    parameters: dict[str, ParameterDecl] = field(default_factory=dict)
    domains: dict[str, DomainDecl] = field(default_factory=dict)
    geometries: dict[str, GeometryDecl] = field(default_factory=dict)
    fields: dict[str, FieldDecl] = field(default_factory=dict)
    equations: list[EquationSpec] = field(default_factory=list)
    boundary_equations: list[EquationSpec] = field(default_factory=list)
    initial_equations: list[EquationSpec] = field(default_factory=list)
    # `start` attributes of differentiated variables that have no explicit initial equation.
    # They select a solution when the initial equations leave freedom, as in Modelica tools.
    start_equations: list[EquationSpec] = field(default_factory=list)
    events: list[EventSpec] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def domain_names(self) -> list[str]:
        return list(self.domains.keys())

    @property
    def domain_symbols(self) -> list[sp.Symbol]:
        return [d.symbol for d in self.domains.values()]

    @property
    def all_equations(self) -> list[EquationSpec]:
        return (
            self.equations
            + self.boundary_equations
            + self.initial_equations
            + self.start_equations
        )
