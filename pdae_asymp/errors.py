"""An error that both languages share; in a module of its own, since `expressions.py` loads SymPy, which takes long."""


class ParseError(SyntaxError):
    """Raised when PDE-Modelica source code cannot be parsed."""
