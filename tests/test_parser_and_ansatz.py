"""Tests for PDE-Modelica lexer, parser, AST lowering, and ansatz utilities."""

from __future__ import annotations

from pathlib import Path
import pytest
import sympy as sp

from pdae_asymp.ansatz import build_multivariate_ansatz, substitute_ansatz
from pdae_asymp.parser import ParseError, parse_modelica_file, parse_modelica_source

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_parse_wave_1d_relative_and_absolute(monkeypatch: pytest.MonkeyPatch) -> None:
    abs_path = EXAMPLES_DIR / "wave_1d.pmo"
    model_abs = parse_modelica_file(abs_path)
    assert model_abs.name == "Wave1D"
    assert model_abs.domain_names == ["x1", "x2"]
    assert list(model_abs.fields.keys()) == ["u"]
    assert len(model_abs.equations) == 1
    assert len(model_abs.boundary_equations) == 2

    monkeypatch.chdir(EXAMPLES_DIR.parent)
    model_rel = parse_modelica_file("examples/wave_1d.pmo")
    assert model_rel.name == "Wave1D"
    assert model_rel.metadata["source_path"] == str(abs_path.resolve())


def test_parse_parameters_constants_and_scalar_fields() -> None:
    src = """
    model AlgebraicTest "Test scalar parameters and algebraic variables"
      constant Real c = 2 * pi;
      parameter Real k = c / 2;
      Real z;
      Real w;
    equation
      z + w = k;
      z^2 - w = 1;
    end AlgebraicTest;
    """
    m = parse_modelica_source(src)
    assert m.parameters["k"].value == sp.pi
    assert m.fields["z"].is_algebraic_scalar is True
    assert m.fields["w"].is_algebraic_scalar is True
    assert len(m.equations) == 2


def test_parse_shorthand_and_comments() -> None:
    src = """
    // Leading single-line comment
    model Shorthand
      /* Multi-line
         comment */
      domain x, y;
      Real u(x, y);
    equation
      pder(u, x, y) + pder(u, x, 2) = sin(x) + exp(y);
    boundary equation
      at(x = 0): u = 0;
    end Shorthand;
    """
    m = parse_modelica_source(src)
    assert m.domain_names == ["x", "y"]
    x, y = m.domain_symbols
    u = m.fields["u"].symbol_or_func(x, y)
    expected_lhs = sp.Derivative(u, x, y) + sp.Derivative(u, (x, 2))
    assert m.equations[0].lhs == expected_lhs
    assert m.equations[0].rhs == sp.sin(x) + sp.exp(y)


def test_parse_errors() -> None:
    with pytest.raises(FileNotFoundError):
        parse_modelica_file("does_not_exist_12345.pmo")

    with pytest.raises(ParseError, match="does not match"):
        parse_modelica_source("model Foo end Bar;")

    with pytest.raises(ParseError, match="Undeclared identifier"):
        parse_modelica_source("model Foo domain x; field u(x); equation u = missing_var; end Foo;")

    with pytest.raises(ParseError, match="must have a value"):
        parse_modelica_source("model Foo parameter Real p; end Foo;")


def test_ansatz_truncation_modes_and_subs_order() -> None:
    src = """
    model M
      domain Real x(center=1, order=2);
      domain Real y(center=0, order=2);
      field Real u(x, y);
    equation
      pder(u, y) = 0;
    boundary equation
      pder(u, y)(x, 0) = x;
    end M;
    """
    m = parse_modelica_source(src)
    centers = {"x": sp.Integer(1), "y": sp.Integer(0)}

    ans_total = build_multivariate_ansatz(
        m.fields["u"], m, {"x": 2, "y": 2}, centers, truncation="total", use_short_coeff_name=True
    )
    # Sum of degrees <= 2 in 2D: 6 terms
    assert len(ans_total.coeff_map) == 6

    ans_tensor = build_multivariate_ansatz(
        m.fields["u"], m, {"x": 2, "y": 3}, centers, truncation="tensor", use_short_coeff_name=True
    )
    # 2 x 3 = 6 terms
    assert len(ans_tensor.coeff_map) == 6

    # Derivative must execute BEFORE boundary substitution y=0
    subbed = substitute_ansatz(m.boundary_equations[0].lhs, {"u": ans_total}).doit()
    y_sym = m.domains["y"].symbol
    assert y_sym not in subbed.free_symbols
    assert subbed != 0
