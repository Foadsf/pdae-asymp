"""The Modelica engine for models of time only: the rules of the language, one small model for each."""

from __future__ import annotations

import pytest

from modelica_cases import CASES
from pdae_asymp.modelica.api import simulate


@pytest.mark.parametrize("section, title, text, expected", CASES, ids=[f"{c[0]} {c[1]}" for c in CASES])
def test_language(section: str, title: str, text: str, expected: dict | str) -> None:
    if isinstance(expected, str):
        with pytest.raises((ValueError, SyntaxError)) as found:
            simulate(text)
        assert expected in str(found.value)
        return
    result = simulate(text)
    for name, value in expected.items():
        name, _, moment = name.partition("@")
        got = float(result(name, float(moment) if moment else result.end))
        assert got == pytest.approx(value, rel=1e-9, abs=1e-9), name
