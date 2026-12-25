"""Functions translated into Python must give what the interpreter gives, and its messages."""

# ruff: noqa: E501 - every function stays together
from __future__ import annotations

import math

import numpy as np
import pytest

from pdae_asymp.modelica import compiled
from pdae_asymp.modelica.api import simulate
from pdae_asymp.modelica.flatten import Flattener
from pdae_asymp.modelica.graph import ModelError
from pdae_asymp.modelica.library import Library
from pdae_asymp.modelica.values import Rec

PACKAGE = """
package P
  type E = enumeration(low, high);
  constant Real c[:] = {0.5, 1.5, -2.0, 4.0};
  constant Real m[2, 3] = [1, 2, 3; 4, 5, 6];
  constant Integer powers[3] = {1, 2, 5};
  record R Real a; Real b = 2; Integer n = 1; end R;
  record Coefficients Real k[3] = {1, 10, 100}; Real shift = 0.25; end Coefficients;
  function square input Real u; output Real y; algorithm y := u*u; end square;
  function keep input Real u; output Real y; algorithm y := u; end keep;
  function pair input Real u; output Real y; output Integer n; algorithm y := u/3; n := integer(u); end pair;
  function make input Real u; output R r; algorithm r.a := u; r.n := 7; end make;
%s
end P;
model M Real x = 1; end M;
"""

FUNCTIONS = {
    "arithmetic": "input Real u; input Integer k = 3; output Real y; algorithm y := (u + k)*2 - k/2 + u^2 - u^(-1) + 2^k + abs(-u)^0.5;",
    "whole numbers": "input Real u; output Integer y; protected Integer n = 7; algorithm y := div(n, 2) + mod(-n, 3)*10 + rem(-n, 3)*100"
    " + integer(u)*1000 + sign(-u); y := y + integer(floor(u)) + integer(ceil(u));",
    "elementary": "input Real u; output Real y; algorithm y := sin(u) + exp(-u)*log(u) + sqrt(u) + atan2(u, 2) + max(u, 1)*min(2, 3) + noEvent(tanh(u));",
    "branches": "input Real u; output Real y; algorithm if u > 3 then y := 1; elseif u > 1 and not u > 2 then y := 2; else y := 3; end if;"
    " y := y + (if u < 1 then 1 else 0.5);",
    "sums": "input Real u; output Real y; algorithm y := 0; for i in 1:size(c, 1) loop y := y + c[i]*u^i; end for;"
    " for i in 1:2, j in 3:-1:1 loop y := y + i*m[i, j]; end for; for p in powers loop y := y*p; end for;",
    "leaving": "input Real u; output Real y; protected Integer i = 0; algorithm y := u; while true loop i := i + 1;"
    " if i > 5 then break; end if; y := y/2; end while; for j in 1:10 loop if j == 4 then return; end if; y := y + j; end for; y := -1;",
    "arrays": "input Real u; output Real y[3]; protected Real v[3]; Integer w[2] = {4, 5}; algorithm for i in 1:3 loop v[i] := u*i; end for;"
    " v[2] := v[1] + w[2]; y := 2*v; y[1] := v*v;",
    "parts": "input Real u; output Real y; protected Real v[2]; algorithm v := m[2, 2:3]; y := v[1]*u + scalar({v[2]}) + size(m, 2);",
    "records": "input Real u; output R r; protected Coefficients k; R s; algorithm r := make(u); r.b := r.a + k.k[2] + k.shift;"
    " s := r; s.a := -1; r.a := r.a + s.a*s.b;",
    "record given": "input Real u; output Real y; protected R r = R(a = u); R q(a = 2*u); algorithm y := r.a + 10*r.b + 100*q.a + r.n;",
    "calls": "input Real u; output Real y; protected Real a; Integer n; algorithm (a, n) := pair(u); y := square(a + 1) + n; (y, ) := pair(y);",
    "defaults": "input Real u; input Real v = 2*u; input Real w[:] = c; output Real y; algorithm y := v + w[1]*size(w, 1);",
    "enumerations": "input Real u; output E e; algorithm e := if u > 1 then E.high else E.low; if e == E.high then e := E.low; end if;",
    "itself": "input Real u; output Real y; algorithm y := if u < 1 then u else 2*f(u - 1);",
    "zero": "input Real u; output Real y; algorithm y := -0.0*u; y := y*1;",
}  # fmt: skip


def _function(body: str):
    files = Library()
    files.add_text(PACKAGE % f"function f {body} end f;")
    ev = Flattener(files)
    t = ev.function(ev.absolute(("P", "f")))
    return ev, t


def _plain(v):
    if isinstance(v, tuple):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return [str(v.dtype), v.shape, [_plain(x) for x in v.reshape(-1).tolist()]]
    if isinstance(v, Rec):
        return {k: _plain(x) for k, x in v.fields.items()}
    return type(v).__name__, repr(v)


def _interpreted(ev, t, given):
    ev.translating = False
    try:
        return ev._run(t, given)
    finally:
        ev.translating = True


@pytest.mark.parametrize("name", FUNCTIONS)
def test_the_same_values(name: str) -> None:
    ev, t = _function(FUNCTIONS[name])
    fast = compiled.translated(ev, t)
    assert fast is not None, "this function should be translated"
    for u in (0.75, 1.5, 2.0, 3.25, 7, 1e-3):
        assert _plain(fast({"u": u})) == _plain(_interpreted(ev, t, {"u": u}))
    assert not fast.failures


@pytest.mark.parametrize(
    ("body", "u", "message"),
    [
        ("input Real u; output Real y; algorithm y := 1/(u - 2);", 2.0, "Division by zero"),
        ("input Real u; output Real y; algorithm y := (-u)^0.5;", 2.0, "not a real number"),
        ("input Real u; output Real y; algorithm y := log(-u);", 2.0, "has no value"),
        ("input Real u; output Real y; algorithm y := exp(1000*u);", 2.0, "has no value"),
        ("input Real u; output Real y; algorithm y := c[integer(u) - 2];", 2.0, ""),
        ("input Real u; output Real y; algorithm y := c[integer(u) + 3];", 2.0, ""),
        ("input Real u; output Real y; protected Real a; algorithm if u > 3 then a := 1; end if; y := a;", 2.0, "before it has a value"),
        ("input Real u; output Real y; algorithm if u > 3 then y := 1; end if;", 2.0, "does not give 'y' a value"),
        ("input Real u; output Real y[2]; algorithm y[1] := u;", 2.0, "does not give 'y' a value"),
        ("input Real u; output Real y; protected Real v[2]; algorithm v[1] := u; y := v[2] + 1;", 2.0, ""),
        ("input Real u; output Real y; protected Real v[2]; algorithm v[1] := u; y := if u > 0 then v[2] else 1.0 + 2.0 + 3.0 + 4.0 + 5.0 + 6.0 + 7.0 + 8.0 + 9.0 + 10.0;", 2.0, ""),
        ("input Real u; output Real y; protected R r; algorithm r.b := u; y := if r.a == u then 1 else 0;", 2.0, ""),
        ("input Real u; output Real y; protected R r; algorithm r.b := u; y := if u > 0 then r.a else 1.0;", 2.0, ""),
        ("input Real u; output Real y; protected R r; algorithm r.b := u; y := keep(r.a);", 2.0, ""),
        ("input Real u; output Real y[2]; protected R r; algorithm r.b := u; y := {r.a, u};", 2.0, ""),
        ("input Real u; output Real y; protected R r; R q(a = r.a); algorithm r.b := u; y := 1.0;", 2.0, ""),
        ("input Real u; output Real y; protected R r; algorithm r.b := u; y := (r.a)^0;", 2.0, ""),
        ("input Real u; output Real y; algorithm y := (1.0 / (u - 2.0))^0;", 2.0, "Division by zero"),
        ('input Real u; output Real y; algorithm assert(u < 1, "too large"); y := u;', 2.0, "too large"),
        ("input Real u; input Real w[2] = {1, 2}; output Real y; algorithm y := u;", np.ones(3), ""),
    ],
)  # fmt: skip
def test_the_same_complaints(body: str, u, message: str) -> None:
    ev, t = _function(body)
    fast = compiled.translated(ev, t)
    assert fast is not None, "this function should be translated"
    given = {"u": u} if not isinstance(u, np.ndarray) else {"u": 1.0, "w": u}
    with pytest.raises(compiled.Again):
        fast(given)
    with pytest.raises(ModelError) as expected:
        _interpreted(ev, t, given)
    assert message in str(expected.value)
    t.runs = compiled.AFTER
    with pytest.raises(ModelError) as found:
        ev._run(t, given)
    assert str(found.value) == str(expected.value)


@pytest.mark.parametrize(
    "body",
    [
        "input Real u; output Real y; algorithm y := sum(u*c);",
        "input Real u; output Real y; output String s; algorithm y := u; s := String(u);",
    ],
)
def test_what_is_not_covered_is_left_to_the_interpreter(body: str) -> None:
    ev, t = _function(body)
    assert compiled.translated(ev, t) is None
    t.runs = compiled.AFTER
    out = ev._run(t, {"u": 2.5})
    assert math.isfinite(out[0] if isinstance(out, tuple) else out)


def test_a_model_with_and_without(monkeypatch: pytest.MonkeyPatch) -> None:
    text = (
        PACKAGE % f"function f {FUNCTIONS['sums']} end f; function g input Real u; output Real y; protected Integer n = 0;"
        " algorithm y := 0; while n < u loop n := n + 1; y := y + f(1/n); end while; end g;"
    )
    text = text.replace("Real x = 1;", "Real x; Real s(start = 0, fixed = true); equation x = P.g(3 + 2*sin(time)); der(s) = x;")
    t = np.linspace(0, 5, 41)
    fast = simulate(text, "M", stop=5.0)
    monkeypatch.setattr("pdae_asymp.modelica.evaluate.AFTER", math.inf)
    slow = simulate(text, "M", stop=5.0)
    assert np.array_equal(fast("s", t), slow("s", t))
