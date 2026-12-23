"""Classes, connections, algorithms, functions, arrays and events."""

# ruff: noqa: E501 - the models are kept compact

from __future__ import annotations

import numpy as np
import pytest

from pdae_asymp import NotApplicable, ParseError, SolveFailure, parse_modelica_source, solve


def values(text: str, **at) -> dict[str, float]:
    s = solve(parse_modelica_source(text))
    assert s.ok, s.warnings
    return {k: float(v) for k, v in s(**at).items()}


W = 2 * np.sqrt(4 - 0.2**2)  # angle of the damped oscillation in circuit.mo at time 2

# ------------------------------------------------------------------------- components

ELECTRICAL = """
connector Pin "terminal" Real v; flow Real i; end Pin;
partial model TwoPin Pin p, n; Real v, i; equation v = p.v - n.v; i = p.i; p.i + n.i = 0; end TwoPin;
model Resistor extends TwoPin; parameter Real R = 1; equation v = R*i; end Resistor;
model Capacitor extends TwoPin; parameter Real C = 1; equation C*der(v) = i; end Capacitor;
model Inductor extends TwoPin; parameter Real L = 1; equation L*der(i) = v; end Inductor;
model Source extends TwoPin; parameter Real V = 1; equation v = V; end Source;
model Ground Pin p; equation p.v = 0; end Ground;
"""


def test_circuit_from_components() -> None:
    v = values(ELECTRICAL + """model RC
      parameter Real tau = 2; Resistor r(R=tau); Capacitor c(C=1, v(start=1, fixed=true)); Source s(V=5); Ground g;
    equation connect(s.p, r.p); connect(r.n, c.p); connect(c.n, s.n); connect(s.n, g.p); end RC;""", time=1.0)  # fmt: skip
    assert v["c.v"] == pytest.approx(5 - 4 * np.exp(-0.5), abs=1e-9)
    assert v["s.i"] == pytest.approx(-2 * np.exp(-0.5), abs=1e-9)
    assert v["g.p.i"] == pytest.approx(0, abs=1e-12)


def test_an_unconnected_flow_is_zero() -> None:
    v = values(ELECTRICAL + """model Open Resistor r(R=3); Source s(V=2); Ground g; Real t2 = time;
    equation connect(s.n, g.p); connect(s.p, r.p); end Open;""", time=0.5)  # fmt: skip
    assert v["r.i"] == 0 and v["r.n.v"] == pytest.approx(2)


def test_nested_components_and_arrays_of_them() -> None:
    """A chain of cells, each a resistor and a capacitor, against the matrix exponential."""
    from scipy.linalg import expm

    text = ELECTRICAL + """
    model Cell Pin a, b, ref; Resistor r; Capacitor c(v(start=0, fixed=true)); parameter Real R = 1; parameter Real C = 1;
    equation connect(a, r.p); connect(r.n, c.p); connect(c.p, b); connect(c.n, ref); end Cell;
    model Chain constant Integer n = 4; Cell cell[n](r(R={1, 2, 3, 4}), c(each C=0.5)); Source s(V=1); Ground g;
    equation connect(s.p, cell[1].a); connect(s.n, g.p);
      for k in 1:n loop connect(cell[k].ref, g.p); end for;
      for k in 1:n-1 loop connect(cell[k].b, cell[k+1].a); end for;
    end Chain;"""
    v = values(text, time=1.0)
    g = 1 / np.array([1.0, 2, 3, 4])
    a = np.diag(-g - np.append(g[1:], 0)) + np.diag(g[1:], 1) + np.diag(g[1:], -1)
    exact = np.linalg.solve(a, (expm(2 * a) - np.eye(4)) @ np.array([g[0], 0, 0, 0]))
    assert [v[f"cell[{k}].c.v"] for k in range(1, 5)] == pytest.approx(exact, abs=1e-8)


def test_extends_with_modifiers_and_short_classes() -> None:
    model = parse_modelica_source("""type Length = Real(unit="m", start=3);
    model Decay parameter Real k = 1; Length x(fixed=true); equation der(x) = -k*x; end Decay;
    model Fast = Decay(k=5);
    model Main extends Fast(k=2*q); parameter Real q = 3; Decay d(x(start=q)); Fast f; end Main;""")  # fmt: skip
    assert [model.parameters[n].value for n in ("k", "d.k", "f.k")] == [6, 1, 5]
    assert [model.fields[n].start for n in ("x", "d.x", "f.x")] == [3, 3, 3]
    assert float(solve(model)(time=1.0)["d.x"]) == pytest.approx(3 * np.exp(-1))


def test_packages_inner_and_outer() -> None:
    v = values("""package P constant Real g = 10; function twice input Real x; output Real y; algorithm y := 2*x*g; end twice;
      model Body outer World world; Real v(start=0, fixed=true); equation der(v) = world.a + twice(0.5); end Body;
      model World parameter Real a = 1; end World; end P;
    model Main inner P.World world(a=7); P.Body b; end Main;""", time=1.0)  # fmt: skip
    assert v["b.v"] == pytest.approx(17)


def test_choice_of_the_model() -> None:
    text = "model A Real x = 1; end A; model B Real x = 2; end B;"
    assert parse_modelica_source(text).name == "B"
    assert parse_modelica_source(text, model_name="A").name == "A"
    with pytest.raises(ParseError, match="defines: A, B"):
        parse_modelica_source(text, model_name="C")


def test_a_wall_described_by_a_pde_between_components() -> None:
    """Two rods with a resistance between them; the steady flux follows from the three resistances in series."""
    v = values("""connector Port Real T; flow Real q; end Port;
    model Rod parameter Real k = 1; parameter Real L = 1; domain Real x(start=0, end=L); field Real u(x); Port a, b;
    equation -k*pder(u, x, 2) = 0;
    boundary equation u(0) = a.T; u(L) = b.T; a.q = -k*pder(u, x)(0); b.q = k*pder(u, x)(L); end Rod;
    model Fixed parameter Real T = 0; Port p; equation p.T = T; end Fixed;
    model Main Rod r1(k=2), r2(k=4, L=2); Fixed hot(T=100), cold;
    equation connect(hot.p, r1.a); connect(r1.b, r2.a); connect(r2.b, cold.p); end Main;""", **{"r1.x": 0.5, "r2.x": 1.0})  # fmt: skip
    assert v["hot.p.q"] == pytest.approx(-100)
    assert v["r1.u"] == pytest.approx(75) and v["r2.u"] == pytest.approx(25)


# ------------------------------------------------------------------------- algorithms


def test_assignments_run_in_order() -> None:
    model = parse_modelica_source("""model M Real a, b; algorithm a := 2; b := 3*a; a := a + b; if b > 5 then a := 10*a; end if; end M;""")
    assert {str(e.lhs): e.rhs for e in model.equations} == {"a": 80, "b": 6}


def test_a_condition_on_an_unknown_gives_an_if_expression() -> None:
    v = values("""model M Real x(start=0, fixed=true); Real y; equation der(x) = 1;
    algorithm y := x; if x > 0.5 then y := 1 - y; end if; end M;""", time=0.75)  # fmt: skip
    assert v["y"] == pytest.approx(0.25)


def test_causal_initial_and_boundary_conditions() -> None:
    """`:=` gives the same solution in algorithm sections and among equations."""
    head = """model Heat domain Real x(start=0, end=1); domain Real t(start=0, end=0.1); field Real u(x, t);
    equation pder(u, t) = pder(u, x, 2);"""
    for kind in ("algorithm", "equation"):
        text = f"{head} initial {kind} u(x, 0) := sin(pi*x); boundary {kind} u(0, t) := 0; at(x = 1): u := u(0, t); end Heat;"
        model = parse_modelica_source(text)
        assert model.boundary_equations[-1].rhs == 0
        got = solve(model)(x=0.5, t=0.1)["u"]
        assert float(got) == pytest.approx(np.exp(-0.1 * np.pi**2), rel=1e-6)


def test_later_assignments_overwrite_parts_of_the_boundary(examples) -> None:
    text = f"""model M domain geometry O = transclude("{(examples / "quarter_annulus.step").as_posix()}", coords=(x, y));
    field Real u(O); equation pder(u, x, 2) + pder(u, y, 2) = 0;
    boundary algorithm on(O): u := x*y; on(O.outer): u := 0; on(O.outer): u := 7; end M;"""
    model = parse_modelica_source(text)
    found = {}
    for e in model.boundary_equations:
        for p in model.geometries["O"].geometry.resolve_selector(e.manifold_ref.selector):
            assert p.name not in found, "one condition per edge"
            found[p.name] = str(e.rhs)
    assert found == {"outer": "7", "inner": "x*y", "bottom": "x*y", "left": "x*y"}


@pytest.mark.parametrize(
    "text, message",
    [
        ("Real a, b; algorithm a := b; b := 1;", "before it has been assigned"),
        ("Real a; algorithm a := a + 1;", "before it has been assigned"),
        ("Real a; algorithm 2*a := 1;", "left side of ':='"),
        ("Real a, b; algorithm b := 1; if time > 1 then a := 1; end if;", "every branch"),
        ("Real a; algorithm while true loop a := 1; end while;", "does not come to an end"),
        ("Real a; algorithm a = 1;", "Expected ':='"),
        ("Real a; equation a = pre(a);", "only inside a when clause"),
        ("Real a; equation connect(a, q);", "not a connector"),
        ("Real a; equation assert(1 > 2, \"wrong size\"); a = 1;", "wrong size"),
        ("Foo a; equation a = 1;", "Unsupported type 'Foo'"),
        ("extends Foo; Real a; equation a = 1;", "Unknown base class"),
    ],
)  # fmt: skip
def test_errors_of_statements(text: str, message: str) -> None:
    with pytest.raises(ParseError, match=message):
        parse_modelica_source(f"model M {text} end M;")


def test_errors_of_classes() -> None:
    with pytest.raises(ParseError, match="has no element 'Q'"):
        parse_modelica_source(ELECTRICAL + "model M Resistor r(Q=1); end M;")
    with pytest.raises(ParseError, match="is partial"):
        parse_modelica_source(ELECTRICAL + "model M TwoPin r; end M;")
    with pytest.raises(ParseError, match="contains itself"):
        parse_modelica_source("model A A a; end A;")
    with pytest.raises(ParseError, match="different variables"):
        parse_modelica_source(ELECTRICAL + "connector Q Real z; end Q; model M Resistor r; Q q; equation connect(r.p, q); end M;")


# -------------------------------------------------------------------------- functions


def test_functions() -> None:
    text = """
    function newton "square root by iteration" input Real a; output Real y; output Integer n;
    protected Real d; algorithm y := a; n := 0; d := 1;
      while d > 1e-12 loop d := y; y := (y + a/y)/2; d := abs(d - y); n := n + 1; if n >= 50 then break; end if; end while; end newton;
    function factorial input Integer n; output Integer f; algorithm if n <= 1 then f := 1; return; end if; f := n*factorial(n - 1); end factorial;
    function poly input Real c[:]; input Real x = 2; output Real y; algorithm y := 0; for k in size(c, 1):-1:1 loop y := y*x + c[k]; end for; end poly;
    function clip input Real x; output Real y; algorithm if x > 1 then y := 1; elseif x < -1 then y := -1; else y := x; end if; end clip;
    function rotate input Real v[2]; input Real w; output Real r[2]; algorithm r := {{cos(w), -sin(w)}, {sin(w), cos(w)}}*v; end rotate;
    model M Real r; Real n; Real f = factorial(6); Real p = poly({1, 2, 3}); Real q = poly(c={1, 2, 3}, x=time); Real c = clip(3*time); Real v[2];
    equation (r, n) = newton(2.0); v = rotate({time, 0}, pi/2); end M;"""
    v = values(text, time=0.5)
    assert v["r"] == pytest.approx(np.sqrt(2)) and 4 <= v["n"] <= 7
    assert (v["f"], v["p"]) == (720, 17)
    assert v["q"] == pytest.approx(2.75) and v["c"] == 1
    assert (v["v[1]"], v["v[2]"]) == pytest.approx((0, 0.5), abs=1e-12)


@pytest.mark.parametrize(
    "text, message",
    [
        ("function f input Real x; output Real y; algorithm y := f(x); end f; model M Real a = f(1); end M;", "calls itself"),
        ("function f input Real x; output Real y; algorithm if x > 5 then y := 1; end if; end f; model M Real a = f(1); end M;", "does not get a value"),
        ("function f input Real x; output Real y; algorithm y := x; end f; model M Real a = f(1, 2); end M;", "takes 1 argument"),
        ("function f input Real x[3]; output Real y; algorithm y := x[1]; end f; model M Real a = f({1, 2}); end M;", "wrong size"),
        ("function f input Real x; output Real y; external \"C\"; end f; model M Real a = f(1); end M;", "External functions"),
    ],
)  # fmt: skip
def test_errors_of_functions(text: str, message: str) -> None:
    with pytest.raises(ParseError, match=message):
        parse_modelica_source(text)


def test_vectors_and_matrices() -> None:
    model = parse_modelica_source("""model M parameter Real A[2,2] = {{1, 2}, {3, 4}}; parameter Real b[2] = {5, 6};
      parameter Real d = b*b; parameter Real e[2] = b.*b; parameter Real s = sum(A[:, 1]) + max(b);
      parameter Real c[3] = cross({1, 0, 0}, {0, 1, 0}); parameter Real t[2, 2] = transpose(A)*identity(2);
      parameter Real l[2] = A[2, :]; parameter Real w = sum(k^2 for k in 1:3);
      Real x[2]; equation A*x = b; end M;""")  # fmt: skip
    p = {k: v.value for k, v in model.parameters.items()}
    assert (p["d"], p["e[1]"], p["e[2]"], p["s"], p["c[3]"], p["t[1,2]"], p["l[1]"], p["w"]) == (61, 25, 36, 10, 1, 3, 3, 14)
    v = solve(model)()
    assert [float(v["x[1]"]), float(v["x[2]"])] == pytest.approx([-4, 4.5])
    with pytest.raises(ParseError, match="Array sizes differ"):
        parse_modelica_source("model M Real x[2]; equation x = {1, 2, 3}; end M;")


def test_a_field_with_components() -> None:
    """An array of fields, with one equation for all of them."""
    text = """model M parameter Integer n = 2; parameter Real D[n] = {1, 2};
    domain Real x(start=0, end=1); domain Real t(start=0, end=0.05); field Real u[n](x, t);
    equation pder(u, t) = D.*pder(u, x, 2); initial equation u(x, 0) = fill(sin(pi*x), n);
    boundary equation u(0, t) = zeros(n); u(1, t) = zeros(n); end M;"""
    v = values(text, x=0.5, t=0.05)
    assert [v["u[1]"], v["u[2]"]] == pytest.approx(np.exp(-0.05 * np.pi**2 * np.array([1, 2])), rel=1e-6)


# ----------------------------------------------------------------------------- events

BALL = """model Ball parameter Real e = 0.8; Real h(start=1, fixed=true), v(start=0, fixed=true); discrete Real n;
equation der(h) = v; der(v) = -10; when h <= 0 then reinit(v, -e*pre(v)); n = pre(n) + 1; end when;
annotation(experiment(StopTime=2)); end Ball;"""


def test_bouncing_ball() -> None:
    first = np.sqrt(0.2)
    hits = first * (1 + 2 * np.cumsum([0, 0.8, 0.64, 0.512]))
    s = solve(parse_modelica_source(BALL))
    t = np.linspace(0, 2, 301)
    k = np.searchsorted(hits, t)
    start, speed = np.append([0], hits)[k], 10 * first * 0.8**k
    exact = np.where(k == 0, 1 - 5 * t**2, speed * (t - start) - 5 * (t - start) ** 2)
    v = s(time=t)
    assert v["h"] == pytest.approx(exact, abs=1e-12)
    assert np.array_equal(v["n"], k) and s.raw.info["events"] == np.sum(hits <= 2)


def test_events_that_accumulate_are_reported() -> None:
    """The bounces end at t = sqrt(0.2)*9. A ball that falls through the floor would be wrong."""
    with pytest.raises(SolveFailure, match="accumulate near time = 4.02"):
        solve(parse_modelica_source(BALL.replace("StopTime=2", "StopTime=6")))


def test_thermostat_with_a_boolean() -> None:
    text = """model T Real T(start=15, fixed=true); Boolean on(start=true); Real switches(start=0);
    equation der(T) = (if on then 10 else 0) - 0.5*(T - 10);
      when T > 21 then on = false; elsewhen T < 19 then on = true; end when;
      when {T > 21, T < 19} then switches = pre(switches) + 1; end when;
      annotation(experiment(StopTime=3)); end T;"""
    v = values(text, time=3.0)
    heat, cool = 2 * np.log(11 / 9), 2 * np.log(11 / 9)  # 19 -> 21 heating towards 30, 21 -> 19 cooling towards 10
    left = 3 - 2 * np.log(15 / 9)
    count = 1 + int(left // cool) if left < cool + heat else None
    phase = left % (heat + cool)
    expected = 10 + 11 * np.exp(-phase / 2) if phase < cool else 30 - 11 * np.exp(-(phase - cool) / 2)
    assert v["T"] == pytest.approx(expected, abs=1e-9)
    assert count is None or v["switches"] == count


def test_sampling_and_algorithms_with_events() -> None:
    """A digital controller: held between samples, against the recursion worked out by hand."""
    text = """model C Real x(start=1, fixed=true); discrete Real u(start=0); equation der(x) = u;
    algorithm when sample(0.1, 0.25) then u := -2*x; if u < -1.5 then u := -1.5; end if; end when; end C;"""
    x, t, u = 1.0, 0.0, 0.0
    for k in range(4):
        x, t = x + u * (0.1 + 0.25 * k - t), 0.1 + 0.25 * k
        u = max(-2 * x, -1.5)
    v = values(text, time=1.0)
    assert v["x"] == pytest.approx(x + u * (1 - t), abs=1e-12) and v["u"] == pytest.approx(u)


@pytest.mark.parametrize(
    "body, name, expected",
    [
        # A parabola that touches zero, and one that passes it by a hair for a moment.
        ("der(h) = v; der(v) = 2; when h < 0 then n = pre(n) + 1; end when;", "n", {-2.0: 0, -2.0001: 1}),
        # At the start, in the middle and exactly at the end.
        ("der(h) = v; der(v) = 0; when sample(0, 1) then n = pre(n) + 1; end when;", "n", {0.0: 3}),
        # One event causes the next at the same moment.
        ("der(h) = 1; der(v) = 0; when h > 1.5 then n = 1; end when; when n > 0.5 then m = 7; end when;", "m", {0.0: 7}),
        # A condition that is true from the start does not become true.
        ("der(h) = 0; der(v) = 0; when h > 0.5 then n = 1; end when;", "n", {0.0: 0}),
    ],
)
def test_when_a_clause_acts(body: str, name: str, expected: dict) -> None:
    for speed, count in expected.items():
        extra = ", m(start=0)" if "m = " in body else ""
        text = f"""model M Real h(start=1, fixed=true), v(start={speed}, fixed=true); Real n(start=0){extra};
          equation {body} annotation(experiment(StopTime=2)); end M;"""
        assert values(text, time=2.0)[name] == count


def test_clauses_without_end_are_reported() -> None:
    text = """model M Real x(start=0, fixed=true), a(start=0); equation der(x) = 1;
      when x > 0.5 and a < 0.5 then a = 1; elsewhen a > 0.5 then a = 0; end when; end M;"""
    with pytest.raises(SolveFailure, match="without end"):
        solve(parse_modelica_source(text))


def test_reinit_on_a_constrained_mechanism() -> None:
    """A pendulum written with an index-3 constraint is stopped and pushed: the other velocity follows."""
    text = """model P Real x(start=0, fixed=true), y(start=-1), vx(start=1, fixed=true), vy, lam; equation
      der(x) = vx; der(y) = vy; der(vx) = -lam*x; der(vy) = -lam*y - 9.81; x^2 + y^2 = 1;
      when time > 0.3 then reinit(vx, 0.5*pre(vx)); end when; end P;"""
    s = solve(parse_modelica_source(text))
    before, after = (s(time=0.3 + d) for d in (-1e-9, 1e-9))
    assert float(after["vx"]) == pytest.approx(0.5 * float(before["vx"]), rel=1e-6)
    assert float(after["x"]) == pytest.approx(float(before["x"]), abs=1e-7)
    assert float(after["x"] * after["vx"] + after["y"] * after["vy"]) == pytest.approx(0, abs=1e-9)
    end = s(time=1.0)
    energy = [float(0.5 * (v["vx"] ** 2 + v["vy"] ** 2) + 9.81 * v["y"]) for v in (after, end)]
    assert energy[0] == pytest.approx(energy[1], abs=1e-6)


def test_events_belong_to_time_only() -> None:
    text = """model M domain Real x(start=0, end=1); domain Real t(start=0, end=1); field Real u(x, t); field Real n(t);
    equation pder(u, t) = pder(u, x, 2); when t > 0.5 then n = 1; end when;
    initial equation u(x, 0) = 0; boundary equation u(0, t) = n; u(1, t) = 0; end M;"""
    with pytest.raises(NotApplicable, match="time only"):
        solve(parse_modelica_source(text))


def test_integrals_and_ranges_in_time(examples) -> None:
    from pdae_asymp import parse_modelica_file

    s = solve(parse_modelica_file(examples / "circuit.mo"))
    (_, _), (top, place) = s.extremes("c.v")
    w = np.sqrt(4 - 0.04)
    assert top == pytest.approx(1 + np.exp(-0.2 * np.pi / w), rel=1e-9) and place["time"] == pytest.approx(np.pi / w, abs=1e-5)
    end = {k: float(v) for k, v in s(time=10.0).items()}
    # The source delivers what the resistor turns into heat and what remains stored.
    assert s.integral("-source.i*source.V") == pytest.approx(
        s.integral("0.4*r.i^2") + 0.5 * end["l.i"] ** 2 + 0.125 * end["c.v"] ** 2, rel=1e-9
    )
    assert s.integral("der(c.v)") == pytest.approx(end["c.v"], rel=1e-9)
    ball = solve(parse_modelica_source(BALL))
    (low, _), (high, _) = ball.extremes("h")
    assert low == pytest.approx(0, abs=1e-12) and high == 1
    assert ball.integral("abs(v)") == pytest.approx(1 + 2 * (0.64 + 0.64**2) + _way(ball), rel=1e-9)


def _way(ball) -> float:
    """What the ball has covered since its last bounce."""
    v = {k: float(x) for k, x in ball(time=2.0).items()}
    speed = np.sqrt(20) * 0.8**3
    return v["h"] if v["v"] > 0 else speed**2 / 10 - v["h"]


def test_removed_aliases_come_back() -> None:
    model = parse_modelica_source("""model M Real a(start=2, fixed=true); Real b = 3*a + 1; Real c = -b; Real d = 4;
    equation der(a) = -a + d - 4; end M;""")  # fmt: skip
    s = solve(model)
    a = 2 * np.exp(-1)
    assert {k: float(v) for k, v in s(time=1.0).items()} == pytest.approx({"a": a, "b": 3 * a + 1, "c": -3 * a - 1, "d": 4})
    t = model.domains["time"].symbol
    assert float(s.polynomials()["c"].subs(t, 1)) == pytest.approx(-3 * a - 1, abs=1e-6)
    assert float(s.polynomials()["d"]) == 4


# ------------------------------------------------------------------------------- STEP


def part(examples, name: str, params: str, coords: str = "x, y"):
    text = f"""model M domain geometry O = transclude("{(examples / name).as_posix()}", coords=({coords}), params=({params}));
    field Real u(O); equation u = 1; end M;"""
    return parse_modelica_source(text).geometries["O"].geometry


def test_any_dimension_of_a_step_file(examples) -> None:
    """The outline stays closed: vertices follow the radii."""
    g = part(examples, "quarter_annulus.step", "#30.radius=3, #31.radius=1/2")
    assert g.bbox["x"] == pytest.approx((0, 3)) and g.bbox["y"] == pytest.approx((0, 3))
    pts = np.array([[0.4, 0.4], [0.3, 0.3], [2.0, 2.0], [2.2, 2.2], [0.55, 0.01], [2.95, 0.01]])
    assert g.contains_points(pts).tolist() == [True, False, True, False, True, True]
    length = {p.name: np.ptp(p.evaluate(np.linspace(*p.param_ranges[0], 3)[:, None])[0], axis=0).max() for p in g.patches}
    assert length["bottom"] == pytest.approx(2.5) and length["left"] == pytest.approx(2.5)


def test_a_dimension_without_influence_is_refused(examples, tmp_path) -> None:
    from pdae_asymp import GeometryError

    text = (examples / "quarter_annulus.step").read_text()
    (tmp_path / "more.step").write_text(text.replace("#40 = EDGE", "#90 = CIRCLE('unused', #24, 5.0);\n#40 = EDGE"))
    assert "#90.radius" not in part(tmp_path, "more.step", "#30.radius=3").metadata["dimensions"]
    with pytest.raises(GeometryError, match="no influence"):
        part(tmp_path, "more.step", "#90.radius=4")


def test_errors_of_step_dimensions(examples) -> None:
    from pdae_asymp import GeometryError

    for params, message in (
        ("#99.radius=1", "no entity #99"),
        ("#33.radius=1", "not a dimension"),
        ("#31.radius=2.5, #20.coordinates[0]=9", "no longer meet"),
        ("#13.radius=1", "not a dimension"),
        ("#3.coordinates[0]=1", "cannot leave its edges"),
        ("R=1", "place in the file"),
    ):
        with pytest.raises(GeometryError, match=message):
            part(examples, "quarter_annulus.step", params)


@pytest.mark.parametrize(
    "name, unknown, at, exact",
    [
        ("circuit.mo", "c.v", {"time": 2.0}, 1 - np.exp(-0.4) * (np.cos(W) + 0.4 / W * np.sin(W))),
        ("causal_conditions.pmo", "T", {"x": 0.5, "t": 1.0}, 20 + 60 * np.exp(-0.2 * np.pi**2)),
    ],
)
def test_examples(examples, name: str, unknown: str, at: dict, exact: float) -> None:
    from pdae_asymp import parse_modelica_file

    s = solve(parse_modelica_file(examples / name))
    assert s.ok and float(s(**at)[unknown]) == pytest.approx(exact, rel=1e-7)
