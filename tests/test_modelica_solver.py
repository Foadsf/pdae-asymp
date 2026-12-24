"""How models are solved: hidden constraints, choice of states, points without a series, cost of functions at events."""

from __future__ import annotations

from math import atan2, exp, sin

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ellipk

from pdae_asymp.modelica import evaluate, kernel
from pdae_asymp.modelica.api import load, simulate
from pdae_asymp.modelica.graph import ModelError
from pdae_asymp.modelica.reduce import reduce_model
from pdae_asymp.modelica.simulate import NoSolution, Simulation


@pytest.fixture(params=["compiled", "python"])
def both(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Each kernel in turn."""
    monkeypatch.setattr(kernel, "_library", None)
    if request.param == "python":
        monkeypatch.setenv("PDAE_ASYMP_KERNEL", "python")
    else:
        monkeypatch.delenv("PDAE_ASYMP_KERNEL", raising=False)
        if not kernel.compiled():
            pytest.skip("there is no compiled kernel")
    return request.param


THREE = """
model Three "inductors that meet in a part of the circuit without a connection to the ground"
  parameter Real L = 1e-3; parameter Real R = 10; parameter Real w = 1000;
  Real i[3](each start = 0); Real u[3]; Real v[3]; Real j[3]; Real n;
equation
  for k in 1:3 loop
    u[k] = 100*sin(w*time - 2*3.141592653589793*(k - 1)/3);
    L*der(i[k]) = u[k] - v[k];
    i[k] = j[k];
    v[k] - n = R*j[k];
  end for;
  j[1] + j[2] + j[3] = 0;
end Three;
"""


def test_a_constraint_that_only_a_sum_of_equations_shows(both: str) -> None:
    assert len(reduce_model(load(THREE)).states) == 2
    t = np.linspace(0, 0.01, 23)
    r = simulate(THREE, stop=0.01)
    a, b, s = 10.0, 1000 * 1e-3, 1000 * t  # of L i' + R i = 100 sin(w t)
    exact = 100 / (a * a + b * b) * (a * np.sin(s) - b * np.cos(s) + b * np.exp(-a / 1e-3 * t))
    assert np.allclose(r("i[1]", t), exact, rtol=0, atol=1e-8)
    assert np.allclose(r("i[1]", t) + r("i[2]", t) + r("i[3]", t), 0, atol=1e-12)
    assert np.allclose(r("n", t), 0, atol=1e-7)


def test_the_independent_states_change_with_the_motion() -> None:
    """A pendulum that turns over: near x = 0 the speed y' says nothing about x', and near y = 0 the other way round."""
    text = """
    model Over
      Real x(start = 0); Real y(start = -1, fixed = true); Real u(start = 8, fixed = true); Real v; Real f;
      Real energy = (u^2 + v^2)/2 + 9.81*y;
    equation
      der(x) = u; der(y) = v; der(u) = -f*x; der(v) = -f*y - 9.81;
      x^2 + y^2 = 1;
    end Over;
    """
    t = np.linspace(0, 3, 40)
    a, b = (simulate(text, stop=3, method=m) for m in ("explicit", "implicit"))
    assert np.allclose(a("x", t), b("x", t), atol=1e-6)
    assert np.allclose(b("energy", t), 32 - 9.81, atol=1e-6)
    assert np.allclose(b("x", t) ** 2 + b("y", t) ** 2, 1, atol=1e-9)


def test_a_state_goes_on_where_an_output_has_no_series(both: str) -> None:
    """sqrt(i^2) has a kink at i = 0. A crude step there would be unstable, since i settles within 1e-8 s."""
    r = simulate("model A Real i(start = 0, fixed = true); Real rms = sqrt(i^2); equation 1e-3*der(i) = 1 - 1e5*i; end A;",
                 stop=1e-7)  # fmt: skip
    t = np.linspace(0, 1e-7, 11)
    assert np.allclose(r("i", t), 1e-5 * (1 - np.exp(-1e8 * t)), rtol=0, atol=1e-13)
    assert r.at_end("rms") == pytest.approx(1e-5 * (1 - exp(-10)), rel=1e-7)


def test_the_angle_of_a_vector_that_stays_zero(both: str) -> None:
    text = "model A Real u = if time < 0.5 then 0 else time - 0.5; Real a = 2*u; Real angle = atan2(u, a); end A;"
    r = simulate(text, stop=1)
    assert r("angle", [0.2, 0.75, 1.0]) == pytest.approx([0, atan2(1, 2), atan2(1, 2)], abs=1e-12)
    assert r.counts["steps"] < 60


def test_derivatives_through_the_second_result_of_a_pair(both: str) -> None:
    """The slope of -sin(phi) is minus the cosine that is computed together with the sine."""
    text = "model A Real x; Real phi; equation x = -sin(phi); x + 0.25*time = -3*phi - 1; end A;"
    r = simulate(text, stop=1)
    for t in (0.0, 0.4, 1.0):
        phi = float(r("phi", t))
        assert -sin(phi) + 0.25 * t + 3 * phi + 1 == pytest.approx(0, abs=1e-12)


def test_members_of_buses_that_only_connections_use() -> None:
    text = """
    expandable connector Axis Boolean moving; Real angle; end Axis;
    expandable connector Bus Axis one; Axis two; end Bus;
    connector Out = output Real; connector In = input Real;
    model Drive Bus bus; Out y; equation y = time; connect(y, bus.one.angle); end Drive;
    block Meter In u; Real z = u; end Meter;
    model Robot Bus bus; Drive drive; Meter m; equation connect(drive.bus, bus); connect(bus.one.angle, m.u); end Robot;
    """
    flat = load(text, "Robot")
    assert not [v.name for v in flat.variables if ".two." in v.name or v.name.endswith("moving")]
    assert simulate(text, "Robot", stop=2).at_end("m.z") == pytest.approx(2)


CONVERT = """
function mean "with a course that depends on its argument"
  input Real u[:]; output Real y;
protected
  Integer n = 0; Real s = 0;
algorithm
  for i in 1:size(u, 1) loop if u[i] > 0.5 then n := n + 1; s := s + u[i]; end if; end for;
  while n > 4 loop n := n - 1; end while;
  y := s/n;
end mean;
model Sampled
  Real buffer[8](each start = 0, each fixed = true); Integer k(start = 0, fixed = true); discrete Real y(start = 0, fixed = true);
algorithm
  when sample(0, 0.125) then
    k := pre(k) + 1;
    if k <= 8 then buffer[k] := time; end if;
  end when;
  when terminal() then
    if k < 8 then assert(false, "too short"); else y := mean(buffer); end if;
  end when;
end Sampled;
"""


def test_a_function_in_a_when_clause_runs_only_when_it_is_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    compute = evaluate.OpaqueCall.compute
    monkeypatch.setattr(
        evaluate.OpaqueCall, "compute", lambda self, values, oracle=None: calls.append(1) or compute(self, values, oracle)
    )
    r = simulate(CONVERT, "Sampled", stop=1)
    assert r.at_end("y") == pytest.approx((0.625 + 0.75 + 0.875) / 3)
    assert 1 <= len(calls) <= 3


def test_discrete_variables_are_kept_by_their_changes(both: str) -> None:
    text = """
    model A Integer n(start = 0, fixed = true); Real x(start = 0, fixed = true);
    equation der(x) = n; when sample(0.5, 0.5) then n = pre(n) + 1; end when; end A;
    """
    r = simulate(text, stop=2.25)
    t = np.array([0, 0.25, 0.5, 0.99, 1.0, 1.7, 2.0, 2.25])
    assert r("n", t).tolist() == [0, 0, 1, 1, 2, 3, 4, 4]
    assert r.at_end("x") == pytest.approx(0.5 * (1 + 2 + 3) + 0.25 * 4)
    assert r.held is not None and sum(map(len, r.held.which)) <= 6


def test_the_method_is_left_when_it_is_stuck_or_slower() -> None:
    """Decay within 1e-7 s after each switching, and a slow variable: the implicit series need far less work."""
    text = """
    model A Real x(start = 0, fixed = true); Real y(start = 0, fixed = true); Boolean on = sin(200*time) > 0;
    equation der(x) = 1e7*((if on then 1 else 0) - x); der(y) = x - y; end A;
    """
    r = simulate(text, stop=0.2)
    assert r.counts["steps"] < 3000 and "implicit" in r.method
    s = simulate(text, stop=0.2, method="implicit")
    assert r.at_end("y") == pytest.approx(s.at_end("y"), rel=1e-7)


@pytest.mark.parametrize("below", ["1 + exp(-x/1e-3)", "exp(-x/1e-3) + 1", "2 - (1 - exp(-x/1e-3))", "3 + 2*exp(-x/1e-3)"])
def test_a_smooth_step_far_from_its_middle(below: str, both: str) -> None:
    """The coefficients of exp(-x/1e-3) are too large for numbers at x = -0.65, those of the quotient are not."""
    r = simulate(f"model A Real x = 1.3*time - 0.65; Real y = 2/({below}); end A;", stop=1)
    t = np.array([0, 0.1, 0.499, 0.5, 0.5005, 0.501, 1])
    x = (1.3 * t - 0.65) / 1e-3
    a, b = (3, 2) if below.startswith("3") else (1, 1)
    assert np.allclose(r("y", t), 2 / (a + b * np.exp(np.minimum(-x, 700))), atol=1e-9)
    assert r.counts["steps"] < 400


def test_a_constant_table_has_no_intervals() -> None:
    """The losses of a gear are often one row: no event when the speed passes the only point of the table."""
    from pdae_asymp.modelica.tables import Table1D

    x = simulate("model M Real x = time; end M;").names["x"]
    level = Table1D(np.array([[0.0, 5.0], [1.0, 5.0]]), np.array([2]), 1, 2)
    assert level.value(1, x) == 5.0
    assert not isinstance(Table1D(np.array([[0.0, 5.0], [1.0, 6.0]]), np.array([2]), 1, 2).value(1, x), float)
    assert not isinstance(Table1D(np.array([[0.0, 5.0], [1.0, 5.0]]), np.array([2]), 1, 4).value(1, x), float)


def test_stated_start_values_come_before_assumed_ones() -> None:
    """The states m and U have no start values, but level and temperature have: an empty tank has no temperature."""
    text = """
    model Tank
      Real m; Real U; Real level(start = 0.8); Real T(start = 293);
    equation
      m = 1000*level; U = 4200*m*T; der(m) = -100; der(U) = -100*4200*T;
      assert(T > 200, "too cold: " + String(T));
    end Tank;
    """
    r = simulate(text)
    assert np.isclose(r("level", 1.0), 0.7) and np.isclose(r("T", 1.0), 293)


def test_a_failed_long_step_leaves_no_trace() -> None:
    """Time constants of 1e-19 s in a run of 1 s: the first steps are far too long, and exp overflows in them."""
    text = """
    model Stiff
      Real v(start = 0, fixed = true); Real i; Real c = 1e-20*(1 + exp(v/0.025)); Real b;
    equation
      c*der(v) = i; i = (5*min(time, 0.5) - b)/100 - 1e-14*(exp(v/0.025) - 1); b = v + 1*(i + 1e-14*(exp(v/0.025) - 1));
    end Stiff;
    """
    r = simulate(text)
    v = float(r("v", 1.0))
    assert abs((2.5 - v) / 101 - 1e-14 * (np.exp(v / 0.025) - 1)) < 1e-9


def test_a_sine_that_starts_at_zero_is_not_taken_for_nothing(both: str) -> None:
    """It is exactly zero at its beginning and at the first event, but only there."""
    text = """
    model S
      Real y = if time < 0.5 then 0 else 2*sin(6.283185307179586*(time - 0.5)); Boolean on; Real z = if on then y else -y;
      Real q(start = 0, fixed = true);
    equation on = y >= 0; der(q) = z; end S;
    """
    r = simulate(text, stop=2)
    t = np.array([0.25, 0.6, 0.75, 1.1, 1.4, 1.9])
    y = np.where(t < 0.5, 0, 2 * np.sin(2 * np.pi * (t - 0.5)))
    assert np.allclose(r("y", t), y, atol=1e-9) and np.allclose(r("z", t), np.abs(y), atol=1e-9)
    assert abs(r.at_end("q") - 6 / np.pi) < 1e-9


def test_the_first_point_of_a_table_may_be_a_jump() -> None:
    """(0, 0) and (0, 1): the first value holds before the point, the second one from there on."""
    from pdae_asymp.modelica.tables import Curve

    curve = Curve(np.array([0.0, 0.0, 1.0, 1.0, 2.0]), np.array([0.0, 1.0, 1.0, 0.0, 0.0]), 1, 1)
    assert [curve(u) for u in (-1.0, 0.0, 0.5, 1.0, 1.5, 3.0)] == [0, 1, 1, 0, 0, 0]


def test_homotopy_leads_to_the_solution_nearest_to_the_simplified_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three solutions, 1, 3 and 6; from x = 2.9 the path ends at 3, from x = 5.5 at 6."""
    text = "model H Real x(start = {}); equation homotopy((x - 1)*(x - 3)*(x - 6), {}) = 0; end H;"
    for simple, right in (("-(x - 2.9)", 3), ("x - 5.5", 6), ("x - 1.4", 1)):
        flat = load(text.format(2.0, simple), _path=True)
        assert Simulation(flat).run(0, 1).at_end("x") == pytest.approx(right, abs=1e-9)
        assert load(text.format(2.0, simple)).homotopy
    # If the direct way fails, the path is taken by itself.
    solve = Simulation.solve

    def hard(self: Simulation, plan: int, t: float) -> None:
        if self.flat.path is None and plan == self.initial_plan:
            raise NoSolution("too hard")
        solve(self, plan, t)

    monkeypatch.setattr(Simulation, "solve", hard)
    assert simulate(text.format(2.0, "x - 5.5")).at_end("x") == pytest.approx(6, abs=1e-9)
    with pytest.raises(NoSolution, match="too hard"):
        simulate("model L Real x; equation x^2 = -1; end L;")


@pytest.mark.parametrize("value", ["n + 0.0", "n + 0.5"])
def test_a_delayed_step_arrives_at_an_event(value: str, both: str) -> None:
    """integer(1.0) lies on the border between 0 and 1; a step to it does not come from below."""
    text = f"""
    model D Integer n(start = 0, fixed = true); Real x; Integer d; Integer k; Real y;
    equation when sample(0.1, 0.3) then n = pre(n) + 1; end when;
      x = {value}; d = integer(delay(x, 0.05)); y = delay(x, 0.05); when d > 1 then k = d; end when; end D;
    """
    r = simulate(text)
    t = np.array([0.05, 0.12, 0.16, 0.42, 0.46, 0.72, 0.76, 1.0])
    assert r("d", t).tolist() == [0, 0, 1, 1, 2, 2, 3, 3] and r("k", t).tolist() == [0, 0, 0, 0, 2, 2, 2, 2]
    assert np.allclose(r("y", t) - r("y", 0.05), [0, 0, 1, 1, 2, 2, 3, 3])


def test_a_branch_follows_an_integer_that_jumps_within_a_function(both: str) -> None:
    """The comparison r == 4 becomes true without a crossing, because the function inside takes another branch."""
    text = """model B
      function region input Real p; output Integer r;
        algorithm r := 1; while r < 4 and p >= 0.25*(r + 1) loop r := r + 1; end while;
        r := if r == 1 then 1 else if r == 2 then 4 else 3; end region;
      function f input Real p; input Integer r; output Real y;
        algorithm y := if r == 3 then 77 else if r == 4 then 2*p else p; end f;
      Real x(start = 0, fixed = true);
      Real y = f(x, region(x));
      equation der(x) = 1; end B;"""
    assert np.allclose(simulate(text)("y", [0.25, 0.505, 0.6, 0.9]), [0.25, 1.01, 1.2, 77], atol=1e-9)


def test_an_initial_equation_may_begin_with_the_integer_zero() -> None:
    text = """model A
      parameter Real a[2](each fixed = false);
      Real x[2];
      Real y[2] = 2*x;
      initial equation 0 = 10*a[1] - 3*a[2]; 0 = 10*a[2] + 4*a[1] + 56; y = a;
      equation der(x) = -x; end A;"""
    r = simulate(text)
    assert [r(n, 0.0) for n in ("a[1]", "a[2]", "x[1]")] == pytest.approx([-1.5, -5, -0.75])
    assert not r.warnings


def test_a_flow_that_is_zero_but_for_rounding_errors() -> None:
    """The library asserts abs(sum(abs(m)) - max(abs(m))) <= 1e-308 for one flow; both terms are the same expression."""
    text = """model A Real m[1]; Real x(start = 1, fixed = true); equation der(x) = -100*x; m[1] = x - exp(-100*time);
      assert(abs(sum(abs(m)) - max(abs(m))) <= 1e-308, "more than one flow"); end A;"""
    assert abs(simulate(text).at_end("m[1]")) < 1e-9


def test_results_that_nothing_else_needs_do_not_shorten_the_steps(both: str) -> None:
    """The angle of a vector that is zero except for rounding errors is noise; the angle of the other one is exact."""
    text = """model A
      Real x(start = 1, fixed = true); Real y(start = 0, fixed = true); Real a; Real b; Real c;
      equation der(x) = -y; der(y) = x;
        a = atan2(x*x + y*y - 1, 1 - x*x - y*y); b = atan2(y, x); c = 2*b + sqrt(x*x + y*y); end A;"""
    r = simulate(text, stop=3)
    t = np.linspace(0, 3, 50)
    assert np.allclose(r("b", t), t, atol=1e-9) and np.allclose(r("c", t), 2 * t + 1, atol=1e-9)
    assert r.counts["steps"] < 20
    assert np.isfinite(r("a", t)).all() and r("b", 0.5).shape == ()


CUBE_ROOT = "noEvent(if u > 0 then u^(1/3) else -(-u)^(1/3))"


def test_a_point_without_a_slope_is_crossed(both: str) -> None:
    """A Nusselt number grows with the cube root of the flow, which reverses at t = 0.3: no series exists there."""
    text = f"""model A Real x(start = 1, fixed = true); Real u = time - 0.3; Real f = {CUBE_ROOT};
      equation der(x) = f; end A;"""
    r = simulate(text, stop=1)
    assert r.at_end("x") == pytest.approx(1 + 0.75 * (0.7 ** (4 / 3) - 0.3 ** (4 / 3)), abs=1e-10)
    assert r("f", [0.2, 0.3, 0.4]) == pytest.approx([-(0.1 ** (1 / 3)), 0, 0.1 ** (1 / 3)], abs=1e-3)


@pytest.mark.parametrize(("slope", "end"), [("x^2", 1.0), ("-1/x", 0.5)])
def test_a_solution_that_ends_is_not_continued(slope: str, end: float, both: str) -> None:
    with pytest.raises(NoSolution, match=f"at t = {end:g}"):
        simulate(f"model A Real x(start = 1, fixed = true); equation der(x) = {slope}; end A;", stop=2)


def _leaves(t: float, x, v, inflow, contents) -> tuple[float, float]:
    """What leaves a pipe of length 1, from the definition: back in time until the material came in at one of the ends."""
    forward = v(t) >= 0
    low, high = (x(t) - 1, x(t)) if forward else (x(t), x(t) + 1)
    s = np.linspace(0, t, 40001)
    out = np.flatnonzero((x(s[:-1]) < low) | (x(s[:-1]) > high))
    if not len(out):
        value = contents(x(0.0) - x(t) + forward)
    else:
        end = 0 if x(s[out[-1]]) < low else 1
        when = brentq(lambda q: x(q) - (high if end else low), s[out[-1]], s[out[-1] + 1], xtol=1e-15)
        value = inflow[end](when)
    return (inflow[0](t), value) if forward else (value, inflow[1](t))


@pytest.mark.parametrize(
    ("speed", "x", "v", "stop"),
    [
        ("1 + time", lambda t: t + t * t / 2, lambda t: 1 + t, 3),
        ("-0.7", lambda t: -0.7 * t, lambda t: -0.7 + 0 * t, 4),
        ("time", lambda t: t * t / 2, lambda t: t, 3),
        ("2*cos(time)", lambda t: 2 * np.sin(t), lambda t: 2 * np.cos(t), 9),
        ("0.8*cos(2*time) + 0.2", lambda t: 0.4 * np.sin(2 * t) + 0.2 * t, lambda t: 0.8 * np.cos(2 * t) + 0.2, 12),
    ],
)
def test_spatial_distribution(speed: str, x, v, stop: float, both: str) -> None:
    """Forward, backward, from rest, and with the flow turning several times, also while old contents are still inside."""
    text = f"""model A Real x(start = 0, fixed = true); Real v = {speed}; Real a; Real b; equation der(x) = v;
      (a, b) = spatialDistribution(sin(3*time), cos(2*time), x, v >= 0, {{0, 0.3, 1}}, {{0, 1, 3}}); end A;"""
    r = simulate(text, stop=stop)
    inflow = (lambda t: np.sin(3 * t), lambda t: np.cos(2 * t))
    for t in np.linspace(0.0137, stop - 0.0137, 41):
        exact = _leaves(t, x, v, inflow, lambda y: np.interp(y, (0, 0.3, 1), (0, 1, 3)))
        assert (float(r("a", t)), float(r("b", t))) == pytest.approx(exact, abs=1e-9), t


def test_a_tank_behind_a_pipe(both: str) -> None:
    """The jump of the inflow arrives one length later: at x = 1 the tank begins to fill with 1, at x = 2 with 1/2."""
    text = """model A Real x(start = 0, fixed = true); Real T(start = 0, fixed = true); Real a; Real b;
      equation der(x) = 1; der(T) = b - T; (a, b) = spatialDistribution(if time < 1 then 1 else 0.5, 0, x, true); end A;"""
    r = simulate(text, stop=3)
    middle = 1 - exp(-1)
    assert [float(r("T", t)) for t in (0.9, 2, 3)] == pytest.approx([0, middle, 0.5 + (middle - 0.5) * exp(-1)], abs=1e-10)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ("1, 1, x", "needs in0, in1, x"),
        ("1, 1, x, x", "Boolean"),
        ("1, 1, x, true, {0, 1}, {0}", "from 0 to 1"),
        ("1, 1, x, true, {0.1, 1}, {0, 0}", "from 0 to 1"),
        ("1, 1, x, true, initialValues = {x, 0}", "must be parameters"),
    ],
)
def test_wrong_spatial_distributions(call: str, message: str) -> None:
    with pytest.raises(ModelError, match=message):
        simulate(f"model A Real x; Real a; Real b; equation x = time; (a, b) = spatialDistribution({call}); end A;")


@pytest.mark.parametrize("method", ["explicit", "implicit"])
def test_an_integer_from_a_loop_changes_in_the_middle_of_a_run(method: str) -> None:
    """A loop in a function: the number of its rounds is an event for whatever depends on it."""
    r = simulate(
        """function f input Real x; output Integer y; algorithm y := 0; while y < x - 1 loop y := y + 1; end while; end f;
        model N Integer y; Integer q(start = 0, fixed = true); Real s(start = 0, fixed = true);
          discrete Real w(start = 0, fixed = true); discrete Real v(start = 0, fixed = true); Real z = if y >= 2 then 5 else 0;
        equation y = f(time); der(s) = y;
          when y >= 2 then w = time; end when;
          when change(y) then v = time; q = pre(q) + 1; end when;
        end N;""",
        model="N", stop=4, method=method,
    )  # fmt: skip
    t = np.array([0.5, 1.5, 2.5, 3.5])
    assert np.array_equal(r("y", t), [0, 1, 2, 3]) and np.array_equal(r("q", t), [0, 1, 2, 3])
    assert np.array_equal(r("z", t), [0, 0, 5, 5])
    assert np.allclose(r("w", t), [0, 0, 2, 2], atol=1e-9) and np.allclose(r("v", t), [0, 1, 2, 3], atol=1e-9)
    assert np.allclose(r("s", t), [0, 0.5, 2, 4.5], atol=1e-9)


def test_newtons_method_as_a_loop_in_a_model() -> None:
    """The course of the loop gives a formula, so its results have exact series like all others."""
    r = simulate(
        """model W Real a = 1 + time; Real r; Integer n; Real v; Real s[3]; Real w(start = 0, fixed = true);
          parameter Real p[3] = {1, 2, 3};
        algorithm r := a; n := 0;
          while abs(r*r - a) > 1e-13*a and n < 50 loop r := (r + a/r)/2; n := n + 1; end while;
          for i in 1:3 loop s[i] := p[i]*r; end for;
          v := der(w);
        equation der(w) = r;
        end W;""",
        stop=3,
    )
    t = np.linspace(0, 2.99, 40)
    assert np.abs(r("r", t) - np.sqrt(1 + t)).max() < 1e-10 and np.abs(r("s[3]", t) - 3 * np.sqrt(1 + t)).max() < 1e-10
    assert np.abs(r("w", t) - 2 / 3 * ((1 + t) ** 1.5 - 1)).max() < 1e-9 and np.allclose(r("v", t), r("r", t), atol=1e-13)
    assert r("n", 0.0) == 0 and r("n", 2.9) >= 5


def test_a_wrong_assertion_in_such_an_algorithm_ends_the_run() -> None:
    text = """model D Integer n; algorithm n := 0; while n < time loop n := n + 1; end while;
      assert(n < 3, "too many: " + String(n)); end D;"""
    with pytest.raises(ModelError, match="too many: 3, at t = 2"):
        simulate(text, stop=5)


def test_demands_of_state_select_are_met_or_refused() -> None:
    with pytest.raises(ModelError, match="StateSelect.always, but it cannot be a state"):
        load_reduced("model A Real v(stateSelect = StateSelect.always) = if time < 1e-5 then 1 else 5; end A;")
    with pytest.raises(ModelError, match="StateSelect.never, but it is needed"):
        load_reduced("model A Real x(stateSelect = StateSelect.never); equation der(x) = time; end A;")
    s = load_reduced("""model A Real x(stateSelect = StateSelect.never); Real y(stateSelect = StateSelect.always);
      equation x = y^3 + y; der(x) = -y; end A;""")
    assert [v.name for v in s.states] == ["der(x)"]  # which is -y
    text = """model A Real x(start = 2, fixed = true); Real y%s; Real z;
      equation x = y^3 + y; der(x) = -z; z = y + x^2; end A;"""
    s = load_reduced(text % "(stateSelect = StateSelect.always)")
    assert [v.name for v in s.states] == ["y"] and not s.warnings
    r, plain = simulate(text % "(stateSelect = StateSelect.always)", stop=2), simulate(text % "", stop=2)
    assert abs(r("y", 1.5) - plain("y", 1.5)) < 1e-9


def load_reduced(text: str):
    return reduce_model(load(text))


def test_the_inverse_of_a_plant_in_a_clocked_controller() -> None:
    """The output of the plant is prescribed by a filter, so its derivative follows from that of the filter: the equations
    must be differentiated before the explicit rule can be used. The numbers are those of the recurrence by hand."""
    r = simulate(
        """model M Real r; Real f1(start = 1, fixed = true); Real f2(start = 0.25, fixed = true); Real x; Real u; Real y;
          Real z; Real T; Real v; Real w;
        equation
          r = sample(1 + time, Clock(Clock(1, 10), solverMethod = "ExplicitEuler"));
          der(f1) = r - f1; der(f2) = f1 - f2;
          der(x) = u - x^3; x = f2; y = hold(u);
          // here the input of the plant follows from the second derivative of its output
          der(z) = T - 2*z; der(T) = v - T; z = f2; w = hold(v);
        end M;""",
        stop=1,
    )
    a, b = 1.0, 0.25
    for k in range(10):
        t = 0.1 * k
        assert abs(r("y", t + 0.05) - (a - b + b**3)) < 1e-14 and abs(r("w", t + 0.05) - (1 + t + a)) < 1e-14
        a, b = a + 0.1 * (1 + t - a), b + 0.1 * (a - b)


def _search(body: str, more: str = "", then: str = "") -> str:
    """A function that looks for the third root of a, used along a solution."""
    return f"""
    model M
      function f
        input Real a;
        output Real x;
        {more}
      protected
        Integer i = 0;
        Real d = 1;
        Boolean found = false;
      algorithm
        x := 1;
        {body}
        {then}
      end f;
      Real u(start = 2, fixed = true);
      Real v = f(u);
      Real s(start = 0, fixed = true);
    equation
      der(u) = 0.5*cos(time);
      der(s) = v;
    end M;"""


def _settled(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    seen: list[bool] = []
    real = evaluate.settle

    def watched(*args) -> bool:
        seen.append(real(*args))
        return seen[-1]

    monkeypatch.setattr(evaluate, "settle", watched)
    return seen


STEP = "d := 0.4*(x^3 - a)/(3*x^2); x := x - d; i := i + 1;"


@pytest.mark.parametrize(
    "body",
    [
        f"while i < 90 and abs(d) > 1e-8 loop {STEP} end while;",
        # It gives up before it is content; the point where it would have come to rest is the better answer.
        f"while i < 40 and not found loop if abs(d) < 1e-10 then found := true; end if; {STEP} end while;",
    ],
)
def test_a_loop_that_comes_to_rest_is_the_equation_of_its_fixed_point(both, body, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _settled(monkeypatch)
    r = simulate(_search(body), stop=3.0)
    assert seen and all(seen)
    t = np.linspace(0.0, 3.0, 7)
    assert r("v", t) == pytest.approx((2 + 0.5 * np.sin(t)) ** (1 / 3), rel=1e-9)


def test_two_unknowns_that_come_to_rest_together(both, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _settled(monkeypatch)
    body = """while i < 60 and not found loop
      d := x^2 + y - a;
      e := y^2 - x - 1;
      if abs(d) < 1e-7 and abs(e) < 1e-7 then found := true; end if;
      det := 4*x*y + 1;
      x := x - 0.5*(2*y*d - e)/det;
      y := y - 0.5*(d + 2*xold*e)/det;
      xold := x;
      i := i + 1;
    end while;"""
    text = _search(body).replace("Real d = 1;", "Real d; Real e; Real det; Real y = 1; Real xold = 1;")
    # The slopes of the function are needed as well: u is found from its value.
    text = text.replace("der(u) = 0.5*cos(time);", "der(w) = 0.5*cos(time); w = f(u);").replace(
        "Real u(start = 2, fixed = true);", "Real u(start = 3); Real w(start = 1.2, fixed = true);"
    )
    r = simulate(text, stop=3.0)
    assert seen and all(seen)
    t = np.linspace(0.0, 3.0, 7)
    x = 1.2 + 0.5 * np.sin(t)
    assert r("u", t) == pytest.approx(x**2 + np.sqrt(x + 1), rel=1e-8)


@pytest.mark.parametrize(
    ("text", "exact"),
    [
        # a sum has no point of rest of its own
        (
            _search("x := 0; while abs(d) > 1e-16 loop i := i + 1; x := x + d; d := d*a/(8*i); end while;"),
            lambda a: np.exp(a / 8),
        ),
        # the point depends on where it begins: a mean of 1 and a
        (
            _search("d := a; while abs(x - d) > 1e-15*x loop e := (x + d)/2; d := sqrt(x*d); x := e; end while;").replace(
                "Real d = 1;", "Real d; Real e;"
            ),
            lambda a: a * np.pi / 2 / ellipk(1 - a**-2.0),
        ),
        # the number of passes is a result
        (
            _search(f"while i < 90 and abs(d) > 1e-13 loop {STEP} end while;", then="x := if i > 5 then x else -1;"),
            lambda a: a ** (1 / 3),
        ),
        # few passes are written out
        (_search("while i < 2 loop x := (x + a/x)/2; i := i + 1; end while;"), lambda a: ((1 + a) / 2 + 2 * a / (1 + a)) / 2),
    ],
)
def test_other_loops_are_written_out(text: str, exact, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _settled(monkeypatch)
    r = simulate(text, stop=3.0)
    assert not any(seen)
    t = np.linspace(0.0, 3.0, 7)
    assert r("v", t) == pytest.approx(exact(2 + 0.5 * np.sin(t)), rel=1e-9)


@pytest.mark.parametrize(
    "body, warned",
    [
        ("Real x(max = 1, start = 0, fixed = true); equation der(x) = 3;", True),
        ("Real x(max = 1); equation x = 3*time;", True),
        ("Real x(min = -1, start = 0, fixed = true); equation der(x) = -3*time;", True),
        ("Real x(max = 3, start = 0, fixed = true); equation der(x) = 3;", False),  # reaches its limit exactly
        ("Real x(min = 0, start = 1, fixed = true); equation der(x) = -x;", False),
    ],
)
def test_limits_are_judged_at_the_end_too(body: str, warned: bool) -> None:
    said = [w for w in simulate(f"model L {body} end L;", stop=1).warnings if "leaves its limits" in w]
    assert len(said) == warned, said
