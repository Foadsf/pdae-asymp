"""Small models for the rules of the Modelica Language Specification 3.7, by section.

Each case is (section, title, text, expected). `expected` holds values at the end of the course, or at another moment with
`name@time`; a text instead of a table is a part of the message with which the model must be refused. The scoreboard
(`benchmarks/scoreboard.py`) lists the same cases, so nothing is called supported there without a test here.
"""

# ruff: noqa: E501 - every model stays together
from __future__ import annotations

from math import cos, e, exp, log, pi, sin, sqrt, tan

CASES: list[tuple[str, str, str, dict | str]] = []


def case(section: str, title: str, text: str, expected: dict | str | None = None, **values) -> None:
    CASES.append((section, title, text, expected if expected is not None else values))


def shortly(body: str) -> str:
    return f"model M\n{body}\nend M;"


# ------------------------------------------------------------------------------------------- 2 lexical structure
case("2.2", "comments", shortly("/* a \n b */ Real x = 1; // rest\nReal y = 2;"), x=1, y=2)
case("2.3.1", "quoted identifiers", shortly("Real 'a+b' = 3; Real x = 'a+b'^2;"), x=9)
case("2.4.1", "numbers", shortly("Real x = 1.5e2 + .5 + 3.;"), x=153.5)
case("2.4.4", "strings", shortly('parameter String s = "a\\nb" + "c"; Integer n = if s == "a\nbc" then 1 else 0;'), n=1)
case("2.2", "comment without an end", "model M /* Real x; end M;", "not closed")

# ------------------------------------------------------------------------------------- 3 operators and expressions
case("3.2", "precedence", shortly("Real x = -2^2 + 3*4/2 - 1; Boolean b = not 1 > 2 and 3 >= 3;"), x=1, b=1)
case("3.4", "arithmetic operators", shortly("Real x = 7/2; Integer i = 7 - 2*3; Real y[2] = {1, 2} .* {3, 4};"), x=3.5, i=1, **{"y[2]": 8})
case("3.5", "relations and logic", shortly("Boolean a = 1 < 2 and 2 <> 3; Boolean b = false or 1 == 1;"), a=1, b=1)
case("3.6.5", "if-expressions", shortly("Real x = if time < 0.5 then 1 elseif time < 0.7 then 2 else 3;"), {"x@0.2": 1, "x@0.6": 2, "x": 3})
case("3.6.7", "time", shortly("Real x = time;"), {"x@0.25": 0.25, "x": 1})
case("3.7.1", "abs, sign, sqrt, Integer, String",
     shortly('type E = enumeration(a, b); Real x = abs(-2.5) + sign(-3) + sqrt(4); Integer i = Integer(E.b);'
             ' Boolean b = String(12) == "12";'), x=3.5, i=2, b=1)
case("3.7.2", "div, mod, rem, ceil, floor, integer",
     shortly("Real a = div(-7, 2); Real b = mod(-7, 2); Real c = rem(-7, 2); Real d = ceil(1.2); Real e = floor(-1.2);"
             " Integer i = integer(2.9);"), a=-3, b=1, c=-1, d=2, e=-2, i=2)
case("3.7.2", "events of floor", shortly("Real x = floor(3.9*time); Integer n(start = 0, fixed = true);"
     " equation when change(x) then n = pre(n) + 1; end when;"), {"x@0.3": 1, "x@0.6": 2, "n": 3})
case("3.7.3", "elementary functions",
     shortly("Real a = sin(1) + cos(1) + tan(1); Real b = asin(0.5) + acos(0.5) + atan(1) + atan2(1, -1);"
             " Real c = sinh(1) + cosh(1) + tanh(0) + exp(1) + log(2) + log10(1000);"),
     a=sin(1) + cos(1) + tan(1), b=pi / 2 + pi / 4 + 3 * pi / 4, c=2 * e + log(2) + 3)
case("3.7.4", "der", shortly("Real x(start = 1, fixed = true); equation der(x) = -x;"), x=exp(-1))
case("3.7.4", "delay", shortly("Real x = delay(time^2, 0.25);"), {"x@0.75": 0.25, "x": 0.5625})
case("3.7.4", "delay in an assertion", shortly('Real y = sin(time); Real x = delay(y, 0.25); equation assert(abs(x - delay(y, 0.25)) < 1e-9, "x");'),
     x=sin(0.75))
case("3.7.4", "homotopy", shortly("Real x(start = 1); equation homotopy(x^2, x) = 4;"), x=2)
case("3.7.4", "semiLinear", shortly("Real x = semiLinear(time - 0.5, 2, 4);"), {"x@0.25": -1, "x": 1})
case("3.7.4", "cardinality", "model M connector C Real v; flow Real i; end C; C a, b, c; Integer n = cardinality(a);"
     " equation connect(a, b); connect(a, c); a.v = 1; b.i = 0; c.i = 0; end M;", n=2)
case("3.7.4", "spatialDistribution",
     shortly("Real a; Real b; equation (a, b) = spatialDistribution(time, 0, 2*time, true, {0, 1}, {0, 0});"), {"a": 1.0, "b": 0.5})
case("3.7.5", "sample, pre, edge, change, initial",
     shortly("Integer n(start = 0, fixed = true); Integer m(start = 0, fixed = true); Boolean b = time > 0.5;"
             " equation when sample(0, 0.3) then n = pre(n) + 1; end when;"
             " when {initial(), edge(b), change(b)} then m = pre(m) + 1; end when;"), n=4, m=2)
case("3.7.5", "noEvent and smooth", shortly("Real x = noEvent(if time > 0.5 then time else 0.5); Real y = smooth(0, if time > 0.5 then time else 0.5);"),
     {"x@0.25": 0.5, "x": 1, "y": 1})
case("3.7.5", "the time at the end", shortly("Boolean b(start = false, fixed = true); equation when terminal() then b = time >= 1; end when; if terminal() then assert(time >= 1, \"too early\"); end if;"), b=1)
case("3.8", "a parameter may not depend on time", shortly("parameter Real p = time;"), "p")

# -------------------------------------------------------------------------------- 4 classes, types and declarations
case("4.2", "double declaration", shortly("Real x = 1; Real x = 2;"), "x")
case("4.4.3", "constants, parameters, discrete variables",
     shortly("constant Real c = 2; parameter Real p = 3*c; discrete Real d(start = 1, fixed = true);"
             " equation when time > 0.5 then d = p; end when;"), {"d@0.25": 1, "d": 6})
case("4.4.4", "bindings without cycles", shortly("parameter Real a = b; parameter Real b = 2*a; Real x = a;"), "a")
case("4.4.5", "conditional components", "connector Out = output Real; connector In = input Real; model A parameter Real k; Out y = k; end A;"
     " model B In u; Real z = 2*u; end B; model M parameter Boolean on = false; A a(k = 5) if on; A b(k = 7) if not on; B c; equation connect(a.y, c.u); connect(b.y, c.u); end M;", {"c.z": 14})
case("4.4.5", "conditional components in equations", shortly("Real x = 1 if time < 2; Real y = 2 if true; Real z = y;"), "condition")
case("4.4.5", "functions of conditional components", "model A function f input Real x; output Real y; algorithm y := x; end f; end A; model M A a if true; Real x = a.f(2); end M;", "has a condition")
case("4.6.1", "short classes and arrays of them", shortly("type V = Real[3](each unit = \"m\"); V v = {1, 2, 3}; Real s = sum(v);"), s=6)
case("4.6", "a class is not a function", "function f input Real x; output Real y; algorithm y := x; end f; class g = f; model M Real x = g(2); end M;", "declared as a class")
case("4.6", "another name for a function", "function f input Real x; output Real y; algorithm y := x; end f; function g = f; model M Real x = g(2); end M;", x=2)
case("4.6.2", "a class with several bases", "model A Real x = 1; end A; model B Real y = 2; end B;"
     " model M extends A; extends B; Real z = x + y; end M;", z=3)
case("4.7", "records", "record R Real a; Real b = 2; end R; model M R r(a = 1); R q = R(3, 4); Real x = r.a + r.b + q.a + q.b; end M;", x=10)
case("4.7", "blocks", "block Gain input Real u; output Real y; parameter Real k = 2; equation y = k*u; end Gain;"
     " model M Gain g(k = 3); equation g.u = time; end M;", {"g.y": 3})
case("4.8", "too few equations", shortly("Real x; Real y; equation x = 1;"), "y")
case("4.8", "too many equations", shortly("Real x; equation x = 1; x = 2;"), "contradict")
case("4.9.5", "enumerations", shortly("type E = enumeration(a, b, c); parameter E p = E.b; Integer i = if p > E.a then Integer(p) else 0;"
     " Real v[E] = {10, 20, 30}; Real x = v[p];"), i=2, x=20)
case("4.9.6", "start and fixed", shortly("Real x(start = 2, fixed = true); Real y(start = 3); equation der(x) = 0; y^2 = 9;"), x=2, y=3)
case("4.9.1", "the start value is the closest to zero within the limits",
     shortly("Real x(min = 2, max = 5); equation x^2 - 7*x + 10 = 0;"), x=2)
case("4.9.7", "StateSelect", shortly("Real x(start = 1, fixed = true, stateSelect = StateSelect.prefer); Real y(stateSelect = StateSelect.never);"
     " equation der(y) = -y; y = 2*x;"), x=exp(-1))

# --------------------------------------------------------------------------- 5 scoping, name lookup and flattening
case("5.3.2", "composite names", "package P constant Real c = 4; package Q constant Real d = 2*c; end Q; end P; model M Real x = P.Q.d; end M;", x=8)
case("5.3.2", "functions through elements of arrays", "model A function f input Real x; output Real y; algorithm y := x; end f; end A; model M A a[3]; Real x = a[2].f(2); end M;", "element of an array")
case("5.3.3", "global names", "package P constant Real c = 1; end P; model M package P constant Real c = 2; end P; Real x = .P.c + 10*P.c; end M;", x=21)
case("5.3.1", "unknown name", shortly("Real x = nothing;"), "nothing")
case("5.4", "inner and outer", "model A outer Real t0; Real x = 2*t0; end A; model M inner Real t0 = time; A a; end M;", {"a.x": 2})
case("5.4", "outer without inner", "model A outer Real t0; Real x = 2*t0; end A; model M A a; end M;", "Without an equation")
case("5.4", "only what the outer class has", "record R Real a; end R; record S extends R; Real b; end S; model A outer R r; Real x = r.b; end A; model M inner S r(a = 1, b = 2); A a; end M;", "has no 'b'")

# ------------------------------------------------------------------------- 6 and 7 types, inheritance, modification
case("6.7", "types that do not fit", shortly("Real x = true;"), "x")
case("7.1", "extends with a modification", "model A parameter Real p = 1; Real x = p; end A; model M extends A(p = 5); end M;", x=5)
case("7.2.3", "the outer modification wins", "model A parameter Real p = 1; end A; model B A a(p = 2); end B;"
     " model M B b(a(p = 3)); Real x = b.a.p; end M;", x=3)
case("7.2.5", "modifiers for arrays", "model A parameter Real p = 1; Real x = p; end A; model M A a[3](p = {1, 2, 3}); A b[2](each p = 7);"
     " Real s = sum(a.x) + sum(b.x); end M;", s=20)
case("7.2.6", "final", "model A final parameter Real p = 1; end A; model M A a(p = 2); end M;", "final")
case("7.2", "modification of an unknown element", "model A Real x = 1; end A; model M A a(q = 2); end M;", "q")
case("7.3", "redeclaration of classes and components",
     "model L parameter Real k = 1; Real y = k*time; end L; model Q extends L(y = k*time^2 + 1); end Q; model Q2 parameter Real k = 1;"
     " Real y = k*time^2 + 1; end Q2; model A replaceable model Law = L; Law law(k = 3); replaceable L c; end A;"
     " model M A a(redeclare model Law = Q2, redeclare Q2 c(k = 5)); end M;", {"a.law.y": 4, "a.c.y": 6})
case("7.3.1", "class extends", "package A replaceable model N Real x = 1; end N; end A; package B extends A;"
     " redeclare model extends N Real y = 2*x; end N; end B; model M B.N n; end M;", {"n.y": 2})
case("7.3.3", "redeclaring what is not replaceable", "model L end L; model K end K; model A L c; end A; model M A a(redeclare K c); end M;", "replaceable")
case("7.4", "selective extension", "model A Real x = 1; Real y = 2; end A; model M extends A(break y); Real y = 5; end M;", y=5)

# ------------------------------------------------------------------------------------------------------ 8 equations
case("8.3.1", "a nonlinear system", shortly("Real x(start = 1); Real y(start = 2); equation x + y = 3; x*y = 2; "), x=1, y=2)
case("8.3.2", "for-equations", shortly("Real x[4]; equation for i in 1:4 loop x[i] = i^2; end for;"), {"x[4]": 16})
case("8.3.4", "if-equations", shortly("parameter Boolean p = true; Real x; Real y; equation if p then x = 1; else x = 2; end if;"
     " if time < 0.5 then y = 1; else y = x + 2; end if;"), {"x": 1, "y@0.25": 1, "y": 3})
case("8.3.4", "branches that define their variables in another order", shortly("Boolean b; Integer i; equation if time > 0.5 then b = true; i = 2; else i = 1; b = false; end if;"),
     {"i@0.2": 1, "b@0.2": 0, "i": 2, "b": 1})
case("8.3.5", "when-equations with elsewhen", shortly("Real x(start = 0, fixed = true);"
     " equation when time > 0.75 then x = 2; elsewhen time > 0.25 then x = 1; end when;"), {"x@0.1": 0, "x@0.5": 1, "x": 2})
case("8.3.6", "reinit", shortly("Real h(start = 1, fixed = true); Real v(start = 0, fixed = true);"
     " equation der(h) = v; der(v) = -10; when h < 0 then reinit(v, -0.5*pre(v)); end when;"),
     {"h@0.8": sqrt(5) * (0.8 - sqrt(0.2)) - 5 * (0.8 - sqrt(0.2)) ** 2, "v@0.8": sqrt(5) - 10 * (0.8 - sqrt(0.2))})
case("8.3.7", "assert", shortly('Real x = time; equation assert(x < 0.5, "x is too large: " + String(x > 0.4));'), "x is too large: true")
case("8.3.7", "assert as a warning", shortly('Real x = time; equation assert(x < 0.5, "large", AssertionLevel.warning);'), x=1)
case("8.3.7", "assert in a when clause", shortly('Integer n(start = 0, fixed = true); equation when sample(0, 0.1) then n = pre(n) + 1; assert(n < 4, "four"); end when;'), "t = 0.3: four")
case("8.3.7", "a quantity that comes to rest at the limit of an assertion", shortly('Real x(start = 0, fixed = true); equation der(x) = 40*(1 - x); assert(x <= 1, "above");'), x=1)
case("8.5", "comparisons exactly at the moment of an event", shortly("Real y(start = 0, fixed = true); Real z(start = 0, fixed = true); equation when sample(0, 0.1) then"
     " y = if time >= 0.3 then 1 else 0; z = if time < 0.4 then 1 else 0; end when;"), {"y@0.25": 0, "y@0.35": 1, "z@0.35": 1, "z@0.45": 0})
case("8.3.8", "terminate", shortly('Real x = time; equation when x > 0.5 then terminate("done"); end when;'), x=0.5)
case("8.4", "constraints between states (index 3)", shortly("Real x(start = 0.6); Real y(start = -0.8, fixed = true); Real u(start = 0, fixed = true); Real v; Real f;"
     " Real E = (u^2 + v^2)/2 + 9.81*y; equation der(x) = u; der(y) = v; der(u) = -f*x; der(v) = -f*y - 9.81; x^2 + y^2 = 1;"),
     {"x@0": 0.6, "y@0": -0.8, "E": -0.8 * 9.81})
case("8.5", "events at the same moment", shortly("Integer a(start = 0, fixed = true); Integer b(start = 0, fixed = true);"
     " equation when time >= 0.5 then a = pre(a) + 1; end when; when a > 0 then b = a + 1; end when;"), a=1, b=2)
case("8.6", "initial equations", shortly("Real x; parameter Real p(fixed = false); initial equation der(x) = 0; p = 2*x; equation der(x) = 3 - x;"), x=3, p=6)
case("8.6", "initial() as an argument", "function f input Boolean b; output Boolean c; algorithm c := b; end f; model M Real x(start = 0, fixed = true); Real y(start = 0, fixed = true); equation der(x) = 0; der(y) = 0; when f(initial()) then reinit(x, 1); end when; when {initial(), time > 5} then reinit(y, 1); end when; end M;", x=0, y=1)
case("8.6", "initial algorithm", shortly("Real x; initial algorithm x := 2; equation der(x) = 1;"), x=3)
case("8.6", "contradicting initial equations", shortly("Real x(start = 1, fixed = true); initial equation x = 2; equation der(x) = 1;"), "contradict")

# --------------------------------------------------------------------------------------- 9 connectors and connections
PINS = """
connector Pin Real v; flow Real i; end Pin;
partial model Two Pin p; Pin n; Real v = p.v - n.v; Real i = p.i; equation p.i + n.i = 0; end Two;
model R extends Two; parameter Real R = 1; equation v = R*i; end R;
model C extends Two; parameter Real C = 1; equation C*der(v) = i; end C;
model V extends Two; parameter Real V = 1; equation v = V; end V;
model Ground Pin p; equation p.v = 0; end Ground;
"""
case("9.2", "potential and flow", PINS + "model M V s(V = 2); R r(R = 0.5); C c(v(start = 0, fixed = true)); Ground g; equation connect(s.p, r.p);"
     " connect(r.n, c.p); connect(c.n, s.n); connect(g.p, s.n); end M;", {"c.v": 2 * (1 - exp(-2)), "r.i": 4 * exp(-2)})
case("9.1", "connections in loops and arrays", PINS + "model M parameter Integer n = 4; V s(V = 8); R r[n]; Ground g; equation connect(s.p, r[1].p);"
     " for k in 1:n - 1 loop connect(r[k].n, r[k + 1].p); end for; connect(r[n].n, g.p); connect(s.n, g.p); end M;", {"r[2].i": 2, "r[3].p.v": 4})
case("9.1.2", "inside and outside connectors", PINS + "model Pair Pin p; Pin n; R a(R = 2); R b(R = 3); equation connect(p, a.p); connect(a.n, b.p);"
     " connect(b.n, n); end Pair; model M V s(V = 10); Pair r; Ground g; equation connect(s.p, r.p); connect(s.n, r.n); connect(g.p, s.n); end M;", {"r.a.i": 2})
case("9.1.3", "expandable connectors", "expandable connector Bus end Bus; connector Out = output Real; connector In = input Real;"
     " model A Bus bus; Out y = 3*time; equation connect(y, bus.speed); end A; model B Bus bus; In u; Real z = 2*u; equation connect(bus.speed, u); end B;"
     " model M A a; B b; equation connect(a.bus, b.bus); end M;", {"b.z": 6})
case("9.3", "connectors that do not fit", "connector A Real v; flow Real i; end A; connector B Real w; flow Real i; end B;"
     " model M A a; B b; equation connect(a, b); a.v = 1; b.i = 0; end M;", "a")

# --------------------------------------------------------------------------------------------------------- 10 arrays
case("10.3.1", "ndims and size", shortly("Real a[2, 3] = zeros(2, 3); Integer n = ndims(a) + 10*size(a, 2) + size(a)*{0, 100};"), n=332)
case("10.3.2", "scalar, vector, matrix", shortly("Real x = scalar({{5}}); Real v[2] = vector({{1}, {2}}); Real m[2, 1] = matrix(v);"), {"x": 5, "m[2,1]": 2})
case("10.3.3", "identity, diagonal, zeros, ones, fill, linspace",
     shortly("Real x = sum(identity(3)) + sum(diagonal({1, 2})) + sum(ones(2, 2)) + sum(fill(3, 2)) + sum(linspace(0, 1, 5));"), x=3 + 3 + 4 + 6 + 2.5)
case("10.3.4", "min, max, sum, product and iterators",
     shortly("Real a = min({3, 1, 2}) + max(4, 5); Real b = sum(i^2 for i in 1:3); Real c = product({2, 3, 4}); Real d = max(i*j for i in 1:2, j in 1:3);"),
     a=6, b=14, c=24, d=6)
case("10.3.5", "transpose, outerProduct, symmetric, cross, skew",
     shortly("Real a[2, 2] = transpose([1, 2; 3, 4]); Real b[3] = cross({1, 0, 0}, {0, 1, 0}); Real c[2, 2] = symmetric([1, 2; 3, 4]);"
             " Real d[3] = skew({1, 2, 3})*{1, 1, 1}; Real f[2, 2] = outerProduct({1, 2}, {3, 4});"),
     {"a[1,2]": 3, "b[3]": 1, "c[2,1]": 2, "d[1]": -1, "f[2,1]": 6})
case("10.4", "constructors with iterators and concatenation",
     shortly("Real a[4] = {i^2 for i in 1:4}; Real b[2, 3] = [1, 2, 3; 4, 5, 6]; Real c[4] = cat(1, {1, 2}, {3, 4}); Real d[2, 4] = [b, {7, 8}];"),
     {"a[3]": 9, "b[2,1]": 4, "c[3]": 3, "d[2,4]": 8})
case("10.5", "slices, end and Boolean indices", shortly("Real a[5] = {1, 2, 3, 4, 5}; Real b[2] = a[{1, 3}]; Real c = a[end - 1]; Real d[3] = a[3:end];"
     " Real f[Boolean] = {7, 8}; Real g = f[true];"), {"b[2]": 3, "c": 4, "d[1]": 3, "g": 8})
case("10.5", "index out of range", shortly("Real a[2] = {1, 2}; Real x = a[3];"), "3")
case("10.6", "matrix algebra", shortly("Real A[2, 2] = [1, 2; 3, 4]; Real x[2] = A*{1, 1}; Real y = {1, 2}*{3, 4}; Real B[2, 2] = A*A; Real C[2, 2] = A^3; Real D[2, 2] = A ./ 2 + A .^ 2;"),
     {"x[2]": 7, "y": 11, "B[1,1]": 7, "C[2,2]": 118, "D[2,1]": 10.5})
case("10.6", "linear systems of matrices", shortly("Real x[2]; equation [2, 1; 1, 3]*x = {3, 5};"), {"x[1]": 0.8, "x[2]": 1.4})
case("10.6.1", "sizes that do not fit", shortly("Real a[2] = {1, 2, 3};"), "a")
case("10.6.12", "vectorised calls", shortly("Real x[3] = sin({0, 1, 2}); Real y[3] = atan2(x, 2);"), {"x[2]": sin(1)})
case("10.7", "empty arrays", shortly("Real a[0]; Real s = sum(a) + size(a, 1) + product(fill(2.0, 0));"), s=1)

# ------------------------------------------------------------------------------------- 11 statements and algorithms
case("11.1.2", "algorithms in models", shortly("Real x; Real y; algorithm x := 1; for i in 1:4 loop x := x*i; end for; y := x + time;"), x=24, y=25)
case("11.2.3", "while, break, return", "function f input Integer n; output Integer k; algorithm k := 0; while true loop k := k + 1;"
     " if k*k > n then break; end if; end while; if k > 5 then return; end if; k := -k; end f; model M Integer a = f(50); Integer b = f(10); end M;", a=8, b=-4)
case("11.2.6", "if-statements that depend on time", shortly("Real x; algorithm if time > 0.5 then x := 2*time; else x := 1; end if;"), {"x@0.25": 1, "x": 2})
case("11.2.7", "when-statements", shortly("discrete Real s(start = 0, fixed = true); algorithm when sample(0.1, 0.2) then s := pre(s) + time; end when;"), s=2.5)

# ------------------------------------------------------------------------------------------------------ 12 functions
case("12.4.1", "positional, named and default arguments", "function f input Real a; input Real b = 2; input Real c = 3; output Real y = a + 10*b + 100*c;"
     " end f; model M Real x = f(1) + f(1, c = 0); end M;", x=321 + 21)
case("12.4.2", "functions as arguments", "partial function F input Real x; output Real y; end F; function twice input F f; input Real x; output Real y = f(f(x));"
     " end twice; function g extends F; input Real k = 1; algorithm y := k*x + 1; end g; model M Real a = twice(function g(k = 2), 3); end M;", a=15)
case("12.4.3", "several results", "function f input Real x; output Real a = 2*x; output Real b = 3*x; end f; model M Real p; Real q; Real r;"
     " equation (p, q) = f(time); (, r) = f(2); end M;", p=2, q=3, r=6)
case("12.4.6", "vectorised calls of functions", "function f input Real x; output Real y = x^2; end f; model M Real v[3] = f({1, 2, 3}); end M;", {"v[3]": 9})
case("12.3", "impure functions are called at each event", "impure function f input Integer i; output Integer y; external \"C\" y = ModelicaRandom_automaticGlobalSeed(i); end f;"
     " model M Integer n(start = 0, fixed = true); equation when sample(0.1, 0.1) then n = pre(n) + (if f(pre(n)) > 0 then 1 else 0); end when; end M;", n=10)
case("12.4", "recursion", "function fac input Integer n; output Integer y = if n < 2 then 1 else n*fac(n - 1); end fac; model M Integer x = fac(6); end M;", x=720)
case("12.6", "record constructors", "record R Real a = 1; Real b = 2*a; end R; model M R r = R(a = 4); Real x = r.b; end M;", x=8)
case("12.7", "derivatives through functions", "function f input Real x; output Real y; algorithm y := x; for i in 1:3 loop y := y*x; end for; end f;"
     " model M Real x = f(time); Real v = der(x); end M;", v=4)
case("12.9", "external functions are refused", 'function f input Real x; output Real y; external "C" y = g(x); end f; model M Real x = f(1); end M;', "is foreign code")

case("12.9", "built-in functions by an external clause", 'function f input Real x; output Real y; external "builtin" y = sin(x); end f; model M Real x = f(0.5); end M;', x=sin(0.5))

# ------------------------------------------------------------------------------------------- 13 to 15 and 18 to 19
case("13.2", "imports", "package P package Q constant Real a = 2; function f input Real x; output Real y = 3*x; end f; end Q; end P;"
     " model M import P.Q; import S = P.Q.f; import P.Q.*; Real x = Q.a + S(1) + f(2); end M;", x=11)
case("13.4.3", "within", "within; model M Real x = 1; end M;", x=1)
case("14.5", "overloaded operators", """
operator record Cx Real re; Real im;
  encapsulated operator 'constructor' import Cx; function fromReal input Real re; input Real im = 0; output Cx c(re = re, im = im); algorithm end fromReal; end 'constructor';
  encapsulated operator function '*' import Cx; input Cx a; input Cx b; output Cx c = Cx(a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re); end '*';
  encapsulated operator function '+' import Cx; input Cx a; input Cx b; output Cx c = Cx(a.re + b.re, a.im + b.im); end '+';
end Cx;
model M Cx a = Cx(1, 2); Cx b = a*a + 3; end M;""", {"b.re": 0, "b.im": 4})
case("15.2", "stream connectors", """
connector Port Real p; flow Real m; stream Real h; end Port;
model Source Port port; parameter Real h = 1; parameter Real m = 1; equation port.m = -m; port.h = h; end Source;
model Sink Port port; Real mixed = actualStream(port.h); equation port.p = 1; port.h = 0; end Sink;
model M Source a(h = 10, m = 1); Source b(h = 40, m = 2); Sink s; equation connect(a.port, s.port); connect(b.port, s.port); end M;""", {"s.mixed": 30})
# ------------------------------------------------------------------------------------------- 16 synchronous elements
case("16.3", "periodic clocks and previous", shortly("Real x(start = 0); Real y; equation when Clock(0.1) then x = previous(x) + 1; end when; y = hold(x);"),
     {"x@0.05": 1, "y@0.15": 2, "y@0.95": 10})
case("16.3", "exact clocks", shortly("Integer n(start = 0); equation when Clock(1, 3) then n = previous(n) + 1; end when;"), {"n@0.3": 1, "n@0.34": 2, "n@0.7": 3})
case("16.3", "event clocks", shortly("Integer n(start = 0); Real d; Boolean f; equation when Clock(sin(20*time) > 0.5) then n = previous(n) + 1; d = interval(); f = firstTick(n); end when;"),
     {"n@0.02": 0, "n@0.03": 1, "d@0.1": 0, "f@0.1": 1, "d@0.4": pi / 10, "f@0.4": 0, "n": 4})
case("16.3", "clocks with a variable interval", shortly("Integer n(start = 1); Real x(start = 0); equation when Clock(n, 20) then n = previous(n) + 1; x = previous(x) + 1; end when;"),
     {"x@0.05": 1, "x@0.11": 2, "x@0.24": 2, "x@0.26": 3, "x@0.44": 3, "x@0.46": 4, "n": 6})
case("16.3", "a clock whose own tick ends its condition", shortly("Real a = 10*sin(2*3.141592653589793*time); Real o(start = 0); Real h; Boolean b; Clock c = Clock(b);"
     " equation b = 3 < abs(a - h); o = sample(a, c); h = hold(o);"), {"o@0.06": 3, "o@0.11": 6, "o@0.2": 9, "o@0.41": 6, "o@0.46": 3, "o@0.53": 0, "o@0.7": -9})
case("16.3", "two definitions of one clock", shortly("Real x = sample(time, Clock(0.1)); Real y = x + sample(time, Clock(0.2));"), "two different definitions")
case("16.2", "clocked and continuous variables may not meet", shortly("Real z(start = 0, fixed = true); Real x = sample(time, Clock(0.1)) + z; equation der(z) = hold(x);"), "sample(...) or hold(...)")
case("16.5.1", "sample takes the value before the tick", shortly("Real x(start = 1, fixed = true); Real xd; Real ud(start = 0); Real u; Clock c = Clock(1, 4);"
     " equation der(x) = u; xd = sample(x, c); ud = -2*xd; u = hold(ud);"), {"x@0.25": 0.5, "x@0.5": 0.25, "x@0.625": 0.1875})
case("16.5.2", "sub-clocks", shortly("Integer n(start = 0), m, k, s, b; equation when Clock(1, 10) then n = previous(n) + 1; end when;"
     " m = subSample(n, 2); k = superSample(n, 2); s = shiftSample(n, 1, 2); b = backSample(s, 1, 2);"),
     {"m@0.15": 1, "m@0.25": 3, "k@0.15": 2, "s@0.02": 0, "s@0.07": 1, "s@0.12": 1, "s@0.17": 2, "b@0.12": 1})
case("16.5.2", "a factor that follows from two clocks", shortly("Integer a(start = 0), b(start = 0), c; equation when Clock(1, 10) then a = previous(a) + 1; end when;"
     " when Clock(2, 10) then b = previous(b) + 1; end when; c = b + subSample(a);"), {"c@0.15": 2, "c@0.25": 5})
case("16.6", "assert at a tick", shortly('Real x(start = 0); equation when Clock(0.1) then x = previous(x) + 1; assert(x < 4, "too many"); end when;'), "t = 0.3: too many")
case("16.6", "clocked algorithm", shortly("Integer a(start = 0), b(start = 0); algorithm when Clock(0.1) then a := previous(a) + 1; b := b + a; end when;"), {"b@0.35": 10})
case("16.7", "equations of a clock that are solved together", shortly("Real a; Real b; Real u = sample(time, Clock(0.1)); equation a + b = 3*u; a - b = u;"), {"a@0.55": 1, "b@0.55": 0.5})
case("16.8", "a discretized differential equation", shortly('Real x(start = 1); Real u = sample(1.0, Clock(Clock(0.1), "ImplicitEuler")); equation der(x) = u - 2*x*u;'),
     {"x@0.05": 1, "x@0.15": 1.1 / 1.2, "x@0.25": (1.1 / 1.2 + 0.1) / 1.2})
case("16.8", "der without a solver method", shortly("Real x(start = 1); Real u = sample(time, Clock(0.1)); equation der(x) = u - x;"), "solver method")
case("16.10", "interval and firstTick of a sub-clock", shortly("Real u = sample(time, Clock(0.1)); Real v = subSample(u, 3); Real h = interval(v); Boolean f = firstTick(v);"), {"h@0.5": 0.3, "f@0.2": 1, "f@0.4": 0})
# ------------------------------------------------------------------------------------------- 17 state machines
UP_AND_DOWN = """model M inner Integer v(start = 0);
block Up outer output Integer v; equation v = previous(v) + 2; end Up; block Down outer output Integer v; equation v = previous(v) - 1; end Down;
Up a; Down b; Integer w = sample(0, Clock(0.1)) + v; equation initialState(a); """
case("17.1", "delayed transitions", UP_AND_DOWN + "transition(a, b, v >= 6, immediate = false); transition(b, a, v == 0, immediate = false); end M;",
     {"v@0.05": 2, "v@0.25": 6, "v@0.35": 5, "v@0.85": 0, "v@0.95": 2})
case("17.1", "immediate transitions", UP_AND_DOWN + "transition(a, b, previous(v) >= 6); transition(b, a, previous(v) == 5); end M;", {"v@0.25": 6, "v@0.35": 5, "v@0.45": 7, "v@0.55": 6})
case("17.1", "ticksInState and activeState", shortly("block S end S; S a, b, c; Boolean x = activeState(a), y = activeState(b), z = activeState(c); equation initialState(a);"
     " transition(a, b, sample(time, Clock(1, 100)) > 0.0951); transition(b, c, ticksInState() >= 5, immediate = false);"),
     {"x@0.095": 1, "y@0.095": 0, "y@0.105": 1, "y@0.145": 1, "z@0.145": 0, "z@0.155": 1, "y@0.155": 0})
case("17.1", "priorities", shortly("block S end S; S a, b, c; Boolean u = activeState(b), w = activeState(c); Integer n = sample(1, Clock(0.1)); Boolean on = n > 0; equation initialState(a);"
     " transition(a, b, on, priority = 2, immediate = false); transition(a, c, on, priority = 1, immediate = false);"), {"u": 0, "w": 1})
case("17.1", "two transitions of the same priority", shortly("block S end S; S a, b, c; equation initialState(a); transition(a, b, true); transition(a, c, true);"), "different priorities")
case("17.1", "no initial state", shortly("block S end S; S a, b; equation transition(a, b, true);"), "exactly one initialState")
HIERARCHY = """model M inner Integer n(start = 0); Integer w = sample(0, Clock(0.1)) + n;
block Outer Integer own(start = 0); inner outer output Integer n;
  block One Integer i(start = 0); outer output Integer n; equation i = previous(i) + 1; n = previous(n) + 1; end One;
  block Two end Two;
  One one; Two two; equation own = previous(own) + 1; initialState(one); transition(one, two, one.i >= 3, immediate = false); end Outer;
block Other outer output Integer n; equation n = previous(n) + 10; end Other;
Outer s; Other o; equation initialState(s); transition(s, o, %s, immediate = false%s); transition(o, s, true, immediate = false%s); end M;"""
case("17.3", "a machine inside a state, with reset", HIERARCHY % ("s.own >= 4", "", ""),
     {"n@0.35": 3, "s.own@0.35": 4, "n@0.45": 13, "s.own@0.45": 4, "s.own@0.55": 1, "s.one.i@0.55": 1, "n@0.55": 14, "n@0.75": 16})
case("17.3", "a machine inside a state, without reset", HIERARCHY % ("s.own >= 4", "", ", reset = false"),
     {"n@0.45": 13, "s.own@0.55": 5, "s.one.i@0.55": 3, "n@0.55": 13, "n@0.65": 23})
case("17.3", "synchronize waits for the final state", HIERARCHY % ("true", ", synchronize = true", ""), {"n@0.25": 3, "n@0.35": 3, "n@0.45": 13, "n@0.55": 14})
case("17.3.6", "outputs of states that are connected", "model M connector O = output Integer; block A parameter Integer d; O y(start = 0); equation y = previous(y) + d; end A; A a(d = 1), b(d = -3); O o;"
     " Integer w = sample(0, Clock(0.1)) + o; equation connect(a.y, o); connect(b.y, o); initialState(a); transition(a, b, ticksInState() >= 3, immediate = false, reset = false);"
     " transition(b, a, timeInState() >= 0.19, immediate = false, reset = false); end M;", {"o@0.25": 3, "o@0.35": -3, "o@0.55": -9, "o@0.65": 4})
case("18.7", "experiment", "model M Real x = time; annotation(experiment(StartTime = 1, StopTime = 3)); end M;", {"x": 3, "x@1": 1})

# ------------------------------------------------------------------------------------------- rules beside the main road
case("3.6.1", "strings, ranges and concatenation", shortly('Real a[3] = {1, 2, 3}; Real b[:] = cat(1, a, 4:0.5:5); Real c = sum(b); Boolean d = "a" + "b" == "ab";'), c=19.5, d=1)
case("3.3", "an assertion guards the evaluation", shortly("Real x = if time > 2 then sqrt(-1) else 1;"), x=1)
case("4.1", "protected elements", "model A protected Real z = 1; end A; model M A a; Real x = a.z; end M;", "protected")
case("4.3", "use before the declaration", shortly("Real y = 2*x; Real x = p; parameter Real p = 3;"), y=6)
case("4.5", "discrete variables change at events only", shortly("discrete Real x; equation x = time;"), "must be assigned in a when clause")
case("5.5", "inner and outer at the same time", "model B outer Real T; Real y = T; end B; model A inner outer Real T = T + 1; B b; Real z = T; end A;"
     " model M inner Real T = 5; A a; end M;", {"a.b.y": 6, "a.z": 5})
case("5.4.1", "functions as inner and outer", "partial function f input Real x; output Real y; end f; function g extends f; algorithm y := x^2; end g;"
     " model A outer function h = f; Real y = h(3); end A; model M inner function h = g; A a; end M;", {"a.y": 9})
case("6.4", "a subtype in place of its base", "record A Real x; end A; record B extends A; Real y; end B; model P replaceable A a; end P;"
     " model M P p(redeclare B a(x = 1, y = 2)); end M;", {"p.a.y": 2})
case("6.4", "not a subtype", "record A Real x; end A; record B Real y; end B; model P replaceable A a; end P; model M P p(redeclare B a(y = 2)); end M;", "x")
case("6.6", "functions that fit", "function f input Real x; output Real y; algorithm y := x; end f; function g input Real x; input Real k = 5; output Real y; algorithm y := k*x; end g;"
     " model P replaceable function h = f; Real y = h(2); end P; model M P p(redeclare function h = g); end M;", {"p.y": 10})
case("7.1.3", "bases of a wrong kind", "connector C Real v; flow Real i; end C; model M extends C; end M;", "")
case("7.2.7", "modifiers removed by break", "model A parameter Real p = 1; end A; model B extends A(p = 2); end B; model M B b(p = break); Real x = b.p; end M;", "p")
case("7.3.2", "constraining type", "model A parameter Real k = 1; Real y = k; end A; model B extends A(k = 7); end B;"
     " model P replaceable A a constrainedby A(k = 3); end P; model M P p(redeclare B a); end M;", {"p.a.y": 3})
case("8.3.3", "connect in loops and conditions", "connector C Real v; flow Real i; end C; model R C p; C n; equation p.v - n.v = 2*p.i; p.i + n.i = 0; end R; model G C p; equation p.v = 0; end G;"
     " model S C p; C n; equation p.v - n.v = 12; p.i + n.i = 0; end S; model M parameter Boolean on = true; S s; G g; R r[3]; equation connect(s.p, r[1].p);"
     " for k in 1:2 loop connect(r[k].n, r[k + 1].p); end for; if on then connect(r[3].n, s.n); end if; connect(s.n, g.p); end M;", {"r[2].p.i": 2})
case("8.3.7", "assert at a moment between events", shortly('Real x = time; equation assert(x < 0.6, "too large");'), "too large")
case("8.2", "if-equations with structure", shortly("parameter Boolean a = false; Real x; equation if a then x = 1; else x = 2; end if;"), x=2)
case("8.6.2", "start values with a priority", shortly("Real x(start = 3); equation x^2 = 9;"), x=3)
case("9.4", "overconstrained connections", """
type A extends Real; function equalityConstraint input A a; input A b; output Real r[0]; algorithm end equalityConstraint; end A;
connector C A phi; Real v; flow Real i; end C;
model G C c; equation Connections.root(c.phi); c.phi = 2; c.v = 0; end G;
model L C a; C b; equation Connections.branch(a.phi, b.phi); a.phi = b.phi; a.v - b.v = a.i; a.i + b.i = 0; end L;
model S C a; C b; equation Connections.branch(a.phi, b.phi); a.phi = b.phi; a.v - b.v = 6; a.i + b.i = 0; end S;
model M G g; L l[3]; S s; equation connect(g.c, s.b); connect(s.a, l[1].a); connect(l[1].b, l[2].a); connect(l[2].b, l[3].a); connect(l[3].b, g.c); end M;""", {"l[2].a.i": 2, "l[3].b.phi": 2})
case("10.1", "sizes from bindings and parameters", shortly("parameter Integer n = 2; Real a[n, :] = [1, 2, 3; 4, 5, 6]; Real x = a[2, 3] + size(a, 2);"), x=9)
case("10.5.1", "enumerations as indices", shortly("type E = enumeration(r, g, b); Real a[E] = {1, 2, 3}; Real x = a[E.g]; Real s = sum(a[e] for e in E);"), x=2, s=6)
case("10.2", "arrays that grow in functions", "function f input Integer n; output Real y; protected Real v[:]; algorithm v := {1.0}; for i in 2:n loop v := cat(1, v, {i}); end for; y := sum(v); end f;"
     " model M Real x = f(4); end M;", x=10)
case("11.1.3", "initial values in algorithms", shortly("Real x; Real y; algorithm x := 2; y := x; x := x*y + 1;"), x=5, y=2)
case("11.2.2", "for-statements", shortly("Real x; algorithm x := 0; for i in {1, 3}, j in 1:2 loop x := x + i*j; end for;"), x=12)
case("11.2.3", "a loop whose end depends on variables", shortly("Integer n; Real r; algorithm n := 0; while n < 3.5*time loop n := n + 1; end while; r := 0; for i in 1:n loop r := r + i*time; end for;"), n=4, r=10)
case("11.2.3", "such a loop beside when", shortly("Integer n; discrete Real y; algorithm n := 0; while n < time loop n := n + 1; end while; when time > 0.5 then y := 1; end when;"), "beside a when clause")
case("12.1", "inherited functions", "partial function b input Real u; output Real y; end b; function f extends b; input Real k = 2; algorithm y := k*u; end f; model M Real x = f(3); end M;", x=6)
case("12.2", "der in a function", "function f input Real u; output Real y; algorithm y := der(u); end f; model M Real x = f(time); end M;", "")
case("12.3", "impure functions", "impure function f input Real u; output Real y; algorithm y := u; end f; model M Real x = f(time); end M;", "impure")
case("12.3", "impure functions at events", "impure function f input Real u; output Real y; algorithm y := u; end f; model M parameter Real p = f(2); Real x(start = 0, fixed = true); Real z = pure(f(time)); equation when time > 0.5 then x = f(p); end when; end M;", x=2, z=1)
case("12.4.4", "local variables with bindings", "function f input Real u; output Real y; protected Real a = 2*u; Real b = a + 1; algorithm y := b; end f; model M Real x = f(3); end M;", x=7)
case("12.4.7", "calls without a use of the result", "function f input Real u; output Real y; algorithm assert(u < 2, \"argument too large\"); y := u; end f; model M equation f(3); end M;", "argument too large")
case("12.7.2", "partial derivatives of functions", "function f input Real x; input Real y; output Real z; algorithm z := x^2*y; end f; function g = der(f, x); model M Real a = g(3, 2); end M;", a=12)
case("12.8", "no events in functions", "function f input Real u; output Real y; algorithm y := if u > 0.5 then 1 else 0; end f; model M Real x = f(0.75); annotation(Inline = true); end M;", x=1)
case("13.1", "constants of packages", "package P constant Real a = 2; constant Real b = a^2; end P; package Q extends P(a = 3); end Q; model M Real x = Q.b; end M;", x=9)
case("13.5", "several classes in one text", "model A Real x = 1; end A; model M A a; end M;", {"a.x": 1})
case("14.4", "overloaded text", """
operator record R Real a; encapsulated operator 'String' import R; function f input R r; output String s; algorithm s := "R" + String(integer(r.a)); end f; end 'String'; end R;
model M parameter String s = String(R(3)); Integer n = if s == "R3" then 1 else 0; end M;""", n=1)
case("14.6", "overloaded negation", """
operator record R Real a; encapsulated operator '-' import R; function neg input R r; output R s = R(-2*r.a); algorithm end neg;
function sub input R r; input R q; output R s = R(r.a - q.a); algorithm end sub; end '-'; end R;
model M R a = -R(3); R b = a - R(1); end M;""", {"a.a": -6, "b.a": -7})
case("15.3", "actualStream in both directions", """
connector Port Real p; flow Real m; stream Real h; end Port;
model V Port port; parameter Real h0; Real m; Real h = actualStream(port.h); equation port.m = m; port.h = h0; end V;
model W Port port; parameter Real h0; Real h = actualStream(port.h); equation port.p = 0; port.h = h0; end W;
model M V a(h0 = 1, m = time - 0.5); W b(h0 = 2); equation connect(a.port, b.port); end M;""", {"a.h@0.25": 1, "a.h@0.75": 2, "b.h@0.75": 2, "b.h@0.25": 1})
case("18.6", "Evaluate and inline annotations", "function f input Real u; output Real y; algorithm y := u^2; annotation(Inline = true); end f;"
     " model M parameter Integer n = 2 annotation(Evaluate = true); Real x[n] = {f(i) for i in 1:n}; end M;", {"x[2]": 4})
case("19.1", "units are texts", shortly('Real v(unit = "m/s") = 3; Real x(quantity = "Length", unit = "m", displayUnit = "mm") = 2*v;'), x=6)
T = 'type T = Real(unit = "K") annotation(absoluteValue = true); type D = Real(unit = "K") annotation(absoluteValue = false);\n'
case("19.2", "numbers with a unit in declarations and equations",
     shortly("""Real x(unit = "m") = -5'cm'; parameter Real R(unit = "Ohm") = 2'kOhm'; Real y = R; Real w = 5'cm'; Real z(unit = "m");
     Real u(unit = "m", start = 3'mm', fixed = true); equation z = 0.05'm'; der(u) = 0;"""), x=-0.05, y=2000, w=5, z=0.05, u=0.003)
case("19.2", "temperatures and their differences", shortly(T + "T a = 20'degC'; D b = 20'degC';"), a=293.15, b=20)
case("19.2", "a temperature that could be both", shortly("""Real a(unit = "K") = 20'degC';"""), "absoluteValue")
case("19.2", "no conversion in equations", shortly("""Real x(unit = "m"); equation x = 5'cm';"""), "units of x and 5'cm' differ")
case("19.2", "no conversion in expressions", shortly("""Real x(unit = "m") = 0'cm' - 5'cm';"""), "differ: m and cm")
case("19.2", "arrays of numbers with units", shortly("""Real x[2](each unit = "m") = {1'cm', 2'm'};"""), "differ: cm and m")
case("19.2", "another quantity", shortly("""Real x(unit = "s") = 5'm';"""), "has the unit 's'")
case("19.1", "an unknown unit", shortly("""Real x(unit = "s") = 5'foo';"""), "'foo' is not known")
