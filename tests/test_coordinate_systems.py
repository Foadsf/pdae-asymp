"""Coordinate systems other than the Cartesian one: metric, operators, axis and seam, integrals, pictures."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import special
import sympy as sp

from pdae_asymp.api import solve
from pdae_asymp.cli import main
from pdae_asymp.expressions import ParseError
from pdae_asymp.jets import NotApplicable
from pdae_asymp.parser import parse_modelica_source as parse
from pdae_asymp.results import TaylorConfig
from pdae_asymp.systems import KNOWN, CoordinateSystem, cleared

PI = np.pi
RANGES = {
    "polar": ((0, 0), (1, 2 * PI)),
    "cylindrical": ((0, 0, 0), (1, 2 * PI, 1)),
    "spherical": ((0, 0, 0), (1, PI, 2 * PI)),
    "elliptic": ((0, 0), (1, 2 * PI)),
    "parabolic": ((0, -1), (1, 1)),
    "bipolar": ((0.5, 0), (1, 2 * PI)),
    "toroidal": ((0.5, 0, 0), (1, 2 * PI, 2 * PI)),
}


def system_of(name: str) -> CoordinateSystem:
    q = sp.symbols("a b c", real=True)
    if name == "skew":  # not orthogonal
        return CoordinateSystem(name, ("x", "y"), ("a", "b"), q[:2], (2 * q[0] + q[1], q[1] + q[0] ** 2 / 2), (0, 0), (1, 1))
    size, function, _ = KNOWN[name]
    more = [sp.Rational(3, 2)] * (function.__code__.co_argcount - size)
    place = tuple(sp.sympify(e) for e in function(*q[:size], *more))
    return CoordinateSystem(name, ("x", "y", "z")[:size], ("a", "b", "c")[:size], q[:size], place, *RANGES[name])


def numbers(system: CoordinateSystem, e) -> np.ndarray:
    """Values of an array of expressions at some places."""
    q = np.random.default_rng(2).random((4, len(system.names))) * np.subtract(system.hi, system.lo) + system.lo
    e = np.array(e, dtype=object)
    f = sp.lambdify(system.symbols, [sp.sympify(v) for v in e.ravel()], "numpy")
    return np.array([np.broadcast_to(v, (4,)) for v in f(*q.T)], dtype=float).reshape(*e.shape, 4)


@pytest.mark.parametrize("name", [*RANGES, "skew"])
def test_operators_agree_with_cartesian_ones(name):
    s = system_of(name)
    x = sp.symbols("x y z")[: len(s.names)]
    here = dict(zip(x, s.place))
    f = x[0] ** 2 * x[1] + x[-1] ** 3 + x[0]
    v = [x[1] ** 2 + x[-1], x[0] * x[1] - x[0], x[0] * x[1] * x[-1]][: len(x)]
    n = range(len(x))
    turn = numbers(s, s.frame.tolist())  # columns are the directions of the components

    def inside(e):  # Cartesian expressions at the places of the system
        return numbers(s, [[sp.sympify(c).subs(here, simultaneous=True) for c in r] for r in e] if isinstance(e[0], list) else
                       [sp.sympify(c).subs(here, simultaneous=True) for c in e])  # fmt: skip

    own = [sum(s.frame[i, j] * v[i].subs(here, simultaneous=True) for i in n) for j in n]
    here_f = f.subs(here, simultaneous=True)
    close = lambda a, b: np.testing.assert_allclose(a, b, atol=1e-9 * max(1.0, np.abs(b).max()))  # noqa: E731
    close(numbers(s, s.gradient(here_f)), np.einsum("ijp,ip->jp", turn, inside([sp.diff(f, a) for a in x])))
    close(numbers(s, [s.laplacian(here_f)]), inside([sum(sp.diff(f, a, 2) for a in x)]))
    slope = [[sp.diff(v[i], x[j]) for j in n] for i in n]
    close(numbers(s, s.vector_gradient(own)), np.einsum("iap,jbp,ijp->abp", turn, turn, inside(slope)))
    close(numbers(s, [s.divergence(own)]), inside([sum(slope[i][i] for i in n)]))
    twice = [sum(sp.diff(v[i], a, 2) for a in x) for i in n]
    close(numbers(s, s.tensor_divergence(s.vector_gradient(own))), np.einsum("iap,ip->ap", turn, inside(twice)))
    if len(x) == 2:
        close(numbers(s, [s.curl(own)]), inside([slope[1][0] - slope[0][1]]))
    else:
        curl = [slope[2][1] - slope[1][2], slope[0][2] - slope[2][0], slope[1][0] - slope[0][1]]
        close(numbers(s, s.curl(own)), np.einsum("iap,ip->ap", turn, inside(curl)))


@pytest.mark.parametrize("name", [*RANGES, "skew"])
def test_places_and_elements(name):
    s = system_of(name)
    q = np.random.default_rng(4).random((50, len(s.names))) * np.subtract(s.hi, s.lo) + s.lo
    points = dict(zip(s.names, q.T))
    back = s.from_cartesian(s.to_cartesian(points))
    np.testing.assert_allclose(np.column_stack(list(back.values())), q, atol=1e-7)
    slope = np.array([np.linalg.det(np.array(s.jacobian.subs(dict(zip(s.symbols, p))).evalf(), dtype=float)) for p in q])
    np.testing.assert_allclose(s.element(set())(points), np.abs(slope), rtol=1e-9)
    np.testing.assert_allclose(numbers(s, [s.volume]) > 0, True)


def test_what_a_map_reveals():
    polar, ball, ellipse, parabola = (system_of(n) for n in ("polar", "spherical", "elliptic", "parabolic"))
    assert polar.periodic == {"b"} and [f.slope for f in polar.folds] == [(-1, 1)] and polar.folds[0].turns == (-1, -1)
    assert ball.periodic == {"c"} and (-1, -1, 1) in [f.slope for f in ball.folds] and not ball.cuts and not polar.cuts
    assert ellipse.cuts == {"a": 0.0} and parabola.cuts == {"a": 0.0} and not system_of("skew").folds
    with pytest.raises(NotApplicable, match="not invertible"):
        a, b = sp.symbols("a b", real=True)
        CoordinateSystem("bad", ("x", "y"), ("a", "b"), (a, b), (a + b, 2 * a + 2 * b), (0, 0), (1, 1))


def test_a_map_with_exact_numbers_of_any_size():
    r, phi = sp.symbols("r phi", real=True)
    size = sp.sqrt(sp.Rational(9 * 10**30 + 1, 4 * 10**30))  # NumPy has no root of whole numbers beyond 64 bits
    place = (size * r * sp.cos(phi), size * r * sp.sin(phi))
    s = CoordinateSystem("large", ("x", "y"), ("r", "phi"), (r, phi), place, (0, 0), (1, 2 * PI))
    q = {"r": np.array([0.2, 0.7]), "phi": np.array([1.0, 4.0])}
    there = s.to_cartesian(q)
    assert np.allclose(there["x"], 1.5 * q["r"] * np.cos(q["phi"]), rtol=1e-14)
    back = s.from_cartesian(there)
    assert all(np.allclose(back[n], q[n], atol=1e-10) for n in q)
    assert np.allclose(s.element(set())(q), 2.25 * q["r"], rtol=1e-14)
    assert s.periodic == {"phi"} and s.folds

def test_equations_are_multiplied_by_their_denominators():
    s, (a, b) = system_of("polar"), sp.symbols("a b", real=True)
    u = sp.Function("u")(a, b)
    out = cleared(s.laplacian(u) - sp.exp(a), s)
    assert sp.expand(out - (a**2 * u.diff(a, 2) + a * u.diff(a) + u.diff(b, 2) - a**2 * sp.exp(a))) == 0


# ------------------------------------------------------------------------------- whole models


DISK = """model Disk domain Real r(start={r0}, end=1); domain Real phi(start=0, end=2*pi); coordinates (x, y) = polar(r, phi);
  {more} field Real T(r, phi); equation {equation} boundary equation {conditions} end Disk;"""


def disk(equation: str, conditions: str, more: str = "", r0: float = 0):
    return parse(DISK.format(equation=equation, conditions=conditions, more=more, r0=r0))


def run(model, basis=None, **options):
    return solve(model, taylor=TaylorConfig(basis=basis, max_seconds=100, **options))


def error(solution, exact, name: str = "T") -> float:
    rng = np.random.default_rng(4)
    points = {n: d.start + (d.end - d.start) * rng.random(400) for n, d in solution.model.domains.items()}
    return float(np.max(np.abs(solution(**points)[name] - exact(*points.values()))))


def flame(r, phi):
    return np.real(np.exp(r * np.exp(1j * phi)))  # exp(x) cos(y)


FLUX = "at(r=1): pder(T, n) + T = exp(x)*cos(y) + exp(x)*(x*cos(y) - y*sin(y));"


@pytest.mark.parametrize("basis", [None, {"phi": "fourier"}])
def test_disk_with_powers_and_with_waves(basis):
    s = run(disk("laplacian(T) = 0;", FLUX), basis)
    assert s.status == "converged" and error(s, flame) < 1e-6
    x, y = np.array([0.3, -0.5, 0.0]), np.array([0.4, 0.2, 0.0])
    np.testing.assert_allclose(s(x=x, y=y)["T"], np.exp(x) * np.cos(y), atol=1e-6)
    assert s.integral("1") == pytest.approx(PI) and s.integral("at(r=1): 1") == pytest.approx(2 * PI)
    assert s.integral("T") == pytest.approx(PI, abs=1e-6)  # the mean value of a harmonic function
    assert s.integral("at(r=1): pder(T, n)") == pytest.approx(0, abs=1e-6)
    assert s.integral("grad(T)*grad(T)") == pytest.approx(s.integral("at(r=1): T*pder(T, n)"), rel=1e-6)
    with pytest.raises(ValueError, match="outside the domain"):
        s(x=0.9, y=0.9)


def test_only_smooth_products_are_kept_at_the_axis():
    """Half of the products remain, and none of them is lost where the source is not smooth."""
    smooth = run(disk("laplacian(T) = x;", "at(r=1): T = 0;"), {"phi": "fourier(terms=4)", "r": "chebyshev(degree=8)"})
    a = smooth.raw.fit.ansatz
    assert a.s.cover == {"r": (-1.0, 1.0)} and a.n == 5 * 5 + 4 * 4  # even: 5 of 9 powers; odd: 4 of 9; waves 0..4, twice
    assert error(smooth, lambda r, phi: (r**3 - r) * np.cos(phi) / 8) < 1e-12
    rough = run(disk("laplacian(T) = r;", "at(r=1): T = 0;"), {"phi": "fourier"})
    assert not rough.raw.fit.ansatz.s.cover and error(rough, lambda r, phi: (r**3 - 1) / 9) < 1e-10


def test_modes_of_a_disk():
    zeros = [special.jn_zeros(0, 1)[0], *[special.jn_zeros(1, 1)[0]] * 2, *[special.jn_zeros(2, 1)[0]] * 2]
    model = disk("laplacian(T) + k*T = 0;", "at(r=1): T = 0;", "eigenvalue Real k;")
    s = run(model, {"phi": "fourier"}, n_eigenvalues=5)
    np.testing.assert_allclose(sorted(v.real for v in s.eigenvalues), np.array(zeros) ** 2, rtol=1e-8)


def test_waves_and_cooling_in_time():
    text = """model Cooling domain Real r(start=0, end=1); domain Real phi(start=0, end=2*pi); domain Real t(start=0, end=0.1);
      coordinates (x, y) = polar(r, phi); field Real T(r, phi, t);
      equation pder(T, t) = laplacian(T); boundary equation at(r=1): pder(T, r) = 2 + 2*x*y; at(t=0): T = x^2 + y^2 + x*y;
      end Cooling;"""
    s = run(parse(text), {"phi": "fourier(terms=4)", "r": "chebyshev", "t": "chebyshev"})
    exact = lambda r, phi, t: r**2 * (1 + np.sin(phi) * np.cos(phi)) + 4 * t  # noqa: E731
    assert s.status == "converged" and error(s, exact) < 1e-6


SPHERE = """model Ball domain Real r(start=0, end=1); domain Real th(start=0, end=pi); {phi}
  coordinates (x, y, z) = spherical(r, th, phi); field Real T(r, th{arg}); equation laplacian(T) = 6;
  boundary equation at(r=1): T = {value}; end Ball;"""


def test_ball():
    whole = SPHERE.format(phi="domain Real phi(start=0, end=2*pi);", arg=", phi", value="1 + x*z + y")
    s = run(parse(whole), {"th": "fourier", "phi": "fourier"})
    exact = lambda r, th, phi: r**2 * (1 + np.sin(th) * np.cos(th) * np.cos(phi)) + r * np.sin(th) * np.sin(phi)  # noqa: E731
    assert s.status == "converged" and error(s, exact) < 1e-10
    round_ = run(parse(SPHERE.format(phi="", arg="", value="1 + z^3 - z")), {"th": "fourier"})
    exact = lambda r, th: r**2 + r**3 * (np.cos(th) ** 3 - 0.6 * np.cos(th)) - 0.4 * r * np.cos(th)  # noqa: E731
    assert round_.status == "converged" and error(round_, exact) < 1e-10
    assert round_.integral("1") == pytest.approx(4 * PI / 3) and round_.integral("at(r=1): 1") == pytest.approx(4 * PI)
    assert round_.integral("T") == pytest.approx(4 * PI / 5) and round_.integral("z^2") == pytest.approx(4 * PI / 15)


def test_a_radius_alone():
    text = """model Shell domain Real r(start=1, end=2); coordinates (x, y, z) = spherical(r, th, phi); field Real T(r);
      equation laplacian(T) = 0; boundary equation at(r=1): T = 1; at(r=2): T = 0; end Shell;"""
    s = run(parse(text), tol=1e-9)
    assert error(s, lambda r: 2 / r - 1) < 1e-8
    assert s.integral("at(r=1): pder(T, n)") == pytest.approx(8 * PI, rel=1e-7) and s.integral("1") == pytest.approx(28 * PI / 3)


@pytest.mark.parametrize("basis", [None, "chebyshev"])
@pytest.mark.parametrize("place, flux", [("(x,y) = polar(r, a)", 2 * PI / np.log(2)), ("(x, y, z) = spherical(r, a, b)", 8 * PI)])
def test_a_given_flux_through_a_whole_circle_or_sphere(place, flux, basis):
    """With a radius alone nothing is left to integrate at r = 2, but the circle or sphere there still has its size."""
    text = """model Shell domain Real r(start=1, end=2); coordinates %s; field Real T(r); Real c; equation laplacian(T) = 0;
      boundary equation at(r=1): T = 0; at(r=2): T = c; at(r=2): integral(pder(T, n)) = %r; end Shell;"""
    s = run(parse(text % (place, float(3 * flux))), basis)
    assert s(r=2.0)["T"] == pytest.approx(3) and s.integral("at(r=2): pder(T, n)") == pytest.approx(3 * flux)


def test_pressure_in_a_thick_pipe():
    """Elasticity with the stress as a matrix; the hoop strain u/r comes from the operators."""
    text = """model Pipe domain Real r(start=1, end=2); coordinates (x, y) = polar(r, phi); parameter Real mu = 1;
      parameter Real la = 1.5; field Real u(r); field Real S[2, 2](r);
      equation S = la*div({u, 0})*identity(2) + mu*(grad({u, 0}) + transpose(grad({u, 0})));
      div(S)*{1, 0} = 0; boundary equation at(r=1): S[1, 1] = -1; at(r=2): S[1, 1] = 0; end Pipe;"""
    s = run(parse(text), tol=1e-9)
    a, b = 1 / 3, 4 / 3  # Lame: the radial stress is a - b/r^2
    np.testing.assert_allclose(s(r=np.array([1.0, 1.4, 2.0]))["S[2,2]"], a + b / np.array([1.0, 1.4, 2.0]) ** 2, rtol=1e-7)


def test_flow_past_the_axis_of_a_pipe():
    """Vectors turn around at an axis: a uniform flow across it has components cos(phi) and -sin(phi)."""
    text = """model Uniform domain Real r(start=0, end=1); domain Real phi(start=0, end=2*pi); coordinates (x, y) = polar(r, phi);
      field Real v[2](r, phi); field Real p(r, phi); equation laplacian(v) = grad(p); laplacian(p) = 0;
      boundary equation at(r=1): v[1] = cos(phi) + y*sin(phi)*x; at(r=1): v[2] = -sin(phi) + x*y*cos(phi); at(r=1): p = 2*x;
      end Uniform;"""
    s = run(parse(text), {"phi": "fourier"})
    assert s.status == "converged" and s.raw.fit.ansatz.s.folded.signs == [{"v[1]": -1, "v[2]": -1, "p": 1}]
    at = s(x=0.0, y=0.0)
    speed = at["v[1]"], at["v[2]"]
    assert np.hypot(*speed) == pytest.approx(np.hypot(*(s(r=0.0, phi=1.0)[f"v[{k}]"] for k in (1, 2))))


def test_ellipse_and_own_map():
    text = """model Ellipse domain Real mu(start=0, end=1); domain Real nu(start=0, end=2*pi); coordinates (x, y) = {map};
      field Real T(mu, nu); equation laplacian(T) = 4; boundary equation at(mu=1): T = x^2 + y^2 + x^2*y - y^3/3; end Ellipse;"""

    def exact(mu, nu):
        x, y = 1.5 * np.cosh(mu) * np.cos(nu), 1.5 * np.sinh(mu) * np.sin(nu)
        return x**2 + y**2 + x**2 * y - y**3 / 3

    for given in ("elliptic(mu, nu, 1.5)", "(1.5*cosh(mu)*cos(nu), 1.5*sinh(mu)*sin(nu))"):
        model = parse(text.format(map=given))
        s = run(model, {"nu": "fourier"})
        true = error(s, exact)
        assert s.status == "converged" and true < 1e-6 and true < 10 * s.estimated_error * 8  # values up to 8
        assert s.integral("1") == pytest.approx(PI * 1.5**2 * np.sinh(1) * np.cosh(1))
    with pytest.raises(NotApplicable, match="must go on across it"):
        run(model)


def test_half_a_disk_needs_its_own_conditions():
    conditions = "at(r=1): T = y; at(phi=0): T = 0; at(phi=pi): T = 0;"
    text = DISK.format(equation="laplacian(T) = 0;", conditions=conditions, more="", r0=0)
    s = run(parse(text.replace("end=2*pi", "end=pi")), {"phi": "sine"})
    assert s.status == "converged" and error(s, lambda r, phi: r * np.sin(phi)) < 1e-9
    assert s.integral("1") == pytest.approx(PI / 2)


def test_lengths_and_places_without_unknowns():
    text = """model Plate domain Real x(start=0, end=2); domain Real y(start=0, end=3); field Real u(x, y);
      equation laplacian(u) = 0; boundary equation at(x=0): u = 0; at(x=2): u = 2; at(y=0): u = x; at(y=3): u = x; end Plate;"""
    s = run(parse(text))
    assert [s.integral(e) for e in ("1", "at(x=2): 1", "at(y=0): x", "at(x=2): y")] == pytest.approx([6, 3, 2, 4.5])


def test_operators_without_a_declaration():
    text = """model Square domain Real x(start=0, end=1); domain Real y(start=0, end=1); field Real u(x, y);
      equation laplacian(u) = 4; boundary equation at(x=0): pder(u, n) = 0; at(x=1): pder(u, n) = 2; at(y=0): u = x^2;
      at(y=1): u = x^2 + 1; end Square;"""
    assert error(run(parse(text)), lambda x, y: x**2 + y**2, "u") < 1e-9


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("polar(r, phi)", "polar(r)", "takes the names of 2 coordinates"),
        ("polar(r, phi)", "polar(q, w)", "needs a domain"),
        ("polar(r, phi)", "helical(r, phi)", "Unknown coordinates"),
        ("polar(r, phi)", "(r, phi, r)", "2 names for 3"),
        ("coordinates (x, y) = polar(r, phi);", "", "need coordinates x, y, z"),
        ("laplacian(T) = 0", "div(T) = 0", "takes an array or a matrix"),
        ("laplacian(T) = 0", "div({T, T, T}) = 0", "arrays of size 2"),
        ("at(r=1): T = 0", "at(r=0.5): pder(T, n) = 0", "no end of the domain"),
        ("at(r=1): T = 0", "pder(T, n)(1, phi) = 0", "in front"),
    ],
)
def test_mistakes_are_explained(old, new, message):
    text = DISK.format(equation="laplacian(T) = 0;", conditions="at(r=1): T = 0;", more="", r0=0)
    assert old in text
    with pytest.raises((ParseError, NotApplicable), match=message):
        parse(text.replace(old, new))


def test_command_line(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    file, picture = tmp_path / "disk.pmo", tmp_path / "disk.png"
    file.write_text(DISK.format(equation="laplacian(T) = 0;", conditions=FLUX, more="", r0=0), encoding="utf-8")
    assert main([str(file), "--check"]) == 0
    out = capsys.readouterr().out
    assert "polar: x = r*cos(phi), y = r*sin(phi)" in out and "Closed        : phi" in out
    assert main([str(file), "--basis", "phi=fourier", "--plot", str(picture), "--integral", "T", "--range", "T"]) == 0
    out = capsys.readouterr().out
    assert picture.stat().st_size and "3.14159" in out and "2.71828" in out


# --------------------------------------------------------------------------------- STEP parts


def flat_part(tmp_path, points: dict, edges: list[str], name: str = "part.step") -> None:
    """A flat part from points and edges such as "rim: a b circle 2 0 0" (radius and centre) or "side: b c"."""
    lines, places = [], {}
    for k, (label, (x, y)) in enumerate(points.items(), start=1):
        lines += [f"#{k}=CARTESIAN_POINT('',({float(x)!r},{float(y)!r},0.));", f"#{100 + k}=VERTEX_POINT('',#{k});"]
        places[label] = k, np.array([x, y], dtype=float)
    for k, text in enumerate(edges, start=1):
        label, _, rest = text.partition(": ")
        a, b, *shape = rest.split()
        n, (ia, pa), (ib, pb) = 200 + 10 * k, places[a], places[b]
        if shape:
            radius, *centre = map(float, shape[1:])
            lines += [f"#{n + 1}=CARTESIAN_POINT('',({centre[0]},{centre[1]},0.));"]
            lines += [f"#{n + 2}=AXIS2_PLACEMENT_3D('',#{n + 1},$,$);", f"#{n + 3}=CIRCLE('',#{n + 2},{radius});"]
        else:
            d = (pb - pa) / np.linalg.norm(pb - pa)
            lines += [f"#{n + 1}=DIRECTION('',({float(d[0])!r},{float(d[1])!r},0.));", f"#{n + 2}=VECTOR('',#{n + 1},1.);"]
            lines += [f"#{n + 3}=LINE('',#{ia},#{n + 2});"]
        lines.append(f"#{n}=EDGE_CURVE('{label}',#{100 + ia},#{100 + ib},#{n + 3},.T.);")
    (tmp_path / name).write_text("ISO-10303-21;DATA;" + "".join(lines) + "ENDSEC;END-ISO-10303-21;")


PART = """model Part geometry P = transclude("part.step", coords=(x, y)); {more} field Real T(P); equation laplacian(T) = 0;
  boundary equation {conditions} end Part;"""
POLAR = "coordinates (x, y) = polar(r, phi);"


def turned(radius: float, degrees: float) -> tuple[float, float]:
    return radius * np.cos(np.radians(degrees)), radius * np.sin(np.radians(degrees))


SECTOR = {"a": turned(1, -30), "b": turned(2, -30), "c": turned(2, 60), "d": turned(1, 60)}
SIDES = ["low: a b", "outer: b c circle 2 0 0", "high: d c", "inner: a d circle 1 0 0"]


@pytest.mark.parametrize("more", ["", POLAR])
def test_the_same_model_in_both_coordinates(tmp_path, more):
    """A sector across the line phi = 0, where the angle would jump back."""
    flat_part(tmp_path, SECTOR, SIDES)
    conditions = "on(P.inner): T = 0; on(P.outer): T = 1; on(P.low): pder(T, n) = 0; on(P.high): nder(T) = 0;"
    s = run(parse(PART.format(more=more, conditions=conditions), base_dir=tmp_path))
    x, y = np.array([1.2, 1.5]), np.array([-0.5, 0.9])
    np.testing.assert_allclose(s(x=x, y=y)["T"], np.log(np.hypot(x, y)) / np.log(2), atol=1e-6)
    assert s.integral("1") == pytest.approx(3 * PI / 4) and s.integral("on(P.outer): 1") == pytest.approx(PI)
    assert s.integral("on(P.outer): pder(T, n)") == pytest.approx(0.5 * PI / np.log(2), rel=1e-5)
    if more:
        r, phi = (s.model.domains[n] for n in ("r", "phi"))
        assert (r.start, r.end) == pytest.approx((1, 2)) and (phi.start, phi.end) == pytest.approx((-PI / 6, PI / 3))
        assert "part" in s.model.metadata and not s.model.geometries


def test_what_is_no_box_is_refused(tmp_path):
    def read(conditions="on(P): T = 1;", more=POLAR):
        return parse(PART.format(more=more, conditions=conditions), base_dir=tmp_path)

    flat_part(tmp_path, {"a": (0, 0), "b": (1, 0), "c": (1, 1), "d": (0, 1)}, ["s1: a b", "s2: b c", "s3: c d", "s4: d a"])
    with pytest.raises(NotApplicable, match="P.s2.* is no surface on which one of the coordinates r, phi is"):
        read()
    step = {"a": turned(1, 0), "b": turned(3, 0), "c": turned(3, 40), "d": turned(2, 40), "e": turned(2, 80), "f": turned(1, 80)}
    notch = ["s1: a b", "s2: b c circle 3 0 0", "s3: d c", "s4: d e circle 2 0 0", "s5: f e", "s6: a f circle 1 0 0"]
    flat_part(tmp_path, step, notch)
    with pytest.raises(NotApplicable, match="no box in the coordinates"):
        read()
    flat_part(tmp_path, {"a": (1, 0), "b": (-1, 0)}, ["up: a b circle 1 0 0", "down: b a circle 1 0 0"])
    with pytest.raises(NotApplicable, match="P.up is only a part of the surface r = 1"):
        read("on(P.up): T = 1; on(P.down): T = 0;")
    assert len(read().boundary_equations) == 3  # both halves together are the whole rim; the seam adds two
    flat_part(tmp_path, {"a": (3, 0), "b": (1, 0)}, ["up: a b circle 1 2 0", "down: b a circle 1 2 0"])
    with pytest.raises(NotApplicable, match="is no surface"):
        read()
    ends = "domain Real r(start=0, end=2); domain Real phi(start=0, end=2*pi);"
    shifted = read(more=ends + "coordinates (x, y) = (2 + r*cos(phi), r*sin(phi));")
    assert (shifted.domains["r"].start, shifted.domains["r"].end) == pytest.approx((0, 1))


def test_hollow_ball(tmp_path):
    """The solution 2 - 2/r is singular inside the void: out of reach for powers of x, y and z."""
    (tmp_path / "part.step").write_text(
        "ISO-10303-21;DATA;#1=CARTESIAN_POINT('',(0.,0.,0.));#2=AXIS2_PLACEMENT_3D('',#1,$,$);#3=SPHERICAL_SURFACE('',#2,2.);"
        "#4=SPHERICAL_SURFACE('',#2,1.);#5=ADVANCED_FACE('outer',(),#3,.T.);#6=ADVANCED_FACE('inner',(),#4,.T.);"
        "#7=CLOSED_SHELL('',(#5));#8=CLOSED_SHELL('',(#6));#9=ORIENTED_CLOSED_SHELL('',*,#8,.F.);"
        "#10=BREP_WITH_VOIDS('',#7,(#9));ENDSEC;END-ISO-10303-21;"
    )
    text = """model Ball geometry P = transclude("part.step"); {} coordinates (x, y, z) = spherical(r, th, phi); field Real T({});
      equation laplacian(T) = 0; boundary equation on(P.outer): T = 1; on(P.inner): T = 0; end Ball;"""
    s = run(parse(text.format("domain Real r;", "r"), base_dir=tmp_path))
    assert error(s, lambda r: 2 - 2 / r) < 1e-7 and s.integral("on(P.outer): pder(T, n)") == pytest.approx(8 * PI)
    whole = parse(text.format("", "P"), base_dir=tmp_path)
    assert list(whole.domains) == ["r", "th", "phi"] and whole.fields["T"].domain_args == ("r", "th", "phi")


LOBES = {
    "keeps angles": ("r*cos(phi) + 0.19*cos(4*phi)/r^4", "r*sin(phi) - 0.19*sin(4*phi)/r^4"),
    "does not": ("r*cos(phi) + 0.1*cos(4*phi)/r^4", "r*sin(phi) + 0.1*sin(4*phi)/r^4"),
    "hyperbolic": ("cosh(r/2)*cos(phi) + 0.01*cosh(3*r/2)*cos(3*phi)", "sinh(r/2)*sin(phi) + 0.01*sinh(3*r/2)*sin(3*phi)"),
}


def own_map(name: str, inner: str, outer: str) -> str:
    return f"""model Q domain Real r(start=1, end=3); domain Real phi(start=0, end=2*pi); coordinates (x, y) = ({LOBES[name][0]},
    {LOBES[name][1]}); field Real V(r, phi); equation laplacian(V) = 0; boundary equation V(1, phi) = {inner};
    V(3, phi) = {outer}; end Q;"""


@pytest.mark.parametrize("name", LOBES)
def test_operators_of_maps_with_several_angles(name: str) -> None:
    """sin(phi) and sin(4 phi) were taken for unrelated functions, so that no fraction was reduced."""
    system = parse(own_map(name, "0", "1")).metadata["system"]
    x, y = system.place
    found = system.laplacian(sp.exp(x / 3) * sp.sin(y / 2) + x * y**2)
    wanted = sp.exp(x / 3) * sp.sin(y / 2) * (sp.Rational(1, 9) - sp.Rational(1, 4)) + 2 * x
    for place in ((1.0, 0.3), (1.7, 2.9), (3.0, 5.0)):
        here = dict(zip(system.symbols, place))
        assert float(found.subs(here)) == pytest.approx(float(wanted.subs(here)), rel=1e-9)


def test_a_map_that_keeps_angles_leaves_no_factor() -> None:
    """The Laplace equation is that of polar coordinates. It had r^42 in it, so that errors on the inner side did not count:
    not_converged after two minutes, with an estimated error of 1e-2."""
    model = parse(own_map("keeps angles", "0", "1"))
    r, phi = model.metadata["system"].symbols
    v = model.fields["V"].symbol_or_func(r, phi)
    polar = r**2 * v.diff(r, 2) + r * v.diff(r) + v.diff(phi, 2)
    assert sp.simplify(model.equations[0].residual / polar).is_number
    s = solve(model, taylor=TaylorConfig(tol=1e-4, basis={"phi": "fourier"}))
    assert s.status == "converged"
    places = np.array([1.0, 1.2, 2.0, 2.9])
    assert s(r=places, phi=places)["V"] == pytest.approx(np.log(places) / np.log(3), abs=1e-4)
    assert s.integral("at(r=3): pder(V, n)") == pytest.approx(2 * np.pi / np.log(3), rel=1e-3)
    assert s.integral("at(r=1): pder(V, n)") == pytest.approx(-2 * np.pi / np.log(3), rel=1e-3)


def test_a_map_that_bends_angles() -> None:
    x, y = LOBES["does not"]
    at = [tuple(e.replace("r^4", f"{r}^4").replace("r*", f"{r}*") for e in (x, y)) for r in (1, 3)]
    model = parse(own_map("does not", *(f"({a})*({b}) + {a}" for a, b in at)))
    s = solve(model, taylor=TaylorConfig(tol=1e-3, basis={"phi": "fourier"}))
    r, phi = np.array([1.0, 1.3, 2.2, 3.0]), np.array([0.1, 2.0, 4.0, 6.0])
    u = [r * np.cos(phi) + 0.1 * np.cos(4 * phi) / r**4, r * np.sin(phi) + 0.1 * np.sin(4 * phi) / r**4]
    assert s.status == "converged"
    assert s(r=r, phi=phi)["V"] == pytest.approx(u[0] * u[1] + u[0], abs=1e-3 * 6)


def conditions_of(model) -> list[tuple]:
    return sorted((sp.srepr(sp.expand((e.lhs - e.rhs).doit())), str(e.manifold_ref)) for e in model.boundary_equations)


@pytest.mark.parametrize(
    "conditions",
    [
        "at(r=1): T := x;",
        "at(r=1): pder(T, n) := y;",
        "at(r=1): pder(T, r) := x*y;",
    ],
)
def test_given_conditions_of_a_disk_with_assignments(conditions):
    """`:=` says the same as `=` about values, normal slopes and slopes along r."""
    with_equals = disk("laplacian(T) = 0;", conditions.replace(":=", "="))
    text = DISK.format(equation="laplacian(T) = 0;", conditions=conditions, more="", r0=0)
    assert "boundary equation" in text
    model = parse(text.replace("boundary equation", "boundary algorithm"))
    assert conditions_of(model) == conditions_of(with_equals) != []


def test_known_values_are_evaluated_before_common_factors_are_removed():
    s, (r, phi) = system_of("polar"), sp.symbols("a b", real=True)
    u = sp.Function("u")(r, phi)
    residual = cleared(u - sp.Subs(r * sp.cos(phi), r, 1), s)
    assert not residual.has(sp.Subs) and sp.simplify(residual - (u - sp.cos(phi))) == 0


def test_given_conditions_on_the_faces_of_a_part_in_other_coordinates(tmp_path):
    flat_part(tmp_path, SECTOR, SIDES)
    conditions = "on(P.inner): T := 0; on(P.outer): T := 1; on(P.low): pder(T, n) := 0; on(P.high): nder(T) := 0;"
    text = PART.format(more=POLAR, conditions=conditions)
    assert "boundary equation" in text
    model = parse(text.replace("boundary equation", "boundary algorithm"), base_dir=tmp_path)
    assert conditions_of(model) == conditions_of(parse(text.replace(":=", "="), base_dir=tmp_path))
    x, y = np.array([1.2, 1.5]), np.array([-0.5, 0.9])
    np.testing.assert_allclose(run(model)(x=x, y=y)["T"], np.log(np.hypot(x, y)) / np.log(2), atol=1e-6)


def test_the_last_value_of_a_face_counts_in_other_coordinates(tmp_path):
    flat_part(tmp_path, SECTOR, SIDES)
    text = PART.format(more=POLAR, conditions="on(P.inner): T := 0; {}on(P.outer): T := 1;")
    text = text.replace("boundary equation", "boundary algorithm")
    once = parse(text.replace("{}", ""), base_dir=tmp_path)
    twice = parse(text.replace("{}", "on(P.outer): T := 7; "), base_dir=tmp_path)
    assert conditions_of(once) == conditions_of(twice) and len(once.boundary_equations) == 2
