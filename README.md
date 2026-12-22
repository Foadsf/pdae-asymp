# pdae-asymp

Solve systems of partial, ordinary and algebraic differential equations with **multivariate Taylor polynomials. No mesh, no grid, no discretisation.**

You write the equations in a Modelica-like language, or in SymPy. The answer is a polynomial (or a few of them) that you can evaluate anywhere, differentiate and integrate exactly. Domains come straight from STEP files. If an exact solution in powers exists, you get it with rational coefficients.

**[Tutorials and documentation](https://foadsf.github.io/pdae-asymp/)**

![Vibration modes of a guitar-shaped membrane, computed on the outline in its STEP file](docs/modules/ROOT/images/guitar.gif)

```bash
pip install "pdae-asymp[plot] @ git+https://github.com/Foadsf/pdae-asymp"
```

Python 3.10 or newer; depends on NumPy, SciPy and SymPy only. The optional `[plot]` part adds matplotlib.

## Quick start

`boundary_layer.pmo`:

```modelica
model BoundaryLayer
  parameter Real eps = 0.05;
  domain Real x(start=0, end=1);
  field Real u(x);
equation
  eps * pder(u, x, 2) + pder(u, x) = 0;
boundary equation
  u(0) = 0;
  u(1) = 1;
end BoundaryLayer;
```

```bash
pdae-asymp boundary_layer.pmo --eval x=0.05 --plot layer.png
pdae-asymp boundary_layer.pmo -p eps=0.1 --compare "u=(1-exp(-x/eps))/(1-exp(-1/eps))"
```

Ordinary Modelica works as well; `time` is implied:

```modelica
model Pendulum
  Real x(start=1), y(start=0), vx(start=0), vy(start=0), lam;
equation
  der(x) = vx;            der(y) = vy;
  der(vx) = -lam * x;     der(vy) = -lam * y - 9.81;
  x^2 + y^2 = 1;
  annotation(experiment(StopTime=3));
end Pendulum;
```

The index-3 constraint needs no manual reformulation: `pdae-asymp examples/pendulum.mo`.

## How it works

1. Every unknown is a polynomial with undetermined coefficients, `u = sum a[i,j] x^i y^j`.
2. The differential equations, compared power by power, become relations between the coefficients. Solving them leaves the family of polynomials that satisfy the equations. This family does not depend on the boundary conditions, and with constant coefficients it satisfies them identically.
3. The remaining coefficients minimise the integral of (boundary condition)² over the exact boundary, whether that is the edge of a box, a CAD curve or a surface that moves in time.

The degree grows until the requested tolerance is met. ODEs and DAEs are solved order by order (Pryce's method), directly at any index; long intervals are covered by successive expansions.

## What it solves

| Problem | Example | Result |
|---|---|---|
| Laplace on a quarter annulus from a STEP file | `annulus.pmo` | 65 coefficients set by the boundary, true error 1e-8 |
| Steady Navier-Stokes (Kovasznay flow) | `kovasznay.pmo` | degree 25, true error 2e-14 |
| Vibration modes of a STEP disk | `drum.pmo` | six eigenvalues to 3e-7 |
| Boundary layer of 1/100 of the domain | `boundary_layer.pmo -p eps=0.01` | degree 130, true error 6e-16 |
| Heat conduction on a part that changes size | `breathing_disk.pmo` | one polynomial in x, y and t |
| Pendulum as an index-3 DAE | `pendulum.mo` | 29 expansions, true error below 1e-9 |
| Beam frequencies, heat, wave, Burgers, coupled PDE-ODE | `examples/` | |

## Methods

`--method auto` (the default) returns the exact power series if one satisfies every equation over the whole domain, and otherwise Taylor polynomials to the tolerance `--tol`. Choose explicitly with `-m`:

| `-m` | Result | Typical call |
|---|---|---|
| `polynomial` | Taylor polynomials over the whole domain, with an error estimate | `--tol 1e-8`, `--degree 20` |
| `series` | exact multivariate power series about a point, recurrences, Padé approximants | `-n 9 -c 0 --verify --pade 4,4` |
| `taylor` | expansion in time whose coefficients are exact functions of space | `-n 8` |
| `frobenius` | all solutions at an ordinary or regular singular point (also infinity), with logarithms | `-c 0`, `-c inf` |
| `wkb` | exponential asymptotics of second-order linear equations | `-n 3` |
| `exact` | closed form from SymPy, verified by substitution | |

`--perturb eps=2` expands in a small parameter and solves the hierarchy with any method. A singular perturbation is detected and reported rather than expanded wrongly.

```bash
pdae-asymp examples/wave_1d.pmo --show-recurrence
pdae-asymp examples/annulus.pmo --plot annulus.png
pdae-asymp examples/bessel.pmo -m frobenius -c 0
pdae-asymp examples/airy.pmo -m wkb
pdae-asymp examples/weakly_nonlinear.pmo --perturb eps=2 -m series
```

## How far to trust the numbers

* The reported error is the larger of two things: the change between two degrees, and the remaining error in the boundary conditions at points not used for the fit. It is an estimate, not a bound.
* For the Laplace equation the error in the boundary values *is* a bound everywhere, by the maximum principle.
* If the tolerance is not met, the status is `not_converged`, the best polynomial is still returned, and the exit code is 3.
* Contradictory or missing conditions are reported (exit code 2). A solution that is not unique is `underdetermined`.

The tests compare with closed forms or independent reference solutions, not only with the solver's own estimate.

## Python

```python
from pdae_asymp import TaylorConfig, parse_modelica_file, solve

sol = solve(parse_modelica_file("examples/annulus.pmo"), taylor=TaylorConfig(tol=1e-6))
sol(x=[0.0, 1.0], y=[1.5, 1.0])["u"]    # NumPy array
u = sol.polynomials()["u"]              # SymPy expression; u.diff(...) is exact, and see pdae_asymp.integrate
sol.status, sol.estimated_error
```

Straight from SymPy, with the truncation order per variable:

```python
import sympy as sp
from pdae_asymp import AsymptoticPdeSolve

x, t = sp.symbols("x t")
u = sp.Function("u")
eqs = [sp.Eq(u(x, t).diff(x, 2), u(x, t).diff(t, 2)),
       sp.Eq(u(x, 0), x**2 + x),
       sp.Eq(u(x, t).diff(t).subs(t, 0), 2*x + 1)]
AsymptoticPdeSolve(eqs, [u(x, t)], [x, t], (4, 4))   # {u(x, t): t**2 + 2*t*x + t + x**2 + x}
```

`model_from_sympy(eqs, [u(x, t)], [(x, 0, 1), (t, 0, 2)])` builds a model for `solve`.

## Limits

A Taylor polynomial is excellent for smooth (analytic) solutions and poor for others. The program reports this instead of guessing:

* Boundary layers thinner than about 1/200 of the domain, and stiff systems whose rates differ by more than about 10,000. Use `-m wkb`, `--perturb`, or another tool.
* Corners with singular solutions, incompatible initial and boundary data, spline outlines that are only twice differentiable: convergence is slow, typically 1e-2 to 1e-4.
* Holes: supported for the Laplace and Poisson equations in two dimensions, by adding logarithmic and negative powers. Not for other equations, eigenvalue problems or 3D.
* Shocks, and coefficients that jump in space.
* Strongly nonlinear PDEs: Newton's method may not converge from a poor `start` value.
* 3D STEP bodies must be intersections of planar, cylindrical and spherical faces. Re-entrant shapes are refused when the file contains the face boundaries.
* Delay, integro-differential and stochastic equations, `when`, `connect`, `algorithm`, inheritance, unbounded domains.

## Documentation

The [site](https://foadsf.github.io/pdae-asymp/) has eleven tutorials and the [language](https://foadsf.github.io/pdae-asymp/reference/language/), [command-line](https://foadsf.github.io/pdae-asymp/reference/command-line/) and [method](https://foadsf.github.io/pdae-asymp/reference/method/) references. Its source is in `docs/`; `docs/tools/figures.py` solves the models and draws every figure.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest -n auto
```

MIT licensed, see [LICENSE](LICENSE).
