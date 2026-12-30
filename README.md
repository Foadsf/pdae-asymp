# pdae-asymp

Solve systems of partial, ordinary and algebraic differential equations with **one series over the whole domain: Taylor polynomials, or Fourier, Chebyshev and other series if you choose them. No mesh: the unknowns are the coefficients, and the result is a formula.**

You write the equations in an extension of the Modelica language, or in SymPy: with partial derivatives, boundary conditions, and assignments (`:=`) for conditions that are simply given. The answer is a polynomial (or a few of them), or a sum of the functions that you chose, that you can evaluate anywhere, differentiate and integrate exactly. Domains come straight from STEP files, and every radius and position in them can be a parameter. If an exact solution in powers exists, you get it with rational coefficients.

**[Tutorials and documentation](https://foadsf.github.io/pdae-asymp/)** · [Compared with Elmer on all 42 of its tutorials](https://foadsf.github.io/pdae-asymp/elmer/) · [Examples from COMSOL documents](https://foadsf.github.io/pdae-asymp/comsol/)

![A stage that moves on three folded leaf springs, coloured by the stress in the leaves](docs/modules/ROOT/images/readme.webp)

```bash
pip install "pdae-asymp[plot] @ git+https://github.com/Foadsf/pdae-asymp"
```

Or download [one file for Windows, macOS or Linux](https://github.com/Foadsf/pdae-asymp/releases/latest) that runs without Python ([which one](https://foadsf.github.io/pdae-asymp/install/)).

Python 3.10 or newer; depends on NumPy, SciPy and SymPy only. With a C compiler, the engine for large Modelica models is compiled during the installation; without one it runs in Python, much slower. The optional `[plot]` part adds matplotlib.

## Quick start

`boundary_layer.pmo`:

```modelica
model BoundaryLayer
  parameter Real eps = 0.05;
  domain Real x(start=0, end=1);
  field Real u(x);
equation
  eps * pder(u, x, 2) + pder(u, x) = 0;
boundary algorithm
  u(0) := 0;
  u(1) := 1;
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

Models that depend on time only can also use the Modelica Standard Library, if you have it, and may be stiff or large. A second engine computes them, with Taylor series step by step:

```bash
python -m pdae_asymp Modelica.Blocks.Examples.PID_Controller --show "inertia1.*"
```

Of the library's 534 models with a stop time, 528 run to their end, though their results are not compared with another tool yet. [What it supports, and times beside OpenModelica](https://foadsf.github.io/pdae-asymp/reference/modelica/).

Components with `connect`, inheritance, functions, algorithms, array equations and `when` clauses are supported too: see `examples/circuit.mo`, `examples/bouncing_ball.mo`, `examples/causal_conditions.pmo` and the [language reference](https://foadsf.github.io/pdae-asymp/reference/language/).

## How it works

1. Every unknown is a polynomial with undetermined coefficients, `u = sum a[i,j] x^i y^j`. For any coordinate you can name other functions than powers, see [Choose a series](#choose-a-series).
2. The differential equations, compared power by power, become relations between the coefficients. Solving them leaves the family of polynomials that satisfy the equations. This family does not depend on the boundary conditions, and for equations such as the heat or wave equation it satisfies them identically. For others, the mean square of what remains is minimised too. Nonlinear equations give nonlinear relations, solved by Newton's method.
3. The remaining coefficients minimise the integral of (boundary condition)² over the exact boundary, whether that is the edge of a box, a CAD curve or a surface that moves in time.

Holes, corners and jumps in the data get extra functions that no polynomial can replace (logarithms, fractional powers, error functions); parts of different materials get one polynomial each; and where an energy exists and helps, the program minimises that instead of the boundary error.

The degree grows until the requested tolerance is met. ODEs and DAEs are solved order by order (Pryce's method), directly at any index; long intervals, also of PDEs in boxes, are covered by successive expansions. [What exactly is divided or sampled](https://foadsf.github.io/pdae-asymp/reference/method/) is listed on the site.

## What it solves

| Problem | Example | Result |
|---|---|---|
| Laplace on a quarter annulus from a STEP file | `annulus.pmo` | 74 coefficients set by the boundary, exact to rounding |
| Steady Navier-Stokes (Kovasznay flow) | `kovasznay.pmo --degree 25` | true error 1e-14 |
| Heated L-shaped plate, with its inward corner | [Elmer page](https://foadsf.github.io/pdae-asymp/elmer/) | estimated error 7e-8 |
| Copper wire with alternating current, in air | [Elmer page](https://foadsf.github.io/pdae-asymp/elmer/) | true error below 1e-9 |
| Vibration modes of a STEP disk | `drum.pmo` | six eigenvalues to 3e-7 |
| Boundary layer of 1/100 of the domain | `boundary_layer.pmo -p eps=0.01` | degree 50, true error 9e-12; 2e-15 at degree 75 |
| Heat conduction on a part that changes size | `breathing_disk.pmo` | one polynomial in x, y and t |
| Pendulum as an index-3 DAE | `pendulum.mo` | 29 expansions, true error below 1e-9 |
| Bouncing ball with events | `bouncing_ball.mo` | position after each bounce to 1e-12 |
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

## Choose a series

Powers are not always the best functions. You can name others for a coordinate, an unknown or the whole model, on the command line, in the model with `annotation(__pdae(series(t = "Fourier")))`, or in Python with `TaylorConfig(basis={"t": "fourier"})`. The program never chooses by itself: without a choice it uses powers.

```bash
pdae-asymp long_string.pmo --basis x=sine,t=exponential        # a string over 100 periods: 16 coefficients, true error 8e-13
pdae-asymp boundary_layer.pmo -p eps=5e-5 --basis x=chebyshev # a layer of 1/20,000 of the domain
pdae-asymp shaken_pool.pmo --basis plane-waves                 # short waves on a STEP part
```

| Series | For |
|---|---|
| `taylor` (powers) | smooth solutions of any kind; the default |
| `chebyshev` | thin layers, steep fronts, many waves, in boxes |
| `fourier`, `sine`, `cosine`, `sine-cosine`, `cosine-sine` | what repeats, or has zero values or slopes at its ends; `+powers` adds a few powers for ends that do not fit |
| `exponential` | ringing and cooling over long times, for linear equations without sources |
| `plane-waves` | the Helmholtz equation with one wave number |

A series that does not fit is worse than powers: a Fourier series for something that is not periodic does not converge, and the program says so. [The tutorial](https://foadsf.github.io/pdae-asymp/tutorials/choose-series/) compares them on 13 problems, failures included.

## Choose coordinates

One line gives a model other coordinates than x, y, z: polar, cylindrical, spherical, elliptic, parabolic, bipolar, toroidal or your own map. Operators, normals and integrals follow from it.

```modelica
domain Real r(start = 1, end = 2);
domain Real phi(end = 2*pi);
coordinates (x, y) = polar(r, phi);
field Real T(r, phi);
equation
  laplacian(T) = 0;
```

It helps most when a coordinate drops out by symmetry, or when a map removes a corner. For a part that is merely round, x and y on the STEP file are as good. [The tutorial](https://foadsf.github.io/pdae-asymp/tutorials/choose-coordinates/) compares both ways on nine problems.

## How far to trust the numbers

* The reported error is the largest difference from the true solution anywhere in the domain, edges and corners included, divided by the largest value of the unknown. It is projected from the changes between degrees and from the errors that remain in the equations and conditions. It is an estimate, not a proven bound; [how it compares with true errors](https://foadsf.github.io/pdae-asymp/reference/limits/#what-the-error-estimate-means) is measured on problems with known solutions. Slopes, fluxes and stresses are less accurate than the unknowns and have [an estimate of their own](https://foadsf.github.io/pdae-asymp/tutorials/python/#errors-of-fluxes-and-stresses).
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
sol.integral("on(Omega.inner): pder(u, n)")   # total flux through an edge
sol.error_of(lambda s: s.integral("on(Omega.inner): pder(u, n)"))   # and its own estimated error
sol.extremes("u")                           # smallest and largest value, with places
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

A global series is excellent for smooth (analytic) solutions and poor for others. The program reports this instead of guessing:

* Boundary layers thinner than about 1/10,000 of the domain, or 1/20,000 with `--basis x=chebyshev` (in 2D and 3D much earlier). Use `-m wkb`, `--perturb`, or another tool. Stiff systems whose rates differ by more than about 10,000 need `--engine time`, which knows no fields and gives no error estimate.
* Corners in two dimensions: supported for potentials, heat conduction, waves, plane elasticity, thin plates and incompressible flow. Abrupt changes of material: one part per material, for potentials, heat conduction and waves. Transport and variable coefficients work on STEP parts, not in boxes. In 3D there are exact functions for straight edges in potentials and heat conduction with constant conductivity; elastic bodies, waves and round edges are slow (1e-2 to 1e-3). 3D bodies with inward edges are refused as one part and have to be cut into several.
* Contradicting start and boundary values: exact treatment for linear diffusion in one coordinate, slow or useless otherwise.
* Holes: exact functions for potentials, heat conduction, plane elasticity, thin plates and slow flow in two dimensions; eigenvalue problems on parts with holes are refused.
* Shocks, turbulence, contact, free surfaces and radiation between surfaces are out of reach.
* Strongly nonlinear PDEs: Newton's method may not converge from a poor `start` value.
* 3D STEP bodies must be intersections of planar, cylindrical, conical and spherical faces. Re-entrant shapes are refused when the file contains the face boundaries.
* Series other than powers: not on STEP parts, except `plane-waves`, and not in models with `when`.
* Other coordinates than x, y, z: not for moving parts or models with several STEP parts.
* Integro-differential and stochastic equations. In models with fields also delays, `when` and the Modelica Standard Library. Unbounded domains need a coordinate such as `1/r`.

## Documentation

The [site](https://foadsf.github.io/pdae-asymp/) has 38 tutorials, comparisons with Elmer and COMSOL examples and [three more collections](https://foadsf.github.io/pdae-asymp/collections/), and the [language](https://foadsf.github.io/pdae-asymp/reference/language/), [Modelica](https://foadsf.github.io/pdae-asymp/reference/modelica/), [command-line](https://foadsf.github.io/pdae-asymp/reference/command-line/) and [method](https://foadsf.github.io/pdae-asymp/reference/method/) references. Its source is in `docs/`; the scripts in `docs/tools/` solve the models and draw every figure.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest -n auto
```

MIT licensed, see [LICENSE](LICENSE).
