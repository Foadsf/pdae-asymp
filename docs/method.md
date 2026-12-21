# Method

## One polynomial per unknown

Every unknown is written as a Taylor polynomial about the centre of the domain, in coordinates scaled so that the domain has size one:

```text
u(x, y, t) = sum over i + j + k <= N of a[i,j,k] * X^i * Y^j * T^k
```

There is no mesh, no grid, no element and no time step. The unknowns are the numbers `a[i,j,k]`.

## The equations relate the coefficients

Inserting the polynomials into a differential equation and comparing equal powers gives algebraic relations between the coefficients. For `u_tt = u_xx` they are

```text
a[i,k+2] = (i+2)(i+1) / ((k+2)(k+1)) * a[i+2,k]
```

These relations are solved first. What remains is `a = a0 + Z q`: all polynomials that satisfy the equations, described by a few free numbers `q`. The boundary conditions are not involved yet, so this step is the same for every shape and every boundary value.

With constant coefficients and polynomial sources, every power is compared and the polynomial satisfies the equation identically. Otherwise the powers up to `N` minus the order of the equation are matched exactly and the higher ones as well as possible.

Nonlinear equations are treated the same way inside Newton's method: products, quotients and elementary functions of truncated power series are again truncated power series (`tps.py`).

## The boundary conditions fix the rest

The numbers `q` minimise the boundary integral of the squared error in the conditions:

```text
minimise  integral over the boundary of (B u - g)^2 ds
```

The integral runs over the exact boundary: the faces of a box, the curves and surfaces of a STEP file, or the surface that a moving boundary sweeps in space and time. It is evaluated with Gauss quadrature; its points are where a boundary formula is evaluated, not unknowns of the solution.

The size of the boundary integral is the error indicator. For the Laplace equation the largest boundary error bounds the error everywhere.

## Holes

A polynomial cannot represent `log(r)` or `1/r` around a hole. For the Laplace and Poisson equations in two dimensions each hole gets a centre with terms `log(r)`, `r^-n cos(n phi)` and `r^-n sin(n phi)`, which also satisfy the equation identically.

## Choice of the degree

The degree grows until two successive results differ by less than `--tol` at 400 points inside the domain and the boundary error is below it too. The larger of both numbers is reported as the estimated error.

## Eigenvalues

With an unknown eigenvalue the relations between the coefficients and the boundary conditions form a matrix polynomial in that eigenvalue. Values that stay the same when the degree changes are reported, together with the change.

## ODEs and DAEs

Without space dependence each unknown is expanded in time. The coefficients follow order by order from small linear systems. Which equation has to be differentiated how often is found with Pryce's structural analysis, so an index-3 mechanism is solved as it is written, and its constraints hold together with their derivatives.

One Taylor series is valid only up to the nearest singularity in the complex plane. The ratio of the last coefficients shows how far that is. Longer intervals are covered by expanding again about a new point (analytic continuation). At an `if`, `abs`, `min` or `max` the switching time is a root of a polynomial and the next expansion starts exactly there.

A structurally singular system, or one with more index than its structure shows, is refused.

## Exact series

`--method series` works in rational arithmetic, also with symbolic parameters, and prints the recurrences. The degree is weighted by the orders of the derivatives: in `u_t = u_xx` a power of `t` counts as two powers of `x`. `auto` tries this first and returns it when it satisfies everything over the whole domain.

## Where plain Taylor polynomials stop

Convergence depends on how far the solution can be continued analytically beyond the domain. Boundary layers, corner singularities, shocks and jumps in the data are therefore out of reach or slow. For linear second-order equations with a small parameter `--method wkb` gives the exponential behaviour, `--method frobenius` handles singular points, and `--perturb` expands in the parameter itself.
