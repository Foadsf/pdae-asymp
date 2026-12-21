# Language reference

A model is a subset of Modelica plus a few keywords for partial differential equations. Files end in `.mo` or `.pmo`; comments are `//` and `/* */`.

```modelica
model Name "description"
  // declarations
equation
  // equations that hold throughout the domain
boundary equation
  // conditions
initial equation
  // initial conditions
end Name;
```

## Declarations

| Declaration | Meaning |
|---|---|
| `parameter Real k(unit="1/s") = 2*pi "text";` | constant; override with `-p k=3` |
| `domain Real x(start=0, end=1, center=0, order=6);` | coordinate; `center` and `order` only matter for series |
| `field Real u(x, t);` | unknown function; `u(x, t, start=x^2)` gives an initial guess |
| `Real z;` | scalar unknown when domains are declared, otherwise a function of `time` |
| `Real y = 2*z;` | unknown together with its equation |
| `Real T[5](each start=0);` | array; elements are `T[1]` ... `T[5]` |
| `eigenvalue Real lam;` | turns the model into an eigenvalue problem |
| `domain geometry Omega = transclude("part.step", ...);` | domain from a STEP file |

Without any `domain` declaration the model is ordinary Modelica: `time` runs from `StartTime` to `StopTime` of `annotation(experiment(...))`, default 0 to 1. `start` with `fixed=true` is an initial condition. `start` alone is used when the initial equations leave freedom, and as a guess for algebraic unknowns. SI unit types such as `Modelica.Units.SI.Mass` are accepted; units are not checked.

## Expressions

`+ - * / ^`, comparisons, `and or not`, `if c then a elseif d then b else e`, and the functions `sin cos tan asin acos atan atan2 sinh cosh tanh asinh acosh atanh exp log ln log10 sqrt abs sign min max erf erfc gamma besselj bessely besseli besselk`. Constants are `pi` and `e`. The prefixes `Modelica.Math.` and `Modelica.Constants.` are accepted.

## Derivatives

| Form | Meaning |
|---|---|
| `der(u)` | derivative with respect to `t` or `time`, or the only coordinate |
| `pder(u, x)`, `pder(u, x, 2)`, `pder(u, x, 2, y, 2)` | partial derivatives |
| `pder(k * pder(T, x), x)` | derivatives of expressions; `k` is assumed smooth |
| `pder(u, n)` or `nder(u)` | outward normal derivative, only after `on(...)` |

## Conditions

All of these are equivalent ways to fix a coordinate:

```modelica
u(0, t) = 1;
at(x = 0): u = 1;
pder(u, x)(1, t) = -2 * u(1, t);          // Robin condition
at(x = 1): pder(u, x) = -2 * u;
```

* **Periodic**: `u(0) = u(1); pder(u, x)(0) = pder(u, x)(1);`
* **Gauge**: `p(0, 0) = 0;` fixes a constant that the equations leave free, such as the pressure level in incompressible flow or the mean of a pure Neumann problem.
* **Free scalars**: one extra condition per scalar unknown determines it, for example an unknown rate `Real k;` in a boundary value problem.
* **Coupling**: a field of `t` only can appear in the boundary conditions of a PDE and have its own `der` equation.

Each coordinate needs as many conditions as the order of the equations in it, counting both ends. Run `--check` to see how conditions were assigned.

## Which coordinate is time?

The coordinate named `t` or `time`, or the one used in `initial equation`, provided every condition on it sits at its start value. If some condition sits elsewhere, the coordinate is treated like a space coordinate and the problem is solved globally, so two-point problems in `t` work.

## Loops

```modelica
for i in 2:4 loop
  der(T[i]) = G * (T[i-1] - 2*T[i] + T[i+1]);
end for;
```

## STEP geometry

```modelica
domain geometry Omega = transclude("disk_parametric.step", coords=(x, y), params=(R=2));
field Real u(Omega);
equation
  pder(u, x, 2) + pder(u, y, 2) = 0;
boundary equation
  on(Omega.rim): u = x;
```

`coords` with two names uses the edges in the drawing plane, with three names the faces of a body. Select boundary parts by STEP name, by id (`on(Omega.#42)`), or all of them with `on(Omega)`. `--inspect-step` lists what is available.

Supported curves are lines, circles, ellipses and splines (B-spline, Bézier, uniform, rational), also through `SURFACE_CURVE` and `TRIMMED_CURVE`; supported surfaces are planes, cylinders, cones, spheres, tori and splines. A B-spline becomes one patch per knot span; its name or id selects all of them.

Coordinates are the numbers written in the file, in its own length unit; `--inspect-step` prints that unit, so choose material constants to match. Angles given in degrees are converted. Assemblies with placed components are refused: export a single part.

Dimensions can be parameters (ISO 10303-108 entities, or comments in the STEP file) and are overridden with `params=` or `--step-param`:

```text
/* @param R = 2.5 */
/* @bind #20.radius = R */
```

Formulas in STEP files use the expression syntax above and are never executed as code.
