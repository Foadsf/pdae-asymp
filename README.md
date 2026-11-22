# pdae-asymp

`pdae-asymp` is an open-source (MIT-licensed) Python CLI and library that parses systems of algebraic, ordinary, and partial differential equations in a declarative PDE-Modelica extension (`.pmo` / `.mo`) — including native parametric STEP (ISO 10303-21 + ISO 10303-108) geometry transclusion — and solves them using multivariate asymptotic power-series expansions.

## Installation

```bash
pip install -e .
```

## Quick Start

Solve a 1D wave PDE with general-term recurrence extraction and residual verification:

```bash
pdae-asymp examples/wave_1d.pmo --show-recurrence --verify
```

Solve a nonlinear inviscid Burgers' equation symbolically:

```bash
pdae-asymp examples/burgers_nonlinear.pmo --verify --eval x=0.5,t=0.2
```

Solve a 2D Laplace problem on a transcluded parametric STEP disk and override its radius from the CLI:

```bash
pdae-asymp examples/laplace_disk.pmo --inspect-step
pdae-asymp examples/laplace_disk.pmo --step-param R=0.75 --verify
```

Solve a 3D steady heat conduction problem on a transcluded parametric STEP cylinder with Neumann and Dirichlet faces:

```bash
pdae-asymp examples/heat_cylinder.pmo --verify
pdae-asymp examples/heat_cylinder.pmo --step-param L=4.0 --verify
```

## PDE-Modelica Language Summary

- `model <Name> ... end <Name>;` — Model block.
- `parameter Real k = 1.0;` — Scalar constants/parameters.
- `domain Real x(start=0, end=1, center=0, order=4);` — Independent coordinates with optional bounds, expansion `center`, and truncation `order`.
- `domain geometry Omega = transclude("file.step", coords=(x, y, z), params=(R=1.0), order=3);` — Native parametric STEP domain transclusion.
- `field Real u(x, t);` or `field Real u(Omega, t);` or `Real z;` — Unknown fields and scalar algebraic variables.
- `equation` / `boundary equation` / `initial equation` — Supports `pder(u, x)`, `pder(u, x, 2)`, `pder(u, x, t)`, `der(u)`, `pder(u, n)` / `nder(u)`, `at(t=0): ...;`, and `on(Omega.<selector>): ...;`.

## License

MIT — see [LICENSE](LICENSE).
