# Changelog

## Unreleased

### Added

* Exact functions for straight edges of bodies in 3D along which the slope is infinite, and for the points in which such edges meet: inward edges, edges between a given value and a given flux, and edges of materials with different conductivity. They exist for equations `a*(u_xx + u_yy + u_zz) = f` with a constant `a`. The current of a plate in a bath now reaches its tolerance of 1 %; its estimated error was 17 % before. The estimate for four joined cubes fell from 2e-2 to 3e-6, and for a perforated capacitor plate, now cut into nine boxes, from 0.13 to 3e-5. These three calculations take up to ten times as long as before.
* The error benchmark has five problems with such edges.

### Changed

* All examples, tutorials and pages now give boundary and initial conditions with `:=`, under `boundary algorithm` and `initial algorithm`. `=` is left for differential equations and for conditions that relate unknowns to each other. The language still accepts `=` for given conditions.
* The integral of a flux over a flat face uses points that crowd towards the edges, if the slope is infinite along an edge of the body.

### Fixed

* `:=` now also works in coordinates other than Cartesian ones, for slopes along the normal at the ends of a box, `at(r = 1): pder(T, n) := 0`, and on the faces of STEP parts that are solved in such coordinates. Before, only `=` did.
* Next to an edge in 3D along which the slope is infinite, polynomials converge so slowly that two results could agree better with each other than with the solution. The reported error now takes the known rate into account.

## 0.2.1

### Changed

* In a box, a source or load that is no polynomial is replaced by the polynomial that is closest to it over the whole box, and no longer by its Taylor series about the centre. Loads with a pole near the box, narrow humps and moving pulses now converge with powers, in systems of equations and in time too. A pulse `exp(-40*(x - 0.2 - 0.5*t)^2)` with its source, for which powers gave no result, comes out with an error of 1e-6.
* In a chain of polynomials, a stretch of time on which Newton's method takes more than 12 steps is made shorter. The 20 long-time problems of the error benchmark now take 593 instead of 941 seconds together.
* The standalone programs no longer contain the rules of all time zones and the parts of matplotlib's data that they never use. They unpack themselves at every start, so fewer files make the start shorter.
* The start program of the standalone programs for Linux has a different address in memory in every run, and its tables of addresses are read-only. The compiled kernel is built with stack protection on Linux and macOS.

### Fixed

* The compiled kernel for models of time only checks every request for memory. If there is not enough, Python gets a `MemoryError` and the command line a message; before, the program could crash.
* A plate whose load has a pole near its edge was reported with an error of 1.8e-3 and was off by 2.1e-3.
* A source too narrow for the degree was not noticed, because all low degrees miss it and agree with each other. The error was reported up to 10 times too small, also by the energy method. What is missing of the source now counts in the estimate, and the search for a degree goes on until the source is seen.
* Unknowns that depend on some of the coordinates only were compared as if they depended on the first ones, when the program looked for a scaling that leaves the equations unchanged.

## 0.2.0

### Added

* Standalone programs, one file each, for Windows, macOS and Linux on x86-64 and ARM64 processors. They need no Python.
* Series other than powers for the coordinates, unknowns or models that you name: Fourier, sine, cosine and quarter waves (also with a few powers added), Chebyshev polynomials, exponentials in time, and plane waves for the Helmholtz equation. `--basis t=fourier`, `annotation(__pdae(series(t = "Fourier")))` or `TaylorConfig(basis={"t": "fourier"})`. Their number can be fixed, `fourier(terms=12)`. Nothing is chosen automatically: without a choice the program uses powers as before, and the report says who chose each series. A comparison on 13 problems is in `docs/tools/series_cases.py`.
* Coordinate systems: `coordinates (x, y) = polar(r, phi);`, also cylindrical, spherical, elliptic, parabolic, bipolar, toroidal and your own map, with `grad`, `div`, `curl`, `laplacian`, normals and true lengths, areas and volumes in integrals. Coordinates on which nothing depends may be left out. STEP parts whose faces are coordinate surfaces can be solved in these coordinates.
* Assignments with `:=`: `algorithm`, `boundary algorithm` and `initial algorithm` sections, and between equations. On a STEP part a later assignment replaces an earlier one on the faces that both name.
* Functions, also with loops, recursion, arrays and several outputs. Calls are replaced by exact expressions.
* Classes and components: `extends`, modifiers, `connect` with `flow` variables, arrays of components, packages, `inner`/`outer`, short classes and types. `--model` chooses one of several models in a file. Components may contain partial differential equations.
* Fields that are declared with their value, `field Real q(x, y) = -k*pder(T, x);`, are names for expressions and no unknowns. Large deformations can thus be written with a stress `P` in a few lines.
* Large deformations in 3D: for equations with an energy that is not quadratic, Newton's method finds the stationary state on parts from STEP files.
* Events in models that depend on time only: `when`/`elsewhen`, `reinit`, `pre`, `sample`, discrete and `Boolean` variables.
* An engine for Modelica models that depend on time only, `--engine time` or `simulate(...)` in Python: packages, `redeclare`, records, overloaded operators, stream connectors, clocks, state machines and the Modelica Standard Library, with implicit steps for stiff models. `--library`, `--start`, `--stop` and `--show` belong to it. `--vary` or `study(...)` runs a model for many values of its parameters, also in several processes; `--check` compares units; `--foreign-code` allows external functions in C. It is chosen automatically for classes of a library and for files that the language for fields cannot read. `benchmarks/scoreboard.md` lists what is supported, with compliance tests and times beside OpenModelica.
* Array equations, matrix products, slices, and `sum`, `transpose`, `cross` and others.
* Any radius or position in a STEP file can be changed by its place, `params=(#20.radius = R)`; the corners of the part follow.
* Corners: fractional powers and logarithms for the Laplace, Poisson and Helmholtz equations, complex powers for clamped and supported plates, for plane elasticity and for flow along walls (Stokes and Navier-Stokes in stream-function form). On STEP parts and on boxes; on STEP parts also for second-order equations with first derivatives and variable coefficients, and around holes.
* Several parts in one model, each with its own polynomial and material, joined by conditions such as `on(A.face): T1 = T2`. A piece of a face can be named if its outline is in the STEP file. The energy also serves for waves that leave through the boundary, and for loads that follow any function of an unknown found before.
* Ritz's method, chosen automatically when the equations have an energy and the boundary fit improves slowly or takes long, as for slender beams; also for eigenvalues.
* Ritz's method also for equations of fourth order, such as plates and leaf springs in bending: on boxes and on drawn parts in two coordinates, also in several parts, with clamped, supported and free edges, elastic coupling between several unknowns, forces in corners, and for frequencies. A corner between two free edges carries no force unless the model gives one. In a box with values on all faces, the energy method no longer gives up at the lowest degree, where no polynomial fits.
* Start values that jump or contradict the boundary values (linear diffusion in one coordinate, also with variable coefficients, and in a flow that is at rest at the wall, as where a pipe begins to be cooled).
* Conditions with integrals, `on(Wire.skin): integral(pder(V, n)) = Q;`, also with a chosen series.
* `--method taylor` starts from an axis, where the equation needs one condition less.
* `pder(x, n)`, `pder(y, n)` and `pder(z, n)` in `on(...)` are the components of the outward normal.
* Python: `Solution.evaluate("pder(u, x)", x=..., y=...)` for values of expressions, and `TaylorConfig(progress=...)` to follow and to end a run (`Progress`, `Cancelled`).
* `--integral` and `--range`, `Solution.integral` and `Solution.extremes`: fluxes, forces, energies and extreme values.
* PDEs over long times: a chain of polynomials follows the solution when one is not enough. Integrals and extreme values work for chains too, and for ODEs and DAEs.
* Fields that each have their own coordinate, such as the layers of a wall as components, are solved in one shared coordinate. The number of layers no longer raises the number of dimensions.
* `--plot` and the table of values show every unknown over its own coordinates. On STEP parts the picture ends exactly on the outline, also for moving parts and for the cut through a body.
* No boundary condition is demanded where the highest derivative drops out: on axes, at poles, and infinitely far away in a coordinate such as `1/r`.
* Coordinates other than time can play its part, also if only an unknown on a part of the coordinates changes along them, as in a packed bed.
* The syntax for PDEs of OpenModelica (`DomainLineSegment1D`, `indomain`).
* Comparisons with all 42 tutorials of Elmer and with the examples of a collection of COMSOL documents (`docs/tools/elmer_cases.py`, `docs/tools/comsol_cases.py`), and with three more collections: ElmerStudio, documents about series, documents about Elmer (`docs/tools/replicate.py`).
* Taylor polynomials over the whole domain for linear and nonlinear PDEs in any number of variables: coefficient recurrences from the equations, boundary conditions by the least boundary integral, automatic degree and an error estimate. On boxes and on STEP geometries, including parts that move or change size in time.
* Functions about the common centre of hollow arcs, as in a quarter of a ring, which then needs a much lower degree.
* Exact functions for parts with holes: Laplace and Poisson equations, also for long holes, plane elasticity, thin plates and slow flow.
* Conical faces of STEP bodies.
* Linear and quadratic eigenvalue problems (`eigenvalue Real k;`).
* ODEs and DAEs of any structural index by Taylor series, solved order by order without index reduction, with automatic re-expansion and exact switching of `if` branches.
* `--method auto|polynomial|series|taylor|frobenius|wkb|exact`, `--perturb`, `--check`, `--compare`, `--plot`, `-p/--param`, repeated `--eval`, and exit codes that distinguish invalid input, ill-posed models and missed tolerances.
* Ordinary Modelica models: implicit `time`, `start`/`fixed`, binding equations, arrays, `for` loops, `if` expressions, SI types, `annotation(experiment(...))`.
* Python: `solve`, `Solution`, `model_from_sympy`, `integrate`, and `AsymptoticPdeSolve(eqns, fs, vars, D)` for SymPy equations.
* `Solution.error_of` estimates the error of whatever is computed from a solution, such as a flux or a stress, which are less accurate than the unknowns. `--integral` and `--range` print it, and the tables of recalculated cases show it for every number.
* `benchmarks/estimates.py` compares reported with true errors on problems with known solutions; its results are in the reference under "What the error estimate means".
* Tutorial: natural convection through a slot in a wall, in elliptic coordinates, with the heat that is conducted and the heat that the air carries (`slot_convection.pmo`).

### Changed

* **The estimated error is larger than before, and closer to what it claims to be**: the largest difference from the true solution, edges and corners included, divided by the largest value of the unknown. Before, it was the last change between two degrees at points inside the domain, which was too small at corners, layers and fronts, in the worst of 498 tested runs by a factor of a million. Now the changes of all degrees tell what further degrees would still add; the errors that remain in the equations and conditions count with what they can do to the solution; and a later degree that disagrees raises the error of an earlier one. Some runs therefore need a higher degree for the same `--tol`, or no longer reach it.
* A fixed degree or number of terms is always the one that is returned, also if a lower one looked better.
* Eigenvalue problems in two and three coordinates go on to higher degrees while time is left.
* The degree is raised as long as the results still change less from step to step. Before, one estimate that was small by chance could end a run early.
* Eigenvalues are printed with `(error ...)` in the place of `(change ...)`; in JSON `eigenvalue_changes` is now `eigenvalue_errors`.
* The components of a vector, such as a displacement, are compared with one largest value in the error estimate, and so are unknowns that continue each other in several parts. Before, a component that is nearly zero kept a good result from counting as converged.
* The energy of joined parts needs about a tenth of the memory, so that higher degrees are possible.
* `*` between two arrays in a declaration is the matrix or scalar product, as in Modelica. Use `.*` for products of single elements.
* Unknowns that only repeat another one (`a = b`, `v = R*i`) are removed before ODEs and DAEs are solved.
* **The default method is `auto`.** Use `--method series` for the behaviour of 0.1.0.
* Series use a weighted degree when time and space derivatives differ in order (`--truncation total` restores the old one), so parabolic problems are no longer reported as underdetermined.
* Polynomial series are computed with sparse exact arithmetic, about ten times faster at order 14.
* All branches of small polynomial systems are reported.
* Unknown STEP parameters, attributes and duplicate names are errors instead of being ignored.

### Fixed

* Two coupled unknowns in time, of which one is found first and drives the other, stopped with `ValueError: NumPy boolean array indexing assignment`. The first one has fewer powers than was assumed, because a power of the time counts twice in heat equations.
* A chain of polynomials in time could be called converged although its values were useless: its errors were compared with the size of a first attempt that had failed. They are now compared with the largest values of the chain itself.
* The error of a condition was compared with the largest of all unknowns. A large one, such as a temperature, hid what was wrong with a small one.
* A flow that meets a cold wall could end with a useless result on some processors, for instance with NumPy 2.6. The error estimate of a stretch of time was multiplied by a ratio of two rounding errors, and the first stretch was halved for a small excess, which made the next one harder.
* The two chains in time whose difference is the error estimate shared errors where rounding leaves some coefficients open, or where the series of a source converges slowly.
* Own coordinates with several angles, such as `cos(phi)` and `cos(4*phi)`: common factors of the equations were not found. They stayed in them as high powers of the radius, which took minutes, and errors on the inner side hardly counted.
* The energy method did not check whether its polynomials can follow the values that are given on a face.
* A solution whose values are all below 1e-13 in its unit was taken for an exact series, whatever its error.
* ODEs and DAEs whose unknowns differ a lot in size could be refused for a wrong reason, because start values were compared with the largest unknown.
* A number too large for the exponential function during Newton's method ended the run with an error of Python.
* Two plates that share an edge: the first one was computed alone, although it had only one condition of its own there and a plate needs two. It then stayed flat, and the result never converged.
* Plates with a corner that is not held could be called converged although all fits agreed on a wrong deflection: no condition said that no force acts in that corner. Such results are now compared with the smallest energy.
* The energy method took rounding errors on curved edges for conditions on the values at degrees above about 16, which bent the solution near the ends of such an edge.
* Integrals over an edge that ends in a point where the slope is infinite, such as the current of a disc electrode, were wrong by several percent at high degrees, because one point was closer to that end than rounding allows.
* Integrals over parts with corners between a straight and a curved edge left out a sliver, about 1e-8 of the area.
* In models of time only, known functions such as `exp(-time)` lost their last terms in steps longer than one time unit, the same in every run, so that the error estimate did not show it.
* The search for an exact series took longer than the solution itself if a coefficient has hundreds of terms, or if the coefficients of the series are long fractions with powers of pi.
* Eigenvalues of equations of higher order, as for beams, lost up to five digits when the matrices were taken apart.
* A singular value decomposition that did not converge ended the run.
* STEP parts with a face whose plane is described by a point far away from the part could not be solved.
* The energy method compared its solutions at points inside the domain only and gave too small an error estimate where heat, sound or a force enters through a small piece of a face.
* The energy method used too few points along whole circles, so means over discs and parts with round holes were wrong. Modes of discs with a variable density came out wrong at high degrees; the error check refused them.
* `--range` and `extremes` on an edge of a 2D STEP part, or on a flat face of a 3D part whose edges are in the file, stopped before the ends of the edge, where the largest stress often is.
* Nonlinear equations on several parts needed several times more memory and time than necessary.
* Faces of long 3D bodies were too large by up to 4e-5 of their size, and strips next to an arc got too few points for high powers.
* In 3D parts that fill little of their bounding box, the energy lost half of its digits.
* A temperature that loads an elastic body made up of parts was solved together with the displacements, and not at all if the load was nonlinear.
* Loads in the interior of parts were cut off at twice the degree of the polynomials.
* The energy method cut off loads in boxes at the degree of the polynomials. For a load with a pole near the box, what was left could be several times as large as the load itself, and results no longer improved with the degree.
* The time limit was looked at between two degrees only, so a long step could not be ended.
* On slow computers the boundary fits could use up the time before Ritz's method was tried.
* High degrees in one coordinate lost their digits; they are now computed with Legendre polynomials.
* Integrals over round 3D bodies are exact, and large whole numbers in exact expressions and in coordinate maps no longer stop the evaluation.
* A sum or product of several hundred terms in one line ended in Python's `RecursionError`. Its length no longer matters.
* Exponentials, sines and cosines in Taylor series of a degree above 170 stopped with an overflow.
* `--plot` stopped with an error for vibration modes.
* The result `unique` was reported for nonlinear problems with several solutions, and `start=` was ignored when an exact series existed.
* Changed dimensions that make the outline of a flat part cross itself or turn inside out are refused.
* Heat flows and similar definitions may stand among the boundary conditions.
* Extreme values name only the coordinates on which the expression depends.
* Outward normals of thin slots could point inwards.
* A gap in a list of eigenvalues was not always reported at coarse tolerances.
* Nonlinear problems with several solutions could take the wrong one if the degree was not prescribed: a very low degree slipped from the start values to another solution, such as a fluid at rest, and all higher degrees stayed there.
* Linear problems in several flat parts with coefficients that vary, such as a coil with an iron core around its axis, gave wrong values inside a part that is much stiffer or softer than the others, however high the degree. A factor that all terms of an equation share, such as `r^2`, no longer hides errors near the axis.
* Chebyshev polynomials for a narrow wave that moves: the stretches of time were too long for it, and the last coefficients did not show that. The matrices for such waves are also built two to four times as fast.
* Results that depended on the rounding of the processor: frequencies of beams lost digits at high degrees, a list of eigenvalues could miss a mode that the energy had found, and Newton's method could fail although it had reached the rounding errors.
* Nonlinear problems at high degrees lost their digits in products of unknowns, and nonlinear conditions at corners between two parts gave results that changed by 1e-3 with the number of processor threads.
* Given start values of ODEs and DAEs could change by up to 3e-13 when the derivatives at the start are very large; they are now kept exactly.
* The error estimate of ODEs and DAEs could be exactly 0 at fine tolerances, because a run was compared with itself.
* In nonlinear equations with large coefficients of the series, the differential equation had far too little weight against the boundary conditions, and Newton's method did not settle.
* Boundary conditions with derivatives had too little weight in boxes with very different sides.
* Quotients and elementary functions of the unknowns need far fewer products of series.
* The energy method refused many one-dimensional eigenvalue problems at higher degrees.
* **Security:** formulas in STEP files and on the command line were evaluated as Python code.
* `@param`/`@bind` formulas in STEP files were cut at the first `*`.
* Trimmed arcs were treated as full circles, and bounding boxes of curved parts were too small.
* Non-convex 2D outlines and outlines with holes were classified wrongly; edge normals could point inwards.
* STEP files are read closer to ISO 10303-21 and -42: angle units, inner shells of hollow bodies, splines with several knot spans and splines trimmed by their edge, surface and trimmed curves, Bézier and uniform splines, string escapes and Latin-1 files. Construction geometry no longer becomes part of the boundary. Assemblies with placed components and 3D bodies with re-entrant edges are refused.
* A truncated series could be reported as a unique solution without any hint that it is invalid over most of the domain.
* Non-ASCII text in strings was garbled. JSON output could contain `Infinity`, which is not valid JSON.
* Nonlinear problems with transcendental terms could run forever in `sympy.solve`.

## 0.1.0

* Power-series solver for PDE-Modelica models with STEP transclusion.
