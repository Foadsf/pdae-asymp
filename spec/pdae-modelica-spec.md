# PDE-Modelica Formal Language Specification (Delta over Modelica 3.7)

**Status**: Canonical specification for `pdae-asymp` unified front-end  
**Base standard**: Modelica Language Specification, Version 3.7 (Appendix A.2 Concrete Syntax)  
**Machine-readable grammar**: [`spec/pdae-modelica.ebnf`](pdae-modelica.ebnf) (ISO/IEC 14977 EBNF)

---

## 1. Design Principles

PDE-Modelica is a **strict syntactic and semantic superset of Modelica 3.7** for systems of coupled partial, ordinary, and algebraic differential equations (PDAEs):

1. **Zero new reserved words**: Every Modelica 3.7 program (including the entire Modelica Standard Library 4.1.0 and the Modelica Association Compliance suite) remains valid with unchanged meaning. All PDE-Modelica keywords are **contextual (soft) keywords** resolved strictly by parser lookahead.
2. **Unified class & package system**: Models with spatial domains and fields are ordinary Modelica classes. They inherit (`extends`), compose (`connect`), parameterize (`redeclare`, `replaceable`, `inner`/`outer`), import multi-file packages (`import`, `MODELICAPATH`), call Modelica functions/records, and participate in unit checking.
3. **Explicit acausal vs. causal separation**: Declarative physics (`equation`, `boundary equation`, `initial equation`) uses `=`; ordered causal assignments (`algorithm`, `boundary algorithm`, `initial algorithm`) use `:=`.
4. **Native geometric domains**: Spatial domains may be intervals (`domain Real`), curvilinear coordinate systems (`coordinates`), or parametric STEP CAD manifolds (`domain geometry ... = transclude(...)`), with exact boundary selectors (`at(...)`, `on(...)`).

---

## 2. Lexical Structure & Contextual Keywords

The lexer (`pdae_asymp/modelica/lexer.py`) preserves the exact Modelica 3.7 keyword set (`KEYWORDS`) unchanged. One token punctuation character, `#`, is recognized strictly for STEP entity references (`#42`) inside `on(...)` and `transclude(..., params=(...))` (invalid in ordinary Modelica 3.7 expressions).

| Soft Keyword | Grammar Position | Exact Lookahead Disambiguation Rule | Ordinary Identifier Still Valid? |
|---|---|---|---|
| `boundary` | Section head inside `composition` | `IDENT("boundary")` followed by `equation` or `algorithm` | Yes (`Real boundary = 1;`) |
| `coordinates` | Element head inside `element-list` | `IDENT("coordinates")` followed by `(` | Yes (`Real coordinates[3];`) |
| `domain` | Component prefix in `component-clause` | `IDENT("domain")` followed by a type/prefix and component name (not `=`, `(`, `[`, `;`, `,`, `.`) | Yes (`Real domain = 0;`) |
| `field` | Component prefix in `component-clause` | `IDENT("field")` followed by a type/prefix and component name | Yes (`Real field = 1;`) |
| `eigenvalue` | Component prefix in `component-clause` | `IDENT("eigenvalue")` followed by a type/prefix and component name | Yes (`Real eigenvalue = 1;`) |
| `geometry` | Built-in type name after `domain` | Type specifier in `domain geometry G = transclude(...)` | Yes (`Real geometry;`) |
| `at` | Equation/statement prefix | `IDENT("at")` followed by `(` ... `)` and `:` (or `,` followed by another `at`/`on` and `:`) | Yes (`Real at = 0;`) |
| `on` | Equation/statement prefix | `IDENT("on")` followed by `(` ... `)` and `:` (or `,` followed by another `at`/`on` and `:`) | Yes (`Boolean on = true;`) |
| `indomain` | Trailing clause on an equation | `IDENT("indomain")` after RHS of `=` before description/`;` | Yes (`Boolean indomain;`) |
| `end` | Domain attribute name inside `(...)` | `end` followed by `=` inside a `domain` component modification | Modelica keyword elsewhere |

Standard PDE operators (`pder`, `nder`, `grad`, `div`, `curl`, `laplacian`, `integral`, `transclude`, `extrapolateField`) use standard Modelica function-call syntax and require no special lexical treatment.

---

## 3. Syntactic Delta over Modelica 3.7 Appendix A.2

| Production (Modelica 3.7 A.2) | Extension in `spec/pdae-modelica.ebnf` |
|---|---|
| `composition` | Adds `boundary-section` (`boundary equation ...` and `boundary algorithm ...`). |
| `element` | Adds `coordinates-clause` (`coordinates (x, y [, z]) = map_expr;`). |
| `component-clause` | Adds optional leading `pde-prefix` (`domain`, `field`, `eigenvalue`). |
| `declaration` | Adds `field-domain-and-modification` allowing positional domain arguments mixed with named attributes: `field Real u(x, t, start = x^2);` and `field Real P[2, 2](Rod) = piola(...);`. |
| `element-modification` | Permits `end` as an attribute name inside `domain` modifications: `domain Real x(start = 0, end = 1);`. |
| `equation` | Adds optional leading `place-prefix` (`at(...):`, `on(...):`), optional trailing `indomain-clause`, and inline `:=` assignments within equation sections. |
| `statement` | Adds optional leading `place-prefix` and extends LHS (`assignment-target`) to boundary/point evaluations such as `T(x, 0) := T0;` and `pder(u, x)(0, t) := 0;`. |
| `primary` | Permits chained evaluation calls `pder(u, x)(1, t)` and Modelica 3.7 unit suffixes `5'cm'`. |
| `named-argument` | Permits `params = (step-param-binding, ...)` inside `transclude(...)`, including `#N.attr[idx] = expr`. |

---

## 4. Static Semantics

### 4.1 Domains & Coordinate Systems
- **`domain Real x(start = a, end = b, center = c, order = n)`**: Declares an independent coordinate $x \in [a, b]$ with $a < b$. `center` defaults to $a$ for series and midpoint $(a+b)/2$ for global polynomials; `order` applies to `--method series`.
- **`domain geometry G = transclude(path, coords = (c1, c2 [, c3]), params = (...))`** (or shorthand `geometry G = transclude(...)` when no user class named `geometry` is in scope): Loads a native parametric STEP (ISO 10303-21 / 10303-108) geometry, binding coordinate domains `c1, c2 [, c3]` to its bounding box and exposing boundary faces/edges by name, entity ID (`#N`), or whole boundary (`G`).
- **`parameter DomainLineSegment1D rod(L = ..., N = ...)`** with **`field Real u(domain = rod)`**: Compatibility shorthand for OpenModelica's 1D PDE domain syntax (when no user class named `DomainLineSegment1D` is in scope).
- **`coordinates (x, y [, z]) = map(...)`**: Defines a smooth invertible coordinate transformation from declared domains to Cartesian space (`polar`, `cylindrical`, `spherical`, `elliptic`, `parabolic`, `bipolar`, `toroidal`, or explicit tuple map). Symbolic differentiation derives metric tensors, outward normals, volume/area elements, and `grad`/`div`/`curl`/`laplacian`. Any coordinate of the map omitted from `domain` declarations is treated as a symmetry coordinate (zero derivative, full geometric measure in `integral(...)`).

### 4.2 Fields, Defined Expressions, and Eigenvalues
- **`field Real u(d1, ..., dk)`** (or `field Real u[m, n](G)`): Declares unknown dependent field(s) over the listed coordinate domains or geometry `G`.
- **Defined fields (`field Real q(x, y) = expr`)**: When a multi-coordinate or geometry field has a binding expression `= expr`, no `start` attribute, is non-cyclic, and the model has no eigenvalue unknown, `q` is elaborated as an exact symbolic alias rather than a separate unknown. It may be differentiated (`pder(q, x)`), queried, integrated, and evaluated like any unknown.
- **`eigenvalue Real lam`**: Declares a spectral unknown, converting the system into a linear or quadratic eigenvalue problem.
- **Scalar unknowns (`Real z;`)**: In a model with spatial domains, a plain `Real` variable without domain arguments is a scalar unknown (or a function of `time` if coupled to a time coordinate).

### 4.3 PDE Operators & Placement
- `pder(u, x)`, `pder(u, x, k)`, `pder(u, x, k1, y, k2)`: Partial derivative of a field or expression.
- `pder(u, n)` / `nder(u)`: Outward unit normal derivative on a boundary (`on(...)` or `at(...)`). `pder(x, n)`, `pder(y, n)`, `pder(z, n)` evaluate to the outward normal components.
- `at(x = x0 [, y = y0]): eq`: Evaluates `eq` on the hyperplane $x = x_0$ (and $y = y_0$). Equivalent to explicit point evaluation `u(x0, y) = ...`.
- `on(G.sel): eq`: Restricts `eq` to the STEP boundary patch(es) matched by `sel` (named face/edge, `#entity_id`, or `on(G)` for the entire boundary).
- `integral(expr) = Q`: Integral condition over the active manifold (or whole domain if unplaced), using true geometric arc-length, area, or volume elements.

---

## 5. Causal Assignment Semantics (`:=`)

Assignments in `algorithm`, `boundary algorithm`, and `initial algorithm` (and inline `:=` statements in equation sections) carry strict **ordered causal semantics**:

1. **Sequential elaboration**: Statements execute top-to-bottom on symbolic expressions. Earlier assignments are substituted into right-hand sides of later statements (`T(0, t) := T0; T(1, t) := T(0, t);`).
2. **Use-before-assign error**: Referencing a target on the right-hand side before it has been assigned in the same section is a static `ParseError`.
3. **Overwrite semantics**: Re-assigning the same target replaces its previous value (`T(x, 0) := T0; T(x, 0) := T(x, 0) + rise*bump(x);`).
4. **STEP face override subtraction**: On a STEP geometry `G`, a later assignment `on(G.inlet): u := 1;` after `on(G): u := 0;` subtracts the patch IDs of `G.inlet` from the earlier assignment, leaving `u = 0` on all remaining patches of `G` and `u = 1` on `G.inlet`.
5. **Conditional branches**: `if` statements whose condition is statically known select one branch; if the condition depends on unknowns, both branches must assign the target and combine into a piecewise expression.

---

## 6. Unified Compilation & Engine Routing

All `.mo` and `.pmo` sources pass through one unified front-end:

```
Source + Library (MSL / user packages)
  -> modelica/lexer.py        (Modelica 3.7 tokens + '#' for STEP IDs)
  -> modelica/grammar.py      (Modelica 3.7 + soft PDE extensions per spec/pdae-modelica.ebnf)
  -> modelica/syntax.py       (Unified AST)
  -> modelica/instance.py     (Unified Scope: inheritance, redeclare, imports, Library lookup)
       |
       +-- No spatial domains/fields --> modelica/flatten.py -> Flat -> _kernel.c (Time-only Taylor/DAE engine)
       |
       +-- Has spatial domains/fields --> modelica/pde_bridge.py -> ModelSpec -> series / polynomial / energy / basis solvers
```

When a model contains spatial domains or fields, it still benefits from the full Modelica 3.7 class system in `instance.py` (multi-file packages, `Library` / MSL constants and SI types, `extends`, `redeclare`, `inner`/`outer`, `connect`, functions, and unit checking).
