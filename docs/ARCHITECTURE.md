# Akreon Convex Architecture

Akreon Convex turns typed expressions into a conic problem and solves it with
a primal-dual interior-point method (PD-IPM). Convex owns modeling, cone
membership, and solver policy. Akreon Linalg supplies fixed-size storage,
affine maps, and numerical kernels. Control and Dynamics can consume Convex
without becoming dependencies.

## Header dependencies

Arrows point from a header to one it includes directly. The overview groups
headers by responsibility. Green covers modeling and canonicalization, amber
covers cones, blue covers the solver and Newton systems, and gray covers
policy and diagnostics.

![Convex header groups and their direct dependencies](images/architecture.svg)

[Open the full header graph](headers.svg) to trace individual files under
`include/akreon/convex/`, including the umbrella `convex.hpp` and includes
within groups. Each focused diagram below shows all direct includes among
the selected headers. The diagrams use the default build without
`AKREON_REPORT_OUTPUT` and omit external headers. Enabling reporting adds
a direct include from `pred_corr.hpp` to `pd_ipm_trace.hpp`.

## Modeling expressions and constraints

Variables and atoms carry dimensions, domains, and curvature in their types.
The disciplined convex programming (DCP) rules constrain how expressions
compose. Sets describe membership constraints. For example, a linear matrix
inequality (LMI) constrains an affine matrix expression to the positive
semidefinite (PSD) cone.

![Variables, quadratic expressions, and LMI dependencies](images/modeling.svg)

The [square atom](https://github.com/Akreon-LLC/akreon-convex/blob/main/include/akreon/convex/functions/square.hpp)
illustrates the transition from a nonlinear expression to a cone constraint.
For a scalar affine expression u, introduce an auxiliary variable t with
u² ≤ t. The rotated second-order cone condition u² ≤ 2vw gives exactly this
bound when v = ½ and w = t. Minimizing t alone drives it to u² at an optimum.

## Canonicalization

Each atom emits a local recipe for affine cone maps, auxiliary columns, and
equalities. The [canonical builder](https://github.com/Akreon-LLC/akreon-convex/blob/main/include/akreon/convex/canonical_form_builder.hpp)
combines these recipes into one coordinate layout. Repeated references to a
decision variable share a column. Each lift owns its auxiliary columns, so
two squares of the same variable can share the input while keeping separate
bounds.

![Problem assembly, canonical emission, traces, and Newton storage](images/canonicalization.svg)

`ConvexProblem` ties the objective to the assembled constraints. A canonical
trace records how the model maps to the assembled representation. Layout
selection also works with tracing disabled.

## Product cones

The builder preserves concrete cone types in `constraint_cones()`. A product
can therefore combine blocks with different scaling and correction rules.
`cone_traits` supplies structural guarantees used during storage selection.

![Concrete cones, cone blocks, and shared traits](images/cones.svg)

| Cone | Structure used by the solver |
| --- | --- |
| Nonnegative orthant | Diagonal scaling couples only columns active in the same row. |
| Second-order cone (SOC) | Jordan multiplication uses an arrowhead solve. The solver moves the last coordinate to the front and restores the original order afterward. |
| Positive semidefinite | Jordan multiplication uses packed storage in scaled symmetric coordinates. |

Exponential and power cone headers support parts of modeling and
canonicalization. End-to-end solver support remains in progress. See the
[support roadmap](ROADMAP.md) before choosing a formulation.

## Primal-dual iteration

The [PD-IPM solver](https://github.com/Akreon-LLC/akreon-convex/blob/main/include/akreon/convex/solver/pd_ipm.hpp)
evaluates residuals, builds the Newton system, computes predictor and
corrector directions, and backtracks to select a step.

![PD-IPM, predictor and corrector, equality coupling, and Newton factors](images/solver.svg)

A finalized immutable problem with owned coefficients caches two layout
tags in `NewtonStorage`, one for the primal matrix and one for the equality
Schur complement. Cold and warm solves reuse the tags. Numerical factors
change with cone scaling and are recomputed each iteration. Within an
iteration, equality elimination and both directions reuse the LDLᵀ factor.

### Newton systems

Consider three orthant rows with active column pairs {0, 1}, {2, 3}, and
{1, 2}. The last pair crosses the boundary between aligned 2 × 2 blocks.
The primal matrix still fits tridiagonal storage, but all four columns are
connected. Its inverse can couple columns 0 and 3, so the Schur complement
may need denser storage.

[Newton systems and storage selection](NEWTON_SYSTEMS.md) explains the
scaling equations, layout tests, and equality coupling in detail.

## Reading a result

Inspect [`PrimalDualResult`](https://github.com/Akreon-LLC/akreon-convex/blob/main/include/akreon/convex/solver/pd_ipm_result.hpp)
before using the iterate.

- Check `tag`, the numerical `event`, and whether backtracking `stalled`.
  A small gap alone does not establish feasibility.
- The solver assigns `OPTIMAL` using the cone residual `rp`, dual residual
  `rd`, and normalized gap `mu`. For equality-constrained problems, check
  the separate equality residual `req` against the application's tolerance.
- Use `canonical_trace` to investigate assembly and `solver_trace` to inspect
  iteration history when tracing is enabled.

## Refresh the diagrams offline

Run from the repository root with Python 3, C++26-capable Clang, Graphviz,
and a local Linalg checkout. The default include directory is
`../akreon-linalg/include`. Pass `--linalg-include PATH` for another checkout
or an installed include directory containing `akreon/linalg/`.

```sh
python3 docs/architecture.py
git diff -- docs/headers.svg docs/images/
```

Clang traces each Convex header independently. Graphviz renders all views
from those traces. Add unclassified headers to `GROUPS` and adjust `FOCUS`
to change the detailed views. Review SVG changes alongside the headers.
Graphviz versions and local fonts can affect layout.
