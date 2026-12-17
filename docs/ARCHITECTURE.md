# Akreon Convex Architecture

This guide describes expression assembly, canonicalization, and solver data flow.
For supported problem classes and future work, see the [support roadmap](ROADMAP.md).

## Source organization

Paths are relative to `include/akreon/convex/`.

| Path | Responsibility |
| --- | --- |
| `atom.hpp`, `variable.hpp`, `convex_traits.hpp` | Typed expressions, variables, and DCP contracts |
| `functions/`, `composed/` | Atoms and compositions, including quadratic forms |
| `sets/`, `inequality.hpp`, `intersection.hpp`, `sum.hpp` | Constraints and expression combinations |
| `canonical_emission.hpp`, `canonical_form_builder.hpp` | Local recipes and shared cone/equality layouts |
| `cones/`, `cone_traits.hpp`, `cone_block.hpp` | Cone operations and product blocks |
| `convex_problem.hpp` | Problem assembly and objectives |
| `solver/`, `solver_traits.hpp`, `solver_config.hpp` | Primal-dual iteration, results, and configuration |
| `canonical_trace.hpp`, `debug/` | Canonicalization traces and diagnostic formatting |

## Data flow

1. Variables and atoms encode dimensions, domains, curvature, and composition
   in template types. Constraints and objectives form a typed problem.
2. Atoms emit affine cone maps and auxiliary/equality requirements. The builder
   merges them into a shared layout of decision and auxiliary coordinates.
3. The primal-dual solver consumes that canonical form, evaluates residuals,
   forms Newton/Schur systems, and applies predictor/corrector updates.
4. Results carry termination status, numerical events, and optional traces.
   Callers must inspect those results; a valid model need not have an optimum.

## Ownership and reference

`convex` owns modeling and solving; `conic` owns cone/building infrastructure;
`config` holds solver settings. Convex owns optimization domains and cone
membership; Linalg owns generic matrices, spaces, affine maps,
and numerical kernels. Convex has no dependency on Control or Dynamics.

Doxygen's namespace, class, and file indexes provide API contracts and algorithm
flow from the headers.

## Newton systems

Finalizing an immutable problem with owned coefficient matrices computes
`NewtonStorage` once. It retains two layout tags for the primal and
equality factors. Cold and warm solves
reuse the tags and recompute the numerical factors at each iteration.
Intermediate stages keep no tags. Mutable builders and custom models
without cached layouts use the same analysis at solve initialization.

Shared variables already use the same column and each lift owns its auxiliary
columns. This works with tracing disabled. An exact nonzero coefficient
activates its column regardless of magnitude.

For each self-scaled cone, $H_k$ is the barrier Hessian at its current
Nesterov–Todd scaling point. The builder keeps the concrete cone types in
`constraint_cones()`. Each type supplies a structural guarantee through
`cone_traits`, while `H(x, y)` computes the operator at each iteration.
Self-duality alone does not imply a diagonal Hessian.

For one cone, let $x$ be the primal slack, $y$ its dual variable, and $P$
the Jordan quadratic representation. For the cone barrier $\phi$ at the
Nesterov–Todd scaling point $w$, use the Jordan trace inner product to
represent the Hessian $H = \phi''(w)$. It maps primal to dual and its
inverse maps dual to primal.

$$
H x = P(w^{-1})x = y, \qquad H^{-1}y = P(w)y = x.
$$

For each summand $F_k^T H_k F_k$, diagonal orthant scaling couples only
columns that occur in the same row. For other cones the solver allows every
pair of columns active anywhere in the cone to couple. Summing these edges
gives a conservative support graph. Diagonal regularization adds no edges.

For each group, `record_pairwise_couplings` scans its active columns once.
A singleton adds no edges. For two columns, their separation determines
whether they are adjacent. An adjacent pair starting at an even index
also fits an aligned 2 by 2 block. An edge touching column zero fits the
arrowhead. Three or more columns induce a triangle and require packed
storage. Each group can only eliminate layouts.

For example, three orthant rows touching {0, 1}, {2, 3}, and {1, 2}
fit tridiagonal storage. The last row crosses a block boundary and rules
out aligned pairs regardless of processing order.

For aligned blocks of width $b$ in canonical order, a group fits exactly
when its first and last columns have the same integer quotient by $b$.
Every group must fit, and $b$ must divide the matrix order. The current
block specialization uses $b=2$. For even $n$ of at least four, it stores
$3n/2$ coefficients instead of the $2n-1$ in a tridiagonal matrix.
The skipped entries are precisely the links between successive pairs.
Assembly and LDLᵀ both skip those links. This changes the amount of work
within the common factorization algorithm. It does not change the global
Newton equations.

In parallel, a disjoint set tracks which columns are connected by a path.
Each group joins its active columns to the first one. In this example
the labels evolve from `[0,1,2,3]` to `[0,0,2,3]`, `[0,0,2,2]`, then
`[0,0,0,0]`. Columns 0 and 3 can therefore couple in the inverse
even though the primal matrix has a structural zero there. Schur analysis
uses these components to group equality rows.

In canonical order the solver tries diagonal, aligned 2 by 2 blocks,
half-bandwidth one, and a scalar arrowhead with shared coordinate zero.
Other symmetric patterns use a packed triangle. This bounds template
instantiations. The runtime factor variant reserves space for its largest
alternative. Assembly streams one scaled column at a time and updates only
stored entries. Predictor, corrector and equality elimination reuse the LDLᵀ
factor.

For $A M^{-1} A^T$, inversion can fill each connected component of the
primal graph. Two equality rows can couple when both touch the same
component, even through different columns. Independent blocks can therefore
give a banded Schur matrix when only neighboring rows share blocks. A
connected tridiagonal primal matrix can give a full Schur matrix. Zero and
one equality retain their specialized paths.

Orthant corrections are componentwise. SOC Jordan multiplication has the
time component last. The solver moves it to the first coordinate for
Linalg's arrowhead representation and restores the original order after the
solve. PSD Jordan multiplication is symmetric in the existing scaled
symmetric-vector coordinates and uses packed storage.
