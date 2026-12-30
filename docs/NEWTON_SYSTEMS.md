# Newton systems

See the [architecture guide](ARCHITECTURE.md) for the surrounding solver flow.

Finalizing an immutable problem with owned coefficient matrices computes
`NewtonStorage` once. It retains two layout tags for the primal and
equality factors. Cold and warm solves reuse the tags and recompute the numerical factors at each iteration.
Intermediate stages keep no tags. Mutable builders and custom models
without cached layouts use the same analysis at solve initialization.

Shared variables already use the same column and each lift owns its auxiliary
columns. This works with tracing disabled. An exact nonzero coefficient
activates its column regardless of magnitude.

At solve initialization, the solver also indexes the nonzero rows of each
column of F. The index holds up to twice the row count in total. If the
map exceeds this budget, products read the dense coefficients. Orthant
assembly still checks each block independently. If every row touches at
most one column, its entire contribution is diagonal, even when a dense
quadratic lift shares the map. A row with multiple entries discards the
temporary diagonal and triggers general assembly for that block. This
keeps workspace linear in the map dimensions. The index serves both F and
Fᵀ products and the column products in Fₖᵀ Hₖ Fₖ. It does not constrain
the sparsity of the result. An SOC can couple every active column.

## Cone scaling

For each self-scaled cone, Hₖ is the barrier Hessian at its current
Nesterov–Todd scaling point. The builder keeps the concrete cone types in
`constraint_cones()`. Each type supplies a structural guarantee through
`cone_traits`, while `H(x, y)` computes the operator at each iteration.
Assembly and both directions share this operator until the iterate changes.
Self-duality alone does not imply a diagonal Hessian.

For one cone, let x be the primal slack, y its dual variable, and P
the Jordan quadratic representation. For the cone barrier φ at the
Nesterov–Todd scaling point w, use the Jordan trace inner product to
represent the Hessian H = φ″(w). It maps primal to dual and its
inverse maps dual to primal.

- Hx = P(w⁻¹)x = y
- H⁻¹y = P(w)y = x

## Primal storage

For each summand Fₖᵀ Hₖ Fₖ, diagonal orthant scaling couples only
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

For aligned blocks of width b in canonical order, a group fits exactly
when its first and last columns have the same integer quotient by b.
Every group must fit, and b must divide the matrix order. The current
block specialization uses b=2. For even n of at least four, it stores
3n/2 coefficients instead of the 2n-1 in a tridiagonal matrix.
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

## Products of Lorentz cones and nonnegative orthants

Convex requires Linalg v0.4.3 or newer for `linalg::sqrt_or` and `linalg::SymmetricWoodbury`.
For a packed primal layout
of order N ≥ 3, count the Lorentz blocks r at compile time. Require
0 < r < N and matching scalar types. Normally every row of F touches at
most one column. One shared spatial row can use an extra update as
described below.
If any feasibility or gap tolerance is below √ε, keep packed LDLᵀ to
avoid losing accuracy in the final steps.

Each orthant contributes a diagonal term. For each Lorentz block, with
scalar coordinate last and cached scaling point w, accumulate

```text
D += det(w) Fₖᵀ diag(I, −1) Fₖ
uₖ = Fₖᵀw
M = D + 2UUᵀ,    U = [u₁ … uᵣ]
```

Choose regularization from the full diagonal of M and add it to D.
Only columns touching a Lorentz scalar row can receive negative terms.
Keep these coordinates in a border of size at most r, even if their
current diagonal happens to be positive. The remaining block H has a
diagonal base. Woodbury caches one response and pivot per update.
For r = 1 this is the Sherman–Morrison formula.

In interior/border order write M = [H C; Cᵀ G]. Cache W = H⁻¹C and
factor S = G − CᵀW. To avoid cancellation, start W at zero and S at the
regularized border diagonal. For each update u = (p, q), using the
interior H before this update, compute

```text
z = H⁻¹p,   d = 1 + 2pᵀz,   t = q − Wᵀp
S += (2/d) ttᵀ
W += (2/d) ztᵀ
```

The equality columns and both Newton directions reuse the factors.
A rejected base, Woodbury pivot or border factor triggers packed assembly
from the cached scalings. Equality Schur storage follows the full graph.

Box QP and the squared-norm QCQP both introduce two SOCs and two
auxiliary coordinates. Their disjoint maps qualify for this path.

### Diagonal plus rank-one Hessians

When the factors are known, use
`QuadForm<Space>::from_factors(d, u, q, r, x)`. It represents
½‖diag(d)x‖² + ½(uᵀx)² + qᵀx + r. For a Hessian diag(p) + uuᵀ,
supply dᵢ = √pᵢ. The two squares are lifted separately, retaining the
projection uᵀx as one spatial row. The ordinary matrix overload keeps
its Cholesky lift and never estimates the rank of the input.

For one shared spatial row aᵀ in a Lorentz block, remove that row from
the diagonal Gram accumulation and append √(det(w)/2) a to U. Its
contribution to 2UUᵀ is det(w) aaᵀ. The projection Fₖᵀw still uses every
row. This requires r + 1 < N and a reliable positive scale. Shared scalar
or orthant rows, multiple shared rows and incomplete column indices
retain packed assembly. The border calculation and equality solves are
unchanged.

## Equality coupling

For A M⁻¹ Aᵀ, inversion can fill each connected component of the
primal graph. Two equality rows can couple when both touch the same
component, even through different columns. Independent blocks can therefore
give a banded Schur matrix when only neighboring rows share blocks. A
connected tridiagonal primal matrix can give a full Schur matrix. Zero and
one equality retain their specialized paths.

## Cone corrections

Orthant corrections are componentwise. SOC Jordan multiplication has the
time component last. The solver moves it to the first coordinate for
Linalg's arrowhead representation and restores the original order after the
solve. PSD Jordan multiplication is symmetric in the existing scaled
symmetric-vector coordinates and uses packed storage.
