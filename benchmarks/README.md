# Convex solver benchmarks

[Published dashboard](https://akreon.ai/akreon-convex/benchmarks/)

The dashboard compares fixed-size numerical solves and end-to-end modeling
workflows in double precision. The opt-in drivers use C++26 for Akreon and Rust
for Clarabel.
Python coordinates runs and also measures CVXPY with Clarabel. No benchmark
dependency is installed with the library.

## Run locally

Use Python 3.12, CMake 3.30+, a C++26 compiler, and Rust 1.90
with Cargo. On Ubuntu 24.04 install g++-14, libopenblas-dev, gfortran,
pkg-config and python3-venv. macOS uses Accelerate. Cargo.lock pins the peers.
Set LINALG_SOURCE to an existing Linalg checkout to override the project pin.

```sh
python3 -m venv out/bench-env
source out/bench-env/bin/activate
python -m pip install -r benchmarks/requirements.txt
python3 -B benchmarks/run.py --smoke
python3 -B benchmarks/run.py
python3 -B benchmarks/run.py --sizes 2 8 --seed 73 --trials 5 --target 1e-9 --output out/strict
python3 -B benchmarks/report.py out/benchmarks/results.json
ctest --test-dir out/bench --output-on-failure
```

Open `out/benchmarks/index.html` offline. Each run replaces index.html and
results.json in its output directory. Choose a separate directory to keep a run.
The common runner includes the seeded DCP surrogate view by default. Use
`--skip-parametric` for a fixed-only run or `--parametric-ticks N` to choose the
surrogate stream length (8 ticks for smoke, 1,000 for a full run by default).

## Methodology

| View | Subset | Timed work | What the comparison tells you |
| --- | --- | --- | --- |
| Canonical | — | Fresh solver setup, solve and teardown on identical conic data | Solver cost after DCP canonicalization |
| End-to-end | Fixed | Build a fresh model, canonicalize, set up, solve and extract primal values | C++ Akreon vs Python CVXPY + Clarabel, including language overhead |
| End-to-end | Objective update | Assign the original linear objective while keeping constraints and quadratic coefficients fixed | Akreon with fixed constraints vs CVXPY with a cached parameterized graph |
| End-to-end | Parameter-varying surrogates | Build a fresh high-level DCP model for each changed seeded tick and solve it | Akreon C++ DCP vs CVXPY + Clarabel, including modeling and language overhead |

End-to-end has three subsets. **Fixed** rebuilds the model for a fixed problem.
**Objective update** covers Box LP, Box QP, Dense QP, and Factored QP in the
standard runner; study-only paired cases remain in the attribution study. Its
constraints and quadratic coefficients remain fixed. CVXPY primes with `-q`
outside timing and each timed batch repeats `q`, so this is not a varying
trajectory. **Parameter-varying surrogates** use seeded Box LP, allocation,
CBF, MPC, and MHE models. Both sides rebuild fresh high-level DCP models for
each changed tick; tick zero primes and is excluded from aggregates. Regimes
cover stationary, smooth, jump, and switch inputs. Both sides use the same
original-space objective, primal, and KKT validation. CVXPY inequality duals
are extracted with the original-space `y >= 0` sign convention; missing or
invalid duals fail validation rather than counting as a pass. An independent
native Clarabel oracle remains outside timing. The strict surrogate smoke gate
uses N=2 and N=4; larger-N numerical failures
remain visible in the full results and common dashboard. Targeted surrogate
builds include the N=2 and N=4 drivers required by the registered smoke test.
An invalid independent oracle marks both sides of that tick as failed with a
validation error and does not discard other tick rows. These are synthetic
surrogates, not exact plant simulations or warm-start comparisons. Raw result rows use `family="End-to-end"` with `mode="fixed"`,
`mode="cost_update"`, or `mode="parametric"`; parametric rows also carry tick
and regime identifiers. The report normalizes older `"Cost update"` rows into
the objective-update subset.

The solver view starts after canonicalization, including any QP lift. Solver-side
validation and structure analysis remain timed. Clarabel receives the same
linear objective and Fz + g ∈ K as A = −F, b = g in Az + s = b.
SOC scalars and multipliers move from last to first.
Symmetric lower rows match upper columns with √2 scaling off diagonal.
Storage conversion is untimed.

The raw results retain native QP trials with Clarabel for separate formulation
studies. The dashboard excludes these trials because the solvers
receive different objectives and constraints.

Workflow timers start with numerical inputs in each library's representation,
including prepared LMI coefficients for Akreon. Each modeler chooses its own
reformulation. In the objective-update subset, CVXPY primes with −q outside
timing and each timed call assigns q; Akreon constructs the objective from q
each time. Constraints remain fixed. All views exclude input generation,
startup, imports, serialization and accuracy checks. Canonical timings use
fresh solver construction. Workflow comparisons disable numerical warm starts;
cached model or solver data reuse is distinct from an iterate warm start.
Parameter-varying surrogate timings use fresh high-level DCP models on both
sides, with independent oracle checks outside timing.

The dashboard separates three questions. Select a cell for exact counts,
including accurate results without native success and native successes that
lack confirmed accuracy. Measured rates exclude tick zero for each stream.

- **Passed** shows Akreon above the reference. Each side must report Solved
  and meet every applicable numerical check at the run target. Cell details
  also show independent accuracy counts regardless of native status.
  Missing results count as misses. Fixed and objective-update workflows check
  objective and primal feasibility. Canonical adds dual feasibility (including
  stationarity) and gap. Scaled parametric runs check all five separately.
- **Native solved rate** shows Akreon’s own termination decision. Select a
  cell for the reference rate. Solvers use different stopping criteria.
- **Performance** uses pairs where both solutions meet the accuracy target,
  and have valid timings, including qualifying results returned after a stall.
  Untimed results still count toward accuracy. Counts below each
  value show eligible pairs over measured attempts. Fixed-input percentiles
  require the first seed to qualify. Speedup is the median reference/Akreon
  time ratio. Teal favors Akreon and red favors the reference. Iterations are
  descriptive. Unsupported comparisons have no rank.

Numerical error maxima use each side’s available measurements independently.

## Inputs and acceptance

Full runs use 20 consecutive seeds starting at 73 and N = 2, 4, 6, 8, 16,
32, 64. Smoke uses three seeds and N = 2, 4. N counts original variables
except for SDP, where it is the matrix order (through 8). A local N = 128
QP probe crashed at the macOS stack limit. This size is excluded pending
further investigation.

All LP and QP cases bound each variable to [0, 1]. The names describe
the original model before conversion to cones.

| Case | Objective | Additional constraints |
| --- | --- | --- |
| Box LP | Linear | None |
| Paired LP | Same as Box LP | Pair sums |
| Box QP | Quadratic with diagonal Hessian | None |
| Paired QP | Same as Box QP | Pair sums |
| Dense QP | Quadratic with dense Hessian | None |
| Factored QP | Same objective as Dense QP, supplied as factors | None |

The attribution study adds the paired cases to isolate equality handling.
They require x₀ + x₁ = 1 and, for sizes ≥ 4, x₂ + x₃ = 1. Larger sizes
still have only two equalities. Dense QP couples variables through a
rank-one update to the diagonal Hessian and uses a new linear term to
place the optimum inside the box.

Dense QP and Factored QP share the same seeds, Hessian, linear term and
bounds. For P = diag(d²) + uuᵀ, Dense QP takes P directly. Factored QP
takes d and u and lifts ½‖diag(d)x‖² and ½(uᵀx)² separately. This adds
one auxiliary variable and a three-dimensional cone. Each canonical
comparison gives both solvers the same lift for that row. Compare
Akreon's median times across the two rows to measure the cost of the
representation. In the end-to-end view both modelers receive the factors.
Original-space validation uses the dense Hessian for both rows.

The seeded workloads have analytic optima. In Box LP (linear program)
and Box QP (quadratic program), each variable can be optimized independently.
Dense QP keeps the same box constraints. Cross terms such as x₁x₂ in the
objective make the best value of one variable depend on the others.

Two cases use the same unit ball and a linear objective. They illustrate
how to express the same feasible set in two ways.

| Case | Original constraint | Meaning |
| --- | --- | --- |
| Ball SOCP (second-order cone program) | ‖x‖₂ ≤ 1 | Bound the vector's length directly |
| Quadratic bound QCQP (quadratically constrained quadratic program) | x₁² + … + xₙ² ≤ 1 | Bound its squared length |

The QCQP label comes from the quadratic constraint. A linear objective
is a special case of a quadratic objective with zero Hessian.

The SDP uses a diagonal cost with 0 ⪯ X ⪯ I. Its optimum sums negative costs.

Parametric surrogates use `scaled-inf-v1` in original coordinates for both
workflows. For Ax ≤ b, y ≥ 0, divide each residual by max(1, scale).
All vector norms below are infinity norms.

| Metric | Residual | Scale |
| --- | --- | --- |
| Objective | Absolute difference from oracle cost | Absolute oracle cost |
| Primal | ‖(Ax − b)₊‖ | max(‖Ax‖, ‖b‖) |
| Dual | ‖(−y)₊‖ | ‖y‖ |
| Stationarity | ‖Px + q + Aᵀy‖ | max(‖Px‖, ‖q‖, ‖Aᵀy‖) |
| Gap | Absolute difference between primal and dual costs | Larger absolute cost |

The dual cost is −½xᵀPx − bᵀy. The oracle must solve and pass the last
four checks. For each scorable iterate, `accuracy_passed` requires all five
metrics at or below the target. `passed` also requires Solved status.
Missing or invalid iterates and oracle failures fail strict validation.
These flags remain in the raw data for smoke checks. The independent quality
panel excludes tick zero and reports P50, P95, P99, maximum and threshold
coverage for each solver’s finite primal-dual pairs regardless of status.
It includes mean and worst absolute slack–multiplier products. Objective
disagreement uses the stored oracle error when available, with its own count.

Fixed and objective-update views check solved status, finite primal values, objective error (1)
and unscaled original feasibility only. The solver view requires solved status,
finite iterates and all of the following at or below the target (default 1e-6). Norms are Euclidean. Cone violations use the worst
negative orthant entry, SOC norm excess or negative minimum eigenvalue.

1. Absolute objective error divided by 1 + absolute known optimum.
2. Maximum of original feasibility violation and cone violation of b − Ax
   divided by 1 + ‖b‖.
3. Maximum of dual cone violation divided by 1 + ‖y‖ and stationarity
   ‖Px + q + Aᵀy‖ divided by 1 + ‖q‖.
4. Absolute primal–dual gap divided by 1 + |primal cost| + |dual cost|.

Solver tolerances are one tenth of the target. Akreon and Clarabel allow
100 iterations. Internal stopping rules differ.

## Sampling and resources

Alternate the timed side by seed. Each solver doubles its independent batch
until it takes at least 50 µs or reaches 2²⁰ calls. Discard calibration.
Use the first fresh batch average per seed for median and P95. Fixed P50
and P99 use 101 batch averages on the first seed only. These describe batch
variability and provide no individual-call jitter or real-time guarantee.

The runner sets OpenMP, OpenBLAS, MKL and Accelerate thread limits to one
before loading NumPy.
It requires one QDLDL thread in Rust and CVXPY Clarabel probes and checks
native Linux OpenBLAS and Python pools visible to threadpoolctl. Accelerate uses
the environment limit only. These checks do not measure process thread counts.

The dashboard shows allocations only for the same cone program. In a separate
process, compare the untimed probe solution with the timing
process probe, then count allocations on an additional fresh solve. The
control checks a known allocation. Hooks observe successful malloc, calloc
and realloc requests on the calling thread on macOS or glibc Linux.
Requested bytes include the entire new realloc size. Zero means no observed
requests. Stack, workspace, peak heap and unhooked paths are unmeasured.

## Extension and publication

Add a seeded case and cone block encoding in src/main.cpp, an independent
oracle and capability declaration in problems.py, and the corresponding
reference adapter in src/main.rs. Update expected coverage and tests.
Exponential and power cones await solver support. Their dual feasibility
checks will need distinct primal and dual formulas.

PRs that change benchmarks, headers, the root CMakeLists.txt or the benchmark
workflow run a smoke test with a 30-minute timeout and upload artifacts only.
Full runs start Mondays at 06:23 UTC or by manual dispatch, with a 120-minute
timeout. They upload the dashboard and raw JSON. Only successful full runs
on main feed Pages. Merging a PR does not trigger a full run.
Documentation rebuilds reuse the latest successful main artifact.

## Solver attribution study

After the same environment setup as the full benchmark, run
`python -B benchmarks/study.py --trials 10` and open
`out/attribution/index.html`. Use `--sizes 4 8` for a short run. This optional
study writes raw records to `out/attribution/study.json` and stays out of Pages
and CI timing results.

1. **Fresh starts.** Both sides use the same finalized cone problem. Every call
   constructs a new solver with its default initial point. Discarded warm-up
   calls exercise code and caches only. No iterate, factor or solver workspace
   carries over. Input generation, DCP and CSC conversion are outside timing.
2. **Total time.** Each seed uses the median of five calibrated batch averages.
   Akreon runs separate builds with and without observation points, alternating
   build order by seed. Both Akreon runs precede Clarabel. The dashboard uses
   the ordinary build for total latency and reports the instrumented ratio.
   Clarabel always includes its built-in timers. Both sides use one solver thread.
3. **Attribution.** A separate fresh probe records phase totals per seed.
   Divide iteration time by completed iterations before taking medians.
   Exclude initialization, postprocessing and teardown from that numerator.
   Phase medians need not sum to median latency. Treat small timings near
   clock resolution as estimates. Akreon computes cone scaling once per
   iteration and reuses it for both directions. Setup includes indexing
   the canonical map by column.
   Factor includes validity checks. Equality covers Schur preparation.
   Search includes blending, step bounds and backtracking. The residual phase
   covers the initial iterate. Search evaluates trial residuals and retains
   the accepted values for termination and the next iteration. Clarabel exposes
   nested timers. Subtract scaling, KKT update and both solves from its iteration
   total to obtain the remainder. Its phase boundaries differ from Akreon’s.
4. **Convergence.** The plots use the first passing seed per cell. Trace rows
   start with iteration, elapsed ns, primal residual, dual residual and μ.
   Akreon records post-step max of primal and equality norms, dual norm,
   then primal step, dual step and trial count. Clarabel records its native
   normalized residuals starting at iteration zero, then step length, σ and
   absolute gap on a separate callback replay. Elapsed traces include observer
   overhead. Compare trends within a solver. Use the independent final KKT
   checks for cross-solver accuracy. Neither the blend nor tolerances change.
5. **Coverage.** The study adds the paired cases described above to the
   same cone program suite, including SDP through order 8. Clarabel receives
   equality rows as zero cones with unrestricted duals. The paired QP check
   eliminates one variable per pair analytically. Only pairs passing both
   independent checks enter timing summaries.

## Native parametric control and estimation (separate suite)

This raw-conic Akreon / Clarabel suite is distinct from the common End-to-end
parameter-varying surrogate view. It uses different drivers and warm-start
semantics. Run it in the same environment.

```sh
LINALG_SOURCE=../akreon-linalg python -B benchmarks/trajectory.py
python -B benchmarks/trajectory.py --skip-build --sizes 4 32 --ticks 8 --output out/trajectory-smoke
ctest --test-dir out/trajectory --output-on-failure
```

Open `out/parametric/index.html` offline. The dashboard compares medians,
tails, iterations, validation counts, retries and heap calls. `summary.csv`
adds dimensions and allocation bytes. `ticks.csv` includes setup tick zero,
solver status, residuals and retry flags. The toolchain and revisions are in
`environment.json`. Each run replaces these files.
Use a separate output directory for each experiment.

N counts original decision coordinates (2, 4, 6, 8, 16, 32, 64).
A scalar horizon of length N has N coordinates. N does not count robot
joints. These are synthetic, dimensionless optimization streams with no
plant simulation or feedback of a solver's answer into the next input.

| Workload | Optimization and changing parameters |
| --- | --- |
| Allocation | Track N actuator requests with diagonal weights and moving symmetric limits. |
| CBF | Add a safety half-space to allocation. Its normal and margin change each tick. |
| Condensed MPC | Track a changing reference over N inputs with moving bounds. Eliminate scalar dynamics x[k+1] = 0.88 x[k] + 0.25 u[k] and penalize inputs with weight 0.12. |
| MHE | Estimate N bounded states from overlapping measurement windows, starting at N=4. Penalize deviations from x[k+1] = 0.93 x[k] with weight 2 and use the preceding unperturbed measurement as an arrival prior. Jump and switch stress a recalibration of the entire window while keeping that prior unchanged. |
| Robust regression | Fit N+1 observations with bounded coefficients. Minimize the Euclidean residual norm plus 0.1 times the mean coefficient. Up to a constant this is the worst residual norm under additive measurement uncertainty of radius 0.1 (1 + mean coefficient). |

Each workload uses one continuous deterministic sequence of 1,000 ticks,
split equally into constant data, sinusoidal motion, steps every 25 ticks
and alternating offsets that stress active-set changes. Short smoke runs
exercise the four sections without necessarily reaching every transition.
Tick zero primes each mode and is excluded from every aggregate.

* Cold times native setup and solve from prepared matrices. Cached replaces
  Akreon's affine maps on a mutable problem and constructs a fresh IPM,
  including layout analysis. Clarabel retains its solver and updates q, b
  and the barrier row where applicable. Presolve is disabled in both
  Clarabel modes for consistent update support.
* Warm carries Akreon's previous solver-accepted primal and dual iterate.
  The committed solver reseeds cone blocks whose primal or dual point fails
  its membership check; this baseline does not change that recovery algorithm.
  The warm flag counts supplied iterates, including internal resets. The
  retry count records only a second solver call after rejection.
  Shift advances the MPC or MHE decision and both box slack and multiplier
  sequences, repeating the last stage and retaining the epigraph block.
  A rejected warm solve gets one cold retry within the timer. Iterations
  include both attempts. A rejected final status clears the next warm start.
  Offline checks never influence subsequent ticks. Clarabel's cached mode
  is the reference for both policies.
* The ranked conic view gives Clarabel and Akreon the same lifted data:
  Akreon uses scalar-last SOC rows and Clarabel uses scalar-first rows.
  Akreon's quadratic epigraph has one extra variable and N+2 SOC rows.
  A separate native-QP Clarabel view uses the original QP for allocation,
  CBF, MPC and MHE; it is unranked. Robust regression is already an SOCP in
  both ranked solvers. Timings exclude input generation, conversion, parsing,
  post-solve bookkeeping, teardown, validation and output. Allocation counts
  come from a separate replay that requires identical primal and dual iterates
  and verifies that the heap hook is active.
* Both use 100 iterations per attempt and 1e-7 solver tolerances. Passing
  requires solved status and normalized primal and dual cone feasibility,
  stationarity and objective gap at most 1e-6 in each solver's coordinates.
  The same residual normalizations as the canonical suite apply. There is
  no known-optimum test. The dashboard suppresses ratios after any failure.
  Repeated ticks are correlated and observed tails do not certify deadlines.
  The CTest smoke gate uses N=2 and N=4; larger-N failures remain in the full
  results rather than being hidden by the smoke test.

### Primal–dual quality

Run `out/bench-env/bin/python benchmarks/report.py out/full-native-quality/results.json`
to rebuild the offline dashboard from a scaled-inf-v1 run. Use the same surrogate
generator and NumPy environment as collection to reconstruct each seeded QP.
The report reads saved vectors and never invokes a solver.

The residual distribution panel pools measured ticks across regimes, excluding tick zero per
stream. Each solver contributes its own usable pairs regardless of either status,
the oracle or the paired success flag. The six residuals include the four scaled
original-space checks described above and the mean and maximum of
`abs((b - A @ x) * y)` across inequalities. These products have objective units
and depend on objective scaling. For infeasible or nonstationary iterates the
objective gap is a diagnostic and does not certify suboptimality.

P50, P95, P99, maximum and inclusive threshold shares use pairs with finite,
correctly shaped vectors and finite residuals. Hover over a share for exact
counts. These per-metric distributions use all available measurements,
including those outside the timing comparison.

## CBF baseline before adaptive centering

The full run at `8638e7b` used seeds 73–92 and 1,000 ticks per stream.
Excluding tick zero leaves 19,980 attempts per size. CVXPY + Clarabel
reported Solved on all measured CBF ticks.

| Size | Akreon stalls | Measured attempts |
| --- | ---: | ---: |
| 2, 4, 6, 8, 16 combined | 0 | 99,900 |
| 32 | 4 | 19,980 |
| 64 | 1,502 | 19,980 |

All 1,506 stalls occurred on even ticks in the switch regime, when the
signal offset was +1.8. To reproduce one case, use
`make_spec("cbf", 64, 1000, 73)` from `surrogate.py` and select tick 752.
Each tick starts a fresh solve.

An instrumented replay of all stalled ticks exhausted 64 backtracking trials
per stall. The final trial always failed the orthant proximity check.
Median μ at the stall was 1.37e-7 against a 1e-7 stopping tolerance.
Of the stalled iterates, 468 passed the independent 1e-6 accuracy checks.
Track both native status and independent accuracy when comparing changes.
