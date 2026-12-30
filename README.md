# akreon-convex

Header-only C++26 convex modeling and optimization, built on [akreon-linalg](https://github.com/Akreon-LLC/akreon-linalg).

[Documentation](https://akreon-llc.github.io/akreon-convex/) · [Architecture](docs/ARCHITECTURE.md) · [Supported capabilities](docs/ROADMAP.md) · [C++ example](examples/consumer/main.cpp) · [Benchmarks](benchmarks/README.md) · [Releases](https://github.com/Akreon-LLC/akreon-convex/releases)

[![DOI](https://zenodo.org/badge/1024451979.svg)](https://doi.org/10.5281/zenodo.23485482)

## Capabilities

Typed variables, DCP expressions, objectives, and constraints are canonicalized into a conic program and solved by a primal-dual predictor-corrector interior-point method. Models and canonicalization support constant evaluation; results include primal/dual iterates, status, numerical events, and optional structural traces.

| Problem class | Support |
|---|---|
| LP, SOCP, SDP | Supported and tested |
| Convex QP and QCQP | Available conic reformulations |
| Exponential and power cones | Partial modeling/canonicalization; solver incomplete |
| Mixed-integer optimization | Planned |

An atom or canonicalization rule alone does not establish solver support. See the [roadmap](docs/ROADMAP.md) for limits.

## PD-IPM stopping rule

For an interior iterate, `OPTIMAL` requires all five normalized residuals to meet their limits. Each residual must be at most its tolerance times the listed scale. Tolerances must be finite and positive.

| Residual | Scale | Tolerance |
|---|---|---|
| Cone equation norm | max(1, ‖g‖₂) | `primal_feas_tol` |
| Equality equation norm | max(1, ‖b‖₂) | `primal_feas_tol` |
| Stationarity norm | max(1, ‖c‖₂) | `dual_feas_tol` |
| Complementarity per cone block | max(1, ‖xₖ‖₂ ‖yₖ‖₂) | `duality_gap_tol` |
| Absolute canonical objective gap | max(1, abs(primal cost), abs(dual cost)) | `duality_gap_tol` |

Symmetric cones use ‖xₖ ∘ yₖ‖₂. Asymmetric cones use the absolute pairing. The unit floor lets the residual decrease as one slack approaches zero. A feasible iterate can have `gap_min` set and remain `PRIMAL_DUAL_FEASIBLE` if a block exceeds the limit. The barrier parameter μ still controls centering.

The orthant uses componentwise multiplication. For SOC points (u,t) and (v,s), the Jordan product includes the direction error su + tv alongside the scalar pairing. For PSD matrices X and Y, the L2 norm in orthonormal `svec` coordinates gives ‖(XY + YX)/2‖F. This catches off-diagonal errors that tr(XY) can miss. For lifted QPs, the [benchmark](benchmarks/README.md) independently checks stationarity in the original variables.

Once stationarity meets the scaled dual tolerance, the solver checks whether the full blended Newton direction would violate it. If so, it uses the existing factors for one iterative refinement step before backtracking. The correction must reduce the stationarity defect and keep the equality defect within tolerance or no larger than before. The accepted iterate still undergoes the usual feasibility and complementarity checks.

After primal and dual feasibility, the solver adapts the predictor weight using the larger of the normalized gap and worst block complementarity, r. For consecutive feasible iterates above tolerance ε, the next predictor weight is ln(2) × (1 − min(1, r / r_prev) × ε / r). Slow progress near the threshold gives the centering direction more weight. Losing feasibility resets the weight to ln(2). Backtracking still contracts by ln(2).

## Example

The [consumer example](examples/consumer/main.cpp) models and solves a linear program, then checks feasibility and the expected optimum. It also demonstrates installed-package integration.

## Build and test

Requirements:

- CMake 3.30 or newer.
- A C++26-capable compiler with the required constexpr math support.
- Git access for retrieving released dependencies when they are not available locally.

Clone the repository and build:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

For local development against an existing Linalg checkout:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DFETCHCONTENT_SOURCE_DIR_AKREON_LINALG=/absolute/path/akreon-linalg
```

The `host-default` and `host-functional-only` CMake presets are also available.

Unit and functional tests are enabled by default for top-level builds. Disable them with:

```sh
-DBUILD_UNIT_TESTS=OFF -DBUILD_FUNCTIONAL_TESTS=OFF
```

Catch2 3 is used for tests; it is not a production dependency.

### Optional sanitizer checks

Use GCC or Clang with a GNU-compatible driver and installed sanitizer runtimes.

```sh
cmake --preset host-sanitized
cmake --build --preset host-sanitized --parallel 2
ctest --preset host-sanitized
```

For a custom test build, set `-DAKREON_CONVEX_ENABLE_SANITIZERS=ON`. This
instruments the Convex test executables through `Akreon::LinalgSanitizers`,
provided by the Linalg dependency.

## Dependency management

Convex requires Linalg `v0.4.3` or newer for the scalar square-root API and symmetric Woodbury factorization.
When reusing a build directory, check any cached `AKREON_LINALG_GIT_TAG`
or local checkout override. Use a fresh build directory for the default pin.

When a parent project already defines `Akreon::Linalg`, Convex reuses that
target. Select Linalg v0.4.3 or newer in the parent as well. For example,
when testing a local Convex checkout from Control, set both
`FETCHCONTENT_SOURCE_DIR_AKREON_CONVEX` and `FETCHCONTENT_SOURCE_DIR_AKREON_LINALG`.

Otherwise, dependency resolution follows this precedence:

1. Explicit local source checkout using `FETCHCONTENT_SOURCE_DIR_AKREON_LINALG`.
2. Installed `AkreonLinalg` CMake package through `CMAKE_PREFIX_PATH`.
3. CMake FetchContent using the pinned upstream `v0.4.3` release.

Users may override the upstream repository or revision using `AKREON_LINALG_GIT_REPOSITORY` and `AKREON_LINALG_GIT_TAG`.

No Git submodules or prescribed sibling-directory layout are required.

## Use in another CMake project

The public CMake target is `Akreon::Convex`, exported by the `AkreonConvex` package.

```cmake
find_package(AkreonConvex 0.1 CONFIG REQUIRED)

add_executable(my_optimizer main.cpp)
target_link_libraries(my_optimizer PRIVATE Akreon::Convex)
```

Public headers are available under:

```cpp
#include <akreon/convex/convex.hpp>
```

The target propagates its include paths, C++ standard requirement, and `Akreon::Linalg` dependency.

To install the library:

```sh
cmake --install build --prefix /absolute/path/akreon-install
```

Ensure `akreon-linalg` is also installed and discoverable through the same prefix or `CMAKE_PREFIX_PATH`. Installed packages resolve dependencies through CMake without fetching source.

The [consumer example](examples/consumer) demonstrates installed-package discovery and linking.

## Documentation and verification

See [architecture](docs/ARCHITECTURE.md), [support and roadmap](docs/ROADMAP.md), [contributing](CONTRIBUTING.md), and [security](SECURITY.md).

Generate API documentation with Doxygen and Graphviz installed:

```sh
doxygen Doxyfile
```

Open `docs/doxygen/html/index.html`. Tests cover implemented cases, not every dimension or conditioning regime.

## Citation and license

For research citation, use [CITATION.cff](CITATION.cff). Licensed under [Apache 2.0](LICENSE); see [NOTICE](NOTICE) for attribution.

This repository retains history from the former Akreon SDK. Older revisions carry their own license terms; SDK-era version labels are not standalone Convex releases.
