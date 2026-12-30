/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "akreon/linalg/numerical_config.hpp"
#include "akreon/linalg/vector/algebra_util.hpp"

namespace config {
/**
 * (dakre) note increase constexpr steps / depth for # steps to increase here
 * for constexpr usage
 */
#ifndef PD_IPM_STEPS
#define PD_IPM_STEPS 32
#endif

/**
 * @brief RegularizationConfig
 */
template <linalg::Real T>
struct RegularizationConfig {
  /// Default primal diagonal shift coefficient before equality elimination.
  T global_eps{1e-12};
  /// Replaces global_eps when column j of the equality matrix A is nonzero and
  /// |M(j,j)| < eq_eps * max(1, max_i |M(i,i)|) for the full primal block M.
  T eq_eps{1e-8};
};

/**
 * @brief PrimalDualIPMConfig
 */
template <linalg::Real T>
struct PrimalDualIPMConfig {
  std::size_t steps{PD_IPM_STEPS}; ///< total number of iter
  std::size_t backtrack_steps{64}; ///< total number of backtracking steps
  /// Cone and equality stopping thresholds multiply this tolerance by
  /// max(1, L2(g)) and max(1, L2(b)), respectively. Absolute in line search.
  T primal_feas_tol{1e-5};
  /// Stationarity uses max(1, L2(c)) as multiplier. Absolute in line search.
  T dual_feas_tol{1e-5};
  /// Shared limit for the normalized canonical objective gap and each
  /// normalized cone complementarity residual.
  T duality_gap_tol{1e-5};
  /// Proximity limit is beta + Delta per cone. For nonnegative orthants
  /// multiply that limit by max(1, number of entries / 16).
  T Delta{2 * linalg::ln2_v<T>};
  FactorConfig<T> schur{.tol = T(1e-12),
                        .floor_eps = T(1e-14)}; ///< Schur Factor Config
  RegularizationConfig<T> reg;                  ///< Regularization config
};

/**
 * @brief SolverResult
 */
enum struct SolverResult : uint8_t {
  INFEASIBLE_OR_UNBOUNDED = 0,
  OPTIMAL,
  PRIMAL_FEASIBLE,
  DUAL_FEASIBLE,
  PRIMAL_DUAL_FEASIBLE,
  PRIMAL_OPTIMAL,
  DUAL_OPTIMAL,
  INFEASIBLE_OPTIMAL
};

} // namespace config
