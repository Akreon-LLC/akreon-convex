/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cmath>
#include <limits>
#include <tuple>
#include <type_traits>

#include "akreon/convex/cone_traits.hpp"
#include "akreon/linalg/norms/vector_norms.hpp"
#include "akreon/linalg/vector/algebra_util.hpp"

namespace convex {

/// @brief Compute normalized complementarity in the cone’s coordinates.
///
/// The calculation scales each vector before taking products. It uses the
/// unscaled residual when the norm product is at most one and cancels
/// the common scale analytically otherwise, avoiding overflow in either
/// regime. Reject nonfinite inputs and unresolved underflow in the final
/// pairing. A tiny term may round away alongside a normal sum. Cone
/// membership is checked separately.
template <class Cone, linalg::VectorContainer Vec>
constexpr auto block_complementarity_residual(const Cone& cone, const Vec& lhs,
                                              const Vec& rhs)
    -> linalg::vector_element_t<Vec> {
  using T = linalg::vector_element_t<Vec>;
  static_assert(linalg::Real<T>,
                "Complementarity requires real vector coordinates");
  constexpr std::size_t N = linalg::vector_dim_v<Vec>;
  T lhs_scale{};
  T rhs_scale{};
  for (std::size_t j = 0; j < N; ++j) {
    if (!std::isfinite(lhs(j)) || !std::isfinite(rhs(j)))
      return std::numeric_limits<T>::infinity();
    lhs_scale = std::max(lhs_scale, linalg::constexpr_abs(lhs(j)));
    rhs_scale = std::max(rhs_scale, linalg::constexpr_abs(rhs(j)));
  }
  if (lhs_scale == T(0) || rhs_scale == T(0)) return T(0);

  Vec lhs_normalized = lhs;
  Vec rhs_normalized = rhs;
  bool lost_term = false;
  for (std::size_t j = 0; j < N; ++j) {
    lhs_normalized(j) /= lhs_scale;
    rhs_normalized(j) /= rhs_scale;
    const T product = lhs_normalized(j) * rhs_normalized(j);
    if (lhs(j) != T(0) && rhs(j) != T(0) &&
        linalg::constexpr_abs(product) < std::numeric_limits<T>::min())
      lost_term = true;
  }
  const T norm_product =
      linalg::L2<Vec>{}(lhs_normalized)*linalg::L2<Vec>{}(rhs_normalized);
  if (!std::isfinite(norm_product) || norm_product <= T(0))
    return std::numeric_limits<T>::infinity();

  // For PSD blocks orthonormal svec makes L2 the Frobenius norm.
  T magnitude{};
  if constexpr (conic::is_cone_symmetric_v<Cone>)
    magnitude = linalg::L2<Vec>{}(cone.circ(lhs_normalized, rhs_normalized));
  else
    magnitude = linalg::constexpr_abs(
        linalg::inner_product(lhs_normalized, rhs_normalized));
  if (magnitude == T(0) && !lost_term) return T(0);
  const auto unsupported = [](T value) {
    return !std::isfinite(value) || value < std::numeric_limits<T>::min();
  };
  if (unsupported(magnitude)) return std::numeric_limits<T>::infinity();
  // lhs_scale * rhs_scale * norm_product <= 1 is the absolute regime.
  // Compare without forming that potentially overflowing product.
  const T small = std::min(lhs_scale, rhs_scale);
  const T large = std::max(lhs_scale, rhs_scale);
  if (large <= T(1) / norm_product || small <= (T(1) / norm_product) / large) {
    const T scale = lhs_scale * rhs_scale;
    const T result = magnitude * scale;
    // A zero or subnormal nonzero intermediate can lose all relative
    // precision. Fail closed instead of returning a misleading residual.
    if (unsupported(scale) || unsupported(result))
      return std::numeric_limits<T>::infinity();
    return result;
  }
  const T result = magnitude / norm_product;
  if (unsupported(result)) return std::numeric_limits<T>::infinity();
  return result;
}

/// @brief Maximum normalized Jordan norm over symmetric blocks.
/// Asymmetric blocks use the absolute primal-dual pairing.
/// Callers must establish cone membership separately.
template <class ConeVar, class... Cones>
constexpr auto cone_complementarity_residual(const std::tuple<Cones...>& cones,
                                             const ConeVar& x, const ConeVar& y)
    -> linalg::vector_element_t<ConeVar> {
  using T = linalg::vector_element_t<ConeVar>;
  static_assert(linalg::Real<T>,
                "Complementarity requires real cone coordinates");
  static_assert((std::size_t{0} + ... +
                 linalg::vector_dim_v<conic::cone_slack_t<Cones>>) ==
                    linalg::vector_dim_v<ConeVar>,
                "Cone tuple and primal/dual vector dimensions must agree");
  std::size_t start{0};
  T result{};
  const auto check = [&](const auto& cone) {
    using Cone = std::remove_cvref_t<decltype(cone)>;
    using Slack = conic::cone_slack_t<Cone>;
    constexpr std::size_t m = linalg::vector_dim_v<Slack>;
    const auto offset = start;
    start += m;
    static_assert(std::same_as<T, linalg::vector_element_t<Slack>>,
                  "Cone blocks must use the primal/dual scalar type");
    Slack lhs{};
    Slack rhs{};
    for (std::size_t j = 0; j < m; ++j) {
      lhs(j) = x(offset + j);
      rhs(j) = y(offset + j);
    }
    result = std::max(result, block_complementarity_residual(cone, lhs, rhs));
  };
  std::apply([&](const auto&... blocks) { (check(blocks), ...); }, cones);
  return result;
}

} // namespace convex
