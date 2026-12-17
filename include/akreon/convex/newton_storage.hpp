// Copyright © 2026 Akreon LLC
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <concepts>
#include <cstdint>
#include "akreon/convex/cone_traits.hpp"

/// Structural analysis of PD-IPM Newton systems in canonical coordinates.
namespace convex::newton {

/// @brief Storage for a symmetric Newton matrix in canonical coordinate order.
/// Several layouts can represent the same matrix. Selection uses only
/// couplings that can occur over the full solve.
enum class StorageLayout : std::uint8_t {
  diagonal,           ///< Independent scalar coordinates.
  block_diagonal_2x2, ///< Independent consecutive pairs starting at index zero.
  tridiagonal,        ///< Only neighboring coordinates can couple.
  arrowhead,          ///< Coordinate zero can couple to every other coordinate.
  packed_symmetric,   ///< Store one triangle when no narrower layout applies.
};

/**
 * @brief Summarize possible nonzeros of a symmetric matrix of order N.
 *
 * Start with every layout supported for N. Each possible off-diagonal
 * entry permanently eliminates layouts that cannot store it. Read the final
 * layout after processing every group of active coordinates.
 *
 * Separately, track connected components with a quick-find disjoint set.
 * Each merge relabels every member of one component, including coordinates
 * linked by earlier groups. At most N - 1 merges need a full label scan.
 * Inversion can introduce nonzeros anywhere within a component. The summary
 * retains component membership without storing a full adjacency matrix.
 */
template <size_t N>
struct SymmetricSparsity {
  /// Start with a diagonal matrix and one component per coordinate.
  constexpr SymmetricSparsity() {
    for (size_t i = 0; i < N; ++i) component[i] = i;
  }

  /// @brief Record the clique induced by one independently scaled group.
  /// Join every active index to the first. The distance between the first
  /// and last bounds every edge. A group of three or more contains a
  /// triangle, which rules out every narrow layout.
  constexpr void record_pairwise_couplings(const std::array<bool, N>& active) {
    size_t first = N;
    size_t last = N;
    size_t count = 0;
    for (size_t i = 0; i < N; ++i) {
      if (!active[i]) continue;
      if (count == 0) first = i;
      ++count;
      last = i;
      const auto old = component[i];
      if (old != component[first])
        for (auto& label : component)
          if (label == old) label = component[first];
    }
    if (count < 2) return;
    diagonal = false;
    tridiagonal &= last - first == 1;
    // For adjacent indices, an even start identifies an aligned pair.
    aligned_pairs &= first % 2 == 0;
    arrowhead &= count == 2 && first == 0;
  }

  /// @return The first compatible specialization, falling back to packed
  /// storage.
  constexpr StorageLayout storage_layout() const {
    if (diagonal) return StorageLayout::diagonal;
    if (tridiagonal)
      return aligned_pairs ? StorageLayout::block_diagonal_2x2
                           : StorageLayout::tridiagonal;
    if (arrowhead) return StorageLayout::arrowhead;
    return StorageLayout::packed_symmetric;
  }

  /**
   * @brief Select storage for the Schur complement @f$A M^{-1} A^T@f$.
   *
   * Two equality rows may couple if they touch the same component of M,
   * even when they have no nonzero column in common.
   * @param a Equality map with N columns when there are multiple rows.
   * @return A compatible layout. Zero and one equality bypass matrix LDLᵀ.
   */
  template <linalg::MatrixContainer A>
  constexpr StorageLayout schur_storage_layout(const A& a) const {
    constexpr auto R = linalg::mat_rows_v<A>;
    SymmetricSparsity<R> schur;
    if constexpr (R > 1) {
      for (size_t c = 0; c < N; ++c) {
        if (component[c] != c) continue;
        std::array<bool, R> active{};
        for (size_t j = 0; j < N; ++j)
          if (component[j] == c)
            for (size_t i = 0; i < R; ++i) active[i] |= a(i, j) != 0;
        schur.record_pairwise_couplings(active);
      }
    }
    return schur.storage_layout();
  }

  /// Coordinates with the same label can couple after elimination.
  std::array<size_t, N> component{};

private:
  /// No group has coupled two distinct coordinates.
  bool diagonal = true;
  /// When tridiagonal, every coupled pair starts at an even index.
  /// The block layout requires at least two complete pairs.
  bool aligned_pairs = N >= 4 && N % 2 == 0;
  /// Only adjacent coordinates can couple. Orders up to two use packed storage
  /// for such couplings.
  bool tridiagonal = N > 2;
  /// Every off-diagonal coupling touches coordinate zero.
  bool arrowhead = N > 2;
};

/**
 * @brief Bound the sparsity of the primal Newton matrix @f$F^T H F@f$.
 *
 * A diagonal cone Hessian only couples columns active in the same row.
 * Otherwise every column active in that cone may couple to every other.
 * Only exact zeros are excluded. Diagonal regularization preserves the bound.
 *
 * @param f Canonical linear map from decision variables to cone coordinates.
 * @param cones Cone blocks in the same order as the row groups of f.
 * @return A sparsity summary valid for all iterates of this problem.
 */
template <linalg::MatrixContainer F, class... K>
constexpr auto analyze_primal_sparsity(const F& f,
                                       const std::tuple<K...>& cones) {
  constexpr auto N = linalg::mat_cols_v<F>;
  SymmetricSparsity<N> primal;
  size_t start = 0;
  auto analyze_cone = [&]<class C>(const C&) {
    constexpr auto rows = linalg::vector_dim_v<conic::cone_slack_t<C>>;
    constexpr auto stride = conic::has_diagonal_hessian_v<C> ? 1 : rows;
    for (size_t r = 0; r < rows; r += stride) {
      std::array<bool, N> active{};
      for (size_t k = 0; k < stride; ++k)
        for (size_t j = 0; j < N; ++j) active[j] |= f(start + r + k, j) != 0;
      primal.record_pairwise_couplings(active);
    }
    start += rows;
  };
  std::apply([&](const auto&... k) { (analyze_cone(k), ...); }, cones);
  return primal;
}

/// Storage decisions valid while the canonical coefficients remain fixed.
struct NewtonStorage {
  StorageLayout primal; ///< Regularized cone curvature in decision coordinates.
  StorageLayout schur;  ///< Equality system after eliminating the primal step.
};

/// A const problem can supply both precomputed Newton layouts by value.
template <class Problem>
concept HasNewtonStorage = requires(const Problem& prob) {
  { prob.newton_storage() } -> std::same_as<NewtonStorage>;
};

/// @brief Determine both layouts from the finalized maps and cone types.
/// Temporary component labels live only for the duration of this call.
constexpr NewtonStorage analyze_storage(const auto& f, const auto& cones,
                                        const auto& a) {
  const auto pattern = analyze_primal_sparsity(f, cones);
  return {pattern.storage_layout(), pattern.schur_storage_layout(a)};
}
} // namespace convex::newton
