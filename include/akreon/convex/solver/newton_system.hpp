// Copyright © 2026 Akreon LLC
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <optional>
#include <variant>
#include "akreon/convex/newton_storage.hpp"
#include "akreon/linalg/operator/ldl.hpp"

namespace convex::newton {
/// Factor that accepts a vector right-hand side for a Newton direction.
template <class F, class V>
concept VectorFactor = requires(const F& f, const V& v) { f.solve(v); };
/// Factor that accepts multiple right-hand sides for equality elimination.
template <class F, class M>
concept MatrixFactor = requires(const F& f, const M& m) { f.apply(m); };

/**
 * @brief Accumulate a matrix contribution one column at a time.
 * @param[in,out] m Destination whose layout covers every possible nonzero.
 * @param column Produces the intermediate vector for column j.
 * @param coefficient Computes entry (i, j) from i and that vector.
 * @pre The contribution must be symmetric. Visit only the stored lower
 * triangle so mirrored entries are added once.
 */
template <linalg::SymmetricMatrixContainer M>
constexpr void add_columns(M& m, auto column, auto coefficient) {
  constexpr auto N = linalg::mat_cols_v<M>;
  for (size_t j = 0; j < N; ++j) {
    const auto v = column(j);
    size_t end = N;
    if constexpr (linalg::Banded<M>) end = std::min(N, j + M::bandwidth + 1);
    if constexpr (linalg::BlockDiagonal<M>)
      end = (j / M::local_size + 1) * M::local_size;
    if constexpr (linalg::ArrowheadOperator<M>) {
      static_assert(M::local_size == 1 && M::shared_size == 1);
      if (j) end = j + 1;
    }
    for (size_t i = j; i < end; ++i) m.ref(i, j) += coefficient(i, v);
  }
}

/// @brief Add left times right to m without materializing the product.
/// @pre The product must fit the destination layout. For Schur assembly,
/// left is the equality map and right is the solved block M⁻¹Aᵀ.
template <linalg::SymmetricMatrixContainer M, class L, class R>
constexpr void add_product(M& m, const L& left, const R& right) {
  add_columns(
      m, [&](size_t j) { return linalg::get_col(right, j); },
      [&](size_t i, const auto& v) {
        linalg::matrix_scalar_t<M> sum{};
        for (size_t k = 0; k < linalg::mat_cols_v<L>; ++k)
          sum += left(i, k) * v(k);
        return sum;
      });
}

/**
 * @brief Add one cone contribution @f$F_k^T H_k F_k@f$ to the primal block.
 * @tparam Start First row of this cone in the canonical map.
 * @tparam End One past its last row.
 * @param[in,out] m Accumulator with the layout selected for the full system.
 * @param f Canonical linear map containing all cone blocks.
 * @param scaling Current cone Hessian operator, applied to one column at a
 * time.
 */
template <size_t Start, size_t End, linalg::SymmetricMatrixContainer M>
constexpr void add_cone(M& m, const auto& f, const auto& scaling) {
  using T = linalg::matrix_scalar_t<M>;
  add_columns(
      m,
      [&](size_t j) {
        linalg::Vector<T, End - Start> v{};
        for (size_t k = Start; k < End; ++k) v(k - Start) = f(k, j);
        return scaling.apply(v);
      },
      [&](size_t i, const auto& v) {
        T sum{};
        for (size_t k = Start; k < End; ++k) sum += f(k, i) * v(k - Start);
        return sum;
      });
}

/**
 * @brief Reusable LDLᵀ factor for the primal or Schur system.
 * @tparam T Real coefficient type.
 * @tparam N Matrix order fixed at compile time.
 *
 * The selected factor lives inline. Workspace is bounded by the largest
 * alternative even when the active layout is diagonal.
 */
template <class T, size_t N>
struct NewtonFactor {
  using Diag = linalg::BandedMatrix<T, N, 0>;
  using Pairs = linalg::BlockDiagonalMatrix<T, (N % 2 == 0 ? N / 2 : 1),
                                            (N % 2 == 0 ? 2 : N)>;
  using Band = linalg::BandedMatrix<T, N, 1>;
  using Arrow = linalg::ArrowheadMatrix<T, N - 1>;
  using Packed = linalg::PackedSymmetricMatrix<T, N>;
  using Factors =
      std::variant<linalg::LDL<Diag>, linalg::LDL<Pairs>, linalg::LDL<Band>,
                   linalg::LDL<Arrow>, linalg::LDL<Packed>>;

  /// @return Whether the factor passed Linalg's pivot checks.
  constexpr bool is_valid() const {
    return std::visit([](const auto& f) { return f.is_valid(); }, factor);
  }

  /// @brief Solve for one direction in the original coordinate order.
  /// @pre is_valid() is true.
  /// @param v Right-hand side in the original coordinate order.
  /// @return Solution and numerical event. Discard the solution on a fatal
  /// event.
  constexpr auto solve(const auto& v) const {
    return std::visit([&](const auto& f) { return f.solve(v); }, factor);
  }

  /// @brief Solve each column of m with the same factor.
  /// @pre is_valid() is true.
  /// @param m Matrix with one right-hand side per column.
  /// @return Solution matrix and numerical event from Linalg.
  constexpr auto apply(const auto& m) const {
    return std::visit([&](const auto& f) { return f.apply(m); }, factor);
  }

  /**
   * @brief Factor a Newton system only after assembly succeeds.
   *
   * @param layout Storage covering every possible nonzero of the system.
   * @param config Linalg pivot tolerance configuration.
   * @param assemble Callback that fills the zero-initialized matrix, including
   * any regularization. Return false to discard a partial matrix before LDLᵀ.
   * @return An empty optional if assembly aborted. Otherwise check the
   * returned factor with is_valid() before solving, since a pivot may fail.
   */
  static constexpr std::optional<NewtonFactor> try_build(StorageLayout layout,
                                                         const auto& config,
                                                         auto assemble) {
    auto make = [&](auto m) -> std::optional<NewtonFactor> {
      if (!assemble(m)) return std::nullopt;
      return std::optional<NewtonFactor>(
          std::in_place,
          Factors(std::in_place_type<linalg::LDL<decltype(m)>>, m, config));
    };
    if (layout == StorageLayout::diagonal) return make(Diag{});
    if constexpr (N >= 4 && N % 2 == 0)
      if (layout == StorageLayout::block_diagonal_2x2) return make(Pairs{});
    if (layout == StorageLayout::tridiagonal) return make(Band{});
    if (layout == StorageLayout::arrowhead) return make(Arrow{});
    return make(Packed{});
  }

  Factors factor; ///< Active factor in its native storage layout.
};

/// Order one needs only a scalar diagonal factor.
template <class T>
struct NewtonFactor<T, 1> {
  using Matrix = linalg::BandedMatrix<T, 1, 0>;

  /**
   * @brief Factor a scalar system only after assembly succeeds.
   *
   * All layouts use the same single diagonal entry.
   * @param cfg Linalg pivot tolerance configuration.
   * @param assemble Callback that fills the zero-initialized entry and
   * returns true to proceed with LDLᵀ.
   * @return An empty optional if assembly aborted. Otherwise check is_valid()
   * on the returned factor to detect a failed pivot.
   */
  static constexpr std::optional<linalg::LDL<Matrix>> try_build(StorageLayout,
                                                                const auto& cfg,
                                                                auto assemble) {
    Matrix m{};
    if (!assemble(m)) return std::nullopt;
    return linalg::LDL(m, cfg);
  }
};
} // namespace convex::newton
