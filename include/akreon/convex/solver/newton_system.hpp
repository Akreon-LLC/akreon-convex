// Copyright © 2026 Akreon LLC
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <variant>
#include "akreon/convex/cones/psd_cone.hpp"
#include "akreon/convex/cones/rplus.hpp"
#include "akreon/convex/cones/soc.hpp"
#include "akreon/convex/newton_storage.hpp"
#include "akreon/linalg/factor/ldl.hpp"
#include "akreon/linalg/factor/symmetric_woodbury.hpp"

namespace convex::newton {
/**
 * @brief Column access to a fixed canonical map for one solve.
 * Keep row indices in ascending order to preserve dot product order.
 * Dense maps exceeding the linear workspace budget use the matrix directly.
 * The backing matrix must remain alive and unchanged throughout the solve.
 */
template <linalg::MatrixContainer Mat>
class ConeColumns {
  using T = linalg::matrix_scalar_t<Mat>;
  static constexpr size_t Rows = linalg::mat_rows_v<Mat>;
  static constexpr size_t Cols = linalg::mat_cols_v<Mat>;

public:
  /// Index exact nonzeros once, with a dense fallback on overflow.
  constexpr ConeColumns(const Mat& F) : matrix(F) {
    size_t count = 0;
    for (size_t j = 0; j < Cols; ++j) {
      for (size_t i = 0; i < Rows; ++i) {
        if (F(i, j) == T(0)) continue;
        if (count == rows.size()) return;
        rows[count++] = i;
      }
      offsets[j + 1] = count;
    }
    indexed = true;
  }

  ConeColumns(const Mat&&) = delete;

  /// Visit the coefficients of one column in cone-local coordinates.
  template <size_t Start, size_t End>
  constexpr void visit(size_t j, auto use) const {
    static_assert(Start <= End && End <= Rows);
    if (indexed) {
      for (size_t k = offsets[j]; k < offsets[j + 1]; ++k) {
        const size_t i = rows[k];
        if (Start <= i && i < End) use(i - Start, matrix(i, j));
      }
    } else {
      for (size_t i = Start; i < End; ++i) use(i - Start, matrix(i, j));
    }
  }

  /// Return the unique row shared by columns, Rows if disjoint, or
  /// nullopt if the index is incomplete or several rows are shared.
  constexpr std::optional<size_t> shared_row() const {
    if (!indexed) return {};
    std::array<bool, Rows> seen{};
    size_t shared = Rows;
    for (size_t k = 0; k < offsets[Cols]; ++k) {
      const size_t i = rows[k];
      if (seen[i]) {
        if (shared != Rows && shared != i) return {};
        shared = i;
      }
      seen[i] = true;
    }
    return shared;
  }

  constexpr bool has_disjoint_columns() const { return shared_row() == Rows; }

  /// Scan one orthant independently when a dense neighboring block
  /// exhausted the shared column index. A row with two entries requires
  /// general assembly. Commit the diagonal only after checking every row.
  template <size_t Start, size_t End, class M, class V>
  constexpr bool try_orthant(M& m,
                             const conic::OrthantScaling<V>& scaling) const {
    static_assert(End <= Rows && End - Start == linalg::vector_dim_v<V>);
    linalg::Vector<T, Cols> diagonal{};
    for (size_t i = Start; i < End; ++i) {
      bool seen = false;
      for (size_t j = 0; j < Cols; ++j) {
        const T a = matrix(i, j);
        if (a == T(0)) continue;
        if (seen) return false;
        seen = true;
        diagonal(j) += a * (scaling.weights(i - Start) * a);
      }
    }
    for (size_t j = 0; j < Cols; ++j) m.ref(j, j) += diagonal(j);
    return true;
  }

  /// Whether all columns have a complete sparse index.
  constexpr bool has_index() const { return indexed; }

  /// Accumulate F_iᵀ diag(weights) F_j over the support of column j.
  template <size_t Start, size_t End>
  constexpr T weighted_dot(size_t i, size_t j, auto weight) const {
    T sum{};
    visit<Start, End>(j, [&](size_t k, T value) {
      sum += matrix(Start + k, i) * (weight(k) * value);
    });
    return sum;
  }

  /// Apply a contiguous block of cone rows.
  template <size_t Start = 0, size_t End = Rows>
  constexpr auto apply(const linalg::Vector<T, Cols>& v) const {
    linalg::Vector<T, End - Start> result{};
    for (size_t j = 0; j < Cols; ++j)
      visit<Start, End>(j,
                        [&](size_t i, T value) { result(i) += value * v(j); });
    return result;
  }

  /// Dot one cone column with a local vector, preserving row order.
  template <size_t Start, size_t Count>
  constexpr T dot(size_t j, const linalg::Vector<T, Count>& v) const {
    T sum{};
    visit<Start, Start + Count>(
        j, [&](size_t i, T value) { sum += value * v(i); });
    return sum;
  }

  /**
   * @brief Add the stored part of column j of FᵀHF given v = HF(:,j).
   * For dense maps, traverse each row of F contiguously while preserving
   * the summation order of each dot product.
   */
  template <size_t Start, size_t Count, linalg::PackedSymmetric M>
  constexpr void add_lower_column(M& m, size_t j,
                                  const linalg::Vector<T, Count>& v) const {
    static_assert(Start + Count <= Rows && linalg::mat_cols_v<M> == Cols);
    if (indexed) {
      for (size_t i = j; i < Cols; ++i) m.ref(i, j) += dot<Start>(i, v);
      return;
    }
    linalg::Vector<T, Cols> sums{};
    for (size_t k = 0; k < Count; ++k)
      for (size_t i = j; i < Cols; ++i) sums(i) += matrix(Start + k, i) * v(k);
    for (size_t i = j; i < Cols; ++i) m.ref(i, j) += sums(i);
  }

  /// Apply the transpose of a cone block starting at row Start.
  template <size_t Start = 0, size_t Count>
  constexpr auto transpose_apply(const linalg::Vector<T, Count>& v) const {
    linalg::Vector<T, Cols> result{};
    for (size_t j = 0; j < Cols; ++j) result(j) = dot<Start>(j, v);
    return result;
  }

private:
  /// Borrowed canonical coefficients.
  const Mat& matrix;
  /// Half-open ranges into rows.
  std::array<size_t, Cols + 1> offsets{};
  /// Space for two nonzeros per row on average.
  std::array<size_t, 2 * Rows> rows{};
  /// Only complete indices may be used.
  bool indexed = false;
};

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

/// Accumulate an indexed orthant block without forming scaled columns.
template <size_t Start, size_t End, class M, class Mat, class V>
constexpr void add_indexed(M& m, const ConeColumns<Mat>& f,
                           const conic::OrthantScaling<V>& scaling) {
  static_assert(End - Start == linalg::vector_dim_v<V>);
  add_columns(
      m, [](size_t j) { return j; },
      [&](size_t i, size_t j) {
        return f.template weighted_dot<Start, End>(
            i, j, [&](size_t k) { return scaling.weights(k); });
      });
}

/// Assemble det(w) Fᵀ diag(I,-1) F + 2(Fᵀw)(Fᵀw)ᵀ.
/// Both terms contribute to the stored matrix before factorization.
template <size_t Start, size_t End, class M, class Mat, class V>
constexpr void add_indexed(M& m, const ConeColumns<Mat>& f,
                           const conic::LorentzScaling<V>& scaling) {
  using T = linalg::matrix_scalar_t<M>;
  static_assert(End - Start == linalg::vector_dim_v<V>);
  const auto z = f.template transpose_apply<Start>(scaling.x);
  add_columns(
      m, [](size_t j) { return j; },
      [&](size_t i, size_t j) {
        // Scale before multiplying coefficients so the unscaled Gram
        // product need not fit in T.
        const T weighted = f.template weighted_dot<Start, End>(
            i, j, [&](size_t k) { return scaling.diagonal(k); });
        return weighted + T(2) * z(i) * z(j);
      });
}

/**
 * @brief Add one cone contribution @f$F_k^T H_k F_k@f$ to the primal block.
 * @tparam Start First row of this cone in the canonical map.
 * @tparam End One past its last row.
 * @param[in,out] m Accumulator with the layout selected for the full system.
 * @param f Canonical linear map containing all cone blocks.
 * @param scaling Cone scaling for indexed or column-wise assembly.
 */
template <size_t Start, size_t End, linalg::SymmetricMatrixContainer M,
          class Mat>
constexpr void add_cone(M& m, const ConeColumns<Mat>& f, const auto& scaling) {
  using T = linalg::matrix_scalar_t<M>;
  if constexpr (requires { add_indexed<Start, End>(m, f, scaling); }) {
    if (f.has_index()) return add_indexed<Start, End>(m, f, scaling);
    if constexpr (requires { f.template try_orthant<Start, End>(m, scaling); })
      if (f.template try_orthant<Start, End>(m, scaling)) return;
  }
  auto column = [&](size_t j) {
    linalg::Vector<T, End - Start> v{};
    f.template visit<Start, End>(j, [&](size_t k, T value) { v(k) = value; });
    return scaling.apply(v);
  };
  if constexpr (linalg::PackedSymmetric<M>) {
    for (size_t j = 0; j < linalg::mat_cols_v<M>; ++j)
      f.template add_lower_column<Start>(m, j, column(j));
  } else {
    add_columns(m, column, [&](size_t i, const auto& v) {
      return f.template dot<Start>(i, v);
    });
  }
}

/// Assemble a single block directly when no column index is available.
template <size_t Start, size_t End, linalg::SymmetricMatrixContainer M,
          linalg::MatrixContainer Mat>
constexpr void add_cone(M& m, const Mat& F, const auto& scaling) {
  add_cone<Start, End>(m, ConeColumns(F), scaling);
}

/// A scaling opts in by defining its correction rank and accumulation rule.
template <class Scaling>
struct LowRankTraits {
  static constexpr bool supported = false;
};

template <linalg::VectorContainer V>
struct LowRankTraits<conic::OrthantScaling<V>> {
  static constexpr bool supported = true;
  static constexpr size_t rank = 0;

  template <size_t Start, size_t End>
  static constexpr void accumulate(auto& system, const auto& F,
                                   const auto& scaling) {
    add_cone<Start, End>(system.B, F, scaling);
  }
};

template <linalg::VectorContainer V>
struct LowRankTraits<conic::LorentzScaling<V>> {
  static constexpr bool supported = true;
  static constexpr size_t rank = 1;

  template <size_t Start, size_t End>
  static constexpr void accumulate(auto& system, const auto& F,
                                   const auto& scaling) {
    system.template add_lorentz<Start, End>(F, scaling);
  }
};

/// Scaling operator and numerical event cached during Newton assembly.
template <class Cone>
using CachedScaling =
    decltype(conic::cache_scaling(std::declval<const Cone&>().H(
        std::declval<const Cone&>().x0(), std::declval<const Cone&>().y0())));

template <class Cone>
using ScalingTraits =
    LowRankTraits<std::tuple_element_t<0, CachedScaling<Cone>>>;

template <class T, class Cone>
constexpr bool supports_low_rank() {
  if constexpr (requires { typename ScalingTraits<Cone>; }) {
    using V = conic::cone_slack_t<Cone>;
    return ScalingTraits<Cone>::supported &&
           std::same_as<V, linalg::Vector<T, linalg::vector_dim_v<V>>>;
  } else return false;
}

/// A single unsupported block requires ordinary assembly for the whole product.
template <class T, class... C>
constexpr size_t product_rank(std::type_identity<std::tuple<C...>>) {
  if constexpr ((supports_low_rank<T, C>() && ...))
    return (0 + ... + ScalingTraits<C>::rank);
  else return 0;
}

/// Require tol ≥ √ε without approximating tiny roots in constant evaluation.
template <class T>
constexpr bool supports_low_rank_tolerance(T tol) {
  return tol > T(0) && tol >= std::numeric_limits<T>::epsilon() / tol;
}

enum class NewtonStrategy { STRUCTURED, SYMMETRIC_WOODBURY };

/// Assembly choice for one solve. A rejected update retries ordinary assembly.
struct NewtonPlan {
  NewtonStrategy strategy{
      NewtonStrategy::STRUCTURED}; ///< Initial assembly strategy.
  /// Global row requiring an extra rank-one correction when present.
  std::optional<size_t> shared_row{};
};

template <size_t N, size_t Rank>
inline constexpr bool eligible_rank = N >= 3 && Rank > 0 && Rank < N;

/// Keep narrower layouts and avoid a reduced system as large as the primal.
template <size_t Rank, class Mat>
constexpr NewtonPlan select_plan(const ConeColumns<Mat>& F,
                                 StorageLayout layout, const auto& config) {
  constexpr size_t N = linalg::mat_cols_v<Mat>;
  if constexpr (!eligible_rank<N, Rank>) return {};
  if (layout != StorageLayout::packed_symmetric) return {};
  const auto tol = std::min(
      {config.primal_feas_tol, config.dual_feas_tol, config.duality_gap_tol});
  if (!supports_low_rank_tolerance(tol)) return {};
  const auto shared = F.shared_row();
  if (!shared) return {};
  if (*shared == linalg::mat_rows_v<Mat>)
    return {NewtonStrategy::SYMMETRIC_WOODBURY};
  if (Rank + 1 >= N) return {};
  return {NewtonStrategy::SYMMETRIC_WOODBURY, *shared};
}

/// Keep weak signed diagonal entries in a small Schur complement.
/// In interior/border order the full matrix is [H C; Cᵀ G].
/// H uses identity placeholders at border indices to retain static shapes.
template <class T, size_t N, size_t Rank>
struct BorderedSystem {
  using V = linalg::Vector<T, N>;
  using Diag = linalg::BandedMatrix<T, N, 0>;
  using Small = linalg::PackedSymmetricMatrix<T, Rank>;
  using Interior = linalg::SymmetricWoodbury<linalg::LDL<Diag>, Rank>;
  Interior interior; ///< Factor of H with the border decoupled.
  std::array<size_t, Rank> indices{}; ///< Original border coordinates.
  size_t count{};                     ///< Active prefix of the border.
  std::array<V, Rank> W{};            ///< Columns of H⁻¹C, zero on the border.
  std::optional<linalg::LDL<Small>> schur; ///< G − CᵀW, padded with identity.

  constexpr bool is_valid() const {
    return interior.is_valid() &&
           (!count || (schur && schur->is_valid() && schur->is_pd()));
  }

  /// A border projection can overflow even when the answer fits.
  constexpr std::tuple<V, linalg::NumericalEvent> solve(const V& b) const {
    const auto result = solve_once(b);
    if (std::get<1>(result) != linalg::NumericalEvent::NONFINITE_SOLUTION)
      return result;
    T scale{};
    for (T value : b) scale = std::max(scale, linalg::constexpr_abs(value));
    if (!(scale > T(1)) || !std::isfinite(scale)) return result;
    V normalized{};
    for (size_t i = 0; i < N; ++i) normalized(i) = b(i) / scale;
    auto [x, event] = solve_once(normalized);
    if (linalg::is_fatal_event(event)) return result;
    for (size_t i = 0; i < N; ++i) {
      auto& value = x(i);
      value *= scale;
      if (!std::isfinite(value)) return result;
    }
    return {x, event};
  }

private:
  constexpr std::tuple<V, linalg::NumericalEvent> solve_once(const V& b) const {
    if (!is_valid())
      return std::tuple(V{}, linalg::NumericalEvent::FACTORIZATION_FAILED);
    auto rhs = b;
    linalg::Vector<T, Rank> reduced{};
    for (size_t k = 0; k < count; ++k) {
      rhs(indices[k]) = 0;
      reduced(k) = b(indices[k]) - linalg::inner_product(W[k], b);
    }
    auto [x, event] = interior.solve(rhs);
    if (!count || linalg::is_fatal_event(event)) return std::tuple(x, event);
    const auto [y, status] = schur->solve(reduced);
    if (linalg::is_fatal_event(status)) return std::tuple(V{}, status);
    for (size_t j = 0; j < N; ++j) {
      for (size_t k = 0; k < count; ++k) x(j) -= W[k](j) * y(k);
      if (!std::isfinite(x(j)))
        return std::tuple(V{}, linalg::NumericalEvent::NONFINITE_SOLUTION);
    }
    for (size_t k = 0; k < count; ++k) x(indices[k]) = y(k);
    return std::tuple(x, event);
  }

public:
  constexpr auto apply(const auto& B) const {
    constexpr size_t cols =
        linalg::mat_cols_v<std::remove_cvref_t<decltype(B)>>;
    using Result = linalg::Matrix<T, N, cols>;
    Result X{};
    for (size_t j = 0; j < cols; ++j) {
      const auto [x, event] = solve(linalg::get_col(B, j));
      if (linalg::is_fatal_event(event)) return std::tuple(Result{}, event);
      for (size_t i = 0; i < N; ++i) X(i, j) = x(i);
    }
    return std::tuple(X, linalg::NumericalEvent::NONE);
  }
};

/**
 * @brief Reusable factor for the primal or Schur system.
 * @tparam T Real coefficient type.
 * @tparam N Matrix order fixed at compile time.
 *
 * The selected factor lives inline. Workspace is bounded by the largest
 * alternative even when the active layout is diagonal.
 */
template <class T, size_t N, size_t Rank = 1>
struct NewtonFactor {
  using Diag = linalg::BandedMatrix<T, N, 0>;
  using Pairs = linalg::BlockDiagonalMatrix<T, (N % 2 == 0 ? N / 2 : 1),
                                            (N % 2 == 0 ? 2 : N)>;
  using Band = linalg::BandedMatrix<T, N, 1>;
  using Arrow = linalg::ArrowheadMatrix<T, N - 1>;
  using Packed = linalg::PackedSymmetricMatrix<T, N>;
  template <class... Extra>
  using Storage =
      std::variant<linalg::LDL<Diag>, linalg::LDL<Pairs>, linalg::LDL<Band>,
                   linalg::LDL<Arrow>, linalg::LDL<Packed>, Extra...>;
  using LowRank = linalg::SymmetricWoodbury<linalg::LDL<Diag>, Rank>;
  using Factors = Storage<LowRank, BorderedSystem<T, N, Rank>,
                          BorderedSystem<T, N, Rank + 1>>;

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

  /// Active factor in its native storage layout.
  Factors factor;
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
