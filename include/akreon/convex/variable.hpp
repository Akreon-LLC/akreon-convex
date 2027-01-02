/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <tuple>
#include "atom.hpp"

#include "canonical_form_builder.hpp"
#include "akreon/linalg/assert.hpp"
#include "akreon/linalg/linalg_util.hpp"
#include "akreon/convex/solver_config.hpp"
#include "convex_traits.hpp"
#include "akreon/linalg/operator/operator_traits.hpp"

namespace convex {

/// @brief alias for nominal vector/matrix variable domain
template <linalg::RnSpace Dom>
using VarDom = ConvexDomain<Dom, VarType::FREE>;

/// @brief alias for nominal vector/matrix variable meta
template <linalg::RnSpace Dom>
using VarMeta = ConvexAtomMeta<VarDom<Dom>, VarDom<Dom>, CurvatureType::AFFINE>;

/// @brief alias for nominal nonnegative vector/matrix variable domain
template <linalg::RnSpace Dom>
using NonnegVarDom = ConvexDomain<Dom, VarType::NONNEG>;

/// @brief alias for nominal nonnegative vector/matrix variable meta
template <linalg::RnSpace Dom>
using NonnegVarMeta =
    ConvexAtomMeta<NonnegVarDom<Dom>, NonnegVarDom<Dom>, CurvatureType::AFFINE>;

/// @brief alias for nominal positive vector/matrix variable domain
template <linalg::RnSpace Dom>
using PosVarDom = ConvexDomain<Dom, VarType::POS>;

/// @brief alias for nominal positive vector/matrix variable meta
template <linalg::RnSpace Dom>
using PosVarMeta =
    ConvexAtomMeta<PosVarDom<Dom>, PosVarDom<Dom>, CurvatureType::AFFINE>;

/// @brief alias for nominal nonpositive vector/matrix variable domain
template <linalg::RnSpace Dom>
using NonposVarDom = ConvexDomain<Dom, VarType::NONPOS>;

/// @brief alias for nominal nonpositive vector/matrix variable meta
template <linalg::RnSpace Dom>
using NonposVarMeta =
    ConvexAtomMeta<NonposVarDom<Dom>, NonposVarDom<Dom>, CurvatureType::AFFINE>;

/// @brief alias for nominal negative vector/matrix variable domain
template <linalg::RnSpace Dom>
using NegVarDom = ConvexDomain<Dom, VarType::NEG>;

/// @brief alias for nominal negative vector/matrix variable meta
template <linalg::RnSpace Dom>
using NegVarMeta =
    ConvexAtomMeta<NegVarDom<Dom>, NegVarDom<Dom>, CurvatureType::AFFINE>;

/// @brief alias for nominal psd matrix variable domain
template <linalg::SquareMatrix Mat>
using SymMatVarDom = ConvexDomain<linalg::SymmetricMatrix<Mat>, VarType::PSD>;

/// @brief alias for nominal psd matrix
template <linalg::SquareMatrix Mat>
using SymMatVarMeta =
    ConvexAtomMeta<SymMatVarDom<Mat>, SymMatVarDom<Mat>, CurvatureType::AFFINE>;

template <typename Meta, typename Child>
  requires(dom_size_v<meta_dom_t<Meta>> == 1)
struct ScalarView : Atom<Meta, ScalarView<Meta, Child>, Child> {
  /// @brief extract aliases from types above useful for this class
  using BaseT = Atom<Meta, ScalarView<Meta, Child>, Child>;
  using typename BaseT::Domain;
  using typename BaseT::T;

  static constexpr std::size_t N = dom_size_v<meta_dom_t<atom_meta_t<Child>>>;

  using SelMatT = linalg::RowVector<T, N>;
  using TransT = linalg::Vector<T, 1>;

  /// Select one coordinate of the original decision vector.
  constexpr explicit ScalarView(std::size_t idx, const Child& child)
      : ScalarView(child, affine::make_selector_map<SelMatT>(idx)) {}

  /// Store a scalar affine map already expressed in decision coordinates.
  constexpr explicit ScalarView(const Child& child,
                                const affine::AffineMap<SelMatT>& projection)
      : BaseT(std::make_tuple(child)), map(projection) {
    static_assert(is_var_type_v<Child>);
  }

  /// Scale both the row and its constant offset.
  constexpr auto mul(T alpha) const {
    affine::AffineMap<SelMatT> new_map(alpha * map.linear_part(),
                                       alpha * map.translation());
    return ScalarView(std::get<0>(this->children), new_map);
  }

  /// Support compile-time scaling of weighted sums.
  template <T Scalar>
  constexpr auto mul() const {
    return mul(Scalar);
  }

  /**
   * @brief add (scalar)
   *
   * @param beta (scalar)
   *
   * @return new var (updated map)
   */
  constexpr auto add(T beta) const {
    affine::AffineMap<SelMatT> new_map(map.linear_part(),
                                       TransT{beta} + map.translation());
    return ScalarView(std::get<0>(this->children), new_map);
  }

  /**
   * @brief canonicalize
   *
   * @param builder (cone block builder)
   *
   * @return new cone block builder
   */
  template <AtomType Type, conic::BuilderLike Builder>
  constexpr auto canonicalize_impl(const Builder& builder) const {
    const auto cb = builder.cb;
    return conic::make_builder<conic::builder_dom_t<Builder>>(
        map, cb, builder.eq_map, builder.canonical_trace);
  }

  /// Row and offset used directly by canonicalization.
  affine::AffineMap<SelMatT> map;
};

/**
 * @brief variable atom
 *
 * Holds the decision var in R^n
 */
template <typename Meta>
struct Variable : Atom<Meta, Variable<Meta>> {
  /// @brief extract aliases from types above useful for this class
  using BaseT = Atom<Meta, Variable<Meta>>;
  using BaseT::DomSign;
  using BaseT::N;
  using typename BaseT::Domain;
  using typename BaseT::T;

  using LinearMatT = linalg::Matrix<T, N, N>;
  using TransT = linalg::Vector<T, N>;

  using ScalarDom = ConvexDomain<linalg::RowVector<T, 1>, DomSign>;
  using ScalarMeta =
      ConvexAtomMeta<ScalarDom, ScalarDom, CurvatureType::AFFINE>;
  using ScalarViewT = ScalarView<ScalarMeta, Variable<Meta>>;

  /**
   * @brief CTOR (default)
   */
  constexpr explicit Variable()
      : BaseT(), map(affine::make_map_id<LinearMatT>()) {}

  /**
   * @brief CTOR
   *
   * @param linear map in
   */
  constexpr explicit Variable(const affine::AffineMap<LinearMatT>& map_in)
      : BaseT(), map(map_in) {}

  /**
   * @brief Select one coordinate of the affine variable.
   *
   * @param idx Zero-based coordinate index less than N.
   *
   * @return ScalarView of var at index
   */
  constexpr ScalarViewT operator()(std::size_t idx) const {
    AK_ASSERT(idx < N && "Variable index out of bounds");
    affine::AffineMap<linalg::RowVector<T, N>> scalar_map(
        linalg::as_row_matrix(this->map.linear_part().row(idx)),
        this->map.translation()(idx));
    return ScalarViewT(*this, scalar_map);
  }

  /**
   * @brief Project this affine variable onto a weighted scalar.
   *
   * @param q Weights in the output coordinates of this variable.
   * @return For x = Az + b, the scalar view (qᵀA)z + qᵀb.
   * Signed weights can change the sign even for a nonnegative variable.
   */
  [[nodiscard]] constexpr auto dot(const TransT& q) const {
    using Projection = ScalarView<VarMeta<linalg::RowVector<T, 1>>, Variable>;
    const affine::AffineMap<linalg::RowVector<T, N>> row(
        linalg::as_row_vector(q));
    return Projection(*this, row.compose(map));
  }

  /**
   * @brief Scale each output coordinate of x = Az + b by its weight.
   *
   * @param weights Signed diagonal entries, including zeros.
   * @return diag(weights) (Az + b), computed in O(N²) by scaling rows.
   */
  [[nodiscard("Use the scaled variable")]]
  constexpr auto scale(const TransT& weights) const {
    auto A = map.linear_part();
    auto b = map.translation();
    for (std::size_t i = 0; i < N; ++i) {
      b(i) *= weights(i);
      for (std::size_t j = 0; j < N; ++j) A(i, j) *= weights(i);
    }
    // Signed weights can reverse the sign of any output coordinate.
    using Scaled = Variable<VarMeta<dom_space_t<Domain>>>;
    return Scaled(affine::AffineMap<LinearMatT>(A, b));
  }

  /**
   * @brief Multiply every output coordinate by a scalar.
   * @param alpha Scalar multiplier.
   * @return For x = Az + b, the variable alpha (Az + b).
   */
  constexpr Variable mul(T alpha) const {
    return Variable(affine::AffineMap<LinearMatT>(alpha * map.linear_part(),
                                                  alpha * map.translation()));
  }

  /**
   * @brief Apply a linear transformation to the affine variable.
   * @param M Left multiplier in the output coordinates.
   * @return For x = Az + b, the variable (MA)z + Mb.
   */
  constexpr Variable mul(const LinearMatT& M) const {
    return Variable(affine::AffineMap<LinearMatT>(M).compose(map));
  }

  /**
   * @brief add (scalar)
   *
   * @param beta (scalar)
   *
   * @return new var (updated map)
   */
  constexpr auto add(const TransT& beta) const {
    affine::AffineMap<LinearMatT> new_map(map.linear_part(),
                                          TransT{beta} + map.translation());
    return Variable(new_map);
  }

  /**
   * @brief canonicalize
   *
   * Almost treated as a no-op as var will always be leaf node but need to pass
   * its map and cone block
   *
   * @param builder (CanonicalFormBuilder)
   *
   * @return cone block builder (new)
   */
  template <AtomType Type, conic::BuilderLike Builder>
  constexpr auto canonicalize_impl(const Builder& builder) const {
    return conic::make_builder<conic::builder_dom_t<Builder>>(
        map, builder.cb, builder.eq_map, builder.canonical_trace);
  }

  /**
   * @brief split
   *
   * x -> (x(0), x(1), ...) tuple
   *
   * @return tuple(ScalarViews...)
   */
  constexpr auto split() const {
    auto form_tup = [this]<std::size_t... Is>(std::index_sequence<Is...>) {
      return std::make_tuple(((*this)(Is))...);
    };
    return form_tup(std::make_index_sequence<N>{});
  }

  /**
   * @brief add_var_block
   *
   * Instead of canonicalization adding the variable to the block it is treated
   * specially by this function to manually add it to F
   *
   * @param builder (CanonicalFormBuilder)
   *
   * @return new cone block builder
   */
  template <AtomType Type, conic::BuilderLike Builder>
  constexpr auto add_var_block(const Builder& builder) const {
    const auto child_builder = this->template canonicalize<Type>(builder);
    return child_builder;
  }

  /** @brief member vars */
  affine::AffineMap<LinearMatT> map;
};

} // namespace convex
