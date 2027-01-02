/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "akreon/convex/canonical_form_builder.hpp"
#include "akreon/convex/convex_traits.hpp"
#include "akreon/convex/functions/norm.hpp"
#include "akreon/convex/functions/square.hpp"
#include "akreon/convex/sum.hpp"
#include "akreon/linalg/factor/cholesky.hpp"
#include "weighted_sum.hpp"

namespace convex {

/**
 * @brief Build a convex quadratic of a scalar affine expression.
 *
 * 0.5 p x^2 + q x + r
 */
template <linalg::Field T>
struct ScalarQuadForm {
  /// @brief Scalar domain and codomain.
  using Space = linalg::Matrix<T, 1, 1>;
  /// Scalar output space.
  using Singleton = Space;

  /**
   * @brief Build the scalar quadratic by squaring a scaled affine expression.
   *
   * @param p Nonnegative quadratic coefficient.
   * @param q Linear coefficient.
   * @param r Constant offset.
   * @param x Scalar affine expression.
   *
   * @return 0.5 p x^2 + q x + r
   */
  template <AtomLike Var>
  constexpr auto operator()(T p, T q, T r, const Var& x) {
    static_assert(
        std::same_as<dom_space_t<meta_codom_t<atom_meta_t<Var>>>, Space>,
        "Scalar quad form requires scalar codomain");
    static_assert(is_fn_type_v<Var> || is_index_type_v<Var>,
                  "Scalar quad form must operate on scalar affine atoms");

    const T alpha = linalg::sqrt_or(T(0.5) * p);
    const auto scaled_x = x.mul(alpha);
    const auto quadratic = Square(scaled_x);
    const auto linear = x.mul(q);

    const auto sum = Sum(quadratic, linear);
    return sum.add(r);
  }

  /**
   * @brief Build the scalar quadratic with zero offset.
   *
   * @param p Nonnegative quadratic coefficient.
   * @param q Linear coefficient.
   * @param x Scalar affine expression.
   *
   * @return 0.5 p x^2 + q x
   */
  template <AtomLike Var>
  constexpr auto operator()(T p, T q, const Var& x) {
    return this->operator()(p, q, T(0), x);
  }
};

/**
 * @brief Build a convex quadratic of a vector variable.
 *
 * 0.5 x^T P x + q^T x + r
 *
 * The dense overload uses one squared norm with 0.5 P = L L^T.
 * Use from_factors() when P is available as diag(d²) + uuᵀ.
 */
template <linalg::RnSpace Space>
struct QuadForm {
  /// @brief Scalar type of the variable.
  using T = linalg::space_type_t<Space>;
  /// Number of coordinates in the variable.
  static constexpr std::size_t N = linalg::space_dim_v<Space>;

  /// @brief Dense Hessian.
  using Mat = linalg::Matrix<T, N, N>;

  /// @brief Coefficient and factor vectors.
  using Vec = linalg::Vector<T, N>;

  /// @brief Scalar output space.
  using Singleton = linalg::Matrix<T, 1, 1>;

  /**
   * @brief Build a quadratic directly from diagonal and rank-one factors.
   *
   * The objective is (‖diag(d)x‖² + (uᵀx)²)/2 + qᵀx + r.
   * This avoids forming P and factoring P/2. Each square has its own
   * lift, so the conic program has one more auxiliary variable than
   * the dense overload. Less setup work can mean a larger Newton system.
   *
   * @param d Diagonal factor. Its entries are squared in the Hessian.
   * @param u Direction of the rank-one term uuᵀ.
   * @param q Linear coefficients.
   * @param r Constant offset.
   * @param x Vector variable, including its affine map.
   * @return Quadratic expression with Hessian diag(d²) + uuᵀ in x.
   * @note Both factors may contain signed or zero entries.
   */
  template <AtomLike Var>
  [[nodiscard]] static constexpr auto from_factors(const Vec& d, const Vec& u,
                                                   const Vec& q, T r,
                                                   const Var& x) {
    static_assert(N > 1 && is_var_type_v<Var>);
    static_assert(
        std::same_as<dom_space_t<meta_codom_t<atom_meta_t<Var>>>, Space>);
    const auto scaled = x.scale(linalg::inv_sqrt2_v<T> * d);
    const auto norm =
        Norm<NormMeta<Space, Singleton>, decltype(scaled), linalg::L2<Vec>>(
            scaled);
    return Sum(Square(norm), Square(x.dot(linalg::inv_sqrt2_v<T> * u)),
               x.dot(q))
        .add(r);
  }

  /**
   * @brief Factor half the Hessian and square the resulting Euclidean norm.
   *
   * 0.5 x^T P x = x^T L L^T x
   *
   * @param P Symmetric positive semidefinite Hessian.
   * @param q Linear coefficients.
   * @param r Constant offset.
   * @param x Vector variable, including its affine map.
   *
   * @return 0.5 x^T P x + q^T x + r
   */
  template <AtomLike Var>
  constexpr auto operator()(const Mat& P, const Vec& q, T r, const Var& x) {
    static_assert(N > 1,
                  "Use ScalarQuadForm<T> for scalar quadratic expressions");
    static_assert(is_var_type_v<Var>, "Quad form must operate on a var type");
    static_assert(
        std::same_as<dom_space_t<meta_codom_t<atom_meta_t<Var>>>, Space>,
        "Invalid quad operator mismatch on vector types");

    const auto chol = linalg::Cholesky<Mat>(T(0.5) * P);
    AK_ASSERT(chol.is_valid() && chol.is_psd() && "Chol(P) is not PSD");

    const auto LT_x = x.mul(linalg::transpose(chol.G()));
    const auto l2 =
        Norm<NormMeta<Space, Singleton>, Var, linalg::L2<Vec>>(LT_x);
    const auto quadratic = Square(l2);
    const auto weighted_sum = WeightedSum<Space>()(q, x);

    const auto sum = Sum(quadratic, weighted_sum);
    return sum.add(r);
  }

  /**
   * @brief Build the vector quadratic with zero offset.
   *
   * @param P Symmetric positive semidefinite Hessian.
   * @param q Linear coefficients.
   * @param x Vector variable, including its affine map.
   *
   * @return 0.5 x^T P x + q^T x
   */
  template <AtomLike Var>
  constexpr auto operator()(const Mat& P, const Vec& q, const Var& x) {
    return this->operator()(P, q, T(0), x);
  }
};

/**
 * @brief make scalar quad form with domain deduced from the scalar affine atom
 *
 * @param p Nonnegative scalar quadratic coefficient.
 * @param q scalar linear coefficient
 * @param r scalar constant offset
 * @param x scalar affine atom
 *
 * @return 0.5 p x^2 + q x + r
 */
template <AtomLike Var>
constexpr auto make_scalar_quad_form(
    const dom_type_t<meta_codom_t<atom_meta_t<Var>>>& p,
    const dom_type_t<meta_codom_t<atom_meta_t<Var>>>& q,
    const dom_type_t<meta_codom_t<atom_meta_t<Var>>>& r, const Var& x) {
  using T = dom_type_t<meta_codom_t<atom_meta_t<Var>>>;
  return ScalarQuadForm<T>()(p, q, r, x);
}

/**
 * @brief make scalar quad form without constant offset
 *
 * @param p Nonnegative scalar quadratic coefficient.
 * @param q scalar linear coefficient
 * @param x scalar affine atom
 *
 * @return 0.5 p x^2 + q x
 */
template <AtomLike Var>
constexpr auto make_scalar_quad_form(
    const dom_type_t<meta_codom_t<atom_meta_t<Var>>>& p,
    const dom_type_t<meta_codom_t<atom_meta_t<Var>>>& q, const Var& x) {
  using T = dom_type_t<meta_codom_t<atom_meta_t<Var>>>;
  return ScalarQuadForm<T>()(p, q, x);
}

/**
 * @brief make quadratic form with domain deduced from the variable atom
 *
 * @param P Symmetric positive semidefinite Hessian.
 * @param q Linear coefficients.
 * @param r Constant offset.
 * @param x decision variable atom
 *
 * @return 0.5 x^T P x + q^T x + r
 */
template <AtomLike Var>
constexpr auto make_quad_form(
    const linalg::Matrix<dom_type_t<meta_codom_t<atom_meta_t<Var>>>,
                         dom_size_v<meta_codom_t<atom_meta_t<Var>>>,
                         dom_size_v<meta_codom_t<atom_meta_t<Var>>>>& P,
    const linalg::Vector<dom_type_t<meta_codom_t<atom_meta_t<Var>>>,
                         dom_size_v<meta_codom_t<atom_meta_t<Var>>>>& q,
    const dom_type_t<meta_codom_t<atom_meta_t<Var>>>& r, const Var& x) {
  using Space = dom_space_t<meta_codom_t<atom_meta_t<Var>>>;
  return QuadForm<Space>()(P, q, r, x);
}

/**
 * @brief make quadratic form without constant offset
 *
 * @param P Symmetric positive semidefinite Hessian.
 * @param q Linear coefficients.
 * @param x decision variable atom
 *
 * @return 0.5 x^T P x + q^T x
 */
template <AtomLike Var>
constexpr auto make_quad_form(
    const linalg::Matrix<dom_type_t<meta_codom_t<atom_meta_t<Var>>>,
                         dom_size_v<meta_codom_t<atom_meta_t<Var>>>,
                         dom_size_v<meta_codom_t<atom_meta_t<Var>>>>& P,
    const linalg::Vector<dom_type_t<meta_codom_t<atom_meta_t<Var>>>,
                         dom_size_v<meta_codom_t<atom_meta_t<Var>>>>& q,
    const Var& x) {
  using Space = dom_space_t<meta_codom_t<atom_meta_t<Var>>>;
  return QuadForm<Space>()(P, q, x);
}

} // namespace convex
