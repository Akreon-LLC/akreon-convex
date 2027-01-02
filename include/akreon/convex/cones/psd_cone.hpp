/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "cone.hpp"
#include "akreon/linalg/operator/quadratic_rep.hpp"
#include "akreon/linalg/space/symmetric_matrix_space.hpp"
#include "akreon/linalg/function/matrix_inverse.hpp"
#include "akreon/linalg/function/matrix_sqrt.hpp"

namespace conic {

/**
 * @brief Circ - Jordan map/product for the PSD cone
 *
 * X circ Y = 0.5 (X Y + Y X)
 */
template <linalg::VectorContainer Vec, std::size_t N>
struct PSDCirc {
  /// @brief types and size extraction
  using T = linalg::vector_element_t<Vec>;

  /**
   * @brief circ (jordan map/product)
   *
   * X circ Y = 0.5 (X Y + Y X)
   *
   * @param x in K
   * @param y in K^*
   *
   * @return x circ y (vector)
   */
  constexpr auto operator()(const Vec& x, const Vec& y) const {
    const auto X = linalg::make_smat<N>(x);
    const auto Y = linalg::make_smat<N>(y);
    return linalg::get_svec(T(0.5) * (X * Y + Y * X));
  }
};

/** @brief psd cone class
 *
 * svec(X) in S^n_+
 */
template <linalg::VectorContainer Slack, std::size_t N>
struct PositiveSemidefiniteCone
    : public Cone<Slack, PositiveSemidefiniteCone<Slack, N>,
                  ConeType::SYMMETRIC> {
  /// @brief bring into scope alias from cone base
  using ConeBase =
      Cone<Slack, PositiveSemidefiniteCone<Slack, N>, ConeType::SYMMETRIC>;

  /// @brief helpers to get T and M
  using ConeBase::eps;
  using ConeBase::M;
  using typename ConeBase::HessianMat;
  using typename ConeBase::T;

  static_assert(M == N * (N + 1) / 2,
                "Encoded dim for PSD Cone does not align with slack dim");

  /// @brief Ambient vector space of real symmetric matrices.
  using ambient_space = linalg::SymmetricMatrixSpace<T, N>;
  /// @brief Canonical matrix representation of an ambient-space element.
  using element_type = linalg::space_element_t<ambient_space>;

  /**
   * @brief Closed-cone membership, including semidefinite boundary elements.
   *
   * Uses the element's numerical PSD classification and tolerance. In contrast,
   * in_cone() checks the positive-definite interior required by the solver.
   */
  static constexpr bool contains(const element_type& element) {
    return element.is_psd();
  }

  /**
   * @brief default x in K
   *
   * @return x
   */
  constexpr Slack x0_impl() const { return e_impl(); }

  /**
   * @brief default y in K^*
   *
   * @return y
   */
  constexpr Slack y0_impl() const { return e_impl(); }

  /**
   * @brief x in K check
   *
   * @param x in K
   *
   * @return T/F
   */
  constexpr bool in_cone_impl(const Slack& x) const {
    const auto X = linalg::make_smat<N, Slack>(x);
    const linalg::Cholesky chol(X);
    return chol.is_pd();
  }

  /**
   * @brief y in K^* check
   *
   * @param y in K^*
   *
   * @return T/F
   */
  constexpr bool in_dual_cone_impl(const Slack& y) const {
    return in_cone_impl(y);
  }

  /**
   * @brief alpha_max (fraction to boundary)
   *
   * sigma(alpha) = frac{1}{sup{alpha | (x + alpha p in K)}}
   *
   * X + alpha P in S^n_++
   * X + alpha P = [
   *  X^{1/2} (I + alpha X^{-1/2} P X^{-1/2}) X^{1/2}
   * ]
   * let U = X^{-1/2} P X^{-1/2} we want I + alpha U >= 0
   * I + alpha U >= 0 iff 1 + alpha lambda_i(U) >= 0 for all i
   *
   * alpha_max = cases{
   *  +inf, if lambda_i(U) >= 0 for all i
   *  -frac{1}{lambda_min(U)} else
   * }
   *
   * @param x in K
   * @param p in E
   *
   * @return alpha_max
   */
  constexpr T alpha_max_impl(const Slack& x,
                             const linalg::Vector<T, M>& p) const {
    constexpr T eta{0.99};
    if (in_cone_impl(x + p)) return eta;

    constexpr std::size_t steps{64};
    T lo{0}, hi{1};
    for (std::size_t i = 0; i < steps; ++i) {
      const T mid = T(0.5) * (lo + hi);
      if (in_cone_impl(x + mid * p)) lo = mid;
      else hi = mid;
    }
    return eta * lo;
  }

  /**
   * @brief alpha_max dual (fraction to dK^*)
   *
   * @param y in K^*
   * @param p in E^*
   *
   *
   * @return alpha_max (dual)
   */
  constexpr T alpha_max_dual_impl(const Slack& y,
                                  const linalg::Vector<T, M>& p) const {
    return alpha_max_impl(y, p);
  }

  /**
   * @brief hessian
   *
   * F(w) = -log det(w)
   * F'(w) = - w^{-1}
   * F''(w) = P(w^{-1})
   *
   * F''(w) x = y
   *
   * @param x in K
   * @param y in K^*
   *
   * @return (H, event)
   */
  constexpr auto H_impl(const Slack& x, const Slack& y) const {
    const auto [w, event] = w_impl(x, y);
    if (linalg::is_fatal_event(event))
      return std::tuple(
          linalg::QuadraticRep<HessianMat, PSDCirc<Slack, N>>(e_impl()), event);
    const auto [w_inv, inv_event] = inv_impl(w);
    if (linalg::is_fatal_event(inv_event))
      return std::tuple(
          linalg::QuadraticRep<HessianMat, PSDCirc<Slack, N>>(e_impl()),
          inv_event);
    const auto out_event = (event != linalg::NumericalEvent::NONE ||
                            inv_event != linalg::NumericalEvent::NONE)
                               ? linalg::NumericalEvent::NUMERICAL_SAFEGUARD
                               : linalg::NumericalEvent::NONE;
    return std::tuple(
        linalg::QuadraticRep<HessianMat, PSDCirc<Slack, N>>(w_inv), out_event);
  }

  /**
   * @brief grad (jacobian)
   *
   * F'(x) = -x^{-1}
   *
   * @param x in K or y in K^*
   *
   * @return (F'(x), event)
   */
  constexpr auto grad_impl(const Slack& x) const {
    const auto [x_inv, event] = inv_impl(x);
    return std::tuple(T(-1) * x_inv, event);
  }

  /**
   * @brief barrier param
   *
   * @return nu (matrix order N, the degree of det(X))
   */
  constexpr T nu_impl() const { return static_cast<T>(N); }

  /**
   * @brief e (jordan identity)
   *
   * e = I
   *
   * @return e
   */
  constexpr auto e_impl() const {
    Slack x{};
    std::size_t k{0};
    for (std::size_t i = 0; i < N; ++i)
      for (std::size_t j = 0; j <= i; ++j, ++k)
        if (i == j) x(k) = T(1);
    return x;
  }

  /// Jordan square root in symmetric-vector coordinates.
  constexpr auto sqrt_impl(const Slack& x) const {
    const auto matrix = linalg::make_smat<N>(x);
    const auto [root, inv_root, event] =
        linalg::MatrixSqrt<decltype(matrix)>()(matrix);
    return std::tuple(linalg::get_svec(root), event);
  }

  /**
   * @brief w (self-scaled point)
   *
   * W = X^{1/2} (X^{1/2} Y X^{1/2})^{-1/2} X^{1/2}
   *
   * @param x in K
   * @param y in K^*
   *
   * @return (w, event)
   */
  constexpr auto w_impl(const Slack& x, const Slack& y) const {
    Slack w{};
    const auto X = linalg::make_smat<N, Slack>(x);
    const auto [X_sqrt, X_inv_sqrt, event1] =
        linalg::MatrixSqrt<decltype(X)>()(X);
    if (linalg::is_fatal_event(event1)) return std::tuple(w, event1);
    (void)X_inv_sqrt;

    const auto Y = linalg::make_smat<N, Slack>(y);
    const auto U = linalg::symmetric_part(X_sqrt * (Y * X_sqrt));
    const auto [U_sqrt, U_inv_sqrt, event2] =
        linalg::MatrixSqrt<decltype(U)>()(U);
    if (linalg::is_fatal_event(event2)) return std::tuple(w, event2);
    (void)U_sqrt;

    w = linalg::get_svec(
        linalg::symmetric_part(X_sqrt * (U_inv_sqrt * X_sqrt)));
    const auto out_event = (event1 != linalg::NumericalEvent::NONE ||
                            event2 != linalg::NumericalEvent::NONE)
                               ? linalg::NumericalEvent::NUMERICAL_SAFEGUARD
                               : linalg::NumericalEvent::NONE;
    return std::tuple(w, out_event);
  }

  /**
   * @brief circ
   *
   * x circ y
   *
   * @param x in K
   * @param y in K^*
   *
   * @return x circ y
   */
  constexpr auto circ_impl(const Slack& x, const Slack& y) const {
    return PSDCirc<Slack, N>()(x, y);
  }

  /**
   * @brief trace
   *
   * tr(XY)
   *
   * @param x in K
   * @param y in K^*
   *
   * @return tr(XY)
   */
  constexpr T trace_impl(const Slack& x, const Slack& y) const {
    const auto X = linalg::make_smat<N, Slack>(x);
    const auto Y = linalg::make_smat<N, Slack>(y);
    return linalg::trace(X * Y);
  }

  /**
   * @brief gamma_F
   *
   * gamma_F = -ln(det(X)) - ln(det(Y)) + nu ln(Tr(X^{1/2} Y X^{1/2}) / nu)
   *
   * @param x in K
   * @param y in K^*
   *
   * @return gamma_F
   */
  constexpr auto gamma_F_impl(const Slack& x, const Slack& y) const {
    // Independent positive rescalings cancel in gamma. Normalize before
    // LDL so a small overall magnitude is distinct from a weak pivot.
    const auto normalize = [](Slack point) {
      T scale{};
      for (const auto value : point)
        scale = std::max(scale, linalg::constexpr_abs(value));
      if (scale > T(0))
        for (std::size_t j = 0; j < linalg::vector_dim_v<Slack>; ++j)
          point(j) /= scale;
      return linalg::make_smat<N, Slack>(point);
    };
    const auto X = normalize(x);
    const auto Y = normalize(y);
    const auto ldl_X = linalg::LDL(X);
    const auto ldl_Y = linalg::LDL(Y);
    if (!ldl_X.is_valid() || !ldl_Y.is_valid())
      return std::tuple(T(0), linalg::NumericalEvent::FACTORIZATION_FAILED);

    // Cyclicity gives tr(sqrt(X) Y sqrt(X)) = tr(XY). Sum pivot logs
    // directly so small determinants do not underflow.
    const auto dx = ldl_X.D();
    const auto dy = ldl_Y.D();
    T gamma{};
    for (std::size_t i = 0; i < N; ++i) {
      if (!(dx(i, i) > T(0) && dy(i, i) > T(0)))
        return std::tuple(T(0), linalg::NumericalEvent::FACTORIZATION_FAILED);
      gamma -= linalg::constexpr_ln_safe(dx(i, i)) +
               linalg::constexpr_ln_safe(dy(i, i));
    }
    gamma +=
        nu_impl() * linalg::constexpr_ln_safe(linalg::trace(X * Y) / nu_impl());
    return std::tuple(gamma, linalg::NumericalEvent::NONE);
  }

  /**
   * @brief inv
   *
   * @param x in K
   *
   * @return (inv(x), event)
   */
  constexpr auto inv_impl(const Slack& x) const {
    const auto X = linalg::make_smat<N, Slack>(x);
    const auto [X_inv, event] =
        linalg::SymmetricMatrixInverse<decltype(X)>()(X);
    return std::tuple(linalg::get_svec(linalg::symmetric_part(X_inv)), event);
  }
};

/**
 * @brief PSD quadratic representation in orthonormal svec coordinates.
 *
 * @tparam T Scalar type of the matrix entries.
 * @tparam N Order of the symmetric matrix.
 */
template <linalg::Real T, size_t N>
struct CongruenceScaling {
  /// Packed inverse scaling point svec(W), with off-diagonals scaled by √2.
  linalg::Vector<T, N*(N + 1) / 2> x;

  /**
   * @brief Apply the congruence defined by the stored matrix W.
   *
   * @param y Symmetric matrix Y packed as svec(Y).
   *
   * @return svec(WYW).
   */
  constexpr auto apply(const linalg::Vector<T, N*(N + 1) / 2>& y) const {
    const auto w = linalg::make_smat<N>(x);
    return linalg::get_svec(w * linalg::make_smat<N>(y) * w);
  }
};

/**
 * @brief Cache the packed inverse scaling point for PSD congruence.
 *
 * @tparam M Hessian matrix type.
 * @tparam V Cone coordinate vector type.
 * @tparam N Order of the symmetric matrix.
 *
 * @param result Quadratic representation and numerical event from H().
 *
 * @return Cached operator for this scaling point and the original event.
 */
template <linalg::SquareMatrix M, linalg::VectorContainer V, size_t N>
constexpr auto cache_scaling(
    std::tuple<linalg::QuadraticRep<M, conic::PSDCirc<V, N>>,
               linalg::NumericalEvent>
        result) {
  const auto& [p, event] = result;
  return std::tuple{CongruenceScaling<linalg::matrix_scalar_t<M>, N>{p.x},
                    event};
}
} // namespace conic
