/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "akreon/linalg/linalg_util.hpp"
#include "newton_system.hpp"

namespace convex {

/**
 * @brief No equality-coupling case for empty A.
 */
template <linalg::VectorContainer Var, linalg::VectorContainer NuVar>
struct NoEqualityCoupling {
  /**
   * @brief solve for pz step
   *
   * @param M_inv Valid factor of the regularized primal block.
   * @param pz_rhs Cone contribution to the primal right-hand side.
   * @param rd (dual residual)
   *
   * @return Primal step, equality multiplier step and numerical event.
   */
  constexpr auto solve_step(const newton::VectorFactor<Var> auto& M_inv,
                            const Var& pz_rhs, const Var& rd,
                            const NuVar& /* req */) const {
    const auto [pz, event] = M_inv.solve(pz_rhs + rd);
    return std::tuple(pz, NuVar{}, event);
  }
};

/**
 * @brief Equality-coupling wrapper for Schur-complement based solve.
 *
 * 2x2 saddle system
 * [ M A^T ] [ pz; pnu] = [ hat{r}_d; req ]
 * [ A 0   ]
 *
 * M block
 * M = F^T H F
 *
 * Schur complement
 * S = A M^{-1} A^T
 */
template <linalg::MatrixContainer EqMat, typename SchurFactor,
          linalg::VectorContainer Var, linalg::VectorContainer NuVar>
struct SchurEqualityCoupling {
  /**
   * @brief Retain the equality map and Schur factor for both Newton directions.
   *
   * @param A_in Linear equality map.
   * @param S_inv_in Valid factor of the Schur complement.
   */
  constexpr explicit SchurEqualityCoupling(const EqMat& A_in,
                                           const SchurFactor& S_inv_in)
      : A(A_in), S_inv(S_inv_in) {}

  /**
   * @brief solve for pz step
   *
   * pnu = S^{-1}(A M^{-1} hat{r}_d - req)
   * pz = M^{-1}(hat{r}_d - A^T pnu)
   * where hat{r}_d = pz_rhs + rd
   *
   * @param M_inv Valid factor of the regularized primal block.
   * @param pz_rhs Cone contribution to the primal right-hand side.
   * @param rd (dual residual)
   * @param req (equality residual)
   *
   * @return Primal step, equality multiplier step and numerical event.
   */
  constexpr auto solve_step(const newton::VectorFactor<Var> auto& M_inv,
                            const Var& pz_rhs, const Var& rd,
                            const NuVar& req) const {
    const auto [M_inv_pz, event_one] = M_inv.solve(pz_rhs + rd);
    if (linalg::is_fatal_event(event_one))
      return std::tuple(Var{}, NuVar{}, event_one);

    const auto schur_rhs = A * M_inv_pz - req;
    const auto [pnu, event_two] = S_inv.solve(schur_rhs);
    if (linalg::is_fatal_event(event_two))
      return std::tuple(Var{}, NuVar{}, event_two);

    const auto [pz, event_three] =
        M_inv.solve(pz_rhs + rd - linalg::transpose(A) * pnu);
    if (linalg::is_fatal_event(event_three))
      return std::tuple(Var{}, NuVar{}, event_three);

    return std::tuple(pz, pnu, linalg::NumericalEvent::NONE);
  }

  /** @brief member vars **/
  EqMat A{};         ///< Equality mat
  SchurFactor S_inv; ///< LDLᵀ factor of @f$S = A M^{-1} A^T@f$.
};

/**
 * @brief Scalar Schur complement wrapper for 1x1 equality case.
 */
template <linalg::MatrixContainer EqMat, linalg::Field Scalar,
          linalg::VectorContainer Var, linalg::VectorContainer NuVar>
struct ScalarEqualityCoupling {
  /**
   * @brief Retain the equality map and Schur factor for both Newton directions.
   *
   * @param A_in Single equality row.
   * @param s_in Positive scalar Schur complement.
   */
  constexpr explicit ScalarEqualityCoupling(const EqMat& A_in,
                                            const Scalar& s_in)
      : A(A_in), s(s_in) {}

  /**
   * @brief solve for pz step
   *
   * pnu = S^{-1}(A M^{-1} hat{r}_d - req)
   * pz = M^{-1}(hat{r}_d - A^T pnu)
   * where hat{r}_d = pz_rhs + rd
   *
   * @param M_inv Valid factor of the regularized primal block.
   * @param pz_rhs Cone contribution to the primal right-hand side.
   * @param rd (dual residual)
   * @param req (equality residual)
   *
   * @return Primal step, equality multiplier step and numerical event.
   */
  constexpr auto solve_step(const newton::VectorFactor<Var> auto& M_inv,
                            const Var& pz_rhs, const Var& rd,
                            const NuVar& req) const {
    const auto [M_inv_pz, event_one] = M_inv.solve(pz_rhs + rd);
    if (linalg::is_fatal_event(event_one))
      return std::tuple(Var{}, NuVar{}, event_one);

    const auto schur_rhs = A * M_inv_pz - req;
    NuVar pnu{};
    pnu(0) = schur_rhs(0) / s;
    if (!std::isfinite(pnu(0)))
      return std::tuple(Var{}, NuVar{},
                        linalg::NumericalEvent::NONFINITE_SOLUTION);

    const auto [pz, event_two] =
        M_inv.solve(pz_rhs + rd - linalg::transpose(A) * pnu);
    if (linalg::is_fatal_event(event_two))
      return std::tuple(Var{}, NuVar{}, event_two);

    return std::tuple(pz, pnu, linalg::NumericalEvent::NONE);
  }

  /** @brief member vars **/
  EqMat A{};  ///< Equality matrix
  Scalar s{}; ///< scalar for S
};

} // namespace convex
