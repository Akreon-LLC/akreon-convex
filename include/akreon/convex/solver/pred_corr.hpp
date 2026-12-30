/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "akreon/convex/cone_traits.hpp"
#include "akreon/convex/convex_traits.hpp"
#include "equality_coupling.hpp"
#include "akreon/linalg/linalg_util.hpp"
#include "newton_step.hpp"
#ifdef AKREON_REPORT_OUTPUT
#include "pd_ipm_trace.hpp"
#endif

namespace convex {

/**
 * @brief Predictor Corrector
 */
template <std::size_t NumCones, linalg::MatrixContainer ConeMat,
          linalg::MatrixContainer EqMat, linalg::VectorContainer Var,
          linalg::VectorContainer ConeVar, class Scalings = std::tuple<>>
struct PredictorCorrector {
  /// @brief extract T and N from Mat
  using T = linalg::matrix_scalar_t<ConeMat>;
  static constexpr std::size_t N = linalg::mat_cols_v<ConeMat>;

  static constexpr std::size_t EqRows = linalg::mat_rows_v<EqMat>;
  using NuVar = linalg::Vector<T, EqRows>;
  using Step = NewtonStep<Var, ConeVar, NuVar>;

  /// Standalone calls accept the original matrix and index it for one pass.
  using Map = std::conditional_t<std::tuple_size_v<Scalings> == 0, ConeMat,
                                 newton::ConeColumns<ConeMat>>;

  /// Assembly fills every slot before either direction uses it.
  [[no_unique_address]] Scalings scalings{};

  /// Standalone direction calls compute their own scaling.
  template <size_t I>
  constexpr decltype(auto) scaling(const auto& cone, const auto& x,
                                   const auto& y) const {
    if constexpr (std::tuple_size_v<Scalings> == 0) return cone.H(x, y);
    else return std::get<I>(scalings).value();
  }

  /**
   * @brief predictor (affine-scaling) direction
   *
   * @param pz_rhs (rhs forward pass accumulate)
   * @param K (cartesian product of cones)
   * @param M_inv (factored M = (F^T H F)^{-1})
   * @param eq (equality coupling)
   * @param F (R^n -> conic space)
   * @param rp (primal residual)
   * @param rd (dual residual)
   * @param req (equality residual)
   * @param x (x in K iterate)
   * @param y (y in K^* iterate)
   *
   * @return pz_rhs, step (ignore rhs on return), event
   */
  template <std::size_t idx = 0, std::size_t Start = 0>
  constexpr auto predictor(Var&& pz_rhs, const auto& K, const auto& M_inv,
                           const auto& eq, const Map& F, const ConeVar& rp,
                           const Var& rd, const NuVar& req, const ConeVar& x,
                           const ConeVar& y
#ifdef AKREON_REPORT_OUTPUT
                           ,
                           PdIpmIterTrace<T, NumCones>& trace_state
#endif
  ) const {
    return direction<idx, Start>(std::move(pz_rhs), nullptr, K, M_inv, eq, F,
                                 rp, rd, req, x, y
#ifdef AKREON_REPORT_OUTPUT
                                 ,
                                 trace_state.predictor
#endif
    );
  }

  /**
   * @brief corrector (centering) direction
   *
   * @param pz_rhs (forward pass accumulate)
   * @param px_aff (newton step affine scaling dir x)
   * @param py_aff (newton step affine scaling dir y)
   * @param K (cartesian product of cones)
   * @param M_inv (factored M = (F^T H F)^{-1})
   * @param eq (equality coupling)
   * @param F (R^n -> conic space)
   * @param rp (primal residual)
   * @param rd (dual residual)
   * @param req (equality residual)
   * @param x (x in K iterate)
   * @param y (y in K^* iterate)
   * @return pz_rhs, step (ignore rhs on return), event
   */
  template <std::size_t idx = 0, std::size_t Start = 0>
  constexpr auto corrector(Var&& pz_rhs, const ConeVar& px_aff,
                           const ConeVar& py_aff, const auto& K,
                           const auto& M_inv, const auto& eq, const Map& F,
                           const ConeVar& rp, const Var& rd, const NuVar& req,
                           const ConeVar& x, const ConeVar& y
#ifdef AKREON_REPORT_OUTPUT
                           ,
                           PdIpmIterTrace<T, NumCones>& trace_state
#endif
  ) const {
    const T barrier = std::apply(
        [](const auto&... cones) { return (T(0) + ... + cones.nu()); }, K);
    const T mu_global = linalg::inner_product(x, y) / barrier;
    return direction<idx, Start>(std::move(pz_rhs),
                                 Affine{px_aff, py_aff, mu_global}, K, M_inv,
                                 eq, F, rp, rd, req, x, y
#ifdef AKREON_REPORT_OUTPUT
                                 ,
                                 trace_state.corrector
#endif
    );
  }

private:
  struct Affine {
    const ConeVar& px; ///< Primal affine direction for the correction.
    const ConeVar& py; ///< Dual affine direction for the correction.
    T mu;              ///< Complementarity shared by all cone blocks.
  };

  /// Accumulate cone contributions, solve once, then recover slack directions.
  /// Only the corrector receives affine directions.
  template <size_t idx, size_t Start, class Correction>
  constexpr auto direction(Var&& pz_rhs, Correction affine, const auto& K,
                           const auto& M_inv, const auto& eq,
                           const newton::ConeColumns<ConeMat>& F,
                           const ConeVar& rp, const Var& rd, const NuVar& req,
                           const ConeVar& x, const ConeVar& y
#ifdef AKREON_REPORT_OUTPUT
                           ,
                           PdIpmStepTrace<T, NumCones>& trace_state
#endif
  ) const {
    if constexpr (idx >= NumCones)
      return std::tuple(std::move(pz_rhs), Step{},
                        linalg::NumericalEvent::NONE);
    else {
      const auto Ki = std::get<idx>(K);
      using Slack = conic::cone_slack_t<decltype(Ki)>;
      constexpr std::size_t KiRows = linalg::vector_dim_v<Slack>;
      constexpr std::size_t End = Start + KiRows;

      using ConePoint = linalg::Vector<T, End - Start>;
      ConePoint xk{};
      ConePoint yk{};
      ConePoint rpk{};

      for (std::size_t i = Start, j = 0; i < End; ++i, ++j) {
        xk(j) = x(i);
        yk(j) = y(i);
        rpk(j) = rp(i);
      }

      const auto& [P, event] = scaling<idx>(Ki, xk, yk);
      if (linalg::is_fatal_event(event))
        return std::tuple(std::move(pz_rhs), Step{}, event);

      ConePoint rhs_c = yk;
      T mu_k{};
      if constexpr (std::same_as<Correction, Affine>) {
        ConePoint px_aff_k{};
        ConePoint py_aff_k{};
        for (size_t j = 0; j < KiRows; ++j) {
          px_aff_k(j) = affine.px(Start + j);
          py_aff_k(j) = affine.py(Start + j);
        }
        // Center every block toward the same product-cone complementarity:
        // mu_global = sum_k <x_k,y_k> / sum_k nu_k (Euclidean coordinates).
        // A block's Jordan trace satisfies trace_k(u,v) = weight_k * <u,v>.
        // Its reduced residual therefore uses mu_k = weight_k * mu_global
        // with grad(x_k) = -inv(x_k). At the target, x_k circ y_k = mu_k * e_k.
        // Orthant/PSD have weight 1; SOC has weight 2. This converts units,
        // rather than centering each block at its own trace_k(x_k,y_k)/nu_k.
        mu_k = affine.mu * Ki.trace_weight();
        const auto [grad_xk, grad_event] = Ki.grad(xk);
        if (linalg::is_fatal_event(grad_event))
          return std::tuple(std::move(pz_rhs), Step{}, grad_event);

        const auto [affine_correction, correction_event] =
            Ki.scaled_affine_correction(xk, P, px_aff_k, py_aff_k);
        if (linalg::is_fatal_event(correction_event))
          return std::tuple(std::move(pz_rhs), Step{}, correction_event);
        rhs_c = yk + mu_k * grad_xk + affine_correction;
      }
      pz_rhs = pz_rhs - F.template transpose_apply<Start>(P.apply(rpk)) -
               F.template transpose_apply<Start>(rhs_c);
#ifdef AKREON_REPORT_OUTPUT
      auto& cone_trace = trace_state.cone(idx);
      if constexpr (std::same_as<Correction, Affine>) cone_trace.mu = mu_k;
      else cone_trace.mu = Ki.trace(xk, yk) / Ki.nu();
      cone_trace.rhs_c_norm = linalg::L2<ConePoint>()(rhs_c);
      cone_trace.pz_rhs_norm = linalg::L2<Var>()(pz_rhs);
      cone_trace.active = true;
#endif

      auto [new_pz_rhs, step, next_event] = direction<idx + 1, End>(
          std::move(pz_rhs), affine, K, M_inv, eq, F, rp, rd, req, x, y
#ifdef AKREON_REPORT_OUTPUT
          ,
          trace_state
#endif
      );
      if (linalg::is_fatal_event(next_event))
        return std::tuple(std::move(new_pz_rhs), std::move(step), next_event);

      if constexpr (idx + 1 == NumCones) {
        const auto [pz_next, pnu_next, solve_event] =
            eq.solve_step(M_inv, new_pz_rhs, rd, req);
        if (linalg::is_fatal_event(solve_event))
          return std::tuple(std::move(new_pz_rhs), std::move(step),
                            solve_event);
        step.pz = pz_next;
        step.pnu = pnu_next;
      }

      const auto px_local = F.template apply<Start, End>(step.pz) + rpk;
      const auto py_local = T(-1) * rhs_c - P.apply(px_local);

      for (std::size_t i = Start, j = 0; i < End; ++i, ++j) {
        step.px(i) = px_local(j);
        step.py(i) = py_local(j);
      }

      return std::tuple(std::move(new_pz_rhs), std::move(step),
                        linalg::NumericalEvent::NONE);
    }
  }
};

} // namespace convex
