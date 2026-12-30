/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <limits>
#include "akreon/convex/convex_problem.hpp"
#include "akreon/convex/solver_traits.hpp"
#include "complementarity.hpp"
#include "equality_coupling.hpp"
#include "newton_step.hpp"
#include "newton_system.hpp"
#include "pd_info.hpp"
#include "pd_ipm_result.hpp"
#include "pred_corr.hpp"
#include "residual_state.hpp"

// Optional benchmark observer. Ordinary builds erase all observation points.
#ifndef AKREON_IPM_OBSERVE
#define AKREON_IPM_OBSERVE(expr) ((void)0)
#endif

namespace convex {
/// Orthant gamma_F sums log deviations across complementary pairs.
/// Keep the original limit through 16 pairs (empirical calibration), then
/// hold the allowed mean log deviation constant. Other barriers differ.
template <class Cone, linalg::Real T>
constexpr T functional_proximity_limit(const Cone& cone, T base) {
  using Slack = conic::cone_slack_t<Cone>;
  if constexpr (std::same_as<Cone, conic::NonnegOrthantCone<Slack>>) {
    constexpr T reference_degree{16};
    return base * std::max(T(1), static_cast<T>(cone.nu()) / reference_degree);
  }
  return base;
}

/**
 * @brief mu - barrier-normalized complementarity
 *
 * <x, y> / nu
 *
 * @param x in K
 * @param y in K^*
 * @param nu sum of barrier param across cones
 *
 * @return mu
 */
template <linalg::VectorContainer ConeVar>
constexpr auto mu(const ConeVar& x, const ConeVar& y,
                  const linalg::vector_element_t<ConeVar>& nu) {
  return linalg::inner_product(x, y) / nu;
}

/// Choose each bump from the full primal diagonal, including low-rank terms.
template <class T, size_t N, linalg::MatrixContainer EqMat>
constexpr void regularization_bumps(
    const linalg::Vector<T, N>& d, const EqMat& A,
    const config::RegularizationConfig<linalg::matrix_scalar_t<EqMat>>& reg,
    auto add) {
  constexpr size_t EqRows = linalg::mat_rows_v<EqMat>;
  constexpr size_t EqCols = linalg::mat_cols_v<EqMat>;
  T s{0};
  for (const auto& x : d) s = std::max(s, linalg::constexpr_abs(x));

  s = std::max(s, T(1));
  const auto delta = reg.global_eps * s;
  const auto eq_delta = reg.eq_eps * s;

  for (std::size_t j = 0; j < N; ++j) {
    T bump = delta;

    if constexpr (EqRows != 0 && EqCols != 0) {
      bool eq_active = false;
      if (j < EqCols) {
        for (std::size_t i = 0; i < EqRows; ++i) {
          if (linalg::constexpr_abs(A(i, j)) > T(0)) {
            eq_active = true;
            break;
          }
        }
      }

      if (eq_active && linalg::constexpr_abs(d(j)) < eq_delta) bump = eq_delta;
    }

    add(j, bump);
  }
}

/**
 * @brief regularize
 *
 * Independent diagonal systems use each pivot's magnitude with a unit floor.
 * Coupled systems use the largest diagonal magnitude with a unit floor and
 * apply the equality regularizer in weak equality directions.
 *
 * @param M (Mat)
 * @param A (EqMat)
 * @param reg (RegularizationConfig)
 *
 * @return M
 */
template <linalg::SquareMatrix Mat, linalg::MatrixContainer EqMat>
constexpr auto regularize(
    Mat M, const EqMat& A,
    const config::RegularizationConfig<linalg::matrix_scalar_t<EqMat>>& reg) {
  using T = linalg::matrix_scalar_t<Mat>;
  constexpr std::size_t N = linalg::mat_cols_v<Mat>;

  // Without equality coupling, each diagonal entry is an independent
  // scalar system. A large pivot must not set another variable's damping.
  if constexpr (std::same_as<Mat, linalg::BandedMatrix<T, N, 0>> &&
                linalg::mat_rows_v<EqMat> == 0) {
    for (size_t j = 0; j < N; ++j) {
      const T scale = std::max(T(1), linalg::constexpr_abs(M(j, j)));
      M.ref(j, j) += reg.global_eps * scale;
    }
    return M;
  }

  linalg::Vector<T, N> d{};
  for (size_t i = 0; i < N; ++i) d(i) = M(i, i);
  regularization_bumps(d, A, reg, [&](size_t j, T bump) {
    if constexpr (linalg::SymmetricMatrixContainer<Mat>) M.ref(j, j) += bump;
    else M(j, j) += bump;
  });

  return M;
}

namespace newton {
/// Accumulate B + 2UUᵀ. A shared spatial row adds one Gram correction.
template <class T, size_t N, size_t Cones, bool Shared = false>
struct ProductSystem {
  static constexpr size_t Rank = Cones + size_t(Shared);
  using Factor = NewtonFactor<T, N, Cones>;
  size_t shared{}; ///< Global row index, used only when Shared is true.
  typename Factor::Diag B{}; ///< Orthant and signed Lorentz diagonal terms.
  std::array<linalg::Vector<T, N>, Rank> U{}; ///< One projected vector per SOC.
  std::array<bool, N> border{}; ///< Columns touching a Lorentz scalar row.
  size_t count{};               ///< Number of update columns assembled so far.

  template <size_t Start, size_t End, class Mat>
  constexpr void add(const ConeColumns<Mat>& F, const auto& P) {
    using Traits = LowRankTraits<std::remove_cvref_t<decltype(P)>>;
    Traits::template accumulate<Start, End>(*this, F, P);
  }

  /// Project one Lorentz scaling and account for a shared spatial row.
  template <size_t Start, size_t End, class Mat>
  constexpr void add_lorentz(const ConeColumns<Mat>& F, const auto& P) {
    U[count++] = F.template transpose_apply<Start>(P.x);
    // A shared scalar row has negative sign and cannot be folded into
    // a positive update. Leave the count short to force packed fallback.
    if constexpr (Shared) {
      if (Start <= shared && shared < End - 1 && P.det > T(0)) {
        const T scale = linalg::sqrt_or(P.det) * linalg::inv_sqrt2_v<T>;
        if (std::isfinite(scale) && scale > T(0) &&
            linalg::constexpr_abs((scale / P.det) * scale - T(0.5)) <=
                T(8) * std::numeric_limits<T>::epsilon()) {
          auto& u = U[count++];
          for (size_t j = 0; j < N; ++j)
            F.template visit<Start, End>(j, [&](size_t k, T a) {
              if (Start + k == shared) u(j) = scale * a;
            });
        }
      }
    }
    for (size_t j = 0; j < N; ++j) {
      F.template visit<End - 1, End>(j, [&](size_t, T value) {
        if (value != 0) border[j] = true;
      });
      B.ref(j, j) += F.template weighted_dot<Start, End>(j, j, [&](size_t k) {
        if constexpr (Shared)
          if (Start + k == shared) return T(0);
        return P.diagonal(k);
      });
    }
  }

  /// Regularize from the full diagonal. Empty means retry packed assembly.
  constexpr std::optional<Factor> factor(const auto& A,
                                         const auto& config) const {
    if (count != Rank) return {};
    auto D = B;
    linalg::Vector<T, N> diagonal{};
    for (size_t j = 0; j < N; ++j) {
      diagonal(j) = B(j, j);
      for (const auto& v : U) diagonal(j) += T(2) * v(j) * v(j);
    }
    regularization_bumps(diagonal, A, config.reg,
                         [&](size_t j, T bump) { D.ref(j, j) += bump; });
    AKREON_IPM_OBSERVE(phase(factor));
    using Border = BorderedSystem<T, N, Rank>;
    std::array<size_t, Rank> indices{};
    size_t n = 0;
    auto directions = U;
    // Only the scalar row of each Lorentz block can subtract from D.
    // Disjoint supports imply at most one such coordinate per block.
    for (size_t j = 0; j < N; ++j) {
      if (!border[j]) continue;
      if (n == Rank) return {};
      indices[n++] = j;
      for (auto& v : directions) v(j) = 0;
    }
    auto H = D;
    for (size_t k = 0; k < n; ++k) H.ref(indices[k], indices[k]) = 1;
    const linalg::LDL base(H, config.schur);
    if (!base.is_valid() || !base.is_pd()) return {};
    const linalg::SymmetricWoodbury update(base, directions, T(2));
    if (!update.is_valid()) return {};
    if constexpr (!Shared)
      if (!n) return Factor{update};

    Border result{update, indices, n, {}, {}};
    typename Border::Small S{};
    for (size_t k = n; k < Rank; ++k) S.ref(k, k) = 1;
    for (size_t k = 0; k < n; ++k) S.ref(k, k) = D(indices[k], indices[k]);
    // Eliminate the interior one rank at a time. Updating S directly
    // avoids subtracting nearly equal terms in G − CᵀH⁻¹C.
    for (size_t r = 0; r < Rank; ++r) {
      const T weight = T(2) / update.pivots()[r];
      linalg::Vector<T, Rank> residual{};
      for (size_t k = 0; k < n; ++k) {
        residual(k) = U[r](indices[k]) -
                      linalg::inner_product(directions[r], result.W[k]);
        for (size_t l = 0; l <= k; ++l)
          S.ref(k, l) += weight * residual(k) * residual(l);
        for (size_t i = 0; i < N; ++i)
          result.W[k](i) += weight * residual(k) * update.responses()[r](i);
      }
    }
    result.schur.emplace(S, config.schur);
    if (!result.is_valid()) return {};
    return Factor{result};
  }
};

} // namespace newton

/**
 * @brief Primal Dual Interior Point Method Solver
 */
template <ProblemLike Problem>
struct PrimalDualIPM {
  /// @brief alias and helpers to get types
  using Builder = prob_builder_t<Problem>;
  using DecVar = conic::builder_dom_t<Builder>;
  using ConeMap = decltype(std::declval<const Problem&>().constraint_map());
  using ConeMat = affine::affine_mat_t<ConeMap>;
  using EqMap = decltype(std::declval<const Problem&>().equality_map());
  using EqMat = affine::affine_mat_t<EqMap>;
  /// Type of the matrix right-hand side Aᵀ in equality elimination.
  using EqTranspose = decltype(linalg::transpose(std::declval<EqMat>()));
  using CanonicalTrace =
      decltype(std::declval<const Problem&>().canonical_trace());
  using T = linalg::space_type_t<DecVar>;

  /// @brief helpers for size of cones & F mat size & A mat rows
  static constexpr std::size_t NumCones = std::tuple_size_v<
      decltype(std::declval<const Problem&>().constraint_cones())>;
  static constexpr std::size_t M = linalg::mat_rows_v<ConeMat>;
  static constexpr std::size_t N = linalg::mat_cols_v<ConeMat>;

  static constexpr std::size_t EqRows = linalg::mat_rows_v<EqMat>;
  using NuVar = linalg::Vector<T, EqRows>;

  /// Square matrix in canonical decision coordinates.
  using BlockMat = linalg::Matrix<T, N, N>;
  using Var = linalg::Vector<T, N>;
  using ConeVar = linalg::Vector<T, M>;
  using Step = NewtonStep<Var, ConeVar, NuVar>;
  using Residuals = ResidualState<Var, ConeVar, NuVar>;
#ifdef AKREON_REPORT_OUTPUT
  using SolverTrace = PdIpmTrace<T, NumCones>;
#else
  using SolverTrace = EmptySolverTrace;
#endif

  static_assert(is_problem_set_v<Problem>,
                "Problem is not set therefore cannot be solved");

  /// @brief Default predictor weight and fixed backtracking contraction.
  static constexpr T rho{linalg::ln2_v<T>};

  /// @brief beta F(beta) neighborhood of central path (within feasibility)
  static constexpr T beta{1 - linalg::ln2_v<T>};

  /**
   * @brief CTOR
   *
   * @param prob (ConvexProblem)
   */
  [[nodiscard("Check the solver status before using the solution")]]
  constexpr explicit PrimalDualIPM(const Problem& prob) {
    solve(prob);
  }

  /**
   * @brief CTOR
   *
   * @param prob (ConvexProblem)
   * @param config_in Solver tolerances and iteration limits.
   */
  [[nodiscard("Check the solver status before using the solution")]]
  constexpr explicit PrimalDualIPM(
      const Problem& prob, const config::PrimalDualIPMConfig<T>& config_in)
      : config(config_in) {
    solve(prob);
  }

  /**
   * @brief CTOR (warm start)
   *
   * @param prob (ConvexProblem)
   * @param iterate (PrimalDualIterate)
   */
  [[nodiscard("Check the solver status before using the solution")]]
  constexpr explicit PrimalDualIPM(
      const Problem& prob,
      const PrimalDualIterate<Var, ConeVar, NuVar>& iterate) {
    res.iterate = iterate;
    solve(prob, true);
  }

  /**
   * @brief CTOR (warm start)
   *
   * @param prob (ConvexProblem)
   * @param iterate (PrimalDualIterate)
   * @param config_in Solver tolerances and iteration limits.
   */
  [[nodiscard("Check the solver status before using the solution")]]
  constexpr explicit PrimalDualIPM(
      const Problem& prob,
      const PrimalDualIterate<Var, ConeVar, NuVar>& iterate,
      const config::PrimalDualIPMConfig<T>& config_in)
      : config(config_in) {
    res.iterate = iterate;
    solve(prob, true);
  }

  /** @brief member vars */
  PrimalDualResult<Var, ConeVar, NuVar, CanonicalTrace, SolverTrace>
      res; ///< PD-IPM result
#ifdef AKREON_REPORT_OUTPUT
  SolverTrace trace{}; ///< debug iteration trace
#endif
  bool dual_feas{false};   ///< status flag for dual feasibility
  bool primal_feas{false}; ///< status flag for primal feasibility
  bool gap_min{false};     ///< status flag for duality gap minimized

private:
  /**
   * @brief Solve the canonical problem and store the outcome in res.
   *
   * Select layouts once per solve and rebuild numerical factors at each
   * iteration. A fatal cone event stops assembly before regularization or
   * factorization and sets res.stalled with the original event in res.event.
   *
   * @param prob Finalized convex problem.
   * @param warm_start Reuse the supplied iterate, reseeding cone blocks
   * whose primal or dual point fails its membership check.
   */
  constexpr void solve(const Problem& prob, bool warm_start = false) {
    const auto c = prob.linear_objective();
    const auto g = prob.constraint_map().translation();
    const auto coefficients = prob.constraint_map().linear_part();
    const auto A = prob.equality_map().linear_part();
    const auto b = prob.equality_map().translation();
    const auto K = prob.constraint_cones();
    res.canonical_trace = prob.canonical_trace();

    AK_ASSERT(prob.validate() && "submitted problem is not valid!");
    if (!prob.validate()) return;

    if (warm_start && !finite_decision(res.iterate.z)) {
      res.event = linalg::NumericalEvent::NONFINITE_SOLUTION;
      res.stalled = true;
      return;
    }

    const newton::ConeColumns<ConeMat> F(coefficients);
    const auto [primal_layout, schur_layout] = [&] {
      if constexpr (newton::HasNewtonStorage<Problem>)
        return prob.newton_storage();
      else return newton::analyze_storage(coefficients, K, A);
    }();
    constexpr size_t rank = newton::product_rank<T>(
        std::type_identity<std::remove_cvref_t<decltype(K)>>{});
    const auto plan = newton::select_plan<rank>(F, primal_layout, config);
    auto& z = res.iterate.z;
    auto& x = res.iterate.x;
    auto& y = res.iterate.y;
    auto& nu = res.iterate.nu;
    // Fᵀy - Aᵀnu = c and Az = b give the dual bound -gᵀy - bᵀnu.
    const auto dual_objective = [&] {
      T value = -linalg::inner_product(g, y);
      if constexpr (EqRows > 0) value -= linalg::inner_product(b, nu);
      return value;
    };
    auto& tag = res.tag;
    auto& i = res.num_iter;

    // One scaling operator per cone, overwritten on each assembly.
    auto pc = std::apply(
        [](const auto&... cones) {
          using Scalings = std::tuple<std::optional<
              newton::CachedScaling<std::remove_cvref_t<decltype(cones)>>>...>;
          return PredictorCorrector<NumCones, ConeMat, decltype(A), Var,
                                    ConeVar, Scalings>{};
        },
        K);

    // Normalize stopping thresholds only. Reports and line search retain
    // absolute residuals. Reject nonfinite norms even if a scale overflows.
    const auto threshold = [](T tolerance, T norm) {
      if (!std::isfinite(norm) || !std::isfinite(tolerance) ||
          tolerance <= T(0))
        return T(-1);
      return tolerance * std::max(T(1), norm);
    };
    const T dual_tol = threshold(config.dual_feas_tol, linalg::L2<Var>()(c));
    const T cone_tol =
        threshold(config.primal_feas_tol, linalg::L2<ConeVar>()(g));
    const T equality_tol =
        threshold(config.primal_feas_tol, linalg::L2<NuVar>()(b));

    const auto barrier_param = seed_prob(K, x, y, warm_start);

    Residuals current{};
    T previous_residual{};
    T predictor_weight = rho;
    for (i = 0; i < config.steps && tag != config::SolverResult::OPTIMAL &&
                !res.stalled;
         ++i) {
#ifdef AKREON_REPORT_OUTPUT
      auto& iter_trace = trace.current();
      iter_trace.reset();
#endif

      /// (dakre) 1 - accumulate and factor block
      linalg::NumericalEvent block_event{};
      AKREON_IPM_OBSERVE(phase(assembly));
      const auto primal = [&] {
        using Factor =
            newton::NewtonFactor<T, N, (rank > 0 && rank < N ? rank : 1)>;
        bool reuse = false;
        if constexpr (newton::eligible_rank<N, rank>) {
          if (plan.strategy == newton::NewtonStrategy::SYMMETRIC_WOODBURY) {
            auto assemble = [&]<bool Shared>() {
              newton::ProductSystem<T, N, rank, Shared> system{};
              if constexpr (Shared) system.shared = *plan.shared_row;
              block_event = accumulate_block(system, F, K, x, y, pc.scalings);
              if (linalg::is_fatal_event(block_event))
                return std::optional<Factor>{};
              return system.factor(A, config);
            };
            auto result = plan.shared_row
                              ? assemble.template operator()<true>()
                              : assemble.template operator()<false>();
            if (result || linalg::is_fatal_event(block_event)) return result;
            reuse = true;
          }
        }
        return Factor::try_build(primal_layout, config.schur, [&](auto& m) {
          block_event = accumulate_block(m, F, K, x, y, pc.scalings, reuse);
          if (linalg::is_fatal_event(block_event)) return false;
          m = regularize(m, A, config.reg);
          AKREON_IPM_OBSERVE(phase(factor));
          return true;
        });
      }();
      if (!primal || !primal->is_valid()) {
        res.event = !primal ? block_event
                            : linalg::NumericalEvent::FACTORIZATION_FAILED;
        res.stalled = true;
        return;
      }
      const auto& M_ldl = *primal;
      AKREON_IPM_OBSERVE(phase(equality));
      const auto [eq_opt, coupling_event] =
          make_equality_coupling(M_ldl, A, schur_layout);
      if (linalg::is_fatal_event(coupling_event) || !eq_opt.has_value()) {
        res.event = coupling_event;
        res.stalled = true;
        return;
      }
      const auto& eq = *eq_opt;

      // Accepted trials already carry the residuals for the next iteration.
      if (i == 0) {
        AKREON_IPM_OBSERVE(phase(residuals));
        current = compute_residuals(F, A, g, c, b, z, nu, x, y);
        report_residuals(current);
      }
#ifdef AKREON_REPORT_OUTPUT
      iter_trace.rd_norm = current.rd_norm;
      iter_trace.rp_norm = current.rp_norm;
      iter_trace.req_norm = current.req_norm;
#endif

      /// (dakre) 3 - predictor step
      AKREON_IPM_OBSERVE(phase(predictor));
      const auto [pred_rhs, pred_step, pred_event] = pc.predictor(
          Var{}, K, M_ldl, eq, F, current.rp, current.rd, current.req, x, y
#ifdef AKREON_REPORT_OUTPUT
          ,
          iter_trace
#endif
      );
      static_cast<void>(pred_rhs);
      if (linalg::is_fatal_event(pred_event)) {
        res.event = pred_event;
        res.stalled = true;
        return;
      }

      /// (dakre) 4 - corrector step
      AKREON_IPM_OBSERVE(phase(corrector));
      const auto [corr_rhs, corr_step, corr_event] =
          pc.corrector(Var{}, pred_step.px, pred_step.py, K, M_ldl, eq, F,
                       current.rp, current.rd, current.req, x, y
#ifdef AKREON_REPORT_OUTPUT
                       ,
                       iter_trace
#endif
          );
      static_cast<void>(corr_rhs);
      if (linalg::is_fatal_event(corr_event)) {
        res.event = corr_event;
        res.stalled = true;
        return;
      }

      /// (dakre) 5 - newton step (blended step equivalent to convex combo)
      AKREON_IPM_OBSERVE(phase(search));
      auto step = blend_steps(pred_step, corr_step, predictor_weight);
      refine_step(step, current, F, A, K, pc.scalings, eq, M_ldl, dual_tol,
                  equality_tol);

      /// (dakre) 6 - alpha max
      auto alpha_xy = alpha_max(T(1), T(1), K, x, y, step.px, step.py);

      /// (dakre) 7 - backtrack line search to acquire next iterate
      const auto accepted =
          backtrack_iterates(alpha_xy, K, F, A, g, c, b, step.pz, step.pnu,
                             step.px, step.py, z, nu, x, y, current);
      AKREON_IPM_OBSERVE(phase(termination));
      res.stalled = !accepted;

      res.mu = mu(x, y, barrier_param);
#ifdef AKREON_REPORT_OUTPUT
      iter_trace.mu = res.mu;
      iter_trace.alpha_x = std::get<0>(alpha_xy);
      iter_trace.alpha_y = std::get<1>(alpha_xy);
      iter_trace.pz_norm = linalg::L2<decltype(step.pz)>()(step.pz);
      iter_trace.pnu_norm = linalg::L2<decltype(step.pnu)>()(step.pnu);
      iter_trace.px_norm = linalg::L2<decltype(step.px)>()(step.px);
      iter_trace.py_norm = linalg::L2<decltype(step.py)>()(step.py);
#endif
      dual_feas = std::isfinite(current.rd_norm) && current.rd_norm <= dual_tol;
      primal_feas =
          std::isfinite(current.rp_norm) && current.rp_norm <= cone_tol &&
          std::isfinite(current.req_norm) && current.req_norm <= equality_tol;
      // Compare canonical objectives. Keep mu for centering and diagnostics.
      res.convex_obj = linalg::inner_product(c, z);
      res.dual_obj = dual_objective();
      const T gap_abs = linalg::constexpr_abs(res.convex_obj - res.dual_obj);
      const T gap_scale =
          std::max(T(1), std::max(linalg::constexpr_abs(res.convex_obj),
                                  linalg::constexpr_abs(res.dual_obj)));
      const T normalized_gap = gap_abs / gap_scale;
      const T tolerance = config.duality_gap_tol;
      const bool valid_gap = std::isfinite(tolerance) && tolerance > T(0) &&
                             std::isfinite(normalized_gap);
      gap_min = valid_gap && normalized_gap <= tolerance;

      // Once feasible, use the slower of gap and complementarity to
      // shift weight toward centering when progress slows near tolerance.
      predictor_weight = rho;
      T residual{};
      bool optimal = false;
      if (primal_feas && dual_feas && valid_gap) {
        residual =
            std::max(normalized_gap, cone_complementarity_residual(K, x, y));
        optimal = residual <= tolerance;
        if (!std::isfinite(residual)) {
          residual = T(0);
        } else if (!optimal && previous_residual > T(0)) {
          const T ratio = std::min(T(1), residual / previous_residual);
          predictor_weight = rho * (T(1) - ratio * tolerance / residual);
        }
      }
      previous_residual = residual;
      tag = get_tag(optimal);
      AKREON_IPM_OBSERVE(point(std::max(current.rp_norm, current.req_norm),
                               current.rd_norm, res.mu, std::get<0>(alpha_xy),
                               std::get<1>(alpha_xy)));
#ifdef AKREON_REPORT_OUTPUT
      iter_trace.tag = tag;
      iter_trace.event = res.event;
      iter_trace.stalled = res.stalled;
      trace.commit_iter();
      res.solver_trace = trace;
#endif
    }

    AKREON_IPM_OBSERVE(phase(post));
    if (i == 0) {
      res.convex_obj = linalg::inner_product(c, z);
      res.dual_obj = dual_objective();
    }
  }

  /// Recover the cone components of a homogeneous Newton correction.
  template <size_t I = 0, size_t Start = 0>
  constexpr void correct_cones(Step& trial, const Var& dz, const auto& F,
                               const auto& K, const auto& scalings) const {
    if constexpr (I < NumCones) {
      const auto cone = std::get<I>(K);
      using Slack = conic::cone_slack_t<decltype(cone)>;
      constexpr size_t End = Start + linalg::vector_dim_v<Slack>;
      const auto dx = F.template apply<Start, End>(dz);
      const auto dy = std::get<0>(*std::get<I>(scalings)).apply(dx);
      for (size_t j = Start; j < End; ++j) {
        trial.px(j) += dx(j - Start);
        trial.py(j) -= dy(j - Start);
      }
      correct_cones<I + 1, End>(trial, dz, F, K, scalings);
    }
  }

  /// Reuse the regularized factors once if the original stationarity
  /// equation would lose dual feasibility at a full Newton step.
  constexpr void refine_step(Step& step, const Residuals& current,
                             const auto& F, const EqMat& A, const auto& K,
                             const auto& scalings, const auto& eq,
                             const auto& factor, T dual_tol,
                             T equality_tol) const {
    if (!(current.rd_norm <= dual_tol)) return;
    const auto defect = [&](const Step& direction) {
      return current.rd +
             dual_residual(F, A, Var{}, direction.pnu, direction.py);
    };
    const auto rd = defect(step);
    const T before = linalg::L2<Var>()(rd);
    if (!(before > dual_tol) || !std::isfinite(before)) return;
    const auto req = equality_residual(A, current.req, step.pz);
    const auto [dz, dnu, event] = eq.solve_step(factor, Var{}, rd, req);
    if (linalg::is_fatal_event(event)) return;
    Step trial = step;
    trial.pz = step.pz + dz;
    if constexpr (EqRows > 0) {
      trial.pnu = step.pnu + dnu;
      const auto remaining = equality_residual(A, current.req, trial.pz);
      if (!(linalg::L2<NuVar>()(remaining) <=
            std::max(equality_tol, linalg::L2<NuVar>()(req))))
        return;
    }
    correct_cones(trial, dz, F, K, scalings);
    if (linalg::L2<Var>()(defect(trial)) < before) step = trial;
  }

  /**
   * @brief accumulate block
   *
   * [  0 F^T -A^T  0 ] [ p_z  ] = -[ r_d  ]
   * [  F 0    0   -I ] [ p_y  ]    [ r_p1 ]
   * [ -A 0    0    0 ] [ p_nu ]    [ r_p2 ]
   * [  0 I    0    H ] [ p_x  ]    [ r_c  ]
   *
   * 2x2 Saddle System
   * [ -F^T H F -A^T ] [ p_z; p_nu ] = - [ hat{r}_d; r_p2 ]
   * [ -A        0   ]
   *
   * where M = sum(F_i^T H_i F_i)
   *
   * @param[in,out] M_blk Primal Newton matrix updated in place
   * @param F mapping from R^n -> conic space
   * @param K cartesian product of cones
   * @param x in K
   * @param y in K^*
   *
   * @param[out] scalings Cone operators shared by both directions on success.
   * @return The first fatal cone scaling event, or NONE on completion.
   * Discard the partially assembled matrix on failure.
   */
  template <std::size_t idx = 0, std::size_t Start = 0>
  constexpr auto accumulate_block(auto& M_blk,
                                  const newton::ConeColumns<ConeMat>& F,
                                  const auto& K, const ConeVar& x,
                                  const ConeVar& y, auto& scalings,
                                  bool reuse = false) const {
    if constexpr (idx >= NumCones) return linalg::NumericalEvent::NONE;
    else {
      const auto Ki = std::get<idx>(K);
      using Slack = conic::cone_slack_t<decltype(Ki)>;

      constexpr std::size_t KiRows = linalg::vector_dim_v<Slack>;
      constexpr std::size_t End = Start + KiRows;

      using ConePoint = linalg::Vector<T, End - Start>;
      ConePoint xk{}, yk{};

      for (std::size_t i = Start, j = 0; i < End; ++i, ++j)
        xk(j) = x(i), yk(j) = y(i);

      AKREON_IPM_OBSERVE(phase(scaling));
      auto& cached = std::get<idx>(scalings);
      if (!reuse) cached.emplace(conic::cache_scaling(Ki.H(xk, yk)));
      const auto& [P, event] = *cached;
      if (linalg::is_fatal_event(event)) return event;

      AKREON_IPM_OBSERVE(phase(assembly));
      if constexpr (requires { M_blk.template add<Start, End>(F, P); })
        M_blk.template add<Start, End>(F, P);
      else newton::add_cone<Start, End>(M_blk, F, P);
      return accumulate_block<idx + 1, End>(M_blk, F, K, x, y, scalings, reuse);
    }
  }

  /**
   * @brief seed problem
   *
   * Initialize x in K and y in K^* with initial primal & dual points in
   * each cone
   *
   * @param K cartesian product of cones
   * @param x in K
   * @param y in K^*
   * @param warm_start (bool)
   *
   * @return nu
   */
  template <std::size_t idx = 0, std::size_t Start = 0>
  constexpr T seed_prob(const auto& K, ConeVar& x, ConeVar& y,
                        bool warm_start) const {
    if constexpr (idx >= NumCones) return T(0);
    else {
      const auto Ki = std::get<idx>(K);
      using Slack = conic::cone_slack_t<decltype(Ki)>;

      constexpr std::size_t KiRows = linalg::vector_dim_v<Slack>;
      constexpr std::size_t End = Start + KiRows;

      if (warm_start) {
        using ConePoint = linalg::Vector<T, End - Start>;
        ConePoint xk{}, yk{};
        for (std::size_t i = Start, j = 0; i < End; ++i, ++j)
          xk(j) = x(i), yk(j) = y(i);

        if (Ki.in_cone(xk) && Ki.in_dual_cone(yk))
          return Ki.nu() + seed_prob<idx + 1, End>(K, x, y, warm_start);
      }

      const auto x0 = Ki.x0(), y0 = Ki.y0();
      for (std::size_t i = Start, j = 0; i < End; ++i, ++j)
        x(i) = x0(j), y(i) = y0(j);

      return Ki.nu() + seed_prob<idx + 1, End>(K, x, y, warm_start);
    }
  }

  /**
   * @brief alpha max
   *
   * for each cone compute alpha max and return
   *
   * @param alpha_x max step to boundary
   * @param alpha_y max step to boundary
   * @param K cartesian product of cones
   * @param x in K
   * @param y in K^*
   * @param px newton step in x dir
   * @param py newton step in y dir
   *
   * @return alpha_max
   */
  template <std::size_t idx = 0, std::size_t Start = 0>
  constexpr auto alpha_max(T&& alpha_x, T&& alpha_y, const auto& K,
                           const ConeVar& x, const ConeVar& y,
                           const ConeVar& px, const ConeVar& py) const {
    if constexpr (idx >= NumCones) {
      const auto ax = std::max(T(0), std::min(T(1), alpha_x));
      const auto ay = std::max(T(0), std::min(T(1), alpha_y));
      return std::tuple(ax, ay);
    } else {
      const auto Ki = std::get<idx>(K);
      using Slack = conic::cone_slack_t<decltype(Ki)>;
      constexpr std::size_t KiRows = linalg::vector_dim_v<Slack>;
      constexpr std::size_t End = Start + KiRows;

      using ConePoint = linalg::Vector<T, End - Start>;
      ConePoint xk{}, yk{}, pxk{}, pyk{};

      for (std::size_t i = Start, j = 0; i < End; ++i, ++j)
        xk(j) = x(i), yk(j) = y(i), pxk(j) = px(i), pyk(j) = py(i);

      alpha_x = std::min(Ki.alpha_max(xk, pxk), alpha_x);
      alpha_y = std::min(Ki.alpha_max_dual(yk, pyk), alpha_y);

      return alpha_max<idx + 1, End>(std::move(alpha_x), std::move(alpha_y), K,
                                     x, y, px, py);
    }
  }

  /**
   * @brief in cones membership check
   *
   * check x in K and y in K^*
   *
   * @param K (cartesian product of cones)
   * @param x in K
   * @param y in K^*
   *
   * @return T/F
   */
  template <std::size_t idx = 0, std::size_t Start = 0>
  constexpr bool check_functional_proximity(const auto& K, const ConeVar& x,
                                            const ConeVar& y) const {
    if constexpr (idx >= NumCones) {
      return true;
    } else {
      const auto Ki = std::get<idx>(K);
      using Slack = conic::cone_slack_t<decltype(Ki)>;
      constexpr std::size_t KiRows = linalg::vector_dim_v<Slack>;
      constexpr std::size_t End = Start + KiRows;

      using ConePoint = linalg::Vector<T, End - Start>;
      ConePoint xk{}, yk{};
      for (std::size_t i = Start, j = 0; i < End; ++i, ++j)
        xk(j) = x(i), yk(j) = y(i);

      const auto beta_limit =
          functional_proximity_limit(Ki, beta + config.Delta);
      const auto [gamma_F, event] = Ki.gamma_F(xk, yk);
      bool rv = Ki.in_cone(xk) && Ki.in_dual_cone(yk) &&
                !linalg::is_fatal_event(event) && gamma_F < beta_limit;
      return rv && check_functional_proximity<idx + 1, End>(K, x, y);
    }
  }

  /**
   * @brief backtrack alpha to acquire next iterate
   *
   * @param alpha_xy (tuple alpha step in x & y dir)
   * @param K (cartesian product of cones)
   * @param F (cone map)
   * @param A (equality mat)
   * @param g (bias)
   * @param c (linear objective)
   * @param b (equality bias)
   * @param pz (newton step in z)
   * @param pnu (newton step in nu)
   * @param px (newton step in x)
   * @param py (newton step in y)
   * @param z in R^n
   * @param nu in EQ dim
   * @param x in K
   * @param y in K^*
   *
   * @param[in,out] curr Residuals at the current iterate, updated only on
   * acceptance.
   * @return T/F (indicates if backtracking found valid alpha)
   */
  constexpr bool backtrack_iterates(std::tuple<T, T>& alpha_xy, const auto& K,
                                    const newton::ConeColumns<ConeMat>& F,
                                    const EqMat& A, const ConeVar& g,
                                    const Var& c, const NuVar& b, const Var& pz,
                                    const NuVar& pnu, const ConeVar& px,
                                    const ConeVar& py, Var& z, NuVar& nu,
                                    ConeVar& x, ConeVar& y, Residuals& curr) {
    T& ax = std::get<0>(alpha_xy);
    T& ay = std::get<1>(alpha_xy);
    ax = std::max(T(0), ax);
    ay = std::max(T(0), ay);

    constexpr T residual_growth{1.05};
    // Allow residuals to move within feasibility tolerances so roundoff near
    // zero does not force smaller steps while the gap is still closing.
    const T dual_limit =
        std::max(residual_growth * curr.rd_norm, config.dual_feas_tol);
    const T primal_limit =
        std::max(residual_growth * curr.rp_norm, config.primal_feas_tol);
    const T equality_limit =
        std::max(residual_growth * curr.req_norm, config.primal_feas_tol);

    for (std::size_t i = 0; i < config.backtrack_steps; ++i) {
      AKREON_IPM_OBSERVE(trial());
      const auto z_tmp = z + ax * pz;
      const auto nu_tmp = nu + ax * pnu;
      const auto x_tmp = x + ax * px;
      const auto y_tmp = y + ay * py;

      const auto tmp =
          compute_residuals(F, A, g, c, b, z_tmp, nu_tmp, x_tmp, y_tmp);

      const bool inflation_check = tmp.rd_norm <= dual_limit &&
                                   tmp.rp_norm <= primal_limit &&
                                   tmp.req_norm <= equality_limit;

      if (inflation_check && finite_decision(z_tmp) &&
          check_functional_proximity(K, x_tmp, y_tmp)) {
        x = x_tmp;
        y = y_tmp;
        z = z_tmp;
        nu = nu_tmp;
        curr = tmp;
        report_residuals(curr);
        return true;
      }

      ax *= rho;
      ay *= rho;
    }
    return false;
  }

  /// Sparse products can skip an entire unconstrained decision coordinate.
  static constexpr bool finite_decision(const Var& z) {
    for (size_t j = 0; j < N; ++j)
      if (!std::isfinite(z(j))) return false;
    return true;
  }

  /// Keep the result consistent even if a later factorization fails.
  constexpr void report_residuals(const Residuals& current) {
    res.rd = current.rd;
    res.rp = current.rp;
    res.req = current.req;
  }

  /**
   * @brief dual residual
   *
   * F^T y - A^T nu - c = rd
   *
   * @param F (global map)
   * @param A (equality map)
   * @param c (linear objective)
   * @param nu (equality multiplier)
   * @param y (dual var slack)
   *
   * @return rd
   */
  constexpr auto dual_residual(const newton::ConeColumns<ConeMat>& F,
                               const EqMat& A, const Var& c, const NuVar& nu,
                               const ConeVar& y) const {
    if constexpr (EqRows == 0) return F.transpose_apply(y) - c;
    else return F.transpose_apply(y) - linalg::transpose(A) * nu - c;
  }

  /**
   * @brief primal residual
   *
   * rp = F z + g - x
   *
   * @param F (global map)
   * @param g (dual objective / bias)
   * @param z (dec var)
   * @param x (primal var slack)
   *
   * @return rp
   */
  constexpr auto primal_residual(const newton::ConeColumns<ConeMat>& F,
                                 const ConeVar& g, const Var& z,
                                 const ConeVar& x) const {
    return F.apply(z) + g - x;
  }

  /**
   * @brief equality residual
   *
   * req = b - A z
   *
   * @param A (eq mat)
   * @param b (bias)
   * @param z (dec var)
   *
   * @return req
   */
  constexpr auto equality_residual(const EqMat& A, const NuVar& b,
                                   const Var& z) const {
    if constexpr (EqRows == 0) return NuVar{};
    else return b - A * z;
  }

  /**
   * @brief compute residual vectors and norms for the current iterate
   *
   * @param F (R^n -> conic space)
   * @param A (equality)
   * @param g (dual weights)
   * @param c (primal weights)
   * @param b (bias affine eq)
   * @param z (dec var)
   * @param nu (equality multiplier)
   * @param x in K
   * @param y in K^*
   */
  constexpr Residuals compute_residuals(const newton::ConeColumns<ConeMat>& F,
                                        const EqMat& A, const ConeVar& g,
                                        const Var& c, const NuVar& b,
                                        const Var& z, const NuVar& nu,
                                        const ConeVar& x,
                                        const ConeVar& y) const {
    Residuals residuals{};
    residuals.rd = dual_residual(F, A, c, nu, y);
    residuals.rp = primal_residual(F, g, z, x);
    residuals.req = equality_residual(A, b, z);
    residuals.rd_norm = linalg::L2<Var>()(residuals.rd);
    residuals.rp_norm = linalg::L2<ConeVar>()(residuals.rp);
    residuals.req_norm = linalg::L2<NuVar>()(residuals.req);
    return residuals;
  }

  /**
   * @brief Prepare equality elimination for the predictor and corrector.
   *
   * @param M_ldl Valid factor of the regularized primal block.
   * @param A Linear equality map.
   * @param layout Schur storage for two or more equalities.
   * @return Optional coupling and numerical event. A failed solve or invalid
   * Schur factor leaves the optional empty.
   */
  constexpr auto make_equality_coupling(
      const newton::MatrixFactor<EqTranspose> auto& M_ldl, const EqMat& A,
      newton::StorageLayout layout) const {
    const auto& schur_config = config.schur;

    if constexpr (EqRows == 0) {
      using Coupling = NoEqualityCoupling<Var, NuVar>;
      return std::tuple(std::optional<Coupling>{Coupling{}},
                        linalg::NumericalEvent::NONE);
    } else if constexpr (EqRows == 1) {
      const auto [M_inv_AT, event] = M_ldl.apply(linalg::transpose(A));
      using Coupling = ScalarEqualityCoupling<EqMat, T, Var, NuVar>;
      if (linalg::is_fatal_event(event))
        return std::tuple(std::optional<Coupling>{}, event);

      const auto S = A * M_inv_AT;

      if (!std::isfinite(S(0, 0)) || S(0, 0) <= 0 || S(0, 0) < schur_config.tol)
        return std::tuple(std::optional<Coupling>{},
                          linalg::NumericalEvent::FACTORIZATION_FAILED);

      return std::tuple(std::optional<Coupling>{Coupling(A, S(0, 0))},
                        linalg::NumericalEvent::NONE);
    } else {
      const auto [M_inv_AT, event] = M_ldl.apply(linalg::transpose(A));
      using SchurFactor = newton::NewtonFactor<T, EqRows>;
      using Coupling = SchurEqualityCoupling<EqMat, SchurFactor, Var, NuVar>;
      if (linalg::is_fatal_event(event))
        return std::tuple(std::optional<Coupling>{}, event);

      const auto S_ldl =
          SchurFactor::try_build(layout, schur_config, [&](auto& m) {
            newton::add_product(m, A, M_inv_AT);
            return true;
          });
      if (!S_ldl || !S_ldl->is_valid())
        return std::tuple(std::optional<Coupling>{},
                          linalg::NumericalEvent::FACTORIZATION_FAILED);

      return std::tuple(std::optional<Coupling>{Coupling(A, *S_ldl)},
                        linalg::NumericalEvent::NONE);
    }
  }

  /**
   * @brief blend affine-scaling and centering newton directions
   *
   * @param pred_step (Newton dir for affine scaling dir)
   * @param corr_step (Newton dir for centering)
   * @param weight Fraction of the affine direction.
   *
   * @return blended (Newton dir)
   */
  constexpr Step blend_steps(const Step& pred_step, const Step& corr_step,
                             T weight) const {
    Step blended{};
    blended.px = weight * pred_step.px + (T(1) - weight) * corr_step.px;
    blended.py = weight * pred_step.py + (T(1) - weight) * corr_step.py;
    blended.pz = weight * pred_step.pz + (T(1) - weight) * corr_step.pz;
    blended.pnu = weight * pred_step.pnu + (T(1) - weight) * corr_step.pnu;
    return blended;
  }

  /**
   * @brief get tag for current iterate
   *
   * @return tag (SolverResult)
   */
  constexpr auto get_tag(bool optimal) const {
    config::SolverResult tag;
    if (optimal) tag = config::SolverResult::OPTIMAL;
    else if (primal_feas && dual_feas)
      tag = config::SolverResult::PRIMAL_DUAL_FEASIBLE;
    else if (primal_feas && gap_min) tag = config::SolverResult::PRIMAL_OPTIMAL;
    else if (dual_feas && gap_min) tag = config::SolverResult::DUAL_OPTIMAL;
    else if (primal_feas) tag = config::SolverResult::PRIMAL_FEASIBLE;
    else if (dual_feas) tag = config::SolverResult::DUAL_FEASIBLE;
    else if (gap_min) tag = config::SolverResult::INFEASIBLE_OPTIMAL;
    else tag = config::SolverResult::INFEASIBLE_OR_UNBOUNDED;
    return tag;
  }

  /** @brief member vars */
  config::PrimalDualIPMConfig<T> config; ///< PD-IPM config
};

} // namespace convex

#undef AKREON_IPM_OBSERVE
