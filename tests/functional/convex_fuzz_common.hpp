/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdio>
#include <random>

#include <akreon/linalg/linalg.hpp>
#include <akreon/convex/convex.hpp>

using namespace linalg;
using namespace convex;
using namespace config;

namespace functional_test {

/// @brief global fuzz test params
constexpr std::size_t TRIALS = 100;
constexpr double TOL = 1e-3;

/// Check the final iterate against the canonical maps independently of
/// Newton storage, including equality feasibility when the model has rows.
bool valid_solution(const auto& prob, const auto& cfg, const auto& res) {
  const auto& [z, x, y, nu] = res.iterate;
  const auto f = prob.constraint_map();
  const auto c = prob.linear_objective();
  const auto rp = f(z) - x;
  const auto primal_cost = inner_product(c, z);
  auto dual_cost = -inner_product(f.translation(), y);
  auto rd = transpose(f.linear_part()) * y - c;
  // Check both sides of each cone before testing the aggregate gap.
  size_t offset = 0;
  double degree = 0;
  auto feasible = [&]<class C>(const C& cone) {
    conic::cone_slack_t<C> primal{}, dual{};
    for (size_t i = 0; i < vector_dim_v<decltype(primal)>; ++i, ++offset) {
      primal(i) = x(offset);
      dual(i) = y(offset);
    }
    degree += cone.nu();
    return cone.in_cone(primal) && cone.in_dual_cone(dual);
  };
  if (!std::apply(
          [&](const auto&... cones) { return (feasible(cones) && ...); },
          prob.constraint_cones()))
    return false;
  auto norm = []<class V>(const V& v) { return L2<V>{}(v); };
  if constexpr (vector_dim_v<decltype(nu)> > 0) {
    const auto a = prob.equality_map();
    dual_cost -= inner_product(a.translation(), nu);
    rd = rd - transpose(a.linear_part()) * nu;
    const auto req = a.translation() - a.linear_part() * z;
    if (!(norm(req) <= cfg.primal_feas_tol && norm(req - res.req) <= 1e-10))
      return false;
  }
  return !is_fatal_event(res.event) && res.mu >= 0 &&
         std::abs(primal_cost - dual_cost) <=
             cfg.duality_gap_tol *
                 std::max({1.0, std::abs(primal_cost), std::abs(dual_cost)}) &&
         std::abs(res.mu - inner_product(x, y) / degree) <= 1e-10 &&
         norm(rp) <= cfg.primal_feas_tol && norm(rd) <= cfg.dual_feas_tol &&
         norm(rp - res.rp) <= 1e-10 && norm(rd - res.rd) <= 1e-10 &&
         std::abs(res.convex_obj - primal_cost) <= 1e-10 &&
         std::abs(res.dual_obj - dual_cost) <= 1e-10;
}

// Fixed-size box LPs with pairwise upper bounds. The edge endpoints
// determine the exact support of the orthant Newton system.
template <size_t N>
auto coupled_lp(convex::newton::StorageLayout layout,
                const Vector<double, N>& cost) {
  static_assert(N >= 4 && N % 2 == 0);
  using Space = Matrix<double, 1, N>;
  using enum convex::newton::StorageLayout;
  const auto x = Variable<VarMeta<Space>>();
  Matrix<double, 3 * N - 1, N> a{};
  Vector<double, 3 * N - 1> b{};
  for (size_t i = 0; i < N; ++i) {
    a(i, i) = -1;
    a(N + i, i) = 1;
    b(N + i) = 1;
    if (i == 0) continue;
    const size_t row = 2 * N + i - 1;
    b(row) = 1.25;
    a(row, i) = 1;
    if (layout == tridiagonal || (layout == block_diagonal_2x2 && i % 2))
      a(row, i - 1) = 1;
    if (layout == arrowhead) a(row, 0) = 1;
  }
  return make_problem(x)
      .in_set(Polyhedron(a, b, x))
      .minimize(WeightedSum<Space>()(cost, x));
}

/// @brief aliases for fuzz tests
template <std::size_t N>
using SpaceT = Matrix<double, 1, N>;

template <std::size_t N>
using VecT = Vector<double, N>;

template <std::size_t N>
using MatT = Matrix<double, N, N>;

/**
 * @brief make bounded R^n_+ prob
 *
 * @param x (dec var)
 * @param prob (convex problem)
 * @param cap (scalar)
 *
 * @return new prob
 */
template <std::size_t N, typename Var, typename Prob>
auto make_bounded_nonneg_problem(const Var& x, const Prob& prob,
                                 const double cap) {
  Matrix<double, N + 1, N> A{};
  Vector<double, N + 1> b{};

  for (std::size_t i = 0; i < N; ++i) {
    A(i, i) = -1.0;
    A(N, i) = 1.0;
  }
  b(N) = cap;

  const auto bounded_poly = Polyhedron(A, b, x);
  return prob.in_set(bounded_poly);
}

/**
 * @brief make R^n_+ prob
 *
 * @param x (dec var)
 * @param prob (convex problem)
 *
 * @return new prob
 */
template <std::size_t N, typename Var, typename Prob>
auto make_nonneg_problem(const Var& x, const Prob& prob) {
  Matrix<double, N, N> A{};
  Vector<double, N> b{};

  for (std::size_t i = 0; i < N; ++i) A(i, i) = -1.0;

  const auto nonneg_poly = Polyhedron(A, b, x);
  return prob.in_set(nonneg_poly);
}

/**
 * @brief make vec helper
 *
 * @param rng (random range)
 * @param d (uniform real dist)
 *
 * @return vec
 */
template <std::size_t N>
auto make_vec(std::mt19937& rng, std::uniform_real_distribution<double>& d) {
  VecT<N> x{};
  for (std::size_t i = 0; i < N; ++i) x(i) = d(rng);
  return x;
}

/**
 * @brief make diag psd
 *
 * @param rng (random range)
 * @param d (uniform real dist)
 *
 * @return P
 */
template <std::size_t N>
auto make_diag_psd(std::mt19937& rng,
                   std::uniform_real_distribution<double>& d) {
  MatT<N> P{};
  for (std::size_t i = 0; i < N; ++i) P(i, i) = d(rng);
  return P;
}

/**
 * @brief sum decision
 *
 * @param z (vec)
 *
 * @return sum
 */
template <std::size_t N, linalg::VectorContainer Vec>
double sum_decision(const Vec& z) {
  double s = 0.0;
  for (std::size_t i = 0; i < N; ++i) s += z(i);
  return s;
}

/**
 * @brief all nonneg
 *
 * @param z (vec)
 * @param tol (scalar)
 *
 * @return T/F
 */
template <std::size_t N, linalg::VectorContainer Vec>
bool all_nonnegative(const Vec& z, double tol) {
  for (std::size_t i = 0; i < N; ++i) {
    if (z(i) < -tol) return false;
  }
  return true;
}

/**
 * @brief make fuzz config
 *
 * @return config
 */
inline auto make_fuzz_config() {
  PrimalDualIPMConfig<double> cfg{};
  cfg.steps = 24;
  cfg.primal_feas_tol = TOL;
  cfg.dual_feas_tol = TOL;
  cfg.duality_gap_tol = TOL;
  return cfg;
}

/**
 * @brief run trials
 *
 * @param name (string)
 * @param trials (std::size_t)
 * @param trial func
 *
 * @return T/F
 */
template <typename Fn>
bool run_trials(const char* name, const std::size_t trials, Fn&& fn) {
  std::mt19937 rng(0xC0FFEE);
  for (std::size_t i = 0; i < trials; ++i) {
    if (!fn(rng)) {
      std::fprintf(stderr, "%s failed on trial %zu\n", name, i);
      return false;
    }
  }
  std::printf("%s passed %zu trials\n", name, trials);
  return true;
}

} // namespace functional_test
