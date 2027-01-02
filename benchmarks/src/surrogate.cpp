// Copyright © 2026 Akreon LLC
// SPDX-License-Identifier: Apache-2.0

#include <akreon/convex/convex.hpp>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace convex;
using namespace linalg;
using namespace config;
using namespace conic;
using Clock = std::chrono::steady_clock;

/// Time fresh high-level DCP construction and solve for one seeded tick.
template <size_t N, bool Linear, size_t Extra>
void run(double tol) {
  using Space = Matrixd<1, N>;
  constexpr size_t M = 2 * N + Extra;
  const auto x = Variable<VarMeta<Space>>();
  Matrixd<N, N> P{};
  Matrixd<2 * N, N> box{};
  Matrixd<M, N> A{};
  Vectord<N> q{};
  Vectord<M> b{};
  size_t input_n{};
  size_t input_m{};
  size_t count{};
  if (!(std::cin >> input_n >> input_m >> count) || input_n != N ||
      input_m != M) {
    throw std::runtime_error("Invalid surrogate header");
  }
  for (size_t i = 0; i < N; ++i)
    for (size_t j = 0; j < N; ++j) std::cin >> P(i, j);
  for (size_t i = 0; i < 2 * N; ++i)
    for (size_t j = 0; j < N; ++j) std::cin >> box(i, j);
  for (size_t i = 0; i < 2 * N; ++i)
    for (size_t j = 0; j < N; ++j) A(i, j) = box(i, j);
  if (!std::cin) throw std::runtime_error("Incomplete surrogate matrices");

  auto build = [&] {
    auto problem = make_problem(x).in_set(Polyhedron(A, b, x));
    if constexpr (Linear) {
      return problem.minimize(WeightedSum<Space>()(q, x));
    } else {
      return problem.minimize(QuadForm<Space>()(P, q, 0., x));
    }
  };
  PrimalDualIPMConfig<double> cfg{};
  cfg.steps = 100;
  cfg.primal_feas_tol = cfg.dual_feas_tol = cfg.duality_gap_tol = tol;

  for (size_t k = 0; k < count; ++k) {
    for (size_t i = 0; i < N; ++i) std::cin >> q(i);
    for (size_t i = 0; i < M; ++i) std::cin >> b(i);
    if constexpr (Extra == 1) {
      for (size_t j = 0; j < N; ++j) std::cin >> A(2 * N, j);
    }
    if (!std::cin) throw std::runtime_error("Incomplete surrogate tick");

    const auto start = Clock::now();
    const PrimalDualIPM solver(build(), cfg);
    Vectord<N> x_out{};
    for (size_t i = 0; i < N; ++i) x_out(i) = solver.res.iterate.z(i);
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             Clock::now() - start)
                             .count();
    const auto& r = solver.res;
    const bool ok = r.tag == SolverResult::OPTIMAL && !r.stalled &&
                    !is_fatal_event(r.event);
    std::cout << elapsed << ' ' << r.num_iter << ' ' << ok << ' ';
    for (size_t i = 0; i < N; ++i) std::cout << x_out(i) << ' ';
    for (size_t i = 0; i < M; ++i) {
      std::cout << r.iterate.y(i);
      if (i + 1 < M) std::cout << ' ';
    }
    std::cout << '\n';
  }
}
} // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  std::cout << std::setprecision(17);
  const std::string kind = argv[1];
  const double tol = std::stod(argv[2]);
  if (kind == "box") {
    run<BENCH_SIZE, true, 0>(tol);
  } else if (kind == "allocation" || kind == "mpc" || kind == "mhe") {
    run<BENCH_SIZE, false, 0>(tol);
  } else if (kind == "cbf") {
    run<BENCH_SIZE, false, 1>(tol);
  } else {
    return 2;
  }
  return 0;
}
