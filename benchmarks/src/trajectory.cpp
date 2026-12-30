// Copyright © 2026 Akreon LLC
// SPDX-License-Identifier: Apache-2.0

#include <akreon/convex/convex.hpp>
#include <chrono>
#include <cstdlib>
#include <dlfcn.h>
#include <iomanip>
#include <iostream>
#include <optional>

namespace {
using namespace convex;
using namespace linalg;
using namespace conic;
using Clock = std::chrono::steady_clock;
constexpr size_t N = BENCH_SIZE;

/// Stream a constant scalar-last conic matrix, then one parameter set per tick.
template <size_t Bounds>
void trajectory(const std::string& mode, bool replay) {
  constexpr size_t M = Bounds + N + 2;
  Matrixd<M, N + 1> F{};
  for (size_t i = 0; i < M; ++i)
    for (size_t j = 0; j <= N; ++j) std::cin >> F(i, j);
  Vectord<M> g{};
  Matrixd<1, N + 1> c{};
  auto build = [&] {
    const ConeBlock block(affine::AffineMap(F, g),
                          NonnegOrthantCone<Vectord<Bounds>>{},
                          SecondOrderCone<Vectord<N + 2>>{});
    auto builder = make_builder<Matrixd<1, N + 1>>(
        affine::AffineMap(c), block,
        affine::AffineMap(Matrixd<0, N + 1>{}, Vectord<0>{}));
    return ConvexProblem<decltype(builder), StageType::PROBLEM_SET>(builder);
  };
  auto problem = build();
  using Solver = PrimalDualIPM<decltype(problem)>;
  decltype(Solver::res.iterate) previous{};
  bool ready = false;
  config::PrimalDualIPMConfig<double> cfg{};
  cfg.steps = 100;
  cfg.primal_feas_tol = cfg.dual_feas_tol = cfg.duality_gap_tol = 1e-7;
  using Probe = void (*)(size_t*);
  auto probe =
      reinterpret_cast<Probe>(dlsym(RTLD_DEFAULT, "convex_heap_probe"));
  if (replay && !probe) throw std::runtime_error("Missing heap probe");
  if (replay) {
    size_t control[2]{};
    probe(control);
    void* allocation = std::malloc(1);
    asm volatile("" : : "g"(allocation) : "memory");
    probe(nullptr);
    if (!allocation || control[0] == 0)
      throw std::runtime_error("Heap probe is not interposed");
    std::free(allocation);
  }
  size_t ticks{};
  if (!(std::cin >> ticks)) throw std::runtime_error("Missing tick count");
  for (size_t k = 0; k < ticks; ++k) {
    for (size_t i = 0; i <= N; ++i) std::cin >> c(0, i);
    for (size_t i = 0; i < M; ++i) std::cin >> g(i);
    if constexpr (Bounds > 2 * N)
      for (size_t j = 0; j < N; ++j) std::cin >> F(2 * N, j);
    if (!std::cin) throw std::runtime_error("Incomplete tick");
    size_t heap[2]{};
    if (replay) probe(heap);
    auto start = Clock::now();
    if (mode == "cold" || !k) problem = build();
    else {
      problem.builder.coord_map = affine::AffineMap(c);
      problem.builder.cb.map = affine::AffineMap(F, g);
    }
    std::optional<Solver> solver;
    const bool warm = ready && (mode == "warm" || mode == "shift");
    if (warm) {
      if (mode == "shift") {
        for (size_t i = 0; i + 1 < N; ++i) {
          previous.z(i) = previous.z(i + 1);
          for (size_t row : {i, i + N}) {
            previous.x(row) = previous.x(row + 1);
            previous.y(row) = previous.y(row + 1);
          }
        }
      }
      solver.emplace(problem, previous, cfg);
    } else solver.emplace(problem, cfg);
    const auto first_solve_end = Clock::now();
    const auto solved = [&] {
      const auto& r = solver->res;
      return r.tag == config::SolverResult::OPTIMAL && !r.stalled &&
             !is_fatal_event(r.event);
    };
    const bool retry = warm && !solved();
    const auto spent = retry ? solver->res.num_iter : 0;
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  first_solve_end - start)
                  .count();
    if (retry) {
      const auto retry_start = Clock::now();
      solver.emplace(problem, cfg);
      ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() -
                                                                 retry_start)
                .count();
    }
    const auto& r = solver->res;
    ready = solved();
    if (ready && (mode == "warm" || mode == "shift")) previous = r.iterate;
    if (replay) probe(nullptr);
    std::cout << ns << ' ' << spent + r.num_iter << ' ' << ready << ' '
              << (warm + retry) << ' ' << heap[0] << ' ' << heap[1];
    for (size_t i = 0; i <= N; ++i) std::cout << ' ' << r.iterate.z(i);
    for (size_t i = 0; i < M; ++i) std::cout << ' ' << r.iterate.y(i);
    std::cout << '\n';
  }
}
} // namespace
int main(int argc, char** argv) {
  if (argc != 4) return 2;
  std::cout << std::setprecision(17);
  if (std::string(argv[1]) == "cbf")
    trajectory<2 * N + 1>(argv[2], std::string(argv[3]) == "heap");
  else trajectory<2 * N>(argv[2], std::string(argv[3]) == "heap");
}
