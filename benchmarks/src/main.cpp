// Copyright © 2026 Akreon LLC
// SPDX-License-Identifier: Apache-2.0

#ifdef BENCH_PHASES
#include "phases.hpp"
#endif
#include <akreon/convex/convex.hpp>
#include <chrono>
#include <dlfcn.h>
#include <iomanip>
#include <iostream>
#include <random>

namespace bench {
using namespace convex;
using namespace linalg;
using namespace config;
using namespace conic;
using std::cout;

/// Emit JSON null for nonfinite iterates so failed seeds remain reportable.
void number(double v) {
  if (std::isfinite(v)) cout << v;
  else cout << "null";
}

/// Serialize a vector or a row of a dense coefficient matrix.
void array(size_t n, auto value) {
  cout << '[';
  for (size_t i = 0; i < n; ++i) {
    if (i) cout << ',';
    number(value(i));
  }
  cout << ']';
}

/// Preserve Akreon's row ordering here. The adapter moves SOC scalars first.
template <class C>
void block(const C&) {
  constexpr auto n = cone_dim_t<C>;
  using V = cone_slack_t<C>;
  if constexpr (std::same_as<C, NonnegOrthantCone<V>>)
    cout << "[\"nonnegative\"," << n;
  else if constexpr (std::same_as<C, SecondOrderCone<V>>)
    cout << "[\"soc\"," << n;
  else {
    constexpr size_t order = (sqrt_or(double(8 * n + 1)) - 1) / 2;
    static_assert(std::same_as<C, PositiveSemidefiniteCone<V, order>>);
    cout << "[\"psd\"," << order;
  }
  cout << ']';
}

/// Emit batch averages in nanoseconds, excluding the probe and calibration.
void timing(size_t samples, auto solve) {
  size_t count = 1;
  auto elapsed = [&] {
    const auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < count; ++i) { solve(); }
    return std::chrono::duration<double, std::nano>(
               std::chrono::steady_clock::now() - start)
        .count();
  };
  if (samples) {
    while (count < (1u << 20) && elapsed() < 50000) count *= 2;
    for (size_t i = 0; i < samples; ++i) {
      if (i) cout << ',';
      cout << elapsed() / count;
    }
  }
  cout << "],\"batch\":" << count << "}";
}

/// Build a fresh model and extract the original decision coordinates.
template <size_t N>
void pipeline(const char* key, auto build, const auto& cfg, size_t samples) {
  auto solve = [&] {
    asm volatile("" : : "g"(&build) : "memory");
    const PrimalDualIPM solver(build(), cfg);
    const auto& res = solver.res;
    Vectord<N> x{};
    for (size_t i = 0; i < N; ++i) x(i) = res.iterate.z(i);
    const bool ok = res.tag == SolverResult::OPTIMAL && !res.stalled &&
                    !is_fatal_event(res.event);
    return std::tuple{x, ok, res.num_iter};
  };
  const auto [x, ok, iters] = solve();
  cout << ",\"" << key << R"(":{"x":)";
  array(N, x);
  cout << R"(,"status":")" << (ok ? "Solved" : "Failed") << R"(","iterations":)"
       << iters << R"(,"times":[)";
  timing(ok ? samples : 0, [&] {
    const auto result = solve();
    asm volatile("" : : "g"(&result) : "memory");
  });
}

/// Measure fresh constructions, excluding DCP construction and JSON output.
template <size_t N>
void measure(auto build, double tol, size_t samples) {
  const auto prob = build();
  PrimalDualIPMConfig<double> cfg{};
  cfg.steps = 100;
  cfg.primal_feas_tol = cfg.dual_feas_tol = cfg.duality_gap_tol = tol;
  using Probe = void (*)(size_t*);
  const auto probe =
      reinterpret_cast<Probe>(dlsym(RTLD_DEFAULT, "convex_heap_probe"));
  size_t heap[2]{};
#ifdef BENCH_PHASES
  recorder.begin();
  const PrimalDualIPM warm(prob, cfg);
  asm volatile("" : : "g"(&warm.res) : "memory");
  recorder.begin();
#endif
  const PrimalDualIPM check(prob, cfg);
#ifdef BENCH_PHASES
  recorder.phase(Recorder::post);
#endif
  if (probe) {
    probe(heap);
    const PrimalDualIPM replay(prob, cfg);
    asm volatile("" : : "g"(&replay.res) : "memory");
    probe(nullptr);
  }
  const auto& res = check.res;
  const auto map = prob.constraint_map();
  const auto c = prob.linear_objective();
  constexpr size_t n = vector_dim_v<decltype(c)>;
  constexpr size_t m = vector_dim_v<decltype(map.translation())>;
  cout << ",\"q\":";
  array(n, c);
  cout << ",\"b\":";
  array(m, map.translation());
  cout << ",\"A\":[";
  for (size_t i = 0; i < m; ++i) {
    if (i) cout << ',';
    array(n, [&](size_t j) { return -map.linear_part()(i, j); });
  }
  cout << "],\"cones\":[";
  bool first = true;
  auto emit = [&](auto cone) {
    if (!first) cout << ',';
    first = false;
    block(cone);
  };
  std::apply([&](auto... cones) { (emit(cones), ...); },
             prob.constraint_cones());
  cout << "]";
#ifdef BENCH_STUDY
  const auto E = prob.equality_map().linear_part();
  constexpr auto rows = mat_rows_v<decltype(E)>;
  if constexpr (rows > 0) {
    cout << R"(,"E":[)";
    for (size_t i = 0; i < rows; ++i) {
      if (i) cout << ',';
      array(n, [&](size_t j) { return E(i, j); });
    }
    cout << R"(],"d":)";
    array(rows, prob.equality_map().translation());
    cout << R"(,"nu":)";
    array(rows, res.iterate.nu);
  }
#endif
  cout << R"(,"result":{"x":)";
  array(n, res.iterate.z);
  if (probe)
    cout << R"(,"allocations":)" << heap[0] << R"(,"bytes":)" << heap[1];
  cout << ",\"y\":";
  array(m, res.iterate.y);
  const bool ok = res.tag == SolverResult::OPTIMAL && !res.stalled &&
                  !is_fatal_event(res.event);
#ifdef BENCH_PHASES
  if (ok) recorder.emit();
#endif
  cout << ",\"status\":\"" << (ok ? "Solved" : "Failed")
       << "\",\"iterations\":" << res.num_iter << ",\"times\":[";
  timing(ok ? samples : 0, [&] {
    asm volatile("" : : "g"(&prob) : "memory");
#ifdef BENCH_PHASES
    recorder.begin();
#endif
    const PrimalDualIPM solver(prob, cfg);
#ifdef BENCH_PHASES
    recorder.phase(Recorder::post);
#endif
    asm volatile("" : : "g"(&solver.res) : "memory");
  });
#ifndef BENCH_STUDY
  if (samples) pipeline<N>("cold", build, cfg, samples);
#endif
}

/// Generate bounded programs with known optima and common original
/// coefficients.
template <size_t N>
void run(unsigned seed, double tol, size_t samples) {
  using Space = Matrixd<1, N>;
  std::mt19937 rng(seed);
  auto unit = [&] { return (rng() + 0.5) / 4294967296.; };
  const auto x = Variable<VarMeta<Space>>();
  Matrixd<2 * N, N> A{};
  Vectord<2 * N> b{};
  Vectord<N> q{};
  Vectord<N> p{};
  for (size_t i = 0; i < N; ++i) {
    A(i, i) = 1;
    A(i + N, i) = -1;
    b(i) = 1;
    q(i) = (i % 2 ? 1 : -1) * (0.5 + unit());
    p(i) = 1 + unit();
  }
  auto box = [&] { return make_problem(x).in_set(Polyhedron(A, b, x)); };
  auto cost = [&] { return WeightedSum<Space>()(q, x); };
  constexpr auto fixed_box = [] {
    constexpr auto v = Variable<VarMeta<Space>>();
    Matrixd<2 * N, N> H{};
    Vectord<2 * N> h{};
    for (size_t i = 0; i < N; ++i) {
      H(i, i) = 1;
      H(i + N, i) = -1;
      h(i) = 1;
    }
    return make_problem(v).in_set(Polyhedron(H, h, v));
  }();
  PrimalDualIPMConfig<double> update_cfg{};
  update_cfg.steps = 100;
  update_cfg.primal_feas_tol = update_cfg.dual_feas_tol =
      update_cfg.duality_gap_tol = tol;
  auto update = [&](auto build) {
    if (samples) pipeline<N>("update", build, update_cfg, samples);
  };
  cout << R"({"name":"Box LP")";
  measure<N>([&] { return box().minimize(cost()); }, tol, samples);
#ifndef BENCH_STUDY
  update([&] { return fixed_box.minimize(cost()); });
#endif
  cout << "}\n";
  cout << R"({"name":"Ball SOCP")";
  measure<N>(
      [&] {
        const auto ball =
            NormBall<NormBallMeta<Space>, decltype(x), NormBallType::L2>(
                Vectord<N>{}, 1., x);
        return make_problem(x).in_set(ball).minimize(cost());
      },
      tol, samples);
  cout << "}\n";
  cout << "{\"name\":\"Box QP\",\"diagonal\":";
  array(N, p);
  cout << ",\"linear\":";
  array(N, q);
  Matrixd<N, N> P{};
  for (size_t i = 0; i < N; ++i) P(i, i) = p(i);
  measure<N>([&] { return box().minimize(QuadForm<Space>()(P, q, 0., x)); },
             tol, samples);
#ifndef BENCH_STUDY
  update([&] { return fixed_box.minimize(QuadForm<Space>()(P, q, 0., x)); });
#endif
  cout << "}\n";
#ifdef BENCH_STUDY
  // Pair sums preserve the planted box optimum for alternating linear costs.
  auto paired = [&] {
    Vectord<N> a{};
    a(0) = a(1) = 1;
    auto first = box().in_set(Hyperplane(a, 1., x));
    if constexpr (N == 2) return first;
    else {
      Vectord<N> e{};
      e(2) = e(3) = 1;
      return first.in_set(Hyperplane(e, 1., x));
    }
  };
  cout << R"({"name":"Paired LP")";
  measure<N>([&] { return paired().minimize(cost()); }, tol, samples);
  cout << "}\n";
  cout << R"({"name":"Paired QP","diagonal":)";
  array(N, p);
  cout << R"(,"linear":)";
  array(N, q);
  measure<N>([&] { return paired().minimize(QuadForm<Space>()(P, q, 0., x)); },
             tol, samples);
  cout << "}\n";
#endif
  // A rank-one update gives a dense positive definite Hessian. Plant
  // an interior optimizer so the independent check needs no QP solver.
  Vectord<N> witness{};
  for (size_t i = 0; i < N; ++i) {
    witness(i) = 0.2 + 0.6 * unit();
    for (size_t j = 0; j < N; ++j) P(i, j) += q(i) * q(j) / N;
  }
  const auto linear = -1. * (P * witness);
  auto emit_qp = [&](const char* name) {
    cout << R"({"name":")" << name << R"(","hessian":[)";
    for (size_t i = 0; i < N; ++i) {
      if (i) cout << ',';
      array(N, [&](size_t j) { return P(i, j); });
    }
    cout << R"(],"linear":)";
    array(N, linear);
  };
  emit_qp("Dense QP");
  measure<N>(
      [&] { return box().minimize(QuadForm<Space>()(P, linear, 0., x)); }, tol,
      samples);
#ifndef BENCH_STUDY
  update(
      [&] { return fixed_box.minimize(QuadForm<Space>()(P, linear, 0., x)); });
#endif
  cout << "}\n";
  // Same original Hessian as Dense QP, supplied as factors.
  emit_qp("Factored QP");
  Vectord<N> d{};
  for (size_t i = 0; i < N; ++i) d(i) = std::sqrt(p(i));
  const auto u = (1. / std::sqrt(double(N))) * q;
  cout << R"(,"factor_diagonal":)";
  array(N, d);
  cout << R"(,"direction":)";
  array(N, u);
  measure<N>(
      [&] {
        return box().minimize(
            QuadForm<Space>::from_factors(d, u, linear, 0., x));
      },
      tol, samples);
#ifndef BENCH_STUDY
  update([&] {
    return fixed_box.minimize(
        QuadForm<Space>::from_factors(d, u, linear, 0., x));
  });
#endif
  cout << "}\n";
  cout << R"({"name":"Quadratic bound QCQP")";
  measure<N>(
      [&] {
        const auto norm =
            Norm<NormMeta<Space, Matrixd<1, 1>>, decltype(x), L2<Vectord<N>>>(
                x);
        const auto square = Square(norm);
        const auto bound =
            Inequality<InequalityType::LEQ, decltype(square), double>(square,
                                                                      1.);
        return make_problem(x).add_constraint(bound).minimize(cost());
      },
      tol, samples);
  cout << "}\n";
  if constexpr (N <= 8) {
    constexpr size_t M = N * (N + 1) / 2;
    using Packed = Matrixd<1, M>;
    Vector<Matrixd<N, N>, M> lower{};
    Vector<Matrixd<N, N>, M> upper{};
    Vectord<M> c{};
    size_t k = 0;
    for (size_t i = 0; i < N; ++i)
      for (size_t j = 0; j <= i; ++j, ++k) {
        lower(k)(i, j) = lower(k)(j, i) = i == j ? 1 : 1 / std::sqrt(2.);
        upper(k) = -1. * lower(k);
        if (i == j) c(k) = q(i);
      }
    const auto X = Variable<VarMeta<Packed>>();
    cout << R"({"name":"PSD bounds SDP")";
    measure<M>(
        [&] {
          return make_problem(X)
              .in_set(LMI(lower, Matrixd<N, N>{}, X))
              .in_set(LMI(upper, make_identity<double, N>(), X))
              .minimize(WeightedSum<Packed>()(c, X));
        },
        tol, samples);
    cout << "}\n";
  }
}
} // namespace bench

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  // Detect inactive allocator hooks before interpreting zero counts.
  if (auto probe = reinterpret_cast<void (*)(size_t*)>(
          dlsym(RTLD_DEFAULT, "convex_heap_probe"))) {
    size_t control[2]{};
    probe(control);
    void* allocation = std::malloc(137);
    asm volatile("" : : "g"(allocation) : "memory");
    probe(nullptr);
    std::free(allocation);
    if (control[0] != 1 || control[1] != 137) return 3;
  }
  std::cout << std::setprecision(17);
  bench::run<BENCH_SIZE>(std::stoul(argv[1]), std::stod(argv[2]),
                         std::stoul(argv[3]));
}
