// Copyright © 2026 Akreon LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <array>
#include <chrono>
#include <iostream>
#include <cstdlib>
#include <type_traits>

namespace bench {
/// One fixed-capacity recorder per single-threaded diagnostic executable.
struct Recorder {
  using Clock = std::chrono::steady_clock;
  enum Phase {
    setup,
    assembly,
    scaling,
    factor,
    equality,
    residuals,
    predictor,
    corrector,
    search,
    termination,
    post,
    count
  };
  /// Accepted iterate, elapsed nanoseconds and line-search trial count.
  struct Point {
    double ns;
    double primal;
    double dual;
    double mu;
    double ax;
    double ay;
    size_t trials;
  };
  /// Exclusive nanoseconds accumulated across the complete solve.
  std::array<double, count> times{};
  /// Capacity matches the driver iteration limit.
  std::array<Point, 100> points{};
  size_t used{};
  size_t attempts{};
  Phase current{setup};
  Clock::time_point start{};
  Clock::time_point last{};

  void begin() {
    used = attempts = 0;
    times.fill(0);
    current = setup;
    start = last = Clock::now();
  }
  void phase(Phase next) {
    const auto now = Clock::now();
    times[current] +=
        std::chrono::duration<double, std::nano>(now - last).count();
    current = next;
    last = now;
  }
  void trial() { ++attempts; }
  void point(double primal, double dual, double mu, double ax, double ay) {
    if (used == points.size()) std::abort();
    points[used++] = {
        std::chrono::duration<double, std::nano>(Clock::now() - start).count(),
        primal,
        dual,
        mu,
        ax,
        ay,
        attempts};
    attempts = 0;
  }
  void emit() const {
    constexpr const char* names[] = {"setup",       "assembly",  "scaling",
                                     "factor",      "equality",  "residuals",
                                     "predictor",   "corrector", "search",
                                     "termination", "post"};
    std::cout << R"(,"phases":{)";
    for (size_t i = 0; i < count; ++i) {
      if (i) std::cout << ',';
      std::cout << '"' << names[i] << "\":" << times[i];
    }
    std::cout << R"(},"trace":[)";
    for (size_t i = 0; i < used; ++i) {
      if (i) std::cout << ',';
      const auto& p = points[i];
      std::cout << '[' << i + 1 << ',' << p.ns << ',' << p.primal << ','
                << p.dual << ',' << p.mu << ',' << p.ax << ',' << p.ay << ','
                << p.trials << ']';
    }
    std::cout << ']';
  }
};
inline Recorder recorder;
} // namespace bench
#define AKREON_IPM_OBSERVE(expr)                                               \
  do {                                                                         \
    using enum ::bench::Recorder::Phase;                                       \
    if (!std::is_constant_evaluated()) ::bench::recorder.expr;                 \
  } while (false)
