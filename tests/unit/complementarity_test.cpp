/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>
#include <tuple>

#include <akreon/convex/solver/complementarity.hpp>
#include <akreon/linalg/linalg.hpp>
#include <akreon/convex/cones/rplus.hpp>
#include <akreon/convex/cones/exp_cone.hpp>
#include <akreon/convex/cones/soc.hpp>
#include <akreon/convex/cones/psd_cone.hpp>

using namespace linalg;
using namespace convex;
using namespace conic;

namespace {
template <class V>
constexpr auto orthant_residual(const V& x, const V& y) {
  return block_complementarity_residual(NonnegOrthantCone<V>{}, x, y);
}
} // namespace

TEST_CASE("PSD complementarity uses the Frobenius norm",
          "[complementarity_test]") {
  using V = Vectord<3>;
  constexpr auto cones = std::tuple{PositiveSemidefiniteCone<V, 2>{}};
  // Both matrices are positive definite. The off-diagonal product
  // contributes twice to the squared Frobenius norm.
  const V x{1., 0., 1e-9};
  const V y{2e-8, std::sqrt(2.) * 1e-4, 1.};
  constexpr double tol = 1e-5;
  REQUIRE(std::abs(inner_product(x, y)) < tol);
  const double off = 0.5 * (1. + 1e-9) * 1e-4;
  const double expected =
      std::sqrt(4e-16 + 1e-18 + 2. * off * off) / (L2<V>{}(x)*L2<V>{}(y));
  const auto residual = cone_complementarity_residual(cones, x, y);
  REQUIRE(std::abs(residual - expected) < 1e-15);
  REQUIRE(residual > tol);
  const V identity{1., 0., 1.};
  REQUIRE(std::abs(cone_complementarity_residual(cones, identity, identity) -
                   1. / std::sqrt(2.)) < 1e-15);
  REQUIRE(cone_complementarity_residual(cones, V{1., 0., 0.}, V{0., 0., 1.}) ==
          0.);
}

TEST_CASE("SOC direction can reject a small scalar gap",
          "[complementarity_test]") {
  using V = Vectord<3>;
  constexpr auto cones = std::tuple{SecondOrderCone<V>{}};
  constexpr V x{1., 0., 1.};
  constexpr V y{-1., 1e-4, 1.00000001};
  constexpr double tol = 1e-5;
  REQUIRE(std::abs(inner_product(x, y)) < tol);
  const auto residual = cone_complementarity_residual(cones, x, y);
  REQUIRE(std::abs(residual - 5e-5) < 1e-12);
  REQUIRE(residual > tol);
  REQUIRE(cone_complementarity_residual(cones, x, V{-1., 0., 1.}) == 0.);
  constexpr V interior{1., 0., 1.00000001};
  const auto base = cone_complementarity_residual(cones, interior, y);
  REQUIRE(base > tol);
  for (const auto scale : {1e-150, 1e150}) {
    const V a = scale * interior;
    const V b = (1. / scale) * y;
    REQUIRE(std::abs(cone_complementarity_residual(cones, a, b) - base) <
            1e-15);
  }
}

TEST_CASE("PD-IPM complementarity handles axial SOC tips",
          "[complementarity_test]") {
  using Slack = Vectord<2>;
  constexpr auto cones = std::tuple{SecondOrderCone<Slack>{}};
  const Slack x{0., 1.};
  for (double delta : {1e-3, 1e-12, 1e-300}) {
    const Slack y{0., delta};
    const auto residual = cone_complementarity_residual(cones, x, y);
    REQUIRE(residual == delta);
  }
  const Slack denormal_y{0., std::numeric_limits<double>::denorm_min()};
  REQUIRE(std::isinf(cone_complementarity_residual(cones, x, denormal_y)));
}

TEST_CASE("PD-IPM complementarity covers every block and reciprocal scaling",
          "[complementarity_test]") {
  using Orthant = Vectord<2>;
  using SOC = Vectord<3>;
  constexpr auto cones =
      std::tuple{NonnegOrthantCone<Orthant>{}, SecondOrderCone<SOC>{}};
  const Vectord<5> x{1., 0., 0.6, 0., 1.};
  const Vectord<5> y{0.8, 0., -0.6, 0., 1.};
  const auto base = cone_complementarity_residual(cones, x, y);
  // The orthant block contributes 0.8; the SOC block contributes 0.64/1.36.
  // A sum or an omitted first block would produce a different result.
  REQUIRE(std::abs(base - 0.8) < 1e-15);

  for (double scale : {1e-200, 1e200}) {
    Vectord<5> scaled_x{};
    Vectord<5> scaled_y{};
    for (std::size_t j = 0; j < 5; ++j) {
      scaled_x(j) = x(j) * scale;
      scaled_y(j) = y(j) / scale;
    }
    const auto scaled =
        cone_complementarity_residual(cones, scaled_x, scaled_y);
    REQUIRE(std::abs(scaled - base) < 1e-15);
  }

  auto bad = x;
  bad(2) = std::numeric_limits<double>::quiet_NaN();
  REQUIRE(std::isinf(cone_complementarity_residual(cones, bad, y)));
  auto bad_orthant = x;
  bad_orthant(0) = std::numeric_limits<double>::quiet_NaN();
  REQUIRE(std::isinf(cone_complementarity_residual(cones, bad_orthant, y)));
}

TEST_CASE("Orthant residual handles extreme intermediates safely",
          "[complementarity_test]") {
  using V = Vectord<8>;
  const double d = std::numeric_limits<double>::denorm_min();
  V lhs{};
  V rhs{};
  for (std::size_t j = 0; j < 8; ++j) {
    lhs(j) = d;
    rhs(j) = 0.25;
  }
  // The scale underflows to zero. Fail closed rather than return a false zero.
  REQUIRE(std::isinf(orthant_residual(lhs, rhs)));

  V huge{};
  V tiny{};
  for (std::size_t j = 0; j < 8; ++j) {
    huge(j) = 1e308;
    tiny(j) = 1e-320;
  }
  const auto result = orthant_residual(huge, tiny);
  const auto expected = std::sqrt(8.) * (tiny(0) * huge(0));
  REQUIRE(std::isfinite(result));
  REQUIRE(result > 0.);
  REQUIRE(std::abs(result - expected) <=
          4 * std::numeric_limits<double>::epsilon() * expected);

  // A non-integral normalized norm must not introduce a subnormal intermediate.
  using Pair = Vectord<2>;
  const Pair precision_lhs{1e308, 0.};
  const Pair precision_rhs{1e-320, 1e-320};
  const auto precision = orthant_residual(precision_lhs, precision_rhs);
  REQUIRE(precision == 1e308 * 1e-320);
}

TEST_CASE("Orthant residual rejects underflowed nonzero products",
          "[complementarity_test]") {
  using V = Vectord<3>;
  const double d = std::numeric_limits<double>::denorm_min();
  const V lhs{1., d, 0.};
  const V rhs{0., d, 1.};
  REQUIRE(std::isinf(orthant_residual(lhs, rhs)));
}

TEST_CASE("PD-IPM residual helpers support constant evaluation",
          "[complementarity_test]") {
  using V = Vectord<2>;
  constexpr V lhs{0., 1.};
  constexpr V rhs{0., 1e-12};
  constexpr auto cones = std::tuple{SecondOrderCone<V>{}};
  STATIC_REQUIRE(orthant_residual(lhs, rhs) == 1e-12);
  STATIC_REQUIRE(cone_complementarity_residual(cones, lhs, rhs) == 1e-12);
}

TEST_CASE("Tiny orthant terms preserve a representable residual",
          "[complementarity_test]") {
  const Vectorf<3> x{1.f, 1e-7f, 1e-25f};
  const Vectorf<3> y{1e-7f, 1.f, 1e-25f};
  REQUIRE(std::abs(orthant_residual(x, y) - std::sqrt(2.f) * 1e-7f) < 1e-12f);
}

TEST_CASE("Asymmetric complementarity uses the normalized pairing",
          "[complementarity_test]") {
  using V = Vectord<3>;
  const V x{0., 1., 2.};
  const V y{-1., 0., 1.};
  REQUIRE(std::abs(block_complementarity_residual(ExpCone<V>{}, x, y) -
                   2. / std::sqrt(10.)) < 1e-15);
}
