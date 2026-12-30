/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>

#include <akreon/linalg/linalg.hpp>
#include <akreon/convex/convex.hpp>
#include <akreon/convex/test_helpers.hpp>

using namespace linalg;
using namespace convex;
using namespace affine;
using namespace conic;
using namespace unit_test;

static constexpr bool ok_psd_event(const linalg::NumericalEvent& event) {
  return event == linalg::NumericalEvent::NONE ||
         event == linalg::NumericalEvent::NUMERICAL_SAFEGUARD;
}

TEST_CASE("Exponential and power cone initial points belong to their cones",
          "[cone_test]") {
  SECTION("ExpCone initial points support single and product cones") {
    using Slack = Vectord<3>;
    constexpr ExpCone<Slack> exp_cone;
    STATIC_REQUIRE(exp_cone.in_cone(exp_cone.x0()));

    constexpr ExpCone<Vectord<9>> exp_cone9;
    STATIC_REQUIRE(exp_cone9.in_cone(exp_cone9.x0()));
  }

  SECTION("PowerCone initial point satisfies equal weights") {
    using Slack = Vectord<4>;
    constexpr vector_traits<Vectord<3>> vec_t;
    constexpr PowerCone<Slack> pcone(vec_t.fill(1.0 / 3.0));
    STATIC_REQUIRE(pcone.in_cone(pcone.x0()));
  }
}

TEST_CASE("Nonnegative cone scaling and numerical safeguards", "[cone_test]") {
  SECTION("Runtime scaling resolves small ratios without clamping the inputs") {
    using Slack = Vectord<2>;
    constexpr NonnegOrthantCone<Slack> cone;
    constexpr auto unit = cone.w(cone.e(), cone.e());
    STATIC_REQUIRE(all_equal(std::get<0>(unit), cone.e(), 1e-10));
    // Force the runtime math path. The legacy Newton estimate stopped at 1e-10.
    volatile double large = 1e24;
    const auto [w, event] = cone.w(cone.e(), Slack{double(large), 1.0});
    REQUIRE(event == NumericalEvent::NONE);
    REQUIRE(constexpr_abs(w(0) * 1e12 - 1.0) < 1e-14);
  }
  SECTION("NT scaling preserves small interior pairs under common rescaling") {
    constexpr auto check = []<typename T>() {
      using Slack = Vector<T, 2>;
      constexpr NonnegOrthantCone<Slack> cone;
      constexpr T precision = std::numeric_limits<T>::epsilon();
      constexpr T small = T(1) / T(1048576);
      constexpr Slack x{small, T(1)};
      constexpr Slack y{T(1), small};
      constexpr auto original = cone.w(x, y);
      constexpr auto scaled = cone.w(small * x, small * y);
      constexpr auto h = cone.H(small * x, small * y);
      constexpr auto guarded = cone.w(Slack{T(0), T(1)}, Slack{T(1), T(0)});
      STATIC_REQUIRE(std::get<1>(scaled) == NumericalEvent::NONE);
      STATIC_REQUIRE(std::get<0>(scaled) == std::get<0>(original));
      STATIC_REQUIRE(std::get<0>(scaled)(0) == T(1) / T(1024));
      STATIC_REQUIRE(std::get<0>(h).apply(x) == y);
      STATIC_REQUIRE(std::get<1>(guarded) ==
                     NumericalEvent::NUMERICAL_SAFEGUARD);
      STATIC_REQUIRE(std::get<0>(guarded)(0) == precision);
      STATIC_REQUIRE(std::get<0>(guarded)(1) == T(1) / precision);
    };
    check.operator()<float>();
    check.operator()<double>();
  }
  SECTION("Small NT weights retain the inverse scaling identity") {
    using Slack = Vectord<2>;
    constexpr NonnegOrthantCone<Slack> cone;
    constexpr Slack x{0x1p-80, 1.0};
    constexpr auto h = cone.H(x, cone.e());
    STATIC_REQUIRE(std::get<1>(h) == NumericalEvent::NONE);
    STATIC_REQUIRE(std::get<0>(h).apply(x) == cone.e());
  }
  SECTION("Affine correction reports denominator safeguards") {
    using Slack = Vectord<4>;
    constexpr NonnegOrthantCone<Slack> rplus;
    constexpr auto scaling = std::get<0>(rplus.H(rplus.e(), rplus.e()));
    constexpr Slack px{2.0, 1.0, -1.0, 0.0};
    constexpr Slack py{3.0, -2.0, 2.0, 1.0};
    constexpr auto interior = rplus.scaled_affine_correction(
        Slack{2.0, 4.0, 1.0, rplus.eps}, scaling, px, py);
    STATIC_REQUIRE(std::get<1>(interior) == NumericalEvent::NONE);
    STATIC_REQUIRE(std::get<0>(interior) == Slack{3.0, -0.5, -2.0, 0.0});

    constexpr double floor = std::numeric_limits<double>::epsilon() *
                             std::numeric_limits<double>::epsilon();
    // Zero, positive below the floor, and negative denominators all clamp.
    // A safeguard is reported even when the corresponding numerator is zero.
    constexpr auto clamped = rplus.scaled_affine_correction(
        Slack{2.0, 0.0, floor / 2.0, -1.0}, scaling, px, py);
    STATIC_REQUIRE(std::get<1>(clamped) == NumericalEvent::NUMERICAL_SAFEGUARD);
    STATIC_REQUIRE(std::get<0>(clamped) ==
                   Slack{3.0, -2.0 / floor, -2.0 / floor, 0.0});
  }

  SECTION("Test rplus cone api") {
    using Slack = Vectord<12>;
    constexpr NonnegOrthantCone<Slack> rplus;
    STATIC_REQUIRE(rplus.in_cone(rplus.x0()));
    STATIC_REQUIRE(rplus.in_dual_cone(rplus.y0()));

    constexpr vector_traits<Slack> vec;
    constexpr auto p = vec.fill(2.0);
    STATIC_REQUIRE(
        linalg::constexpr_abs(rplus.alpha_max(rplus.x0(), p) - 0.99) < eps);

    STATIC_REQUIRE(rplus.alpha_max(rplus.x0(), p) ==
                   rplus.alpha_max_dual(rplus.y0(), p));

    constexpr auto w_res = rplus.w(rplus.x0(), rplus.y0());
    constexpr auto w = std::get<0>(w_res);
    constexpr auto w_event = std::get<1>(w_res);
    constexpr auto ones = vec.fill(1.0);
    STATIC_REQUIRE(w_event == linalg::NumericalEvent::NONE);
    STATIC_REQUIRE(L2<Slack>()(w - ones) < eps);

    constexpr auto H_res = rplus.H(rplus.x0(), rplus.y0());
    constexpr auto P = std::get<0>(H_res);
    constexpr auto H_event = std::get<1>(H_res);
    STATIC_REQUIRE(H_event == linalg::NumericalEvent::NONE);
    STATIC_REQUIRE(P.apply(Slack{}) == Slack{});
    constexpr auto q = vec.fill(0.25);
    STATIC_REQUIRE(L2<Slack>()(P.apply(q) - q) < eps);

    constexpr auto e = vec.fill(1.0);
    STATIC_REQUIRE(rplus.e() == e);

    constexpr RplusCirc<Slack> circ;
    STATIC_REQUIRE(circ(rplus.x0(), rplus.y0()) == e);
    STATIC_REQUIRE(rplus.circ(rplus.x0(), rplus.e()) == rplus.x0());
    STATIC_REQUIRE(rplus.circ(rplus.e(), rplus.y0()) == rplus.y0());

    STATIC_REQUIRE(rplus.nu() == 12.0);
  }

  SECTION("Stress rplus w/H on random interior points") {
    using Slack = Vectord<8>;
    constexpr NonnegOrthantCone<Slack> rplus;
    constexpr auto zero = Slack{};
    constexpr auto l2 = L2<Slack>();

    auto make_rplus_point = [](std::mt19937& rng) {
      std::uniform_real_distribution<double> coord_dist(0.05, 3.0);
      Slack x{};
      for (std::size_t i = 0; i < 8; ++i) x(i) = coord_dist(rng);
      return x;
    };

    std::mt19937 rng(0xBEEF);
    constexpr std::size_t trials = 512;
    constexpr double tol = 1e-5;
    constexpr double eta = 0.99;
    constexpr double boundary_eps = 1e-8;

    for (std::size_t i = 0; i < trials; ++i) {
      const auto x = make_rplus_point(rng);
      const auto y = make_rplus_point(rng);
      const auto p = (-2.0) * x;

      REQUIRE(rplus.in_cone(x));
      REQUIRE(rplus.in_dual_cone(y));

      const auto [w, w_event] = rplus.w(x, y);
      REQUIRE(w_event == linalg::NumericalEvent::NONE);
      REQUIRE(rplus.in_cone(w));
      REQUIRE(rplus.in_dual_cone(w));

      const auto [Hw, H_event] = rplus.H(x, y);
      REQUIRE(H_event == linalg::NumericalEvent::NONE);
      REQUIRE(l2(Hw.apply(zero)) < tol);

      QuadraticRep<Matrixd<8, 8>, RplusCirc<Slack>> P(w);
      REQUIRE(l2(x - P.apply(y)) < eps);
      Slack w_inv{};
      for (std::size_t j = 0; j < 8; ++j) w_inv(j) = 1.0 / w(j);
      REQUIRE(l2(rplus.circ(w, w_inv) - rplus.e()) < eps);

      QuadraticRep<Matrixd<8, 8>, RplusCirc<Slack>> P_inv(w_inv);
      REQUIRE(l2(y - P_inv.apply(x)) < eps);

      const auto hx = Hw.apply(x);
      REQUIRE(l2(hx - y) <= eps);

      const auto alpha = rplus.alpha_max(x, p);
      const auto alpha_hit = alpha / eta;
      REQUIRE(constexpr_abs(alpha_hit - 0.5) < tol);
      REQUIRE(rplus.in_cone(x + alpha * p));
      REQUIRE(!rplus.in_cone(x + (alpha_hit + boundary_eps) * p));
    }
  }
}

TEST_CASE("Cone identities survive uniform changes of scale", "[cone_test]") {
  using Slack = Vectord<3>;
  constexpr SecondOrderCone<Slack> soc;
  constexpr NonnegOrthantCone<Slack> orthant;
  constexpr PositiveSemidefiniteCone<Slack, 2> psd;
  constexpr Slack x{0.5, 0., 1.};
  constexpr Slack p{1., 0., 0.};
  constexpr Slack d{1., 2., 4.};
  constexpr Slack matrix{2., 0.5, 1.};
  constexpr auto step = soc.alpha_max(1e-10 * x, 1e-10 * p);
  STATIC_REQUIRE(constexpr_abs(step - 0.495) < 1e-14);
  constexpr Slack linear{-1., 0., -1.};
  STATIC_REQUIRE(constexpr_abs(soc.alpha_max(x, linear) - 0.7425) < 1e-14);
  STATIC_REQUIRE(std::get<1>(soc.inv(Slack{1., 0., 1.})) ==
                 NumericalEvent::NUMERICAL_SAFEGUARD);
  STATIC_REQUIRE(std::get<1>(psd.gamma_F(Slack{-1., 0., -1.}, psd.e())) ==
                 NumericalEvent::FACTORIZATION_FAILED);
  constexpr auto extreme =
      orthant.gamma_F(Slack{0x1p-170, 1., 2.}, orthant.e());
  STATIC_REQUIRE(constexpr_abs(std::get<0>(extreme) - 169. * ln2_v<double>) <
                 1e-11);
  const auto expected = std::get<0>(psd.gamma_F(matrix, psd.e()));
  const auto pair = psd.gamma_F(Slack{2e-14, 0., 1e-14}, Slack{1e6, 0., 3e6});
  REQUIRE(std::get<1>(pair) == NumericalEvent::NONE);
  REQUIRE(constexpr_abs(std::get<0>(pair) - std::log(25. / 24.)) < 1e-12);
  for (double scale : {1e-14, 1e-6, 1., 1e6}) {
    CAPTURE(scale);
    const auto point = scale * x;
    const auto [inv, status] = soc.inv(point);
    REQUIRE(status == NumericalEvent::NONE);
    REQUIRE(L2<Slack>()(soc.circ(point, inv) - soc.e()) < 1e-12);
    REQUIRE(constexpr_abs(soc.alpha_max(point, scale * p) - 0.495) < 1e-12);
    const auto [gamma, event] = orthant.gamma_F(scale * d, orthant.e());
    REQUIRE(event == NumericalEvent::NONE);
    REQUIRE(constexpr_abs(
                gamma - std::get<0>(orthant.gamma_F(d, orthant.e()))) < 1e-12);
    REQUIRE(constexpr_abs(scale * std::get<0>(orthant.grad(scale * d))(0) +
                          1.) < 1e-12);
    const auto [value, psd_event] = psd.gamma_F(scale * matrix, psd.e());
    REQUIRE(psd_event == NumericalEvent::NONE);
    REQUIRE(constexpr_abs(value - expected) < 1e-12);
  }
}

TEST_CASE("Second-order cone scaling and interior-point identities",
          "[cone_test]") {
  SECTION("Test soc cone api") {
    using Slack = Vectord<10>;
    constexpr SecondOrderCone<Slack> soc;
    STATIC_REQUIRE(soc.in_cone(soc.x0()));
    STATIC_REQUIRE(soc.in_dual_cone(soc.y0()));

    constexpr vector_traits<Slack> vec;
    constexpr auto p = vec.fill(0.5);
    STATIC_REQUIRE(linalg::constexpr_abs(soc.alpha_max(soc.x0(), p) - 0.99) <
                   eps);
    STATIC_REQUIRE(soc.alpha_max(soc.x0(), p) ==
                   soc.alpha_max_dual(soc.y0(), p));

    constexpr auto H_res = soc.H(soc.x0(), soc.y0());
    constexpr auto P = std::get<0>(H_res);
    constexpr auto H_event = std::get<1>(H_res);
    STATIC_REQUIRE(H_event == linalg::NumericalEvent::NONE);
    STATIC_REQUIRE(P.apply(Slack{}) == Slack{});
    constexpr auto q =
        Slack{0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8, 0.9, 0.2};
    STATIC_REQUIRE(L2<Slack>()(P.apply(q) - q) < eps);

    STATIC_REQUIRE(soc.nu() == 2.0);
    STATIC_REQUIRE(constexpr_abs(std::get<0>(soc.gamma_F(soc.e(), soc.e()))) <
                   eps);

    constexpr Vectord<10> e{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    STATIC_REQUIRE(soc.e() == e);
    constexpr auto soc_w_res = soc.w(soc.x0(), soc.y0());
    constexpr auto soc_w = std::get<0>(soc_w_res);
    constexpr auto soc_w_event = std::get<1>(soc_w_res);
    STATIC_REQUIRE(soc_w_event == linalg::NumericalEvent::NONE);
    STATIC_REQUIRE(L2<Slack>()(soc_w - soc.e()) < eps);

    constexpr SOCCirc<Slack> circ;
    constexpr auto x = vec.fill(5.5);
    STATIC_REQUIRE(circ(x, soc.e()) == x);
    STATIC_REQUIRE(soc.circ(x, soc.e()) == x);
    STATIC_REQUIRE(soc.circ(soc.e(), x) == x);
  }

  SECTION("Stress soc w/H on random interior points") {
    using Slack = Vectord<4>;
    constexpr SecondOrderCone<Slack> soc;
    constexpr auto zero = Slack{};
    constexpr auto l2 = L2<Slack>();

    auto make_soc_point = [](std::mt19937& rng) {
      std::uniform_real_distribution<double> coord_dist(-2.0, 2.0);
      std::uniform_real_distribution<double> margin_dist(0.05, 2.0);

      Slack x{};
      for (std::size_t i = 0; i < 3; ++i) x(i) = coord_dist(rng);

      Vectord<3> v{x(0), x(1), x(2)};
      x(3) = L2<Vectord<3>>()(v) + margin_dist(rng);
      return x;
    };

    std::mt19937 rng(0xC0FFEE);
    constexpr std::size_t trials = 512;
    constexpr double tol = 1e-5;
    constexpr double eta = 0.99;
    constexpr double boundary_eps = 1e-8;

    for (std::size_t i = 0; i < trials; ++i) {
      const auto x = make_soc_point(rng);
      const auto y = make_soc_point(rng);
      const auto p = (-2.0) * x;

      REQUIRE(soc.in_cone(x));
      REQUIRE(soc.in_dual_cone(y));

      const auto [w, w_event] = soc.w(x, y);
      REQUIRE(w_event == linalg::NumericalEvent::NONE);
      REQUIRE(soc.in_cone(w));
      REQUIRE(soc.in_dual_cone(w));

      const auto [x_inv, x_inv_event] = soc.inv(x);
      REQUIRE(x_inv_event == linalg::NumericalEvent::NONE);
      const auto [x_inv_inv, x_inv_inv_event] = soc.inv(x_inv);
      REQUIRE(x_inv_inv_event == linalg::NumericalEvent::NONE);
      REQUIRE(l2(x - x_inv_inv) < eps);
      REQUIRE(l2(x - soc.circ(soc.sqrt(x), soc.sqrt(x))) < eps);
      REQUIRE(l2(soc.circ(x, x_inv) - soc.e()) < eps);

      const auto x_eigs = soc.eigs(x);
      const auto det = std::get<0>(x_eigs) * std::get<1>(x_eigs);
      const auto xv = std::get<0>(splice<3>(x));
      REQUIRE(constexpr_abs(det - (x(3) * x(3) - inner_product(xv, xv))) < eps);

      const auto [Hw, H_event] = soc.H(x, y);
      REQUIRE(H_event == linalg::NumericalEvent::NONE);
      REQUIRE(l2(Hw.apply(zero)) < tol);

      QuadraticRep<Matrixd<4, 4>, SOCCirc<Slack>> P(w);
      REQUIRE(l2(x - P.apply(y)) < eps);

      const auto [w_inv, w_inv_event] = soc.inv(w);
      REQUIRE(w_inv_event == linalg::NumericalEvent::NONE);
      QuadraticRep<Matrixd<4, 4>, SOCCirc<Slack>> P_inv(w_inv);
      REQUIRE(l2(y - P_inv.apply(x)) < eps);

      const auto hx = Hw.apply(x);
      REQUIRE(l2(hx - y) <= eps);

      const auto alpha = soc.alpha_max(x, p);
      const auto alpha_hit = alpha / eta;
      REQUIRE(constexpr_abs(alpha_hit - 0.5) < tol);
      REQUIRE(soc.in_cone(x + alpha * p));
      REQUIRE(!soc.in_cone(x + (alpha_hit + boundary_eps) * p));
    }
  }
}

TEST_CASE("PSD cone scaling and interior-point identities", "[cone_test]") {
  SECTION("Test psd cone api") {
    using Slack = Vectord<3>;
    constexpr PositiveSemidefiniteCone<Slack, 2> psd;
    STATIC_REQUIRE(psd.nu() == 2.0);
    constexpr auto trial = psd.gamma_F(psd.e(), Slack{1., 0., 1e-20});
    STATIC_REQUIRE(std::get<1>(trial) ==
                   linalg::NumericalEvent::FACTORIZATION_FAILED);
    STATIC_REQUIRE(constexpr_abs(std::get<0>(psd.gamma_F(psd.e(), psd.e()))) <
                   eps);
    STATIC_REQUIRE(psd.in_cone(psd.x0()));
    STATIC_REQUIRE(psd.in_dual_cone(psd.y0()));

    constexpr auto x = Slack{2.0, 3.0, 5.0};
    constexpr auto y = Slack{7.0, 0.0, 11.0};
    constexpr auto expected = Slack{14.0, 27.0, 55.0};

    STATIC_REQUIRE(all_equal(psd.circ(x, y), expected));
    STATIC_REQUIRE(all_equal(psd.circ(x, psd.e()), x));
    STATIC_REQUIRE(all_equal(psd.circ(psd.e(), x), x));

    constexpr auto z = Slack{4.0, 2.0, 3.0};
    constexpr auto z_inv = Slack{0.3, -0.2, 0.4};
    constexpr auto z_inv_res = psd.inv(z);
    constexpr auto z_inv_calc = std::get<0>(z_inv_res);
    constexpr auto z_inv_event = std::get<1>(z_inv_res);
    STATIC_REQUIRE(z_inv_event == linalg::NumericalEvent::NONE);
    STATIC_REQUIRE(psd.in_cone(z_inv_calc));
    STATIC_REQUIRE(all_equal(z_inv_calc, z_inv));
    STATIC_REQUIRE(all_equal(make_smat<2>(z) * make_smat<2>(z_inv_calc),
                             make_identity<double, 2>(), 1e-5));
    STATIC_REQUIRE(all_equal(psd.circ(z, z_inv_calc), psd.e()));

    constexpr auto gx = Slack{4.0, 0.0, 9.0};
    constexpr auto gy = Slack{1.0, 0.0, 16.0};
    constexpr auto expected_gamma =
        -1.0 * constexpr_ln_safe(36.0) - 1.0 * constexpr_ln_safe(16.0) +
        psd.nu() * constexpr_ln_safe(148.0 / psd.nu());
    constexpr auto gamma_res = psd.gamma_F(gx, gy);
    constexpr auto gamma = std::get<0>(gamma_res);
    constexpr auto event = std::get<1>(gamma_res);
    STATIC_REQUIRE(event == linalg::NumericalEvent::NONE);
    REQUIRE(constexpr_abs(gamma - expected_gamma) < 1e-5);

    constexpr auto gw = Slack{2.0, 0.0, 0.75};
    constexpr auto w_res_psd = psd.w(gx, gy);
    constexpr auto w_psd = std::get<0>(w_res_psd);
    constexpr auto w_psd_event = std::get<1>(w_res_psd);
    STATIC_REQUIRE(ok_psd_event(w_psd_event));
    REQUIRE(psd.in_cone(w_psd));
    REQUIRE(L2<Slack>()(w_psd - gw) < 1e-5);
    const auto P = QuadraticRep<Matrixd<3, 3>, PSDCirc<Slack, 2>>(w_psd);
    REQUIRE(L2<Slack>()(P.apply(gy) - gx) < 1e-5);

    constexpr auto grad_x = Slack{-0.25, 0.0, -1.0 / 9.0};
    const auto [grad_x_calc, grad_event] = psd.grad(gx);
    REQUIRE(grad_event == linalg::NumericalEvent::NONE);
    REQUIRE(L2<Slack>()(grad_x_calc - grad_x) < 1e-5);

    const auto [Hw, H_event] = psd.H(gx, gy);
    REQUIRE(ok_psd_event(H_event));
    REQUIRE(Hw.apply(Slack{}) == Slack{});
    REQUIRE(L2<Slack>()(Hw.apply(gx) - gy) < 1e-5);

    constexpr auto q = Slack{8.0, 3.0, 9.0};
    constexpr auto Hq = Slack{2.0, 2.0, 16.0};
    REQUIRE(L2<Slack>()(Hw.apply(q) - Hq) < 1e-5);

    constexpr auto p_neg = Slack{-8.0, 0.0, -18.0};
    constexpr auto p_neg_dual = Slack{-2.0, 0.0, -32.0};
    constexpr auto p_pos = Slack{1.0, 0.0, 1.0};
    REQUIRE(constexpr_abs(psd.alpha_max(gx, p_neg) - 0.495) < 1e-5);
    REQUIRE(constexpr_abs(psd.alpha_max_dual(gy, p_neg_dual) - 0.495) < 1e-5);
    REQUIRE(constexpr_abs(psd.alpha_max(gx, p_pos) - 0.99) < 1e-5);
  }

  SECTION("Stress psd w/H on random interior points") {
    using Slack = Vectord<6>;
    constexpr PositiveSemidefiniteCone<Slack, 3> psd;
    constexpr auto zero = Slack{};
    constexpr auto l2 = L2<Slack>();

    auto make_psd_point = [](std::mt19937& rng) {
      std::uniform_real_distribution<double> diag_dist(0.5, 3.0);
      return Slack{diag_dist(rng), 0.0, diag_dist(rng), 0.0, 0.0,
                   diag_dist(rng)};
    };

    std::mt19937 rng(0xFACE);
    constexpr std::size_t trials = 256;
    constexpr double tol = 1e-5;
    constexpr double eta = 0.99;
    constexpr double boundary_eps = 1e-8;

    for (std::size_t i = 0; i < trials; ++i) {
      const auto x = make_psd_point(rng);
      const auto y = make_psd_point(rng);
      const auto p = (-2.0) * x;

      REQUIRE(psd.in_cone(x));
      REQUIRE(psd.in_dual_cone(y));

      const auto [x_inv, x_inv_event] = psd.inv(x);
      REQUIRE(x_inv_event == linalg::NumericalEvent::NONE);
      REQUIRE(psd.in_cone(x_inv));
      REQUIRE(all_equal(make_smat<3>(x) * make_smat<3>(x_inv),
                        make_identity<double, 3>(), tol));
      REQUIRE(all_equal(make_smat<3>(x_inv) * make_smat<3>(x),
                        make_identity<double, 3>(), tol));

      const auto [w, w_event] = psd.w(x, y);
      REQUIRE(ok_psd_event(w_event));
      REQUIRE(psd.in_cone(w));
      REQUIRE(psd.in_dual_cone(w));

      const auto [Hw, H_event] = psd.H(x, y);
      REQUIRE(ok_psd_event(H_event));
      REQUIRE(l2(Hw.apply(zero)) < tol);

      QuadraticRep<Matrixd<6, 6>, PSDCirc<Slack, 3>> P(w);
      REQUIRE(l2(x - P.apply(y)) < tol);

      const auto [w_inv, w_inv_event] = psd.inv(w);
      REQUIRE(w_inv_event == linalg::NumericalEvent::NONE);
      QuadraticRep<Matrixd<6, 6>, PSDCirc<Slack, 3>> P_inv(w_inv);
      REQUIRE(l2(y - P_inv.apply(x)) < tol);

      const auto hx = Hw.apply(x);
      REQUIRE(l2(hx - y) < tol);

      const auto alpha = psd.alpha_max(x, p);
      const auto alpha_hit = alpha / eta;
      REQUIRE(constexpr_abs(alpha_hit - 0.5) < tol);
      REQUIRE(psd.in_cone(x + alpha * p));
      REQUIRE(!psd.in_cone(x + (alpha_hit + boundary_eps) * p));
    }
  }

  SECTION("Near-boundary PSD alpha and functional proximity") {
    using Slack = Vectord<6>;
    constexpr PositiveSemidefiniteCone<Slack, 3> psd;
    constexpr double tol = 1e-8;
    constexpr double boundary_eps = 1e-9;
    constexpr double eta = 0.99;

    const auto X_int = make_identity<double, 3>();
    const auto X_near = Matrixd<3, 3>{
        Vectord<3>{1e-6, 0.0, 0.0},
        Vectord<3>{0.0, 1.0, 0.0},
        Vectord<3>{0.0, 0.0, 1.0},
    };
    const auto X_out = Matrixd<3, 3>{
        Vectord<3>{-1e-6, 0.0, 0.0},
        Vectord<3>{0.0, 1.0, 0.0},
        Vectord<3>{0.0, 0.0, 1.0},
    };

    const auto x_int = get_svec(X_int);
    const auto x_near = get_svec(X_near);
    const auto x_out = get_svec(X_out);
    const auto y_int = x_int;
    const auto p = get_svec(Matrixd<3, 3>{
        Vectord<3>{-1.0, 0.0, 0.0},
        Vectord<3>{0.0, 0.0, 0.0},
        Vectord<3>{0.0, 0.0, 0.0},
    });

    REQUIRE(psd.in_cone(x_int));
    REQUIRE(psd.in_cone(x_near));
    REQUIRE(!psd.in_cone(x_out));

    const auto alpha_int = psd.alpha_max(x_int, p);
    const auto alpha_near = psd.alpha_max(x_near, p);
    REQUIRE(alpha_near < alpha_int);
    REQUIRE(alpha_near < 1e-4 * alpha_int);

    const auto alpha_hit_near = alpha_near / eta;
    REQUIRE(psd.in_cone(x_near + alpha_near * p));
    REQUIRE(!psd.in_cone(x_near + (alpha_hit_near + boundary_eps) * p));

    const auto [gamma_int, gamma_int_event] = psd.gamma_F(x_int, y_int);
    const auto [gamma_near, gamma_near_event] = psd.gamma_F(x_near, y_int);
    REQUIRE(gamma_int_event == linalg::NumericalEvent::NONE);
    REQUIRE(gamma_near_event == linalg::NumericalEvent::NONE);
    REQUIRE(gamma_near > gamma_int + tol);
  }

  SECTION("Stress psd w/H on random SPD points with off-diagonals") {
    using Slack = Vectord<6>;
    constexpr PositiveSemidefiniteCone<Slack, 3> psd;
    constexpr auto zero = Slack{};
    constexpr auto l2 = L2<Slack>();

    auto make_psd_point = [](std::mt19937& rng) {
      std::uniform_real_distribution<double> diag_dist(0.75, 2.0);
      std::uniform_real_distribution<double> offdiag_dist(-0.2, 0.2);

      const double l00 = diag_dist(rng);
      const double l10 = offdiag_dist(rng);
      const double l11 = diag_dist(rng);
      const double l20 = offdiag_dist(rng);
      const double l21 = offdiag_dist(rng);
      const double l22 = diag_dist(rng);

      const auto L =
          Matrixd<3, 3>{Vectord<3>{l00, 0.0, 0.0}, Vectord<3>{l10, l11, 0.0},
                        Vectord<3>{l20, l21, l22}};
      const auto X = L * transpose(L);
      return get_svec(X);
    };

    std::mt19937 rng(0xBADA55);
    constexpr std::size_t trials = 128;
    constexpr double tol = 1e-5;
    constexpr double eta = 0.99;
    constexpr double boundary_eps = 1e-8;

    for (std::size_t i = 0; i < trials; ++i) {
      const auto x = make_psd_point(rng);
      const auto y = make_psd_point(rng);
      const auto p = (-2.0) * x;

      REQUIRE(psd.in_cone(x));
      REQUIRE(psd.in_dual_cone(y));

      const auto [x_inv, x_inv_event] = psd.inv(x);
      REQUIRE(x_inv_event == linalg::NumericalEvent::NONE);
      REQUIRE(psd.in_cone(x_inv));

      REQUIRE(l2(psd.circ(x, x_inv) - psd.e()) < tol);
      REQUIRE(l2(psd.circ(x_inv, x) - psd.e()) < tol);

      const auto [w, w_event] = psd.w(x, y);
      REQUIRE(ok_psd_event(w_event));
      REQUIRE(psd.in_cone(w));
      REQUIRE(psd.in_dual_cone(w));

      const auto W = make_smat<3>(w);
      const auto lhs = linalg::symmetric_part(W * (make_smat<3>(y) * W));
      REQUIRE(all_equal(lhs, make_smat<3>(x), tol));

      QuadraticRep<Matrixd<6, 6>, PSDCirc<Slack, 3>> P(w);
      REQUIRE(l2(x - P.apply(y)) < tol);

      const auto [w_inv, w_inv_event] = psd.inv(w);
      REQUIRE(w_inv_event == linalg::NumericalEvent::NONE);
      QuadraticRep<Matrixd<6, 6>, PSDCirc<Slack, 3>> P_inv(w_inv);
      REQUIRE(l2(y - P_inv.apply(x)) < tol);

      const auto [Hw, H_event] = psd.H(x, y);
      REQUIRE(ok_psd_event(H_event));
      REQUIRE(l2(Hw.apply(zero)) < tol);

      const auto hx = Hw.apply(x);
      REQUIRE(l2(hx - y) < tol);

      const auto alpha = psd.alpha_max(x, p);
      const auto alpha_hit = alpha / eta;
      REQUIRE(constexpr_abs(alpha_hit - 0.5) < tol);
      REQUIRE(psd.in_cone(x + alpha * p));
      REQUIRE(!psd.in_cone(x + (alpha_hit + boundary_eps) * p));
    }
  }

  SECTION("Stress 4x4 psd w/H on random SPD points with off-diagonals") {
    using Slack = Vectord<10>;
    constexpr PositiveSemidefiniteCone<Slack, 4> psd;
    constexpr auto zero = Slack{};
    constexpr auto l2 = L2<Slack>();

    auto make_psd_point = [](std::mt19937& rng) {
      std::uniform_real_distribution<double> diag_dist(0.75, 2.0);
      std::uniform_real_distribution<double> offdiag_dist(-0.2, 0.2);

      const double l00 = diag_dist(rng);
      const double l10 = offdiag_dist(rng);
      const double l11 = diag_dist(rng);
      const double l20 = offdiag_dist(rng);
      const double l21 = offdiag_dist(rng);
      const double l22 = diag_dist(rng);
      const double l30 = offdiag_dist(rng);
      const double l31 = offdiag_dist(rng);
      const double l32 = offdiag_dist(rng);
      const double l33 = diag_dist(rng);

      const auto L = Matrixd<4, 4>{
          Vectord<4>{l00, 0.0, 0.0, 0.0}, Vectord<4>{l10, l11, 0.0, 0.0},
          Vectord<4>{l20, l21, l22, 0.0}, Vectord<4>{l30, l31, l32, l33}};
      const auto X = L * transpose(L);
      return get_svec(X);
    };

    std::mt19937 rng(0xD00DFEED);
    constexpr std::size_t trials = 96;
    constexpr double tol = 1e-5;
    constexpr double eta = 0.99;
    constexpr double boundary_eps = 1e-8;

    for (std::size_t i = 0; i < trials; ++i) {
      const auto x = make_psd_point(rng);
      const auto y = make_psd_point(rng);
      const auto p = (-2.0) * x;

      REQUIRE(psd.in_cone(x));
      REQUIRE(psd.in_dual_cone(y));

      const auto [x_inv, x_inv_event] = psd.inv(x);
      REQUIRE(x_inv_event == linalg::NumericalEvent::NONE);
      REQUIRE(psd.in_cone(x_inv));

      REQUIRE(l2(psd.circ(x, x_inv) - psd.e()) < tol);
      REQUIRE(l2(psd.circ(x_inv, x) - psd.e()) < tol);

      const auto [w, w_event] = psd.w(x, y);
      REQUIRE(ok_psd_event(w_event));
      REQUIRE(psd.in_cone(w));
      REQUIRE(psd.in_dual_cone(w));

      const auto W = make_smat<4>(w);
      const auto lhs = linalg::symmetric_part(W * (make_smat<4>(y) * W));
      REQUIRE(all_equal(lhs, make_smat<4>(x), tol));

      QuadraticRep<Matrixd<10, 10>, PSDCirc<Slack, 4>> P(w);
      REQUIRE(l2(x - P.apply(y)) < tol);

      const auto [w_inv, w_inv_event] = psd.inv(w);
      REQUIRE(w_inv_event == linalg::NumericalEvent::NONE);
      QuadraticRep<Matrixd<10, 10>, PSDCirc<Slack, 4>> P_inv(w_inv);
      REQUIRE(l2(y - P_inv.apply(x)) < tol);

      const auto [Hw, H_event] = psd.H(x, y);
      REQUIRE(ok_psd_event(H_event));
      REQUIRE(l2(Hw.apply(zero)) < tol);

      const auto hx = Hw.apply(x);
      REQUIRE(l2(hx - y) < tol);

      const auto alpha = psd.alpha_max(x, p);
      const auto alpha_hit = alpha / eta;
      REQUIRE(constexpr_abs(alpha_hit - 0.5) < tol);
      REQUIRE(psd.in_cone(x + alpha * p));
      REQUIRE(!psd.in_cone(x + (alpha_hit + boundary_eps) * p));
    }
  }
}

TEST_CASE("PSD cone Jordan trace", "[symmetric_matrices]") {
  using Slack = Vectord<3>;
  constexpr conic::PositiveSemidefiniteCone<Slack, 2> psd;
  constexpr auto x = Slack{2.0, 3.0, 5.0};
  constexpr auto y = Slack{7.0, 0.0, 11.0};

  constexpr auto X = make_smat<2>(x);
  constexpr auto Y = make_smat<2>(y);

  STATIC_REQUIRE(psd.trace(x, y) == 69.0);
  STATIC_REQUIRE(psd.trace(x, y) == trace(X * Y));
  STATIC_REQUIRE(psd.trace(x, psd.e()) == trace(X));
}

TEST_CASE("PSD cone owns membership in the symmetric ambient space",
          "[cone_test][contracts]") {
  using Space = linalg::SymmetricMatrixSpace<double, 2>;
  using Psd =
      conic::PositiveSemidefiniteCone<linalg::space_coordinate_t<Space>, 2>;
  STATIC_REQUIRE(std::same_as<Psd::ambient_space, Space>);
  STATIC_REQUIRE(
      std::same_as<Psd::element_type, linalg::space_element_t<Space>>);

  constexpr auto pd =
      linalg::from_coordinates<Space>(Vectord<3>{2.0, 0.0, 3.0});
  constexpr auto boundary =
      linalg::from_coordinates<Space>(Vectord<3>{1.0, 0.0, 0.0});
  constexpr auto zero =
      linalg::from_coordinates<Space>(Vectord<3>{0.0, 0.0, 0.0});
  constexpr auto indefinite =
      linalg::from_coordinates<Space>(Vectord<3>{1.0, 0.0, -1.0});
  constexpr auto negative =
      linalg::from_coordinates<Space>(Vectord<3>{-1.0, 0.0, -2.0});
  STATIC_REQUIRE(Psd::contains(pd));
  STATIC_REQUIRE(Psd::contains(boundary));
  STATIC_REQUIRE(Psd::contains(zero));
  STATIC_REQUIRE(!Psd::contains(indefinite));
  STATIC_REQUIRE(!Psd::contains(negative));

  // The solver's interior check remains strict even though the closed set
  // includes rank-deficient elements.
  constexpr Psd cone;
  STATIC_REQUIRE(cone.in_cone(linalg::coordinates<Space>(pd)));
  // Zero-pivot Cholesky paths cannot be evaluated as constant expressions.
  REQUIRE(!cone.in_cone(linalg::coordinates<Space>(boundary)));
  REQUIRE(!cone.in_cone(linalg::coordinates<Space>(zero)));
}

TEST_CASE("Native Jordan solves agree with dense multiplication operators") {
  STATIC_REQUIRE([] {
    using V = Vectord<3>;
    auto check = [](auto cone, V lambda) {
      Matrixd<3, 3> a{};
      for (size_t j = 0; j < 3; ++j) {
        V e{};
        e(j) = 1;
        const auto col = cone.circ(lambda, e);
        for (size_t i = 0; i < 3; ++i) a(i, j) = col(i);
      }
      const V rhs{1., -2., 3.};
      const LDL dense(a);
      if (!dense.is_valid()) return false;
      const auto [ref, event] = dense.solve(rhs);
      const auto [x, status] = cone.solve_jordan(lambda, rhs);
      for (size_t i = 0; i < 3; ++i)
        if (constexpr_abs(x(i) - ref(i)) > 1e-12) return false;
      return status == event;
    };
    return check(SecondOrderCone<V>{}, V{1., -2., 4.}) &&
           check(PositiveSemidefiniteCone<V, 2>{}, V{3., 1., 4.});
  }());
}

TEST_CASE("Lorentz membership handles extreme spatial scales", "[cone_test]") {
  using V = Vector<float, 3>;
  constexpr SecondOrderCone<V> cone;
  STATIC_REQUIRE(cone.in_cone(V{1e20f, 0.f, 2e20f}));
  STATIC_REQUIRE_FALSE(cone.in_cone(V{2e-30f, 0.f, 1e-30f}));
  REQUIRE(cone.in_cone(V{1e20f, 0.f, 2e20f}));
  REQUIRE_FALSE(cone.in_cone(V{2e-30f, 0.f, 1e-30f}));
  REQUIRE_FALSE(
      cone.in_cone(V{std::numeric_limits<float>::quiet_NaN(), 0.f, 1.f}));
}

TEST_CASE("Lorentz square roots reconstruct small and boundary points",
          "[cone_test]") {
  auto check = []<class T>() {
    using V = Vector<T, 3>;
    const SecondOrderCone<V> cone;
    for (const V x : {V{}, V{T(0), T(0), T(4)}, V{T(3), T(4), T(5)},
                      V{T(-1e-30), T(0), T(2e-30)}, V{T(1e20), T(0), T(2e20)},
                      V{T(1e-9), T(0), T(2e-9)}, V{T(1e-9), T(0), T(1)}}) {
      const auto r = cone.sqrt(x);
      const auto reconstructed = cone.circ(r, r);
      for (size_t i = 0; i < 3; ++i)
        if (!(constexpr_abs(reconstructed(i) - x(i)) <=
              T(8) * std::numeric_limits<T>::epsilon() * constexpr_abs(x(i))))
          return false;
    }
    return true;
  };
  STATIC_REQUIRE(check.template operator()<float>());
  STATIC_REQUIRE(check.template operator()<double>());
  REQUIRE(check.template operator()<float>());
  REQUIRE(check.template operator()<double>());
}

TEST_CASE("Lorentz NT scaling preserves uniformly rescaled interior pairs",
          "[cone_test]") {
  auto check = []<class T>(T scale) {
    using V = Vector<T, 3>;
    const SecondOrderCone<V> cone;
    const V x{T(1), T(0), T(2)};
    const V y = cone.e();
    const auto [reference, initial] = cone.w(x, y);
    const auto [w, event] = cone.w(scale * x, scale * y);
    const auto [h, status] = cone.H(scale * x, scale * y);
    if (initial != NumericalEvent::NONE || event != NumericalEvent::NONE ||
        status != NumericalEvent::NONE)
      return false;
    const auto mapped = h.apply(scale * x);
    constexpr T tol = T(32) * std::numeric_limits<T>::epsilon();
    for (size_t i = 0; i < 3; ++i)
      if (!(constexpr_abs(w(i) - reference(i)) <= tol &&
            constexpr_abs(mapped(i) / scale - y(i)) <= tol))
        return false;
    return true;
  };
  STATIC_REQUIRE(check(1e-5f));
  STATIC_REQUIRE(check(1e-9));
  for (double scale : {1e-5, 1e-9}) {
    REQUIRE(check(float(scale)));
    REQUIRE(check(scale));
  }
}
