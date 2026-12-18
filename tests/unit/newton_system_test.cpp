// Copyright © 2026 Akreon LLC
// SPDX-License-Identifier: Apache-2.0
#include <type_traits>
#include <catch2/catch_test_macros.hpp>
#include <akreon/convex/convex.hpp>

// An external cone can supply slack coordinates without a Hessian guarantee.
struct UnspecifiedHessianCone {};
template <>
struct conic::cone_traits<UnspecifiedHessianCone> {
  using SlackT = linalg::Vector<double, 3>;
};
namespace {
using namespace convex::newton;
using namespace linalg;
using Factor = NewtonFactor<double, 4>;
constexpr bool check(StorageLayout layout, size_t index) {
  Matrix<double, 4, 4> a{};
  for (size_t i = 0; i < 4; ++i) a(i, i) = 2;
  if (layout != StorageLayout::diagonal) a(0, 1) = 1;
  if (layout == StorageLayout::tridiagonal) a(1, 2) = 1;
  if (layout == StorageLayout::arrowhead) a(3, 0) = 1;
  if (layout == StorageLayout::packed_symmetric) a(1, 3) = 1;
  auto cones = std::tuple{conic::NonnegOrthantCone<Vector<double, 4>>{}};
  auto selected = analyze_primal_sparsity(a, cones).storage_layout();
  if (selected != layout) return false;
  auto assemble = [&](auto& m) {
    add_product(m, transpose(a), a);
    return true;
  };
  auto f = Factor::try_build(layout, config::FactorConfig<double>{}, assemble);
  if (!f || !f->is_valid() || f->factor.index() != index) return false;
  LDL dense(transpose(a) * a);
  auto [x, e] = f->apply(a);
  auto [y, d] = dense.apply(a);
  Vector<double, 4> b{1., 2., 3., 4.};
  auto [u, ue] = f->solve(b);
  auto [v, ve] = dense.solve(b);
  for (size_t i = 0; i < 4; ++i) {
    if (constexpr_abs(u(i) - v(i)) > 1e-12) return false;
    for (size_t j = 0; j < 4; ++j)
      if (constexpr_abs(x(i, j) - y(i, j)) > 1e-12) return false;
  }
  return e == d && ue == ve;
}
TEST_CASE("A cross-block row permanently rules out aligned pairs") {
  STATIC_REQUIRE(
      std::is_same_v<std::underlying_type_t<StorageLayout>, std::uint8_t>);
  constexpr auto sparsity = [] {
    SymmetricSparsity<4> s;
    s.record_pairwise_couplings({false, true, true, false});
    s.record_pairwise_couplings({true, true, false, false});
    s.record_pairwise_couplings({false, false, true, true});
    return s;
  }();
  STATIC_REQUIRE(sparsity.storage_layout() == StorageLayout::tridiagonal);
  STATIC_REQUIRE(sparsity.component[0] == sparsity.component[3]);
}

TEST_CASE("A three-column row also couples its two endpoints") {
  STATIC_REQUIRE([] {
    SymmetricSparsity<4> pattern;
    pattern.record_pairwise_couplings({true, true, true, false});
    return pattern.storage_layout() == StorageLayout::packed_symmetric &&
           pattern.component[0] == pattern.component[2] &&
           pattern.component[2] != pattern.component[3];
  }());
}

TEST_CASE("Missing Hessian metadata permits full coupling") {
  constexpr auto map = make_identity<double, 3>();
  constexpr auto sparsity =
      analyze_primal_sparsity(map, std::tuple{UnspecifiedHessianCone{}});
  STATIC_REQUIRE(sparsity.storage_layout() == StorageLayout::packed_symmetric);
}

TEST_CASE(
    "The same affine rows couple differently under orthant and SOC scaling") {
  using V = Vector<double, 3>;
  using Orthant = conic::NonnegOrthantCone<V>;
  using SOC = conic::SecondOrderCone<V>;
  STATIC_REQUIRE(conic::cone_traits<Orthant>::has_diagonal_hessian);
  STATIC_REQUIRE_FALSE(conic::cone_traits<SOC>::has_diagonal_hessian);
  STATIC_REQUIRE_FALSE(
      conic::cone_traits<
          conic::PositiveSemidefiniteCone<V, 2>>::has_diagonal_hessian);
  constexpr auto f = make_identity<double, 6>();
  constexpr auto mixed =
      analyze_primal_sparsity(f, std::tuple{Orthant{}, SOC{}});
  STATIC_REQUIRE(mixed.component[0] != mixed.component[1]);
  STATIC_REQUIRE(mixed.component[2] != mixed.component[3]);
  STATIC_REQUIRE(mixed.component[3] == mixed.component[4]);
  STATIC_REQUIRE(mixed.component[4] == mixed.component[5]);
  STATIC_REQUIRE(mixed.storage_layout() == StorageLayout::packed_symmetric);
}

TEST_CASE("Newton layouts solve the same systems as dense LDL") {
  STATIC_REQUIRE(check(StorageLayout::diagonal, 0));
  STATIC_REQUIRE(check(StorageLayout::block_diagonal_2x2, 1));
  STATIC_REQUIRE(check(StorageLayout::tridiagonal, 2));
  STATIC_REQUIRE(check(StorageLayout::arrowhead, 3));
  STATIC_REQUIRE(check(StorageLayout::packed_symmetric, 4));
  for (size_t i = 0; i < 5; ++i)
    REQUIRE(check(static_cast<StorageLayout>(i), i));
}
TEST_CASE("Schur support accounts for inverse fill") {
  STATIC_REQUIRE([] {
    SymmetricSparsity<4> s;
    s.record_pairwise_couplings({true, true, false, false});
    s.record_pairwise_couplings({false, false, true, true});
    Matrix<double, 3, 4> a{};
    a(0, 0) = a(1, 1) = a(1, 2) = a(2, 3) = 1;
    if (s.schur_storage_layout(a) != StorageLayout::tridiagonal) return false;
    s.record_pairwise_couplings({false, true, true, false});
    return s.schur_storage_layout(a) == StorageLayout::packed_symmetric;
  }());
}
} // namespace

TEST_CASE("Pivot thresholds, regularization and nonfinite solutions") {
  constexpr auto make = [](double pivot) {
    config::FactorConfig<double> cfg{};
    cfg.tol = 0.125;
    return Factor::try_build(StorageLayout::diagonal, cfg, [&](auto& m) {
      for (size_t i = 0; i < 4; ++i) m.ref(i, i) = pivot;
      return true;
    });
  };
  constexpr auto zero = make(0.);
  constexpr auto below = make(0.124999);
  constexpr auto f = make(0.125);
  STATIC_REQUIRE(zero && !zero->is_valid());
  STATIC_REQUIRE(below && !below->is_valid());
  STATIC_REQUIRE(f && f->is_valid());
  constexpr Vector<double, 4> b{std::numeric_limits<double>::max(), 0., 0., 0.};
  REQUIRE(std::get<1>(f->solve(b)) == NumericalEvent::NONFINITE_SOLUTION);
  STATIC_REQUIRE([] {
    Matrix<double, 1, 4> a{};
    a(0, 1) = 1;
    BandedMatrix<double, 4, 0> d{};
    d.ref(0, 0) = 2;
    config::RegularizationConfig<double> reg{};
    reg.global_eps = 0.125;
    reg.eq_eps = 0.25;
    const auto m = convex::regularize(d, a, reg);
    return m(0, 0) == 2.25 && m(1, 1) == 0.5 && m(2, 2) == 0.25;
  }());
}

TEST_CASE("Independent SOC pairs yield a tridiagonal equality solve") {
  STATIC_REQUIRE([] {
    using V = Vector<double, 4>;
    using W = Vector<double, 3>;
    using C = conic::SecondOrderCone<Vector<double, 2>>;
    auto f = make_identity<double, 4>();
    f(0, 1) = 0.25;
    f(2, 3) = -0.5;
    const auto sparsity = analyze_primal_sparsity(f, std::tuple{C{}, C{}});
    Matrix<double, 3, 4> a{};
    a(0, 0) = a(1, 1) = a(1, 2) = a(2, 3) = 1;
    const auto [h, event] = C{}.H(C{}.e(), C{}.e());
    if (is_fatal_event(event)) return false;
    config::FactorConfig<double> cfg{};
    auto m = NewtonFactor<double, 4>::try_build(sparsity.storage_layout(), cfg,
                                                [&](auto& block) {
                                                  add_cone<0, 2>(block, f, h);
                                                  add_cone<2, 4>(block, f, h);
                                                  return true;
                                                });
    if (!m || !m->is_valid() || m->factor.index() != 1) return false;
    const auto [inv, ev] = m->apply(transpose(a));
    if (is_fatal_event(ev)) return false;
    auto s = NewtonFactor<double, 3>::try_build(
        sparsity.schur_storage_layout(a), cfg, [&](auto& block) {
          add_product(block, a, inv);
          return true;
        });
    if (!s || !s->is_valid() || s->factor.index() != 2) return false;
    LDL md(transpose(f) * f);
    if (!md.is_valid()) return false;
    auto [r, re] = md.apply(transpose(a));
    if (is_fatal_event(re)) return false;
    LDL sd(a * r);
    if (!sd.is_valid()) return false;
    auto step = [&](const auto& primal, auto schur) {
      convex::SchurEqualityCoupling<decltype(a), decltype(schur), V, W> eq(
          a, schur);
      return eq.solve_step(primal, V{1., 2., 3., 4.}, V{}, W{1., -1., 2.});
    };
    auto [x, y, e] = step(*m, *s);
    auto [u, v, d] = step(md, sd);
    for (size_t i = 0; i < 4; ++i)
      if (constexpr_abs(x(i) - u(i)) > 1e-12) return false;
    for (size_t i = 0; i < 3; ++i)
      if (constexpr_abs(y(i) - v(i)) > 1e-12) return false;
    return e == d && !is_fatal_event(e);
  }());
}

TEST_CASE("Sub-tolerance coefficients still create structural edges") {
  STATIC_REQUIRE([] {
    auto f = make_identity<double, 4>();
    f(1, 3) = 1e-30;
    auto cones = std::tuple{conic::NonnegOrthantCone<Vector<double, 4>>{}};
    return analyze_primal_sparsity(f, cones).storage_layout() ==
           StorageLayout::packed_symmetric;
  }());
}

TEST_CASE("Aborted Newton assembly yields no factor") {
  constexpr auto abort = [](auto& m) {
    m.ref(0, 0) = 1.;
    return false;
  };
  constexpr config::FactorConfig<double> cfg{};
  STATIC_REQUIRE_FALSE(
      Factor::try_build(StorageLayout::diagonal, cfg, abort).has_value());
  STATIC_REQUIRE_FALSE(
      (NewtonFactor<double, 1>::try_build(StorageLayout::diagonal, cfg, abort)
           .has_value()));
}

TEST_CASE("Scalar assembly returns a factor even when the pivot fails") {
  constexpr auto make = [](double pivot) {
    return NewtonFactor<double, 1>::try_build(
        StorageLayout::diagonal, config::FactorConfig<double>{}, [&](auto& m) {
          m.ref(0, 0) = pivot;
          return true;
        });
  };
  constexpr auto singular = make(0.);
  STATIC_REQUIRE(singular && !singular->is_valid());
  constexpr auto f = make(2.);
  STATIC_REQUIRE(f && f->is_valid());
  constexpr auto result = f->solve(Vector<double, 1>{6.});
  STATIC_REQUIRE(std::get<0>(result)(0) == 3.);
  STATIC_REQUIRE(std::get<1>(result) == NumericalEvent::NONE);
}
