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

TEST_CASE("Uncoupled diagonal regularization respects each pivot scale") {
  // A zero pivot relies on the unit floor alone to reach the factor tolerance.
  constexpr config::PrimalDualIPMConfig<double> cfg{};
  constexpr auto factor =
      Factor::try_build(StorageLayout::diagonal, cfg.schur, [&](auto& m) {
        m.ref(0, 0) = 1024;
        m = convex::regularize(m, Matrix<double, 0, 4>{}, cfg.reg);
        return true;
      });
  STATIC_REQUIRE(factor && factor->is_valid());

  STATIC_REQUIRE([] {
    BandedMatrix<double, 3, 0> d{};
    d.ref(0, 0) = 1024;
    d.ref(1, 1) = 2;
    Matrix<double, 0, 3> a{};
    config::RegularizationConfig<double> reg{};
    reg.global_eps = 0.125;
    const auto m = convex::regularize(d, a, reg);
    return m(0, 0) == 1152 && m(1, 1) == 2.25 && m(2, 2) == 0.125;
  }());
}

TEST_CASE("Regularization accepts a lower precision equality map") {
  STATIC_REQUIRE([] {
    Matrix<double, 3, 3> m{};
    Matrix<float, 1, 3> a{};
    a(0, 1) = 1;
    config::RegularizationConfig<float> reg{};
    reg.global_eps = 0.125f;
    reg.eq_eps = 0.25f;
    const auto result = convex::regularize(m, a, reg);
    return result(0, 0) == 0.125 && result(1, 1) == 0.25;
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

TEST_CASE("Sparse cone products respect local row offsets and empty columns") {
  static constexpr auto F = mat_traits<Matrixd<4, 3>>{}(2., 0., 0., 0., 0., -3.,
                                                        4., 0., 0., 0., 5., 0.);
  constexpr ConeColumns columns(F);
  STATIC_REQUIRE_FALSE(
      std::is_constructible_v<decltype(columns), decltype(F)&&>);
  STATIC_REQUIRE(columns.apply<1, 3>(Vectord<3>{1., 2., 3.}) ==
                 Vectord<2>{-9., 4.});
  STATIC_REQUIRE(columns.transpose_apply<1>(Vectord<2>{1., 2.}) ==
                 Vectord<3>{8., 0., -3.});
}

TEST_CASE("Dense cone products discard a partial column index") {
  static constexpr auto F = mat_traits<Matrixd<2, 3>>{}(1., 2., 3., 4., 5., 6.);
  constexpr ConeColumns columns(F);
  constexpr Vectord<3> z{1., -2., 3.};
  constexpr Vectord<2> y{2., 3.};
  STATIC_REQUIRE(columns.apply(z) == F * z);
  STATIC_REQUIRE(columns.transpose_apply(y) == transpose(F) * y);
}

TEST_CASE("Dense neighbors preserve independent orthant bounds") {
  STATIC_REQUIRE([] {
    Matrixd<7, 4> f{};
    for (size_t i : {0u, 1u, 5u, 6u})
      for (size_t j = 0; j < 4; ++j) f(i, j) = 1.;
    f(2, 1) = 2.;
    f(4, 1) = -3.;
    const conic::OrthantScaling scaling{Vectord<3>{2., 4., 5.}};
    const ConeColumns columns(f);
    if (columns.has_index()) return false;
    PackedSymmetricMatrix<double, 4> probe{};
    if (!columns.try_orthant<2, 5>(probe, scaling) || probe(1, 1) != 53.)
      return false;
    PackedSymmetricMatrix<double, 4> m{};
    m.ref(1, 1) = 7.;
    m.ref(2, 1) = 9.;
    add_cone<2, 5>(m, columns, scaling);
    if (m(1, 1) != 60. || m(2, 1) != 9.) return false;
    // A late overlap must discard the speculative first row.
    f(4, 2) = 1.;
    if (ConeColumns(f).try_orthant<2, 5>(probe, scaling) || probe(1, 1) != 53.)
      return false;
    add_cone<2, 5>(m, ConeColumns(f), scaling);
    return m(1, 1) == 113. && m(2, 1) == -6. && m(2, 2) == 5.;
  }());
}

TEST_CASE("Dense packed assembly adds only the selected cone rows") {
  constexpr auto M = [] {
    const auto F = mat_traits<Matrixd<4, 3>>{}(9., 9., 9., 1., 2., 3., 4., 5.,
                                               6., 8., 8., 8.);
    PackedSymmetricMatrix<double, 3> result{};
    result.ref(2, 0) = 7.;
    // Orthant scaling squares each coordinate, giving H = diag(4, 1).
    const QuadraticRep<Matrixd<2, 2>, conic::RplusCirc<Vectord<2>>> scaling(
        Vectord<2>{2., 1.});
    add_cone<1, 3>(result, F, scaling);
    return result;
  }();
  STATIC_REQUIRE(M(0, 0) == 20.);
  STATIC_REQUIRE(M(1, 0) == 28.);
  STATIC_REQUIRE(M(1, 1) == 41.);
  STATIC_REQUIRE(M(2, 0) == 43.);
  STATIC_REQUIRE(M(2, 1) == 54.);
  STATIC_REQUIRE(M(2, 2) == 72.);
}

namespace {
/// Compare the cached operators and the accumulated mixed block with the
/// generic Jordan representation, including a nearly singular Lorentz point.
template <class T>
constexpr bool check_cached_scaling() {
  using V = Vector<T, 3>;
  using M = Matrix<T, 3, 3>;
  Matrix<T, 9, 2> f{};
  for (size_t k = 0; k < 9; ++k) {
    f(k, k % 2) = T(k + 1) / T(8);
    if (k % 3 == 2) f(k, 1 - k % 2) = T(-0.5);
  }
  PackedSymmetricMatrix<T, 2> m{};
  Matrix<T, 2, 2> reference{};
  const auto close = [](T a, T b) {
    const T tol =
        T(128) * std::numeric_limits<T>::epsilon() * (T(1) + std::max(b, -b));
    return std::max(a - b, b - a) <= tol;
  };
  auto block = [&]<size_t Start>(auto generic) {
    const auto event = NumericalEvent::NUMERICAL_SAFEGUARD;
    const auto [cached, status] =
        conic::cache_scaling(std::tuple{generic, event});
    if (status != event) return false;
    add_cone<Start, Start + 3>(m, f, cached);
    for (size_t j = 0; j < 2; ++j) {
      V v{};
      for (size_t k = 0; k < 3; ++k) v(k) = f(Start + k, j);
      const auto expected = generic.apply(v);
      const auto actual = cached.apply(v);
      for (size_t k = 0; k < 3; ++k) {
        if (!close(actual(k), expected(k))) return false;
        for (size_t i = 0; i < 2; ++i)
          reference(i, j) += f(Start + k, i) * expected(k);
      }
    }
    return true;
  };
  if (!block.template operator()<0>(
          QuadraticRep<M, conic::RplusCirc<V>>(V{T(0.0001), T(2), T(1)})))
    return false;
  if (!block.template operator()<3>(
          QuadraticRep<M, conic::SOCCirc<V>>(V{T(0.6), T(-0.8), T(1.00001)})))
    return false;
  if (!block.template operator()<6>(
          QuadraticRep<M, conic::PSDCirc<V, 2>>(V{T(1), T(-0.5), T(0.12501)})))
    return false;
  for (size_t i = 0; i < 2; ++i)
    for (size_t j = 0; j < 2; ++j)
      if (!close(m(i, j), reference(i, j))) return false;
  return true;
}
} // namespace

TEST_CASE("Generic scaling preserves the operator and numerical event") {
  STATIC_REQUIRE([] {
    struct Scaling {
      double weight;
      constexpr double apply(double v) const { return weight * v; }
    };
    constexpr auto event = NumericalEvent::NUMERICAL_SAFEGUARD;
    const auto [op, status] =
        conic::cache_scaling(std::tuple{Scaling{3.}, event});
    return status == event && op.apply(2.) == 6.;
  }());
}

TEST_CASE("Cached mixed cone assembly agrees with explicit Jordan products") {
  STATIC_REQUIRE(check_cached_scaling<float>());
  STATIC_REQUIRE(check_cached_scaling<double>());
  REQUIRE(check_cached_scaling<float>());
  REQUIRE(check_cached_scaling<double>());
}

TEST_CASE("SOC assembly scales before squaring large float coefficients") {
  using V = Vector<float, 3>;
  const QuadraticRep<Matrix<float, 3, 3>, conic::SOCCirc<V>> p(
      V{0.f, 0.f, 0.1f});
  Matrix<float, 3, 1> f{};
  f(0, 0) = 2e19f;
  PackedSymmetricMatrix<float, 1> m{};
  add_cone<0, 3>(
      m, f,
      std::get<0>(conic::cache_scaling(std::tuple{p, NumericalEvent::NONE})));
  const auto expected = f(0, 0) * p.apply(get_col(f, 0))(0);
  REQUIRE(std::isfinite(m(0, 0)));
  REQUIRE(std::abs(m(0, 0) / expected - 1.f) < 1e-6f);
}

TEST_CASE("One Lorentz update serves equality columns and both directions") {
  STATIC_REQUIRE([] {
    Matrix<double, 5, 4> f{};
    for (size_t j = 0; j < 4; ++j) f(j, j) = j + 1;
    const ConeColumns columns(f);
    if (!columns.has_disjoint_columns()) return false;
    const conic::LorentzScaling p(Vector<double, 5>{1., -2., 0.5, 1., 4.});
    Factor::Diag B{};
    for (size_t j = 0; j < 4; ++j)
      B.ref(j, j) = f(j, j) * p.diagonal(j) * f(j, j);
    const Factor factor{
        linalg::SymmetricWoodbury(LDL{B}, columns.transpose_apply<0>(p.x), 2.)};
    PackedSymmetricMatrix<double, 4> full{};
    add_cone<0, 5>(full, columns, p);
    const LDL direct(full);
    Matrix<double, 4, 2> rhs{};
    rhs(0, 0) = 3;
    rhs(2, 0) = -1;
    rhs(1, 1) = 2;
    rhs(3, 1) = 5;
    const auto [cols, event] = factor.apply(rhs);
    if (event != NumericalEvent::NONE) return false;
    for (size_t j = 0; j < 2; ++j) {
      const auto b = get_col(rhs, j);
      const auto [x, e] = factor.solve(b);
      const auto [ref, r] = direct.solve(b);
      if (e != NumericalEvent::NONE || e != r) return false;
      for (size_t i = 0; i < 4; ++i) {
        double residual = -b(i);
        for (size_t k = 0; k < 4; ++k) residual += full(i, k) * x(k);
        if (constexpr_abs(residual) > 1e-12 ||
            constexpr_abs(x(i) - ref(i)) > 1e-12 || cols(i, j) != x(i))
          return false;
      }
    }
    f(0, 1) = 1e-20;
    return !ConeColumns(f).has_disjoint_columns();
  }());
}

TEST_CASE("Newton plans preserve layout, rank and accuracy constraints") {
  using enum NewtonStrategy;
  using V = Vector<double, 3>;
  using SOC = conic::SecondOrderCone<V>;
  using PSD = conic::PositiveSemidefiniteCone<V, 2>;
  STATIC_REQUIRE(
      product_rank<double>(std::type_identity<std::tuple<SOC, PSD>>{}) == 0);
  STATIC_REQUIRE(
      product_rank<double>(
          std::type_identity<std::tuple<SOC, UnspecifiedHessianCone>>{}) == 0);
  STATIC_REQUIRE([] {
    Matrix<double, 4, 4> f{};
    for (size_t j = 0; j < 4; ++j) f(j, j) = 1.;
    config::PrimalDualIPMConfig<double> cfg{};
    constexpr auto packed = StorageLayout::packed_symmetric;
    const auto narrow =
        select_plan<1>(ConeColumns(f), StorageLayout::diagonal, cfg);
    const auto disjoint = select_plan<3>(ConeColumns(f), packed, cfg);
    if (narrow.strategy != STRUCTURED || narrow.shared_row ||
        select_plan<0>(ConeColumns(f), packed, cfg).strategy != STRUCTURED ||
        select_plan<4>(ConeColumns(f), packed, cfg).strategy != STRUCTURED ||
        disjoint.strategy != SYMMETRIC_WOODBURY || disjoint.shared_row)
      return false;
    f(2, 0) = 1.;
    const auto plan = select_plan<1>(ConeColumns(f), packed, cfg);
    if (plan.strategy != SYMMETRIC_WOODBURY || plan.shared_row != 2 ||
        select_plan<3>(ConeColumns(f), packed, cfg).strategy != STRUCTURED)
      return false;
    cfg.duality_gap_tol = 1e-9;
    if (select_plan<1>(ConeColumns(f), packed, cfg).strategy != STRUCTURED)
      return false;
    cfg.duality_gap_tol = 1e-5;
    f(1, 0) = 1.;
    return select_plan<1>(ConeColumns(f), packed, cfg).strategy == STRUCTURED;
  }());
}

TEST_CASE("Unsafe Lorentz splits require the full factor") {
  STATIC_REQUIRE_FALSE(supports_low_rank_tolerance(1e-5f));
  STATIC_REQUIRE(supports_low_rank_tolerance(1e-3f));
  STATIC_REQUIRE_FALSE(supports_low_rank_tolerance(1e-9));
  STATIC_REQUIRE(supports_low_rank_tolerance(1e-7));
}

TEST_CASE(
    "SOC regularization uses the full diagonal and borders signed bases") {
  Matrix<double, 4, 3> f{};
  f(0, 0) = 1;
  f(1, 1) = 1;
  Matrix<double, 1, 3> a{};
  a(0, 2) = 1;
  config::PrimalDualIPMConfig<double> cfg{};
  cfg.reg.global_eps = 0.01;
  cfg.reg.eq_eps = 0.25;
  const conic::LorentzScaling p(Vector<double, 4>{1., 0., 0., 2.});
  for (bool signed_base : {false, true}) {
    f(3, 2) = signed_base ? 1. : 0.;
    ProductSystem<double, 3, 1> system{};
    system.add<0, 4>(ConeColumns(f), p);
    const auto factor = system.factor(a, cfg);

    REQUIRE(factor);
    REQUIRE(factor->is_valid());
    REQUIRE(std::holds_alternative<NewtonFactor<double, 3>::LowRank>(
                factor->factor) == !signed_base);
    PackedSymmetricMatrix<double, 3> full{};
    add_cone<0, 4>(full, f, p);
    const LDL direct(convex::regularize(full, a, cfg.reg));
    const Vector<double, 3> b{1., -2., 3.};
    const auto [x, e] = factor->solve(b);
    const auto [ref, r] = direct.solve(b);
    REQUIRE(e == r);
    for (size_t j = 0; j < 3; ++j) REQUIRE(std::abs(x(j) - ref(j)) < 1e-12);
  }
}

TEST_CASE("Mixed cone products preserve a coupled border and equality solves") {
  using V = Vector<double, 3>;
  using SOC = conic::SecondOrderCone<V>;
  using O = conic::NonnegOrthantCone<Vector<double, 2>>;
  STATIC_REQUIRE(
      product_rank<double>(std::type_identity<std::tuple<SOC, O, SOC>>{}) == 2);
  STATIC_REQUIRE(
      product_rank<float>(std::type_identity<std::tuple<SOC, O, SOC>>{}) == 0);
  Matrix<double, 8, 4> f{};
  for (size_t i = 0; i < 8; ++i)
    f(i, std::array<size_t, 8>{0, 1, 2, 0, 1, 2, 3, 3}[i]) = 1;
  const ConeColumns columns(f);
  REQUIRE(columns.has_disjoint_columns());
  const conic::LorentzScaling p(V{1., -2., 3.});
  const conic::OrthantScaling o{Vector<double, 2>{1., 2.}};
  const conic::LorentzScaling q(V{1., 2., 4.});
  ProductSystem<double, 4, 2> system{};
  PackedSymmetricMatrix<double, 4> full{};
  auto add = [&]<size_t Start, size_t End>(const auto& scaling) {
    system.add<Start, End>(columns, scaling);
    add_cone<Start, End>(full, columns, scaling);
  };
  add.template operator()<0, 3>(p);
  add.template operator()<3, 5>(o);
  add.template operator()<5, 8>(q);
  Matrix<double, 2, 4> a{};
  a(0, 0) = 1;
  a(0, 3) = 1;
  a(1, 1) = 2;
  a(1, 2) = -1;
  config::PrimalDualIPMConfig<double> cfg{};
  const auto factor = system.factor(a, cfg);
  REQUIRE(factor);
  REQUIRE(std::holds_alternative<BorderedSystem<double, 4, 2>>(factor->factor));
  const auto [x, event] = factor->apply(transpose(a));
  REQUIRE(event == NumericalEvent::NONE);
  const LDL direct(convex::regularize(full, a, cfg.reg));
  const auto [ref, status] = direct.apply(transpose(a));
  REQUIRE(status == event);
  for (size_t i = 0; i < 4; ++i)
    for (size_t j = 0; j < 2; ++j)
      REQUIRE(std::abs(x(i, j) - ref(i, j)) < 1e-12);
}

TEST_CASE("Border elimination retains small Schur pivots under large updates") {
  ProductSystem<double, 3, 1> system{};
  system.B.ref(0, 0) = 1;
  system.B.ref(1, 1) = 1;
  system.B.ref(2, 2) = 1;
  system.border[2] = true;
  system.U[0] = Vector<double, 3>{4000., 0., 4000.};
  system.count = 1;
  Matrix<double, 1, 3> a{};
  config::PrimalDualIPMConfig<double> cfg{};
  cfg.reg.global_eps = 0;
  const auto factor = system.factor(a, cfg);
  REQUIRE(factor);
  const auto [x, event] = factor->solve(Vector<double, 3>{1., 0., -1.});
  REQUIRE(event == NumericalEvent::NONE);
  REQUIRE(std::abs(x(0) - 1.) < 1e-12);
  REQUIRE(std::abs(x(2) + 1.) < 1e-12);
  system.U[0](0) = 1e8;
  REQUIRE_FALSE(system.factor(a, cfg));
}

TEST_CASE("A finite border solve can require a scaled projection") {
  ProductSystem<double, 3, 1> system{};
  system.B.ref(0, 0) = 10000;
  system.B.ref(1, 1) = 100;
  system.B.ref(2, 2) = 1;
  system.border[0] = true;
  system.U[0] = Vector<double, 3>{300., 10., 0.};
  system.count = 1;
  Matrix<double, 1, 3> a{};
  config::PrimalDualIPMConfig<double> cfg{};
  cfg.reg.global_eps = 0;
  const auto factor = system.factor(a, cfg);
  REQUIRE(factor);
  // W = 20. The unscaled reduced RHS would be −2e309.
  const auto [x, event] = factor->solve(Vector<double, 3>{0., 1e308, 0.});
  REQUIRE(event == NumericalEvent::NONE);
  REQUIRE(std::abs(x(0) / 1e308 + 6000. / 21000000.) < 1e-15);
  REQUIRE(std::abs(x(1) / 1e308 - 190000. / 21000000.) < 1e-15);
}

TEST_CASE("A shared spatial row contributes one additional Gram update") {
  Matrixd<6, 4> f{};
  for (size_t j = 0; j < 4; ++j) {
    f(j, j) = 1;
    f(4, j) = double(j) - 1.5;
  }
  f(5, 3) = 0.25;
  const ConeColumns columns(f);
  REQUIRE(columns.shared_row() == 4);
  const conic::LorentzScaling p(Vectord<6>{1., -2., 1., 0., 1., 4.});
  ProductSystem<double, 4, 1, true> system{};
  system.shared = 4;
  system.add<0, 6>(columns, p);
  Matrix<double, 0, 4> a{};
  config::PrimalDualIPMConfig<double> cfg{};
  const auto factor = system.factor(a, cfg);
  REQUIRE(factor);
  PackedSymmetricMatrix<double, 4> full{};
  add_cone<0, 6>(full, columns, p);
  const LDL direct(convex::regularize(full, a, cfg.reg));
  const auto rhs = make_identity<double, 4>();
  const auto [x, event] = factor->apply(rhs);
  const auto [ref, status] = direct.apply(rhs);
  REQUIRE(event == NumericalEvent::NONE);
  REQUIRE(event == status);
  for (size_t i = 0; i < 4; ++i)
    for (size_t j = 0; j < 4; ++j)
      REQUIRE(std::abs(x(i, j) - ref(i, j)) < 1e-12);
  f(5, 0) = 1.;
  REQUIRE_FALSE(ConeColumns(f).shared_row());
  for (size_t j = 0; j < 4; ++j) f(4, j) = 0.;
  ProductSystem<double, 4, 1, true> signed_row{};
  signed_row.shared = 5;
  signed_row.add<0, 6>(ConeColumns(f), p);
  REQUIRE_FALSE(signed_row.factor(a, cfg));
}
