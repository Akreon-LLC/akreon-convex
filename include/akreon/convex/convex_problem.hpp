/*
 * Copyright © 2025-2026 Akreon LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <variant>
#include "canonical_form_builder.hpp"
#include "newton_storage.hpp"

namespace convex {

/**
 * @brief make problem
 *
 * @param dec var x
 *
 * @return convex problem
 */
template <AtomLike Var>
constexpr auto make_problem(const Var& x) {
  using Space = dom_space_t<meta_dom_t<atom_meta_t<Var>>>;
  const auto builder = conic::create_empty_cblk_builder<Space>();
  const auto new_builder = x.template add_var_block<AtomType::VAR>(builder);
  return ConvexProblem<decltype(new_builder), StageType::INIT>(new_builder);
}

/// @brief External views may change through aliases even on a const builder.
template <class Builder>
inline constexpr bool owns_constraint_maps_v = false;

/// @brief Both canonical coefficient matrices are stored by value.
template <class Domain, class Objective, class T, size_t M, size_t N, size_t R,
          size_t C, class Trace, class... Cones>
inline constexpr bool owns_constraint_maps_v<conic::CanonicalFormBuilder<
    Domain, Objective,
    conic::ConeBlock<affine::AffineMap<linalg::Matrix<T, M, N>>, Cones...>,
    affine::AffineMap<linalg::Matrix<T, R, C>>, Trace>> = true;

/**
 * @brief ConvexProblem
 *
 * min  c^T z
 * s.t. F z + g in K
 *
 * transformed to a fully cone problem
 * min c^T x
 * s.t. x = F z + g
 *      x in K = K1 x K2 ... Kn
 *
 * The objective c pushed forward through linear functional c_x when x is
 * feasible: c^T z = <c_x, x> s.t. { x | exists z, F z + g = x }
 */
template <conic::BuilderLike Builder, StageType Stage>
struct [[nodiscard("Use the returned optimization problem")]] ConvexProblem {
private:
  /// Cache Newton layouts only for finalized problems whose const builder
  /// owns both constraint matrices.
  static constexpr bool cache_storage =
      Stage == StageType::PROBLEM_SET && std::is_const_v<Builder> &&
      owns_constraint_maps_v<std::remove_const_t<Builder>>;

public:
  /// @brief alias for scalar type
  using T = linalg::space_type_t<conic::builder_dom_t<Builder>>;

  /**
   * @brief CTOR
   *
   * @param builder_in Canonical maps and cone blocks for this stage.
   */
  constexpr explicit ConvexProblem(const Builder& builder_in)
      : builder(builder_in) {
    if constexpr (cache_storage) {
      if (validate())
        storage = newton::analyze_storage(builder.cb.map.linear_part(),
                                          builder.cb.cones,
                                          builder.eq_map.linear_part());
    }
  }

  /**
   * @brief in set constraint
   *
   * (ex) A x = b is an affine subspace in set constraint
   *
   * @param atom (set)
   *
   * @return new convex prob
   */
  template <AtomLike Atom>
  constexpr auto in_set(const Atom& atom) const {
    if constexpr (!(is_set_type_v<Atom> || is_cap_type_v<Atom>))
      static_assert(false, "Atom is not a set type");
    else {
      const auto new_builder =
          atom.template canonicalize<AtomType::SET>(builder);
      return ConvexProblem<decltype(new_builder), StageType::IN_PROGRESS>(
          new_builder);
    }
  }

  /**
   * @brief add ineq constraint
   *
   * @param ineq (Inequality)
   *
   * @return new convex prob
   */
  template <InequalityType IType, AtomLike LHS, typename RHS>
  constexpr auto add_constraint(const Inequality<IType, LHS, RHS>& ineq) const {
    const auto new_builder = ineq.template canonicalize<AtomType::CAP>(builder);
    return ConvexProblem<decltype(new_builder), StageType::IN_PROGRESS>(
        new_builder);
  }

  /**
   * @brief feasibility
   *
   * @return problem set
   */
  constexpr auto feasibility() const {
    const auto cb = builder.cb;
    static constexpr std::size_t ConeN =
        linalg::mat_cols_v<decltype(cb.map.linear_part())>;
    static constexpr std::size_t EqN =
        linalg::mat_cols_v<decltype(builder.eq_map.linear_part())>;
    static constexpr std::size_t AugN = (ConeN > EqN) ? ConeN : EqN;
    linalg::RowVector<T, AugN> c{};
    affine::AffineMap<decltype(c)> new_map(c);

    const auto new_builder = conic::make_builder<conic::builder_dom_t<Builder>>(
        new_map, cb, builder.eq_map, builder.canonical_trace);
    return ConvexProblem<decltype(new_builder), StageType::PROBLEM_SET>(
        new_builder);
  }

  /**
   * @brief minimize
   *
   * @param atom
   *
   * @return new problem
   */
  template <AtomLike Atom>
  constexpr auto minimize(const Atom& atom) const {
    if constexpr (is_set_type_v<Atom> || is_cap_type_v<Atom>) {
      static_assert(false,
                    "Attempting to minimize a set or intersection of sets");
    } else if constexpr (is_var_type_v<Atom>) {
      static_assert(
          false,
          "Attempting to minimize over a var type, please use affine op, "
          "convex function, or index of var instead of raw type");
    } else if constexpr (is_index_type_v<Atom>) {
      const auto cb = builder.cb;
      static constexpr std::size_t ConeN =
          linalg::mat_cols_v<decltype(cb.map.linear_part())>;
      static constexpr std::size_t EqN =
          linalg::mat_cols_v<decltype(builder.eq_map.linear_part())>;
      static constexpr std::size_t AugN = (ConeN > EqN) ? ConeN : EqN;
      linalg::RowVector<T, AugN> c{};
      auto b = builder.coord_map.translation()(0) + atom.map.translation()(0);
      static constexpr std::size_t N =
          linalg::space_dim_v<conic::builder_dom_t<Builder>>;
      constexpr std::size_t CopyN = (N < AugN) ? N : AugN;
      for (std::size_t i = 0; i < CopyN; ++i)
        c(0, i) = atom.map.linear_part()(0, i);
      const affine::AffineMap<decltype(c)> new_map(c, b);
      const auto new_builder =
          conic::make_builder<conic::builder_dom_t<Builder>>(
              new_map, cb, builder.eq_map, builder.canonical_trace);
      return ConvexProblem<decltype(new_builder), StageType::PROBLEM_SET>(
          new_builder);
    } else {
      static constexpr CurvatureType Tag = meta_curv_v<atom_meta_t<Atom>>;
      if constexpr (Tag == CurvatureType::CONCAVE) {
        static_assert(false, "Attempting to minimize a concave function");
      } else {
        const auto obj_builder =
            atom.template canonicalize<AtomType::CAP>(builder);
        static constexpr std::size_t ConeN =
            linalg::mat_cols_v<decltype(obj_builder.cb.map.linear_part())>;
        static constexpr std::size_t EqN =
            linalg::mat_cols_v<decltype(obj_builder.eq_map.linear_part())>;
        static constexpr std::size_t FullN = (ConeN > EqN) ? ConeN : EqN;
        static constexpr std::size_t ObjN =
            linalg::mat_cols_v<decltype(obj_builder.coord_map.linear_part())>;

        linalg::RowVector<T, FullN> c{};
        constexpr std::size_t CopyN = (ObjN < FullN) ? ObjN : FullN;
        for (std::size_t i = 0; i < CopyN; ++i)
          c(0, i) = obj_builder.coord_map.linear_part()(0, i);

        const auto b = obj_builder.coord_map.translation()(0);
        const auto obj_map = affine::AffineMap<decltype(c)>(c, b);
        const auto new_builder =
            conic::make_builder<conic::builder_dom_t<decltype(obj_builder)>>(
                obj_map, obj_builder.cb, obj_builder.eq_map,
                obj_builder.canonical_trace);
        return ConvexProblem<decltype(new_builder), StageType::PROBLEM_SET>(
            new_builder);
      }
    }
  }

  /**
   * @brief maximize
   *
   * @param atom
   *
   * @return new problem
   */
  template <AtomLike Atom>
  constexpr auto maximize(const Atom& atom) const {
    if constexpr (is_set_type_v<Atom> || is_cap_type_v<Atom>) {
      static_assert(false,
                    "Attempting to maximize a set or intersection of sets");
    } else if constexpr (is_var_type_v<Atom>) {
      static_assert(
          false,
          "Attempting to maximize over a var type, please use affine op, "
          "concave function, or index of var instead of raw type");
    } else {
      static constexpr CurvatureType Tag = meta_curv_v<atom_meta_t<Atom>>;
      if constexpr (Tag == CurvatureType::CONVEX) {
        static_assert(false, "Attempting to maximize a convex function");
      } else {
        if constexpr (is_fn_type_v<Atom> || is_add_type_v<Atom>)
          return minimize(atom.template mul<-1.0>());
        else return minimize(atom.mul(-1.0));
      }
    }
  }

  /**
   * @brief validate
   *
   * @return bool
   */
  constexpr bool validate() const { return builder.cb.validate(); }

  /**
   * @brief linear objective
   *
   * min c^T z
   *
   * @return c
   */
  constexpr auto linear_objective() const
    requires(Stage == StageType::PROBLEM_SET)
  {
    return linalg::as_vector(builder.coord_map.linear_part());
  }

  /**
   * @brief constraint map (canonical conic form) [ F; g ]
   *
   * F z + g
   *
   * @return conic constraint map
   */
  constexpr auto constraint_map() const
    requires(Stage == StageType::PROBLEM_SET)
  {
    return builder.cb.map;
  }

  /**
   * @brief cones
   *
   * @return tuple of cones
   */
  constexpr auto constraint_cones() const
    requires(Stage == StageType::PROBLEM_SET)
  {
    return builder.cb.cones;
  }

  /**
   * @brief affine equality map [ A; b ]
   *
   * A z = b
   *
   * @return affine equality map
   */
  constexpr auto equality_map() const
    requires(Stage == StageType::PROBLEM_SET)
  {
    return builder.eq_map;
  }

  /**
   * @brief Structural trace of canonical rows emitted during canonicalization.
   *
   * Cone records are aligned with `constraint_map()` rows and equality records
   * are aligned with `equality_map()` rows. The trace is intentionally
   * structural: presentation layers can interpret lineage without changing the
   * solver's numeric result contract.
   *
   * @return canonical trace
   */
  constexpr auto canonical_trace() const
    requires(Stage == StageType::PROBLEM_SET)
  {
    return builder.canonical_trace;
  }

  /// @brief Reuse the Newton layouts computed at problem finalization.
  /// Mutable builders are analyzed by the solver after any coefficient edits.
  constexpr newton::NewtonStorage newton_storage() const
    requires(cache_storage)
  {
    return storage;
  }

  Builder builder; ///< Canonical maps, cone blocks and trace.

private:
  /// Problems ineligible for caching store no layout metadata.
  [[no_unique_address]] std::conditional_t<cache_storage, newton::NewtonStorage,
                                           std::monostate> storage{};
};

} // namespace convex
