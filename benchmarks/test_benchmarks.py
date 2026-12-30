# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for cone adapters, common gates and paired aggregation."""

import unittest
from unittest.mock import Mock

import numpy as np

from problems import canonical, check_qp_factors, native, validate, violation
from report import render, summarize
from run import reference


class ComparisonTests(unittest.TestCase):
    def test_factored_qp_matches_dense_objective(self):
        dense = dict(linear=[3, 4], hessian=[[5, -2], [-2, 4]])
        factored = dict(dense, factor_diagonal=[2, 0], direction=[1, -2])
        check_qp_factors(dense, factored)
        for change in (dict(linear=[3, 5]), dict(direction=[1, 2])):
            with self.assertRaises(ValueError):
                check_qp_factors(dense, dict(factored, **change))

    def test_soc_scalar_and_dual_move_together(self):
        case = dict(
            q=[1],
            A=[[1], [2], [3], [4]],
            b=[1, 2, 3, 4],
            cones=[["nonnegative", 1], ["soc", 3]],
            result=dict(y=[5, 6, 7, 8]),
        )
        model, result = canonical(case)
        self.assertEqual(model["A"], [[1], [4], [2], [3]])
        self.assertEqual(model["b"], [1, 4, 2, 3])
        self.assertEqual(result["y"], [5, 8, 6, 7])

    def test_psd_packing(self):
        self.assertAlmostEqual(violation([1, 2**0.5 * 2, 1], [["psd", 2]]), 1)

    def test_unsupported_cone_never_runs(self):
        result = reference({"cones": [["power", 3]]}, "Clarabel", 1e-7, 1)
        self.assertEqual(result["status"], "Unsupported")

    def test_unsupported_is_unranked(self):
        row = dict(
            seed=1,
            family="Canonical",
            solver="Clarabel",
            name="future",
            size=2,
            reference=dict(status="Unsupported"),
        )
        cell = summarize([row])[0]
        self.assertTrue(cell["unsupported"])
        self.assertNotIn("metrics", cell)

    def test_dashboard_keeps_only_same_formulation_solver_pairs(self):
        row = dict(
            seed=1,
            solver="Clarabel",
            name="Dense QP",
            size=2,
            reference=dict(status="Unsupported"),
        )
        rows = [dict(row, family=f) for f in ("Canonical", "Native")]
        output = Mock()
        render(dict(rows=rows, peers=["clarabel 0.11.1"]), output)
        html = output.write_text.call_args.args[0]
        self.assertIn("Dense QP", html)
        self.assertNotIn('"family": "Native"', html)
        self.assertNotIn("Lifted vs direct", html)
        self.assertIn("paired ticks", html)
        self.assertEqual(len(rows), 2)

    def test_cost_update_is_an_end_to_end_subset(self):
        base = dict(
            seed=1,
            solver="CVXPY + Clarabel",
            name="Box LP",
            size=2,
            reference=dict(status="Unsupported"),
        )
        rows = [
            dict(base, family="End-to-end", mode="fixed"),
            dict(base, family="Cost update"),
        ]
        cells = summarize(rows)
        self.assertEqual(
            {(cell["family"], cell["mode"]) for cell in cells},
            {("End-to-end", "fixed"), ("End-to-end", "cost_update")},
        )

    def test_parametric_aggregation_uses_ticks_and_regimes(self):
        def side(t):
            return dict(
                passed=True,
                status="Solved",
                times=[t],
                iterations=2,
                objective=0,
                primal=0,
                dual=0,
                stationarity=0,
                gap=0,
            )

        base = dict(
            seed=1,
            family="End-to-end",
            mode="parametric",
            solver="CVXPY + Clarabel",
            name="MPC surrogate",
            size=2,
        )
        rows = [
            dict(base, tick=0, regime="stationary", akreon=side(10), reference=side(20)),
            dict(base, tick=1, regime="stationary", akreon=side(10), reference=side(20)),
            dict(base, tick=2, regime="smooth", akreon=side(10), reference=side(20)),
        ]
        cells = summarize(rows)
        all_cell = next(cell for cell in cells if cell["regime"] == "all")
        self.assertEqual(all_cell["total"], 2)
        self.assertEqual(
            {cell["regime"] for cell in cells}, {"all", "stationary", "smooth"}
        )
        with self.assertRaises(ValueError):
            summarize(rows + [rows[1]])

    def test_dense_and_factored_qp_use_bounded_oracle_at_boundary(self):
        from problems import original

        for name in ("Dense QP", "Factored QP"):
            with self.subTest(case=name):
                case = dict(
                    name=name,
                    q=[-10, 0],
                    linear=[-10, 0],
                    hessian=np.eye(2),
                )
                if name == "Factored QP":
                    case.update(factor_diagonal=[1, 1], direction=[0, 0])
                error, feasibility = original(case, np.array([1.0, 0.0]), 2)
                self.assertAlmostEqual(error, 0, places=6)
                self.assertEqual(feasibility, 0)

    def test_parametric_setup_failure_is_visible_without_counting_tick(self):
        def side(passed):
            return dict(
                passed=passed,
                status="Solved" if passed else "Failed",
                times=[10],
                iterations=2,
                objective=0,
                primal=0,
                dual=0,
                stationarity=0,
                gap=0,
            )

        base = dict(
            seed=1,
            family="End-to-end",
            mode="parametric",
            solver="CVXPY + Clarabel",
            name="MPC surrogate",
            size=2,
            regime="stationary",
        )
        rows = [
            dict(base, tick=0, akreon=side(False), reference=side(True)),
            dict(base, tick=1, akreon=side(True), reference=side(True)),
        ]
        cell = next(cell for cell in summarize(rows) if cell["regime"] == "all")
        self.assertEqual(cell["total"], 1)
        self.assertEqual(cell["paired"], 1)
        self.assertEqual(len(cell["failures"]), 1)
        self.assertIn("tick 0", cell["failures"][0])

    def test_native_qp_rejects_false_success(self):
        case = dict(name="Box QP", linear=[-2], diagonal=[1], q=[-2, 0, 1])
        for x, y, ok in [
            (1, [1, 0], True),
            (0, [1, 0], False),
            (1, [0, 0], False),
            (None, [1, 0], False),
        ]:
            result = dict(status="Solved", x=[x], y=y)
            validate(case, native(case), result, 1, 1e-6)
            self.assertEqual(result["passed"], ok)

    def test_validation_preserves_status_and_scores_failed_iterates(self):
        import pipeline

        case = dict(name="Box LP", q=[-1])
        model = dict(P=[[0]], q=[-1], A=[[1], [-1]], b=[1, 0],
                     cones=[["nonnegative", 2]])
        for check in (pipeline.check, lambda c, r, n, t: validate(c, model, r, n, t)):
            failed = dict(status="Failed", x=[1], y=[1, 0])
            check(case, failed, 1, 1e-6)
            self.assertEqual(failed["objective"], 0)
            self.assertFalse(failed["passed"])
            missing = dict(status="Solved")
            check(case, missing, 1, 1e-6)
            self.assertEqual(missing["status"], "Solved")
            self.assertIn("validation_error", missing)
            self.assertFalse(missing["passed"])

    def test_timing_requires_accuracy_independent_of_status(self):
        good = dict(
            status="Solved", times=[30], iterations=2,
            objective=0, primal=0, dual=0, stationarity=0, gap=0,
        )
        failed = dict(good, status="Failed", times=[10], objective=2e-6)
        inaccurate = dict(good, times=[100], objective=3e-6)
        for stream in (False, True):
            base = dict(family="End-to-end", solver="Clarabel", name="Box LP", size=2)
            if stream:
                base.update(mode="parametric", regime="smooth")
            rows = [
                dict(base, tick=1, seed=1, akreon=failed, reference=good),
                dict(base, tick=2, seed=2, akreon=inaccurate, reference=good),
            ]
            cell = summarize(rows, target=2e-6)[0]
            self.assertEqual(cell["paired"], 1)
            self.assertEqual(cell["metrics"]["Solved"], [50, 100])
            self.assertEqual(cell["metrics"]["Accurate"], [50, 100])
            self.assertEqual(cell["metrics"]["Passed"], [0, 100])
            self.assertEqual(cell["counts"]["reference"]["Passed"], 2)
            self.assertEqual(cell["counts"]["akreon"]["accurate_without_solve"], 1)
            self.assertEqual(cell["metrics"]["Speedup"], [3])
            self.assertEqual(cell["metrics"]["objective"], [3e-6, 0])
            self.assertEqual(len(cell["failures"]), 1)
            self.assertNotIn("Speedup", summarize(rows)[0]["metrics"])

    def test_accuracy_requires_all_workload_checks_on_each_side(self):
        good = dict(status="Solved", objective=0, primal=0, times=[10], iterations=2)
        row = dict(
            family="End-to-end", solver="Clarabel", name="Box LP", size=2,
            seed=1, tick=1, akreon=good, reference=good,
        )
        self.assertEqual(summarize([row])[0]["paired"], 1)
        row["family"] = "Canonical"
        self.assertEqual(summarize([row])[0]["paired"], 0)
        good.update(dual=0, gap=0)
        self.assertEqual(summarize([row])[0]["paired"], 1)
        row.update(family="End-to-end", mode="parametric", regime="smooth")
        self.assertEqual(summarize([row])[0]["paired"], 0)
        good.update(stationarity=0)
        for missing in (dict(good, gap=None), dict(good, validation_error="missing")):
            cell = summarize([dict(row, reference=missing)])[0]
            self.assertEqual(cell["metrics"]["Accurate"], [100, 0])
            self.assertNotIn("Median", cell["metrics"])

    def test_untimed_accurate_results_stay_in_accuracy_only(self):
        good = dict(status="Solved", times=[10], objective=0, primal=0)
        for samples in ([], [0], [float("nan")]):
            row = dict(
                family="End-to-end", solver="Clarabel", name="Box LP", size=2,
                seed=1, akreon=good,
                reference=dict(good, status="optimal_inaccurate", times=samples),
            )
            cell = summarize([row])[0]
            self.assertEqual(cell["metrics"]["Accurate"], [100, 100])
            self.assertEqual(cell["jointly_accurate"], 1)
            self.assertEqual(cell["paired"], 0)
            self.assertNotIn("Speedup", cell["metrics"])

    def test_legacy_parametric_data_requires_fresh_checks(self):
        with self.assertRaisesRegex(ValueError, "scaled-inf-v1"):
            render(dict(rows=[dict(mode="parametric")]), Mock())

    def test_failed_seed_stays_visible_without_biasing_ratio(self):
        def side(t):
            return dict(
                passed=t > 0,
                status="Solved" if t else "Failed",
                times=[t],
                iterations=2,
                allocations=0,
                bytes=0,
                objective=0 if t else None,
                primal=0,
                dual=0,
                gap=0,
            )

        rows = [
            dict(
                seed=i,
                family="Canonical",
                solver="Clarabel",
                name="Box LP",
                size=2,
                akreon=side(a),
                reference=side(b),
            )
            for i, (a, b) in enumerate([(0, 2), (1, 10), (100, 200)])
        ]
        cell = summarize(rows)[0]
        self.assertEqual(cell["metrics"]["Speedup"], [6])
        self.assertEqual(cell["paired"], 2)
        self.assertNotIn("Fixed P99", cell["metrics"])
        self.assertEqual(len(cell["failures"]), 1)
        with self.assertRaises(ValueError):
            summarize(rows + rows)

    def test_objective_updates_cover_standard_lp_qp_cases(self):
        import pipeline

        dense_hessian = [[4, 1], [1, 3]]
        diagonal_hessian = [[4, 0], [0, 9]]
        cases = [
            dict(name="Box LP", q=[-1, 1]),
            dict(
                name="Box QP",
                q=[-1, -1],
                linear=[-1, -1],
                diagonal=[4, 9],
            ),
            dict(
                name="Dense QP",
                q=[-1, -1],
                linear=[-1, -1],
                hessian=dense_hessian,
            ),
            dict(
                name="Factored QP",
                q=[-1, -1],
                linear=[-1, -1],
                hessian=diagonal_hessian,
                factor_diagonal=[2, 3],
                direction=[0, 0],
            ),
        ]
        for case in cases:
            with self.subTest(case=case["name"]):
                result = pipeline.reference(case, 2, 1e-7, 1, True)
                pipeline.check(case, result, 2, 1e-6)
                self.assertTrue(result["passed"], result)

    def test_cost_update_changes_optimum_and_checks_threads(self):
        import pipeline

        case = dict(name="Box LP", q=[-1, 1])
        result = pipeline.reference(case, 2, 1e-7, 1, True)
        self.assertEqual((result["backend"], result["threads"]), ("qdldl", 1))
        pipeline.check(case, result, 2, 1e-6)
        self.assertTrue(result["passed"])
        result["x"] = [0, 1]
        pipeline.check(case, result, 2, 1e-6)
        self.assertFalse(result["passed"])

    def test_workflow_omits_unavailable_metrics(self):
        side = dict(
            passed=True,
            status="Solved",
            iterations=2,
            times=[100],
            objective=0,
            primal=0,
        )
        row = dict(
            seed=1,
            family="End-to-end",
            solver="CVXPY + Clarabel",
            name="Box LP",
            size=2,
            akreon=side,
            reference=side,
        )
        metrics = summarize([row])[0]["metrics"]
        self.assertEqual(metrics["Speedup"], [1])
        self.assertFalse(set(metrics) & {"gap", "dual", "allocations", "bytes"})
