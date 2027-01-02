# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for seeded high-level DCP surrogate workflows."""

import json
import unittest
from unittest.mock import patch

import numpy as np

import report
import run
import surrogate


class SurrogateTests(unittest.TestCase):
    def test_seeded_streams_are_reproducible_and_feasible(self):
        for name in surrogate.CASES:
            with self.subTest(case=name):
                first = surrogate.make_spec(name, 2, 8, 73)
                second = surrogate.make_spec(name, 2, 8, 73)
                self.assertEqual(surrogate.payload(first), surrogate.payload(second))
                self.assertNotEqual(
                    surrogate.payload(first),
                    surrogate.payload(surrogate.make_spec(name, 2, 8, 74)),
                )
                for k, (q, b, _) in enumerate(first["ticks"]):
                    self.assertTrue(np.isfinite(q).all())
                    self.assertTrue(np.isfinite(b).all())
                    A = surrogate.constraints(first, k)
                    self.assertLessEqual(float(np.max(A @ np.zeros(2) - b)), 0)

    def test_reference_matches_independent_oracle(self):
        for name in surrogate.CASES:
            spec = surrogate.make_spec(name, 2, 8, 73)
            for k in (2, 4):
                with self.subTest(case=name, tick=k):
                    result = surrogate.reference_tick(spec, k)
                    oracle = surrogate.oracle_x(spec, k)
                    surrogate.attach_validation(result, spec, k, oracle)
                    self.assertIsNotNone(result["y"])
                    self.assertIn("kkt_error", result)
                    self.assertTrue(result["passed"], result)

    def test_smoke_gate_checks_coverage_and_larger_n_failures(self):
        base = dict(
            mode="parametric",
            name="Box LP surrogate",
            seed=73,
        )
        rows = [
            dict(
                base,
                tick=0,
                size=32,
                akreon=dict(passed=True),
                reference=dict(passed=True),
            ),
            dict(
                base,
                tick=1,
                size=32,
                akreon=dict(passed=False),
                reference=dict(passed=True),
            ),
        ]
        surrogate.verify_smoke(
            rows, sizes=(32,), ticks=2, seeds=(73,), cases=("box",)
        )
        with self.assertRaises(ValueError):
            surrogate.verify_smoke(
                [], sizes=(2,), ticks=1, seeds=(73,), cases=("box",)
            )
        for row in rows:
            row["size"] = 2
        with self.assertRaises(ValueError):
            surrogate.verify_smoke(
                rows, sizes=(2,), ticks=2, seeds=(73,), cases=("box",)
            )
        rows[1]["akreon"]["passed"] = True
        rows[0]["akreon"]["passed"] = False
        with self.assertRaises(ValueError):
            surrogate.verify_smoke(
                rows, sizes=(2,), ticks=2, seeds=(73,), cases=("box",)
            )

    def test_nonfinite_failed_rows_are_serializable(self):
        spec = surrogate.make_spec("box", 2, 8, 73)
        side = dict(
            status="Failed",
            x=[float("nan"), 0.0],
            y=[float("inf"), 0.0, 0.0, 0.0],
        )
        surrogate.attach_validation(side, spec, 0, np.zeros(2))
        self.assertFalse(side["passed"])
        self.assertIsNone(side["x"])
        self.assertIsNone(side["y"])
        json.dumps(side, allow_nan=False)

    def test_target_controls_validation_threshold(self):
        spec = surrogate.make_spec("box", 2, 8, 73)
        oracle = surrogate.oracle_x(spec, 0)
        for target, expected in ((1e-9, False), (1e-6, True)):
            with self.subTest(target=target):
                side = surrogate.reference_tick(spec, 0)
                with patch(
                    "surrogate.objective_value",
                    side_effect=[1.0, 1.0 + 1e-8],
                ):
                    surrogate.attach_validation(side, spec, 0, oracle, target)
                self.assertEqual(side["passed"], expected)

    def test_scale_and_infinity_norm(self):
        # Two equal residuals must not grow by sqrt(2) with dimension.
        metrics = surrogate.kkt_metrics(
            1e6 * np.eye(2), -np.eye(2), -np.ones(2), np.zeros(2),
            np.ones(2), np.full(2, 999999.5),
        )
        self.assertAlmostEqual(metrics["stationarity"], 5e-7, places=14)
        self.assertAlmostEqual(metrics["gap"], 1e-6, places=14)
        self.assertEqual(metrics["primal"], 0)
        self.assertEqual(metrics["dual"], 0)

    def test_primal_dual_scales_and_unit_floor(self):
        for scale in (0.5, 10.0):
            metrics = surrogate.kkt_metrics(
                np.zeros((2, 2)), np.eye(2), np.zeros(2), np.zeros(2),
                np.full(2, scale), np.full(2, -scale),
            )
            self.assertEqual(metrics["primal"], min(1, scale))
            self.assertEqual(metrics["dual"], min(1, scale))

    def test_status_required_even_for_accurate_iterate(self):
        spec = surrogate.make_spec("box", 2, 8, 73)
        oracle = surrogate.oracle_x(spec, 0)
        side = surrogate.reference_tick(spec, 0)
        side["status"] = "Failed"
        surrogate.attach_validation(side, spec, 0, oracle)
        self.assertTrue(side["accuracy_passed"])
        self.assertFalse(side["passed"])
        side.update(status="Solved", y=[0.0])
        surrogate.attach_validation(side, spec, 0, oracle)
        self.assertFalse(side["passed"])
        self.assertNotIn("accuracy_passed", side)
        self.assertNotIn("stationarity", side)

    def test_solver_error_visible_with_missing_vectors(self):
        spec = surrogate.make_spec("box", 2, 8, 73)
        side = dict(status="SolverError", x=None, y=None)
        surrogate.attach_validation(side, spec, 0, np.zeros(2))
        reason = report._failure_reason(side)
        self.assertIn("SolverError", reason)
        self.assertIn("Missing", reason)

    def test_missing_dual_is_validation_failure(self):
        spec = surrogate.make_spec("box", 2, 8, 73)
        oracle = surrogate.oracle_x(spec, 0)
        side = dict(status="Solved", x=oracle.tolist())
        surrogate.attach_validation(side, spec, 0, oracle)
        self.assertFalse(side["passed"])
        self.assertEqual(side["validation_error"], "Missing dual vector")
        self.assertNotIn("kkt_error", side)
        json.dumps(side, allow_nan=False)

    def test_targeted_builds_include_smoke_drivers(self):
        self.assertEqual(
            run.surrogate_targets((8,)),
            ["surrogate_2", "surrogate_4", "surrogate_8"],
        )
        self.assertEqual(
            run.surrogate_targets((2, 4, 64)),
            ["surrogate_2", "surrogate_4", "surrogate_64"],
        )

    def test_oracle_failure_preserves_tick_and_reports_error(self):
        line = " ".join(["1", "2", "1", "0", "0", "0", "0", "0", "0"])
        output = "\n".join([line] * 8)

        def reference(*args):
            return dict(
                status="Solved",
                iterations=2,
                times=[20.0],
                batch=1,
                x=[0.0, 0.0],
                y=[0.0, 0.0, 0.0, 0.0],
            )

        def oracle(spec, k, tol, target):
            if k == 3:
                raise ValueError("oracle invalid")
            return np.zeros(2)

        with (
            patch("surrogate.subprocess.check_output", return_value=output),
            patch("surrogate.reference_tick", side_effect=reference),
            patch("surrogate.oracle_x", side_effect=oracle),
        ):
            rows = surrogate.collect("box", 2, 8, 73)

        self.assertEqual(len(rows), 8)
        failed = rows[3]
        for key in ("akreon", "reference"):
            side = failed[key]
            self.assertFalse(side["passed"])
            self.assertEqual(side["validation_error"], "oracle invalid")
            self.assertNotIn("objective", side)
            self.assertNotIn("primal", side)
        self.assertNotIn("validation_error", rows[0]["akreon"])
        json.dumps(rows, allow_nan=False)

        from report import summarize

        cell = next(cell for cell in summarize(rows) if cell["regime"] == "all")
        self.assertTrue(
            any("oracle invalid" in failure for failure in cell["failures"])
        )


if __name__ == "__main__":
    unittest.main()
