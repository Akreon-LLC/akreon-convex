# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Check attribution boundaries independently of native driver builds."""

import unittest
import numpy as np
from study import model, timers
from problems import validate


class StudyTests(unittest.TestCase):
    def test_exclusive_iteration_time(self):
        values = timers(
            [
                "setup : 1.5ms",
                "  presolve : 20ns",
                "  default start : 2µs",
                "IP iteration : 1µs",
                "scale cones : 100ns",
                "kkt update : 250ns",
                "kkt solve : 500ns",
                "post-process : 1ns",
            ]
        )
        self.assertEqual(values["other iteration"], 150)
        self.assertEqual(sum(values.values()), 1503001)

    def test_equality_multiplier_is_free_but_primal_is_constrained(self):
        case = dict(
            name="Paired LP",
            q=[-1, 1],
            A=[[-1, 0], [0, -1], [1, 0], [0, 1]],
            b=[0, 0, 1, 1],
            cones=[["nonnegative", 4]],
            E=[[1, 1]],
            d=[1],
            nu=[-1],
            result=dict(x=[1, 0], y=[0, 0, 2, 0], status="Solved"),
        )
        problem, result = model(case)
        validate(case, problem, result, 2, 1e-6)
        self.assertTrue(result["passed"])
        problem["b"][-1] = 0
        validate(case, problem, result, 2, 1e-6)
        self.assertGreater(result["primal"], 0)

    def test_pair_qp_optimum(self):
        from problems import original

        case = dict(name="Paired QP", q=[0, 0], linear=[-1, 1], diagonal=[4, 4], d=[1])
        self.assertEqual(original(case, np.array([0.75, 0.25]), 2), (0, 0))
