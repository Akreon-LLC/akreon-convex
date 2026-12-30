# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Trajectory model and reporting invariants."""

import unittest
from pathlib import Path

import numpy as np

from trajectory import (
    CASES,
    check,
    driver_sizes,
    inputs,
    lift,
    replay_matches,
    stream,
    summarize,
    verify_smoke,
)


class TrajectoryTests(unittest.TestCase):
    def test_lift_and_feasibility(self):
        for n in (4, 64):
            for name in CASES:
                P, A, ticks = stream(name, n, 8)
                B, updated = lift(P, A, ticks, n)
                m = 2 * n + int(name == "cbf")
                self.assertEqual(B.shape, (m + n + 2, n + 1))
                for (q, b, row), (c, g, barrier) in zip(ticks, updated, strict=True):
                    self.assertTrue(np.all(b[:m] > 0))
                    np.testing.assert_array_equal(row, barrier)
                    if name == "robust":
                        np.testing.assert_array_equal(A, B)
                        continue
                    x = np.linspace(-0.5, 0.5, n)
                    t = 0.5 * x @ P @ x
                    z = np.r_[x, t]
                    slack = g - B @ z
                    np.testing.assert_allclose(slack[:m], b - A @ x)
                    self.assertAlmostEqual(slack[m], np.linalg.norm(slack[m + 1 :]))
                    self.assertAlmostEqual(c @ z, t + q @ x)

    def test_known_solution_and_bad_multiplier(self):
        P, A, ticks = stream("allocation", 8, 8)
        q, b, _ = ticks[-1]
        x = np.clip(-q / P.diagonal(), -b[8:], b[:8])
        y = np.maximum(A @ (-P @ x - q), 0)
        self.assertLess(max(check(P, A, q, b, 16, x, y)), 1e-12)
        self.assertGreater(max(check(P, A, q, b, 16, x, -y)), 1e-6)

    def test_targeted_build_includes_smoke_drivers(self):
        self.assertEqual(driver_sizes((6,)), (2, 4, 6))
        self.assertEqual(driver_sizes((2, 4, 64)), (2, 4, 64))

    def test_ranked_models_share_lift_and_native_is_separate(self):
        specs = list(inputs("allocation", 4, 8, Path("out/trajectory")))
        conic = [s for s in specs if s["family"] == "conic"]
        self.assertEqual([s["solver"] for s in conic], ["Clarabel", "Akreon"])
        np.testing.assert_array_equal(conic[0]["P"], conic[1]["P"])
        np.testing.assert_array_equal(conic[0]["A"], conic[1]["A"])
        for left, right in zip(conic[0]["ticks"], conic[1]["ticks"], strict=True):
            for a, b in zip(left, right, strict=True):
                np.testing.assert_array_equal(a, b)
        native = [s for s in specs if s["family"] == "native"]
        self.assertEqual([s["solver"] for s in native], ["Clarabel"])
        robust = list(inputs("robust", 4, 8, Path("out/trajectory")))
        self.assertEqual({s["family"] for s in robust}, {"conic"})

    def test_replay_requires_identical_iterates(self):
        timing = np.array([[10, 2, 1, 0, 0, 0, 3.0, 4.0]])
        replay = timing.copy()
        replay[0, 0] = 99
        replay[0, 4:6] = [7, 8]
        self.assertTrue(replay_matches(timing, replay))
        divergent = replay.copy()
        divergent[0, 6] += 1
        self.assertFalse(replay_matches(timing, divergent))
        divergent = replay.copy()
        divergent[0, 7] -= 1
        self.assertFalse(replay_matches(timing, divergent))

    def test_unusable_smoke(self):
        for passed, warm in ((0, 1), (1, 0)):
            with self.assertRaises(ValueError):
                verify_smoke(
                    [dict(regime="all", mode="shift", passed=passed, warm=warm)]
                )
        with self.assertRaises(ValueError):
            verify_smoke(
                [dict(regime="all", mode="warm", passed=1, warm=1, ticks=2)]
            )
        verify_smoke(
            [dict(regime="all", mode="warm", passed=2, warm=2, ticks=2)]
        )

    def test_failures_and_retries_stay_in_tail(self):
        rows = [
            dict(
                case="mpc",
                n=2,
                horizon=2,
                variables=3,
                rows=8,
                solver="Akreon",
                mode="warm",
                regime=regime,
                tick=k,
                us=100 if k == 2 else 1,
                iterations=10,
                allocations=0,
                bytes=0,
                passed=int(k != 2),
                warm=int(k > 0),
                retry=int(k == 2),
            )
            for k, regime in enumerate(
                ("stationary", "stationary", "smooth", "jump", "switch")
            )
        ]
        total = next(summarize(rows))
        self.assertEqual(
            (total["ticks"], total["passed"], total["retry"], total["us_max"]),
            (4, 3, 1, 100),
        )
