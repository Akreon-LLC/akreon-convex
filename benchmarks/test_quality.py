# Copyright © 2026 Akreon LLC
# SPDX-License-Identifier: Apache-2.0

"""Tests for the independent primal-dual dashboard."""

import unittest

import numpy as np

import quality
import surrogate


class QualityTests(unittest.TestCase):
    def test_products_cannot_cancel(self):
        spec = surrogate.make_spec("box", 2, 8, 73)
        side = dict(x=[0, 0], y=[2, -2, 0, 0])
        metrics = quality.residuals(spec, 1, side)
        self.assertEqual(metrics[-2:], [1, 2])
        self.assertEqual(metrics[1], 1)

    def test_unusable_vectors(self):
        spec = surrogate.make_spec("box", 2, 8, 73)
        for y in (None, [0], [0, 0, 0, np.nan]):
            self.assertIsNone(quality.residuals(spec, 1, dict(x=[0, 0], y=y)))

    def test_profile_keeps_failed_iterates_and_excludes_prime(self):
        failed = dict(x=[0, 0], y=[0, 0, 0, 0], status="Failed", times=[1000])
        missing = dict(failed, y=None, status="Solved", times=[3000])
        rows = [
            dict(mode="parametric", name=surrogate.DISPLAY["box"], size=2,
                 seed=73, tick=k, akreon=a, reference=missing)
            for k, a in enumerate((missing, dict(failed, objective=0.5), missing))
        ]
        profiles = quality.profiles(rows, 8)
        self.assertEqual(len(profiles["cells"]), 4)
        for cell in profiles["cells"]:
            a, b = cell["sides"]
            self.assertEqual((a["valid"], a["solved"], a["total"]), (1, 1, 2))
            self.assertEqual(a["median_us"], 2)
            self.assertEqual(a["metrics"]["mean"]["counts"], [1] * 8)
            objective = a["metrics"]["objective"]
            self.assertEqual(objective["count"], 1)
            self.assertEqual(objective["quantiles"], [0.5] * 4)
            self.assertEqual(b["metrics"], {})
            self.assertEqual(b["solved"], 2)
