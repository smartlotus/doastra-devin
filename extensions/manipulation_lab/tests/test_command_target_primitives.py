"""Guard rails for the C3 command-target primitive helpers (read-only analysis utilities)."""
import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from c3_command_target_primitives import (  # noqa: E402
    cv_report, dataset_dir, gray16, ridge_fit, ridge_predict, r2_score)


class PrimitiveHelperTests(unittest.TestCase):
    def test_gray16_is_static_geometry_only_and_bounded(self):
        frame = np.full((128, 128, 3), 255, dtype=np.uint8)
        dark = np.zeros((128, 128, 3), dtype=np.uint8)
        bright, black = gray16(frame), gray16(dark)
        self.assertEqual(bright.shape, (256,))
        self.assertTrue(np.all((bright >= 0) & (bright <= 1)))
        np.testing.assert_allclose(bright[0], 1.0)
        np.testing.assert_allclose(black[0], 0.0)

    def test_ridge_recovers_a_known_linear_map_without_reference_leakage(self):
        rng = np.random.default_rng(82001)
        weights = np.array([2.0, -1.0, .5])
        X = rng.normal(size=(200, 3))
        y = X @ weights + 3.0
        fitted, mean, std = ridge_fit(X[:150], y[:150])
        prediction = ridge_predict(X[150:], fitted, mean, std)
        # alpha=1.0 shrinkage is part of the frozen protocol, so allow a small bias.
        self.assertLess(float(np.abs(prediction - y[150:]).max()), .1)
        recovered = fitted[:-1] / std          # undo standardisation: y = w . (x-mean)/std + b
        np.testing.assert_allclose(recovered, weights, atol=.05)
        self.assertLess(abs(float(fitted[-1]) - 3.0), .1)   # intercept absorbs the shrinkage

    def test_cv_report_is_at_least_as_good_as_the_constant_baseline_on_a_real_signal(self):
        rng = np.random.default_rng(82002)
        X = rng.normal(size=(60, 2))
        y = X[:, 0] * 3.0 + rng.normal(scale=.01, size=60)
        report = cv_report(X, y)
        self.assertGreater(report["cv_r2"], .99)
        self.assertLess(report["cv_mae_mm"], .15)
        self.assertEqual(report["cv_folds"], 5)

    def test_cv_report_penalises_a_target_with_no_usable_signal(self):
        rng = np.random.default_rng(82003)
        report = cv_report(rng.normal(size=(40, 2)), rng.normal(size=40))
        self.assertLessEqual(report["cv_r2"], 0.05)

    def test_r2_score_handles_a_constant_target(self):
        self.assertEqual(r2_score(np.ones(4), np.ones(4) * 2), 0.0)

    def test_dataset_dir_accepts_a_bare_dataset_name(self):
        directory = dataset_dir("cube_place_cohort_a")
        self.assertTrue((directory / "bundle.json").is_file())
        self.assertEqual(directory.name, "cube_place_cohort_a")
