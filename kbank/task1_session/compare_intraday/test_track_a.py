import unittest

import numpy as np

from run_track_a import TRACK_A_CONFIGS, assert_fold1_4_only, pooled_ratio


class TrackAFoldFirewallTests(unittest.TestCase):
    def test_only_predeclared_six_track_a_experiments(self):
        self.assertEqual(sum(map(len, TRACK_A_CONFIGS.values())), 6)
        self.assertEqual(set(TRACK_A_CONFIGS), {"huber_regressor", "ann_huber", "cnn_huber"})

    def test_fold_manifest_rejects_fold_five(self):
        arrays = {"target_date": np.asarray(["2026-10-01", "2026-10-02"])}
        manifest = {
            "outer_folds": [{"fold": number} for number in range(1, 6)],
            "fold5_validation_samples_in_prepared_dataset": 0,
            "included_sample_count": 2,
            "included_dates": ["2026-10-01", "2026-10-02"],
        }
        with self.assertRaises(AssertionError):
            assert_fold1_4_only(arrays, manifest)

    def test_fold_manifest_rejects_cutoff_dates(self):
        arrays = {"target_date": np.asarray(["2026-10-21"])}
        manifest = {
            "outer_folds": [{"fold": number} for number in range(1, 5)],
            "fold5_validation_samples_in_prepared_dataset": 0,
            "included_sample_count": 1,
            "included_dates": ["2026-10-21"],
        }
        with self.assertRaises(AssertionError):
            assert_fold1_4_only(arrays, manifest)

    def test_pooled_rmse_ratio_uses_root_mean_squared_error(self):
        rows = [
            {
                "validation_samples": 2,
                "naive_rmse_sum": 8.0,
                "model_rmse_sum": 2.0,
            }
        ]
        self.assertAlmostEqual(pooled_ratio(rows, "rmse"), 0.5)


if __name__ == "__main__":
    unittest.main()
