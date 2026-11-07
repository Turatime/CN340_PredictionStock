import unittest

import numpy as np

from run_track_a import (
    TRACK_A_CONFIGS,
    assert_fold1_4_only,
    pooled_ratio,
    trial_log_row,
)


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

    def test_completed_and_failed_trials_have_log_rows(self):
        complete = {
            "folds": [{
                "fold": 1,
                "rmse": 0.4,
                "mae": 0.3,
                "mase": 1.2,
                "rmse_ratio_to_naive": 0.8,
                "mae_ratio_to_naive": 1.1,
                "mase_ratio_to_naive": 1.1,
            }],
            "inner_cv_mean_rmse": 0.5,
            "pooled_rmse_ratio_to_naive": 0.8,
            "pooled_mae_ratio_to_naive": 1.1,
            "rmse_wins": 1,
            "full_pass": False,
            "partial_improvement": False,
            "code_commit_hash": "abc123",
        }
        row = trial_log_row("A0101", "huber_regressor", {}, "abc123", "2026-11-05T22:00:00+07:00", complete)
        self.assertEqual(row["rmse_by_fold"], '{"1": 0.4}')
        self.assertEqual(row["code_commit_hash"], "abc123")
        failed = trial_log_row("A0102", "huber_regressor", {}, "abc123", "2026-11-05T22:00:00+07:00", failure="fit error")
        self.assertEqual(failed["folds_used"], "[]")
        self.assertIn("FAILED", failed["notes"])


if __name__ == "__main__":
    unittest.main()
