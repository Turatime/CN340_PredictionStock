import unittest

import numpy as np

from run_track_b import (
    classifier_gate,
    changed_labels,
    load_folds1_4,
)


class TrackBDecisionGateTests(unittest.TestCase):
    def test_change_definition_is_exact_close_inequality(self):
        labels = changed_labels(
            np.asarray([10.0, 10.1, 10.0]),
            np.asarray([10.0, 10.0, 10.1]),
        )
        np.testing.assert_array_equal(labels, [False, True, True])

    def test_gate_requires_auc_and_better_log_loss(self):
        passes = classifier_gate([
            {"auc": 0.56, "log_loss": 0.6, "baseline_log_loss": 0.7},
            {"auc": 0.54, "log_loss": 0.6, "baseline_log_loss": 0.7},
        ])
        self.assertEqual(passes["mean_auc"], 0.55)
        self.assertTrue(passes["passed"])

        fails_auc = classifier_gate([
            {"auc": 0.54, "log_loss": 0.5, "baseline_log_loss": 0.7},
        ])
        self.assertFalse(fails_auc["passed"])
        fails_loss = classifier_gate([
            {"auc": 0.7, "log_loss": 0.7, "baseline_log_loss": 0.7},
        ])
        self.assertFalse(fails_loss["passed"])

    def test_track_b_input_is_restricted_to_outer_folds_one_to_four(self):
        arrays, manifest, folds = load_folds1_4()
        self.assertEqual([fold["fold"] for fold in folds], [1, 2, 3, 4])
        self.assertEqual(manifest["fold5_validation_samples_in_prepared_dataset"], 0)
        self.assertFalse(np.any(arrays["target_date"] >= "2026-10-21"))


if __name__ == "__main__":
    unittest.main()
