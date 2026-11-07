import unittest

from dryrun_frozen_fold5 import compare_metric


class DryRunToleranceTests(unittest.TestCase):
    def test_deterministic_metric_uses_relative_tolerance(self):
        stored = {"mae": 0.459486898597397}
        close_value = stored["mae"] + 1.0e-8
        comparison = compare_metric("ridge", "mae", close_value, stored)
        self.assertEqual(comparison["comparison_rule"], "relative_1e-6")
        self.assertTrue(comparison["passed"])
        self.assertLessEqual(comparison["relative_difference"], 1e-6)

    def test_deterministic_metric_rejects_difference_above_relative_tolerance(self):
        stored = {"rmse": 0.5512901474100206}
        comparison = compare_metric("ridge", "rmse", stored["rmse"] * (1 + 1.1e-6), stored)
        self.assertFalse(comparison["passed"])

    def test_neural_metric_retains_seed_standard_deviation_bound(self):
        stored = {"mae": 0.461334777, "seed_mae_std": 0.0007239}
        comparison = compare_metric("ann", "mae", stored["mae"] + 0.0005, stored)
        self.assertEqual(comparison["comparison_rule"], "stored_seed_std")
        self.assertTrue(comparison["passed"])

    def test_neural_metric_rejects_difference_outside_seed_range(self):
        stored = {"rmse": 0.5509629, "seed_rmse_std": 0.0021481}
        comparison = compare_metric("cnn", "rmse", stored["rmse"] + 0.003, stored)
        self.assertFalse(comparison["passed"])


if __name__ == "__main__":
    unittest.main()
