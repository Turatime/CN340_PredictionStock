import unittest

import numpy as np

from run_baselines import calculate_metrics, moving_average_3_price


class BaselineMetricTests(unittest.TestCase):
    def test_metrics_use_price_units_and_return_mase(self):
        actual = np.array([101.0, 98.0])
        predicted = np.array([100.0, 100.0])
        base = np.array([100.0, 100.0])

        metrics = calculate_metrics(actual, predicted, base, mase_scale=2.0)

        self.assertAlmostEqual(metrics["mae"], 1.5)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(2.5))
        self.assertAlmostEqual(metrics["mape"], (1 / 101 + 2 / 98) * 50)
        self.assertAlmostEqual(metrics["mase"], 0.75)
        self.assertEqual(metrics["directional_accuracy"], 0.5)

    def test_rejects_nonpositive_mase_scale(self):
        with self.assertRaises(ValueError):
            calculate_metrics(
                np.array([1.0]),
                np.array([1.0]),
                np.array([1.0]),
                mase_scale=0.0,
            )

    def test_moving_average_reconstructs_price_from_relative_features(self):
        features = np.zeros((2, 12, 4))
        features[:, -3:, 3] = [[0.01, 0.0, -0.01], [0.02, 0.03, 0.01]]
        base_close = np.array([100.0, 200.0])

        forecast = moving_average_3_price(features, base_close, close_channel=3)

        np.testing.assert_allclose(forecast, [100.0, 204.0])


if __name__ == "__main__":
    unittest.main()
