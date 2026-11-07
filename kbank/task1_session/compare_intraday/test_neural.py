import unittest

import numpy as np
import torch

from run_neural import (
    NEURAL_CONFIGS,
    fit_feature_scaler,
    make_model,
    model_input,
    normalize_partitions,
)


class NeuralProtocolTests(unittest.TestCase):
    def test_six_configs_per_neural_family(self):
        self.assertEqual(set(NEURAL_CONFIGS), {"ann", "cnn"})
        self.assertTrue(all(len(configs) == 6 for configs in NEURAL_CONFIGS.values()))

    def test_scaler_uses_only_training_samples(self):
        train = np.ones((3, 12, 4), dtype=np.float32)
        validation = np.full((2, 12, 4), 1000, dtype=np.float32)
        mean, scale = fit_feature_scaler(train)
        self.assertEqual(mean.tolist(), [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(scale.tolist(), [1.0, 1.0, 1.0, 1.0])
        x_train, _, x_validation, _, _ = normalize_partitions(
            train, np.array([0.0, 0.1, -0.1]), validation
        )
        self.assertTrue(torch.equal(x_train, torch.zeros_like(x_train)))
        self.assertTrue(torch.all(x_validation > 900))

    def test_models_respect_parameter_cap_and_cnn_layout(self):
        for family in ("ann", "cnn"):
            model = make_model(family, NEURAL_CONFIGS[family][0], 12, 4)
            self.assertLessEqual(sum(parameter.numel() for parameter in model.parameters()), 5000)
        values = torch.zeros((2, 12, 4))
        self.assertEqual(model_input("cnn", values).shape, (2, 4, 12))


if __name__ == "__main__":
    unittest.main()
