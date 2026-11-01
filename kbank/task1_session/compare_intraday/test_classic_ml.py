import unittest

from run_classic_ml import CONFIGS, make_inner_folds, seed_list


class ClassicMLProtocolTests(unittest.TestCase):
    def test_six_frozen_configurations_per_model(self):
        self.assertEqual(set(CONFIGS), {"ridge", "lasso", "random_forest", "xgboost", "rbf_svr"})
        self.assertTrue(all(len(configs) == 6 for configs in CONFIGS.values()))

    def test_inner_folds_expand_with_one_date_embargo(self):
        dates = [f"2026-01-{day:02d}" for day in range(1, 101)]
        folds = make_inner_folds(dates)
        self.assertEqual(len(folds), 3)
        self.assertEqual([len(fold["validation_dates"]) for fold in folds], [20, 20, 20])
        self.assertEqual([len(fold["embargo_dates"]) for fold in folds], [1, 1, 1])
        for fold in folds:
            self.assertEqual(fold["train_dates"][-1], dates[dates.index(fold["embargo_dates"][0]) - 1])
            self.assertGreater(fold["validation_dates"][0], fold["embargo_dates"][0])

    def test_seed_repeats_only_for_stochastic_classifiers(self):
        self.assertEqual(seed_list("random_forest"), (0, 1, 2, 3, 4))
        self.assertEqual(seed_list("xgboost"), (0, 1, 2, 3, 4))
        self.assertEqual(seed_list("rbf_svr"), (0,))
        self.assertEqual(seed_list("ridge"), (0,))


if __name__ == "__main__":
    unittest.main()
