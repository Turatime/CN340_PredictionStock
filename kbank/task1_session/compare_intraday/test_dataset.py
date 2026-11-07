import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_dataset import (  # noqa: E402
    Bar,
    build_track,
    fit_channel_scaler,
    make_outer_folds,
    session_slots_for_date,
    verify_dataset_track,
    verify_scaler_scope,
)


def synthetic_bars(date_text: str, missing: set[datetime] | None = None) -> list[Bar]:
    missing = missing or set()
    result = []
    line = 2
    for session in ("morning", "afternoon"):
        for index, timestamp in enumerate(session_slots_for_date(date_text, session)):
            if timestamp in missing:
                continue
            close = 200.0 + index / 10
            result.append(
                Bar(
                    timestamp,
                    (close, close + 0.1, close - 0.1, close, 1000.0 + index),
                    line,
                )
            )
            line += 1
    return result


class DatasetBuilderTests(unittest.TestCase):
    def test_windows_and_horizon_do_not_cross_session(self):
        data = build_track(synthetic_bars("2026-10-20"), 3, 1, "ohlc")
        check = verify_dataset_track(data, 3, 1, "2026-10-21")
        self.assertEqual(len(data["X"]), 56)
        self.assertTrue(check["exact_horizon_and_same_date"])
        self.assertEqual(set(data["session"].tolist()), {"morning", "afternoon"})
        for origin, target in zip(data["origin_timestamp"], data["target_timestamp"]):
            self.assertEqual(
                datetime.fromisoformat(target) - datetime.fromisoformat(origin),
                timedelta(minutes=5),
            )

    def test_missing_bar_invalidates_windows_without_filling(self):
        missing = {session_slots_for_date("2026-10-20", "morning")[10]}
        bars = synthetic_bars("2026-10-20", missing)
        data = build_track(bars, 3, 1, "ohlc")
        self.assertEqual(len(data["X"]), 52)
        self.assertNotIn(missing.pop().isoformat(), data["origin_timestamp"].tolist())

    def test_cutoff_target_is_rejected(self):
        data = build_track(synthetic_bars("2026-10-21"), 3, 1, "ohlc")
        with self.assertRaises(AssertionError):
            verify_dataset_track(data, 3, 1, "2026-10-21")

    def test_scaler_uses_only_fit_fold_windows(self):
        bars = synthetic_bars("2026-10-19") + synthetic_bars("2026-10-20")
        dataset = build_track(bars, 3, 1, "ohlc")
        fold = {
            "train_dates": ["2026-10-19"],
            "embargo_dates": [],
            "validation_dates": ["2026-10-20"],
        }
        checked = verify_scaler_scope(dataset, fold, 1, "synthetic")
        self.assertTrue(checked["fit_dates_match_training_samples"])
        self.assertTrue(checked["embargo_and_validation_excluded"])

        fit_x = np.zeros((2, 3, 1), dtype=np.float32)
        fit_x[:, :, 0] = 4
        scaler = fit_channel_scaler(fit_x, np.asarray(["2026-10-19"] * 2))
        validation = np.full((1, 3, 1), 4000, dtype=np.float32)
        self.assertEqual(float(scaler["mean"][0]), 4.0)
        self.assertEqual(scaler["fit_dates"], ["2026-10-19"])
        self.assertTrue(np.all(np.isfinite((validation - scaler["mean"]) / scaler["scale"])))

    def test_outer_folds_have_one_date_embargo_and_disjoint_validation(self):
        dates = [
            f"{year:04d}-{month:02d}-{day:02d}"
            for year in (2025, 2026)
            for month in range(1, 13)
            for day in range(1, 29)
        ][:317]
        folds = make_outer_folds(dates)
        self.assertEqual(len(folds), 5)
        validations = []
        for fold in folds:
            self.assertEqual(len(fold["embargo_dates"]), 1)
            self.assertEqual(len(fold["validation_dates"]), 20)
            self.assertNotIn(fold["embargo_dates"][0], fold["train_dates"])
            self.assertNotIn(fold["embargo_dates"][0], fold["validation_dates"])
            validations.extend(fold["validation_dates"])
        self.assertEqual(len(validations), len(set(validations)))


if __name__ == "__main__":
    unittest.main()
