import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_sealed_test_primary as sealed


class SealedTestPreparationTests(unittest.TestCase):
    def test_metrics_use_close_price_errors(self):
        metrics = sealed.close_metrics(
            np.asarray([10.0, 12.0]),
            np.asarray([11.0, 10.0]),
        )
        self.assertEqual(metrics["mae"], 1.5)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(2.5))

    def test_two_day_bootstrap_samples_five_date_indices(self):
        samples = sealed.bootstrap_date_indices(5)
        self.assertEqual(samples.shape, (sealed.BOOTSTRAP_REPLICATES, 5))
        self.assertTrue(np.all((samples >= 0) & (samples < 5)))
        self.assertTrue(np.all(samples[:, :4:2] + 1 == samples[:, 1:4:2]))
        np.testing.assert_array_equal(samples, sealed.bootstrap_date_indices(5))

    def test_paired_bootstrap_reports_model_and_reference_intervals(self):
        actual = np.tile(np.linspace(100.0, 101.0, 38), 5)
        dates = np.repeat(
            np.asarray([f"2026-10-{day:02d}" for day in (21, 22, 26, 27, 28)]),
            38,
        )
        predictions = {
            "naive_close": actual + 0.25,
            "moving_average_3": actual + 0.5,
            "ridge": actual + 0.2,
            "ann": actual + 0.1,
            "cnn": actual + 0.15,
        }
        metrics, intervals = sealed.score_and_bootstrap(predictions, actual, dates)
        self.assertEqual(len(metrics), 5)
        self.assertEqual(len(intervals), 22)
        contrasts = [
            row for row in intervals
            if row["comparison"] == "paired_model_minus_reference"
        ]
        self.assertEqual(len(contrasts), 12)
        self.assertTrue(all(row["ci95_low"] <= row["ci95_high"] for row in intervals))

    def test_runner_requires_explicit_test_authorization_before_data_access(self):
        with patch("sys.argv", ["run_sealed_test_primary.py"]):
            output = io.StringIO()
            with contextlib.redirect_stderr(output):
                with self.assertRaises(SystemExit) as raised:
                    sealed.main()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("No test access performed", output.getvalue())

    def test_failed_attempt_without_predictions_can_be_retried_and_is_recorded(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            state, attempt = sealed.prepare_attempt_state(
                output, None, "a" * 40, "2026-11-05T10:00:00+07:00"
            )
            self.assertEqual(attempt, 1)
            state["status"] = "failed_before_results"
            state["attempts"].append({
                "event": "failed_before_results",
                "attempt": 1,
                "timestamp": "2026-11-05T10:01:00+07:00",
                "error_type": "RuntimeError",
            })

            retried, retry_number = sealed.prepare_attempt_state(
                output, state, "a" * 40, "2026-11-05T10:02:00+07:00"
            )
            self.assertEqual(retry_number, 2)
            self.assertEqual(retried["status"], "running")
            self.assertTrue(any(
                event["event"] == "failed_before_results"
                for event in retried["attempts"]
            ))
            self.assertEqual(
                retried["attempts"][-1]["event"],
                "attempt_started",
            )

    def test_partial_or_completed_attempt_cannot_be_retried(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for status in ("partial_results_present", "completed"):
                state = {
                    "status": status,
                    "attempts": [{"event": "attempt_started", "attempt": 1}],
                    "prediction_files_written": [],
                    "test_data_accessed": True,
                }
                with self.assertRaises(RuntimeError):
                    sealed.prepare_attempt_state(
                        output, state, "a" * 40, "2026-11-05T10:02:00+07:00"
                    )

    def test_model_prediction_is_checkpointed_to_distinct_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = sealed.write_model_prediction_file(
                Path(temporary),
                "ridge",
                np.asarray(["2026-10-21"]),
                np.asarray(["2026-10-21T10:00:00+07:00"]),
                np.asarray([100.0]),
                np.asarray([101.0]),
                np.asarray([100.5]),
            )
            self.assertEqual(path.name, "predictions_ridge.csv")
            self.assertTrue(path.is_file())
            with path.open(encoding="utf-8", newline="") as stream:
                row = next(__import__("csv").DictReader(stream))
            self.assertEqual(float(row["predicted_close"]), 100.5)


if __name__ == "__main__":
    unittest.main()
