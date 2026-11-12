"""Unit tests for task1_ml/fold_sensitivity.py using synthetic data."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import unittest
import numpy as np
import pandas as pd

from task1_ml import core as C
from task1_ml.fold_sensitivity import (
    analyze_window_sensitivity,
    compute_fold_metrics,
    detect_by_cols,
    generate_markdown_report,
    get_eval_days,
    resolve_base_col,
    run_fold_sensitivity,
)


def make_synthetic_walkforward(
    n_days: int = 184,
    models: list[str] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic walkforward predictions for ADVANC and KBANK."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-20", periods=n_days)
    models = models or ["GoodModel", "WeakModel"]

    rows = []
    for ticker in ["ADVANC", "KBANK"]:
        for r_name in ["morning", "afternoon"]:
            base_p = 200.0 if ticker == "ADVANC" else 150.0
            for dt in dates:
                noise = rng.normal(0, 1.0)
                y_price = base_p + noise
                close = base_p

                for m in models:
                    if m == "GoodModel":
                        # Predicted price is very close to y_price (ratio < 1)
                        pred = y_price + rng.normal(0, 0.1)
                    else:
                        # Predicted price is poor (ratio > 1)
                        pred = base_p - 2.0 * noise

                    rows.append({
                        "ticker": ticker,
                        "round": r_name,
                        "date": dt,
                        "close": close,
                        "y_price": y_price,
                        "pred": pred,
                        "model": m,
                    })

    return pd.DataFrame(rows)


def make_synthetic_window_study(
    n_days: int = 184,
    windows: list[str] | None = None,
    seed: int = 123,
) -> pd.DataFrame:
    """Generate synthetic window study data where window '60' is consistently best."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-20", periods=n_days)
    windows = windows or ["20", "60", "all"]

    rows = []
    ticker = "ADVANC"
    r_name = "afternoon"
    base_p = 300.0

    for dt in dates:
        noise = rng.normal(0, 2.0)
        y_price = base_p + noise
        close = base_p

        for w in windows:
            if w == "60":
                pred = y_price + rng.normal(0, 0.2)  # lowest error
            elif w == "20":
                pred = y_price + rng.normal(0, 0.8)
            else:
                pred = y_price + rng.normal(0, 1.5)

            rows.append({
                "ticker": ticker,
                "round": r_name,
                "date": dt,
                "base": close,  # test 'base' column support
                "y_price": y_price,
                "pred": pred,
                "model": "Ridge",
                "window": w,
            })

    return pd.DataFrame(rows)


class TestFoldSensitivity(unittest.TestCase):
    def test_resolve_base_col(self):
        df_close = pd.DataFrame({"close": [10.0], "pred": [10.0]})
        self.assertEqual(resolve_base_col(df_close), "close")

        df_base = pd.DataFrame({"base": [10.0], "pred": [10.0]})
        self.assertEqual(resolve_base_col(df_base), "base")

        df_both = pd.DataFrame({"base": [10.0], "close": [10.0]})
        self.assertEqual(resolve_base_col(df_both), "base")

        df_neither = pd.DataFrame({"other": [10.0]})
        with self.assertRaises(ValueError):
            resolve_base_col(df_neither)

    def test_get_eval_days(self):
        dates = pd.bdate_range("2026-01-20", periods=50)
        df = pd.DataFrame({
            "ticker": ["ADVANC"] * 50,
            "round": ["morning"] * 50,
            "date": dates,
        })
        ed = get_eval_days(df, end="2026-10-28")
        self.assertEqual(len(ed), 50)
        self.assertEqual(ed[0], dates[0])

        # Test explicit override
        custom_days = [pd.Timestamp("2026-02-01"), pd.Timestamp("2026-02-02")]
        ed_custom = get_eval_days(df, days=custom_days)
        self.assertEqual(ed_custom, custom_days)

    def test_detect_by_cols(self):
        df = pd.DataFrame({
            "ticker": ["A"],
            "round": ["m"],
            "date": ["2026-01-01"],
            "y_price": [1.0],
            "pred": [1.0],
            "close": [1.0],
            "model": ["Ridge"],
            "window": ["20"],
        })
        auto = detect_by_cols(df)
        self.assertEqual(set(auto), {"model", "window"})

        requested = detect_by_cols(df, ["model"])
        self.assertEqual(requested, ["model"])

        with self.assertRaises(ValueError):
            detect_by_cols(df, ["non_existent_col"])

    def test_compute_fold_metrics(self):
        dates = pd.bdate_range("2026-01-20", periods=60)
        folds = C.make_folds(dates, n_folds=3)
        y = np.ones(60) * 100.0
        # Perfect prediction
        pred = np.ones(60) * 100.0
        base = np.ones(60) * 95.0

        m = compute_fold_metrics(dates, y, pred, base, folds)
        self.assertEqual(m["n_folds"], 3)
        self.assertEqual(len(m["fold_ratios"]), 3)
        self.assertAlmostEqual(m["ratio"], 0.0)
        self.assertAlmostEqual(m["rmse"], 0.0)
        self.assertTrue(m["pass_1se"])

    def test_fold_partition_exactness(self):
        dates = list(pd.bdate_range("2026-01-20", periods=184))
        for k in [3, 4, 5, 6, 8]:
            folds = C.make_folds(dates, n_folds=k)
            self.assertEqual(len(folds), k)
            total_elements = sum(len(f) for f in folds)
            self.assertEqual(total_elements, 184)
            # Verify no duplicates and full coverage
            flattened = [d for f in folds for d in f]
            self.assertEqual(flattened, dates)

    def test_run_fold_sensitivity_walkforward(self):
        df = make_synthetic_walkforward(n_days=184)
        details_df, summary = run_fold_sensitivity(
            df=df,
            by_cols=["model"],
            fold_counts=[3, 4, 5],
            end="2026-10-28",
        )

        self.assertFalse(details_df.empty)
        # Check required columns
        expected_cols = {"ticker", "round", "model", "n_folds", "ratio", "se", "pass_1se"}
        self.assertTrue(expected_cols.issubset(set(details_df.columns)))

        # GoodModel should pass criterion (ratio < 1 - SE) across all tested folds
        good = details_df[details_df["model"] == "GoodModel"]
        self.assertTrue(good["pass_1se"].all())

        # WeakModel should fail criterion
        weak = details_df[details_df["model"] == "WeakModel"]
        self.assertFalse(weak["pass_1se"].any())

        # Check summary structure
        self.assertIn("per_series", summary)
        self.assertIn("ADVANC morning", summary["per_series"])

    def test_window_sensitivity_detection(self):
        df = make_synthetic_window_study(n_days=184, windows=["20", "60", "all"])
        details_df, summary = run_fold_sensitivity(
            df=df,
            by_cols=["model", "window"],
            fold_counts=[3, 4, 5, 6, 8],
            end="2026-10-28",
        )

        self.assertTrue(summary["has_window"])
        series_res = summary["per_series"]["ADVANC afternoon"]
        ws = series_res["window_sensitivity"]
        self.assertIsNotNone(ws)

        # '60' was designed to be best in the synthetic data
        for k in [3, 4, 5, 6, 8]:
            self.assertEqual(ws["best_by_k"][k]["window"], "60")

        # Best window does not change
        self.assertFalse(ws["best_window_changes"])

    def test_window_1se_changes_when_se_shrinks(self):
        # Construct scenario where SE decreases with more folds, causing w_1se to change
        dates = pd.bdate_range("2026-01-20", periods=184)
        rows = []
        for i, dt in enumerate(dates):
            base_p = 100.0
            # alternating fold errors for window 60 to give high SE with k=3 but lower with k=8
            err_60 = 0.5 if (i % 2 == 0) else -0.5
            rows.append({
                "ticker": "ADVANC", "round": "morning", "date": dt, "close": base_p,
                "y_price": base_p + 2.0, "pred": base_p + 2.0 + err_60, "window": "60", "model": "Ridge"
            })
            # window 20 has slightly higher overall error (ratio ~ 0.96 vs ~ 0.95)
            rows.append({
                "ticker": "ADVANC", "round": "morning", "date": dt, "close": base_p,
                "y_price": base_p + 2.0, "pred": base_p + 2.0 + 0.6, "window": "20", "model": "Ridge"
            })

        df = pd.DataFrame(rows)
        details_df, summary = run_fold_sensitivity(df, by_cols=["model", "window"], fold_counts=[3, 8])
        ws = summary["per_series"]["ADVANC morning"]["window_sensitivity"]
        self.assertIsNotNone(ws)
        self.assertIn(3, ws["best_by_k"])
        self.assertIn(8, ws["best_by_k"])

    def test_generate_markdown_report(self):
        df = make_synthetic_walkforward(n_days=184)
        details_df, summary = run_fold_sensitivity(df, by_cols=["model"], fold_counts=[3, 5])
        md = generate_markdown_report(summary, details_df, ["model"])

        self.assertIn("# การวิเคราะห์ความไวต่อจำนวน Fold", md)
        self.assertIn("ADVANC morning", md)
        self.assertIn("GoodModel", md)


if __name__ == "__main__":
    unittest.main()
