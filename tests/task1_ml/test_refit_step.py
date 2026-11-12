from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from task1_ml import core as C
from task1_ml.refit_step import (
    build_comparison_table,
    format_markdown,
    load_v3_targets,
    parse_model_approach,
    plot_comparison,
)


def synth_frame(n=100, seed=42):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-01", periods=n)
    f1 = rng.normal(size=n)
    ret = 20 * f1 + rng.normal(scale=30, size=n)
    close = np.full(n, 200.0)
    return pd.DataFrame({
        "date": days,
        "round": "afternoon",
        "close": close,
        "y_price": np.round(close * (1 + ret / 1e4)),
        "y_ret_bps": ret,
        "f1": f1,
    })


def test_walk_forward_step_changes_fit_frequency():
    """Verify that --step directly changes the number of training refits."""
    frame = synth_frame(n=100)
    # 20 evaluation days (e.g. days 50 to 69)
    eval_days = list(frame["date"].iloc[50:70])
    assert len(eval_days) == 20

    # Step 1: refits 20 times (every day)
    with patch("task1_ml.core.fit_moves", wraps=C.fit_moves) as mock_fit1:
        C.walk_forward(frame, ["f1"], eval_days, ["Ridge"], window=30, step=1)
        assert mock_fit1.call_count == 20

    # Step 5: refits 4 times (every 5 days)
    with patch("task1_ml.core.fit_moves", wraps=C.fit_moves) as mock_fit5:
        C.walk_forward(frame, ["f1"], eval_days, ["Ridge"], window=30, step=5)
        assert mock_fit5.call_count == 4

    # Step 20: refits 1 time (entire 20-day block once)
    with patch("task1_ml.core.fit_moves", wraps=C.fit_moves) as mock_fit20:
        C.walk_forward(frame, ["f1"], eval_days, ["Ridge"], window=30, step=20)
        assert mock_fit20.call_count == 1


def test_parse_model_approach():
    assert parse_model_approach("HistGB (unified)") == ("HistGB", "unified")
    assert parse_model_approach("RandomForest (separate)") == ("RandomForest", "separate")
    assert parse_model_approach("naive") == ("naive", "-")


def test_build_comparison_table_and_1se_evaluation(tmp_path):
    targets = [
        {"ticker": "ADVANC", "round": "afternoon", "model": "HistGB", "approach": "unified", "v3_use": "HistGB"},
        {"ticker": "KBANK", "round": "morning", "model": "HistGB", "approach": "unified", "v3_use": "HistGB"},
    ]

    # Mock summaries for step 1, 5, 20
    # Case 1 (ADVANC): max diff is 0.005, se_step5 is 0.015 -> NOT exceeds 1 SE
    # Case 2 (KBANK): max diff is 0.030, se_step5 is 0.008 -> EXCEEDS 1 SE
    s1 = pd.DataFrame([
        {"ticker": "ADVANC", "round": "afternoon", "approach": "unified", "model": "HistGB", "dev_ratio": 0.970, "se": 0.014},
        {"ticker": "KBANK", "round": "morning", "approach": "unified", "model": "HistGB", "dev_ratio": 0.970, "se": 0.007},
    ])
    s5 = pd.DataFrame([
        {"ticker": "ADVANC", "round": "afternoon", "approach": "unified", "model": "HistGB", "dev_ratio": 0.972, "se": 0.015},
        {"ticker": "KBANK", "round": "morning", "approach": "unified", "model": "HistGB", "dev_ratio": 0.992, "se": 0.008},
    ])
    s20 = pd.DataFrame([
        {"ticker": "ADVANC", "round": "afternoon", "approach": "unified", "model": "HistGB", "dev_ratio": 0.975, "se": 0.016},
        {"ticker": "KBANK", "round": "morning", "approach": "unified", "model": "HistGB", "dev_ratio": 1.000, "se": 0.009},
    ])

    summaries = {1: s1, 5: s5, 20: s20}
    tbl = build_comparison_table(targets, summaries)

    adv = tbl[(tbl["ticker"] == "ADVANC") & (tbl["round"] == "afternoon")].iloc[0]
    assert np.isclose(adv["max_diff"], 0.005, atol=1e-5)
    assert not adv["exceeds_1se"]
    assert "ไม่เกิน 1 SE" in adv["conclusion"]

    kb = tbl[(tbl["ticker"] == "KBANK") & (tbl["round"] == "morning")].iloc[0]
    assert np.isclose(kb["max_diff"], 0.030, atol=1e-5)
    assert kb["exceeds_1se"]
    assert "ต่างกันเกิน 1 SE" in kb["conclusion"]

    # Test markdown formatting
    md = format_markdown(tbl, {1: "v3-step1", 5: "v3", 20: "v3-step20"})
    assert "ADVANC" in md
    assert "KBANK" in md
    assert "ต่างกันเกิน 1 SE" in md

    # Test plot generation
    plot_file = tmp_path / "plot.png"
    plot_comparison(tbl, plot_file, steps=[1, 5, 20])
    assert plot_file.exists()
