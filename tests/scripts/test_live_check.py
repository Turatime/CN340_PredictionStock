from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest

from scripts.live_check import (
    binomial_pvalue,
    build_sessions,
    evaluate_task1,
    evaluate_task2,
    generate_markdown,
    wilson_ci,
)


def test_wilson_ci():
    low, high = wilson_ci(10, 16, confidence=0.95)
    assert 0.38 < low < 0.40
    assert 0.81 < high < 0.83

    # Boundary cases
    l0, h0 = wilson_ci(0, 10, confidence=0.95)
    assert l0 == 0.0 and h0 > 0.0

    l1, h1 = wilson_ci(10, 10, confidence=0.95)
    assert l1 < 1.0 and h1 == 1.0


def test_binomial_pvalue():
    # 5/10 is exactly 50% chance
    assert np.isclose(binomial_pvalue(5, 10, p0=0.5), 1.0)

    # 10/10 has p = 2 * (0.5)^10 = 0.001953
    p10 = binomial_pvalue(10, 10, p0=0.5)
    assert np.isclose(p10, 2 * (0.5 ** 10), atol=1e-5)


def test_build_sessions():
    csv_data = (
        "datetime,open,high,low,close,volume\n"
        "2026-11-04 03:00:00+00:00,340.0,341.0,339.0,340.5,1000\n"   # 10:00 BKK (morning)
        "2026-11-04 05:25:00+00:00,340.5,342.0,340.0,338.0,2000\n"   # 12:25 BKK (morning close)
        "2026-11-04 07:00:00+00:00,338.0,339.0,337.0,337.5,1500\n"   # 14:00 BKK (afternoon open)
        "2026-11-04 09:35:00+00:00,337.5,339.0,336.0,339.0,5000\n"   # 16:35 BKK (afternoon close)
    )
    s = build_sessions("ADVANC", csv_data)
    d = pd.Timestamp("2026-11-04")
    assert d in s.index
    assert s.loc[d, "m_open"] == 340.0
    assert s.loc[d, "m_close"] == 338.0
    assert s.loc[d, "a_open"] == 338.0
    assert s.loc[d, "close"] == 339.0


def test_evaluate_task1():
    # Mock sessions
    dates = [pd.Timestamp("2026-11-04"), pd.Timestamp("2026-11-05")]
    sessions = {
        "ADVANC": pd.DataFrame({
            "m_close": [338.0, 340.0],
            "close": [339.0, 342.0],
        }, index=dates),
        "KBANK": pd.DataFrame({
            "m_close": [240.0, 242.0],
            "close": [241.0, 244.0],
        }, index=dates),
    }

    pred_advanc = (
        "target_date,round,made_at,base,price,method,note\n"
        "2026-11-04,morning,2026-11-04 09:16:00+07:00,340.0,339.0,ml,replay: late\n"
        "2026-11-05,morning,2026-11-05 09:16:00+07:00,338.0,340.0,ml,normal\n"
    )
    pred_kbank = (
        "target_date,round,made_at,base,price,method,note\n"
        "2026-11-04,morning,2026-11-04 09:16:00+07:00,242.0,240.0,naive,normal\n"
        "2026-11-05,morning,2026-11-05 09:16:00+07:00,240.0,240.0,naive,replay: late\n"
    )

    def mock_fetch(path: str) -> str:
        if "advanc" in path:
            return pred_advanc
        return pred_kbank

    summary, details = evaluate_task1(sessions, mock_fetch)
    assert not summary.empty
    adv_m = summary[(summary["ticker"] == "ADVANC") & (summary["round"] == "morning")].iloc[0]
    assert adv_m["n_days"] == 2
    assert adv_m["on_time_count"] == 1
    assert adv_m["total_count"] == 2
    # Errors: day1 price=339, act=338 (err=1); day2 price=340, act=340 (err=0) -> RMSE = sqrt(0.5)
    assert np.isclose(adv_m["rmse_model"], np.sqrt(0.5))


def test_evaluate_task2():
    # Mock sessions
    day1 = pd.Timestamp("2026-11-09")
    day2 = pd.Timestamp("2026-11-10")
    sessions = {
        "KBANK": pd.DataFrame({
            "m_open": [240.0, 242.0],
            "m_close": [242.0, 241.0],   # day1: up=1, day2: up=0
            "a_open": [242.0, 241.0],
            "close": [243.0, 240.0],
        }, index=[day1, day2]),
    }

    file1 = "kbank_intraday/results/blind_test/KBANK_2026-11-09_morning.json"
    content1 = json.dumps({
        "ticker": "KBANK",
        "date": "2026-11-09",
        "session": "morning",
        "created_utc": "2026-11-09T02:20:00Z",  # 09:20 BKK <= 09:30 -> on_time=True
        "models": {
            "logreg": {"pred_up": 1},
            "ann": {"pred_up": 1},
            "cnn": {"pred_up": 1},
            "always_not_up": {"pred_up": 0},
        }
    })

    file2 = "kbank_intraday/results/blind_test/KBANK_2026-11-10_morning.json"
    content2 = json.dumps({
        "ticker": "KBANK",
        "date": "2026-11-10",
        "session": "morning",
        "created_utc": "2026-11-10T08:35:00Z",  # 15:35 BKK > 09:30 -> on_time=False
        "models": {
            "logreg": {"pred_up": 0},
            "ann": {"pred_up": 0},
            "cnn": {"pred_up": 1},
            "always_not_up": {"pred_up": 0},
        }
    })

    def mock_fetch(path: str) -> str:
        if "2026-11-09" in path:
            return content1
        return content2

    df_all, df_metrics, df_breakdown = evaluate_task2(sessions, [file1, file2], mock_fetch)
    assert len(df_all) == 2
    assert bool(df_all.loc[0, "on_time"]) is True
    assert bool(df_all.loc[1, "on_time"]) is False

    # Day 1: up=1 (logreg: 1 correct, ann: 1 correct, cnn: 1 correct, always_not_up: 0 correct)
    # Day 2: up=0 (logreg: 0 correct, ann: 0 correct, cnn: 1 incorrect, always_not_up: 0 correct)
    # Total correct: logreg=2/2 (100%), ann=2/2 (100%), cnn=1/2 (50%), always_not_up=1/2 (50%)
    lr_metric = df_metrics[(df_metrics["period"] == "Blind Test (9-13 Nov)") & (df_metrics["model"] == "logreg")].iloc[0]
    assert lr_metric["correct"] == 2
    assert lr_metric["accuracy"] == 1.0


def test_generate_markdown():
    # Verify markdown generation does not crash and includes essential section headers
    t1_sum = pd.DataFrame([{
        "ticker": "ADVANC", "round": "morning", "n_days": 7, "date_min": "2026-11-04",
        "date_max": "2026-11-12", "rmse_model": 3.4, "rmse_naive": 3.3, "ratio": 1.03,
        "methods": "ml", "on_time_count": 1, "total_count": 7, "on_time_pct": 14.3
    }])
    t1_det = {"ADVANC": pd.DataFrame([{
        "target_date": pd.Timestamp("2026-11-04"), "round": "morning",
        "made_at": pd.Timestamp("2026-11-04 09:16:00"), "base": 340.0, "price": 340.0,
        "actual": 335.0, "method": "ml", "on_time": False
    }])}
    t2_det = pd.DataFrame([{
        "ticker": "KBANK", "date": "2026-11-09", "session": "morning",
        "actual_up": 1, "created_bkk": "11-09 09:20", "on_time": True,
        "logreg": 1, "ann": 1, "cnn": 1, "always_not_up": 0
    }])
    t2_met = pd.DataFrame([{
        "period": "Blind Test (9-13 Nov)", "model": "ann", "n": 16, "correct": 10,
        "accuracy": 0.625, "ci_95_low": 0.386, "ci_95_high": 0.815,
        "p_value_50": 0.4545, "actual_up": 6, "on_time_count": 2
    }])
    t2_brk = pd.DataFrame([{
        "ticker": "KBANK", "session": "morning", "n": 4, "actual_up": 1,
        "logreg_acc": 0.25, "logreg_corr": "1/4", "ann_acc": 0.25, "ann_corr": "1/4",
        "cnn_acc": 0.25, "cnn_corr": "1/4", "always_not_up_acc": 0.75, "always_not_up_corr": "3/4"
    }])
    gh_df = pd.DataFrame([{
        "workflow": "Task 1 live forecast", "date": "2026-11-12", "round": "morning",
        "planned_cron_bkk": "08:30 / 08:50", "actual_start_bkk": "15:35:53",
        "delay_hrs": 7.1, "deadline_bkk": "09:30", "on_time": False,
        "status": "completed", "conclusion": "failure"
    }])

    md = generate_markdown(t1_sum, t1_det, t2_det, t2_met, t2_brk, gh_df, "origin/main")
    assert "# รายงานการตรวจสอบผลการทดสอบสด" in md
    assert "Task 1: การทายราคาปิดหุ้น" in md
    assert "Task 2: การทายทิศทางหุ้น" in md
    assert "GitHub Actions เริ่มรันจริงกี่โมง" in md
    assert "95% CI (Wilson)" in md
