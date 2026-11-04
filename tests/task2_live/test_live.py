"""Task 2 live helpers: the 'bars are there' check and the rows sent to Supabase."""
import importlib.util
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


live = load("t2_live", "kbank_intraday/live.py")
sync = load("t2_sync", "scripts/sync_task2_to_supabase.py")


def bars(tmp_path, days, hms):
    rows = []
    for d in days:
        for h, m in hms:
            rows.append({"datetime": f"{d}T{h:02d}:{m:02d}:00+07:00", "open": 100.0, "high": 101.0,
                         "low": 99.0, "close": 100.5, "volume": 1.0})
    p = tmp_path / "KBANK_5m.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_morning_needs_previous_close_bar(tmp_path):
    p = bars(tmp_path, ["2026-11-03"], [(16, 30)])
    assert not live.ready(p, pd.Timestamp("2026-11-04").date(), "morning")[0]
    p = bars(tmp_path, ["2026-11-03"], [(16, 35)])
    assert live.ready(p, pd.Timestamp("2026-11-04").date(), "morning")[0]


def test_afternoon_needs_the_1225_bar_of_the_day(tmp_path):
    day = pd.Timestamp("2026-11-09").date()
    assert not live.ready(bars(tmp_path, ["2026-11-09"], [(12, 20)]), day, "afternoon")[0]
    assert live.ready(bars(tmp_path, ["2026-11-09"], [(12, 25)]), day, "afternoon")[0]


def test_sync_rows_use_the_chosen_model_and_fill_the_result(tmp_path, monkeypatch):
    kb = tmp_path / "kbank_intraday"
    (kb / "results" / "blind_test").mkdir(parents=True)
    (kb / "data").mkdir()
    # morning of 2026-11-09: opens 100, last bar (12:25) closes 102 -> up
    rows = [{"datetime": "2026-11-09T09:55:00+07:00", "open": 100.0, "high": 100, "low": 100, "close": 100, "volume": 1},
            {"datetime": "2026-11-09T12:25:00+07:00", "open": 101.0, "high": 102, "low": 101, "close": 102.0, "volume": 1}]
    pd.DataFrame(rows).to_csv(kb / "data" / "KBANK_5m.csv", index=False)
    log = {"ticker": "KBANK", "date": "2026-11-09", "session": "morning", "created_utc": "2026-11-09T02:20:00+00:00",
           "n_train": 80, "train_share_up": 0.4,
           "models": {"logreg": {"prob_up": 0.61, "pred_up": 1}, "ann": {"prob_up": 0.4, "pred_up": 0},
                      "cnn": {"prob_up": 0.45, "pred_up": 0}, "always_not_up": {"prob_up": 0.0, "pred_up": 0}}}
    (kb / "results" / "blind_test" / "KBANK_2026-11-09_morning.json").write_text(json.dumps(log))
    monkeypatch.setattr(sync, "KB", kb)
    monkeypatch.setattr(sync, "LOG_DIR", kb / "results" / "blind_test")

    (kb / "blind_config.json").write_text(json.dumps({"submit": None}))
    r = sync.build_rows()[0]
    assert r["answer_up"] is None and r["submit_model"] is None
    assert r["actual_up"] is True and r["session_open"] == 100.0 and r["session_close"] == 102.0
    assert r["p_logreg"] == 0.61 and r["up_ann"] is False

    (kb / "blind_config.json").write_text(json.dumps({"submit": "logreg"}))
    r = sync.build_rows()[0]
    assert r["answer_up"] is True and r["submit_model"] == "logreg"

    (kb / "blind_config.json").write_text(json.dumps({"submit": "always_not_up"}))
    assert sync.build_rows()[0]["answer_up"] is False


def test_forecast_made_after_the_deadline_is_marked_replay():
    assert sync.late_note("2026-11-09T02:20:00+00:00", "2026-11-09", "morning") is None          # 09:20 Bangkok
    assert sync.late_note("2026-11-09T05:50:00+00:00", "2026-11-09", "afternoon") is None        # 12:50
    assert sync.late_note("2026-11-09T12:58:00+00:00", "2026-11-09", "afternoon").startswith("replay")  # 19:58
