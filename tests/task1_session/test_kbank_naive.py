"""KBANK Task 1 naive: reads only bars that exist at the forecast time, and the sync fills actuals only once known."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


N = _load("kbank_task1_naive", "scripts/kbank_task1_naive.py")
SYNC = _load("sync_to_supabase", "scripts/sync_to_supabase.py")


def bars(spec):
    """spec: {day: {hm: close}} -> frame like load_bars()."""
    rows = [{"day": d, "hm": hm, "close": c} for d, v in spec.items() for hm, c in v.items()]
    return pd.DataFrame(rows)


def test_morning_uses_previous_close_and_ignores_target_day():
    a = bars({"2026-11-05": {"12:25": 247, "16:35": 244}, "2026-11-06": {"10:00": 999, "12:25": 999, "16:35": 999}})
    b = bars({"2026-11-05": {"12:25": 247, "16:35": 244}, "2026-11-06": {"10:00": 1, "12:25": 2, "16:35": 3}})
    assert N.base_price("morning", "2026-11-06", a) == 244 == N.base_price("morning", "2026-11-06", b)


def test_afternoon_uses_1225_bar_and_ignores_later_bars():
    a = bars({"2026-11-06": {"10:00": 240, "12:25": 241, "14:05": 999, "16:35": 999}})
    b = bars({"2026-11-06": {"10:00": 240, "12:25": 241, "14:05": 1, "16:35": 2}})
    assert N.base_price("afternoon", "2026-11-06", a) == 241 == N.base_price("afternoon", "2026-11-06", b)


def test_missing_bars_raise():
    with pytest.raises(SystemExit):
        N.base_price("morning", "2026-11-06", bars({"2026-11-05": {"12:25": 247}}))        # no closing bar
    with pytest.raises(SystemExit):
        N.base_price("afternoon", "2026-11-06", bars({"2026-11-06": {"12:20": 241}}))      # no 12:25 bar


def test_replay_row_is_marked_and_stamped_at_the_forecast_time():
    r = N.make_row("morning", "2026-11-06", bars({"2026-11-05": {"16:35": 247}}), replay=True)
    assert r["made_at"] == "2026-11-06T09:16:00+07:00" and r["price"] == r["base"] == 247 and r["steps"] == 0
    assert r["note"].startswith("replay: run after the deadline on data cut at 2026-11-06 09:16") and r["method"] == "naive"


def test_kbank_actuals_only_when_the_closing_bar_is_in(tmp_path, monkeypatch):
    f = tmp_path / "KBANK_5m.csv"
    pd.DataFrame({"datetime": ["2026-11-05T12:25:00+07:00", "2026-11-05T16:35:00+07:00", "2026-11-06T12:25:00+07:00"],
                  "close": [247.0, 244.0, 241.0]}).to_csv(f, index=False)
    monkeypatch.setattr(SYNC, "KBANK_5M", f)
    a = SYNC.kbank_actuals()
    assert a.loc["2026-11-05", "m_close"] == 247 and a.loc["2026-11-05", "close"] == 244
    assert a.loc["2026-11-06", "m_close"] == 241 and pd.isna(a.loc["2026-11-06", "close"])   # the day is not over
