"""predict_next_day.py: history-only features, weekend skipping, closing-bar check, one forecast."""
import numpy as np
import pandas as pd
import pytest

import predict_next_day as P

TZ = "Asia/Bangkok"


def _bars(start: str, periods: int) -> pd.DataFrame:
    idx = pd.date_range(start, periods=periods, freq="5min", tz=TZ)
    return pd.DataFrame({"close": 1.0}, index=idx)


def _frame(n: int = 200, seed: int = 0, signal: float = 40.0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n)
    x = rng.normal(size=n)
    y = signal * x + rng.normal(scale=10.0, size=n)
    train = pd.DataFrame({"date": dates, "close": 300.0, "x": x, "y_ret_bps": y})
    train["y_price"] = train["close"] * (1 + train["y_ret_bps"] / 1e4)
    live = pd.Series({"date": dates[-1] + pd.offsets.BDay(1), "close": 300.0, "x": 1.0})
    return train, live


def test_morning_candidates_have_no_world_feature():
    c = P.history_only_candidates("morning")
    assert not set(P.DROP_MORNING) & set(c)
    assert "vola_20" in c


def test_afternoon_candidates_are_history_only():
    c = P.history_only_candidates("afternoon")
    assert all(x.startswith("h_") or x == "dow" for x in c)
    assert "morn_ret_today" not in c


def test_next_trading_day_skips_weekend():
    assert P.next_trading_day(pd.Timestamp("2026-11-13")) == pd.Timestamp("2026-11-16")
    assert P.next_trading_day(pd.Timestamp("2026-11-16")) == pd.Timestamp("2026-11-17")


def test_closing_bar_present():
    day = pd.Timestamp("2026-11-13")
    assert not P.closing_bar_present(_bars("2026-11-13 16:00", 7), day)  # last bar starts 16:30
    assert P.closing_bar_present(_bars("2026-11-13 16:00", 8), day)      # 16:35 is there


def test_forecast_set_price_on_tick_grid():
    train, live = _frame()
    r = P.forecast_set(train, live, ["x"], None, 300.0)
    assert r["price"] % 1.0 == 0 and len(r["feats"]) <= 5


def test_forecast_set_no_feature_is_naive():
    train, live = _frame()
    train["x"] = 1.0
    r = P.forecast_set(train, live, ["x"], None, 300.0)
    assert r["price"] == 300.0 and r["steps"] == 0


def test_forecast_set_nan_live_feature_falls_back():
    train, live = _frame()
    live["x"] = np.nan
    r = P.forecast_set(train, live, ["x"], None, 300.0)
    assert r["price"] == 300.0 and r["note"]


def test_check_fresh_refuses_stale_data(monkeypatch):
    stale = _bars("2026-11-11 16:30", 2)
    monkeypatch.setattr(P, "load_bars", lambda t, iv: stale)
    with pytest.raises(SystemExit) as e:
        P.check_fresh("KBANK", pd.Timestamp("2026-11-16"), False)
    assert "KBANK_1h" in str(e.value)


def test_check_fresh_refuses_missing_closing_bar(monkeypatch):
    bars = _bars("2026-11-13 16:00", 7)  # no 16:35 bar
    monkeypatch.setattr(P, "load_bars", lambda t, iv: bars)
    with pytest.raises(SystemExit) as e:
        P.check_fresh("ADVANC", pd.Timestamp("2026-11-16"), False)
    assert "closing" in str(e.value)
    P.check_fresh("ADVANC", pd.Timestamp("2026-11-16"), True)  # --allow-partial passes
