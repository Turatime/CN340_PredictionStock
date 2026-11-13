import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")  # CI installs requirements.txt only (no torch): skip there

from advanc.cnn.task1_session.run import SmallCNN, candle_image
from task1_cnn import data as D
from task1_cnn import engine as E
from task1_cnn.model import CandleCNN, Config, n_params

TZ = "Asia/Bangkok"


def day_bars(day="2026-03-02", seed=0):
    """5m bars of one SET day as in data/*_5m.csv: 09:55..12:25, 13:55..16:25, ATC 16:35."""
    starts = list(pd.date_range(f"{day} 09:55", f"{day} 12:25", freq="5min")) + \
        list(pd.date_range(f"{day} 13:55", f"{day} 16:25", freq="5min")) + [pd.Timestamp(f"{day} 16:35")]
    idx = pd.DatetimeIndex(starts).tz_localize(TZ)
    rng = np.random.default_rng(seed)
    close = 250 + np.cumsum(rng.integers(-1, 2, len(idx))).astype(float)
    b = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close,
                      "volume": rng.integers(1, 100, len(idx)).astype(float)}, index=idx)
    nxt = b.index.to_series().shift(-1)
    full = b.index.to_series() + pd.Timedelta(minutes=5)
    b["end"] = full.where(~((nxt.dt.date == b.index.to_series().dt.date) & (nxt < full)), nxt)
    return b


def test_default_is_small_cnn():
    assert n_params(CandleCNN(Config())) == n_params(SmallCNN()) == 23585


def test_heads_and_widths_run():
    for cfg in (Config(), Config(head="flat"), Config(n_bars=15), Config(n_bars=15, head="flat"), Config(width=8)):
        m = CandleCNN(cfg).eval()
        assert m(torch.zeros(2, 1, 32, 3 * cfg.n_bars)).shape == (2,)


def test_window_never_crosses_lunch_or_future():
    g = day_bars()
    for hm in D.times("14:30", "17:00") + D.times("10:30", "12:30"):
        t = (pd.Timestamp("2026-03-02") + pd.Timedelta(hm + ":00")).tz_localize(TZ)
        w = D.session_window(g, t, 30)
        assert (w["end"] <= t).all()
        hms = w.index.strftime("%H:%M")
        assert (hms < "12:30").all() or (hms >= "12:30").all()
    # after the close: the last 30 bars all belong to the afternoon session
    w = D.session_window(g, pd.Timestamp("2026-03-02 17:00", tz=TZ), 30)
    assert len(w) == 30 and w.index[0].strftime("%H:%M") >= "13:55" and w.index[-1].strftime("%H:%M") == "16:35"


def test_build_targets_and_forecast_image():
    g = day_bars()
    rows = pd.DataFrame({"date": [pd.Timestamp("2026-03-02")], "feature_date": [pd.Timestamp("2026-02-27")],
                         "close": [251.0], "y_price": [253.0], "xd_amount": [0.0]})
    meta, imgs = D.build("X", "afternoon", 30, bars=g, rows=rows)
    fc = meta[meta["forecast"]]
    assert len(fc) == 1 and fc["t"].iloc[0] == "12:30"
    # forecast image = the morning session's last 30 bars, redrawn from scratch
    t = pd.Timestamp("2026-03-02 12:30", tz=TZ)
    assert np.array_equal(imgs[fc.index[0]], candle_image(g[g["end"] <= t].iloc[-30:], 30).astype(np.uint8))
    assert np.allclose(meta["y_bps"], (253.0 / meta["price_t"] - 1) * 1e4)


def test_split_days_holdout_and_no_block_day():
    days = np.array(pd.bdate_range("2026-01-01", periods=100), dtype="datetime64[ns]")
    fit, ho = E.split_days(days, days[90], 40)
    assert len(fit) == 32 and len(ho) == 8
    assert fit[-1] < ho[0] and ho[-1] < days[90]
    fit, ho = E.split_days(days, days[90], None)
    assert len(fit) + len(ho) == 90 and len(ho) == 18


def test_bars_in_image_counts_drawn_bars():
    g = day_bars()
    for k in (1, 7, 30):
        img = candle_image(g.iloc[:k], 30).astype(np.uint8)
        assert E.bars_in_image(img[None])[0] == k


def test_decision_rule_needs_all_three():
    from task1_cnn.report import decide
    s = pd.DataFrame([dict(ticker="KBANK", round="morning", ratio=0.95, se=0.02, ml_ratio=0.99, live_ratio=0.98),
                      dict(ticker="KBANK", round="afternoon", ratio=0.95, se=0.02, ml_ratio=0.94, live_ratio=0.98),
                      dict(ticker="ADVANC", round="afternoon", ratio=0.99, se=0.02, ml_ratio=1.0, live_ratio=0.9),
                      dict(ticker="ADVANC", round="morning", ratio=0.95, se=0.02, ml_ratio=1.0, live_ratio=1.02)])
    sends = [d["send"].split(" ")[0] for d in decide(s)]
    assert sends == ["CNN", "naive", "ML", "ML"]
