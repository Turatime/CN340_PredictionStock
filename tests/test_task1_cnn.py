"""Task 1 CNN: pictures never cross sessions or show the future; a saved model gives the same answer."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from task1_price_kbank.cnn import images as I  # noqa: E402
from task1_price_kbank.cnn import network as N  # noqa: E402

TZ = "Asia/Bangkok"


def day_bars(day="2026-03-02"):
    starts = [*pd.date_range(f"{day} 09:55", f"{day} 12:25", freq="5min"),
              *pd.date_range(f"{day} 13:55", f"{day} 16:25", freq="5min"), pd.Timestamp(f"{day} 16:35")]
    idx = pd.DatetimeIndex(starts).tz_localize(TZ)
    rng = np.random.default_rng(0)
    close = 250 + np.cumsum(rng.integers(-1, 2, len(idx))).astype(float)
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close,
                         "volume": rng.integers(1, 100, len(idx)).astype(float), "end": idx + pd.Timedelta("5min")}, index=idx)


def test_window_never_crosses_lunch_or_shows_the_future():
    g = day_bars()
    for t in pd.date_range("2026-03-02 10:30", "2026-03-02 17:00", freq="5min", tz=TZ):
        w = I.session_window(g, t, 30)
        hm = w.index.strftime("%H:%M")
        assert (w["end"] <= t).all() and ((hm < "12:30").all() or (hm >= "12:30").all())


def test_training_picture_equals_the_live_picture():
    g, day = day_bars(), pd.Timestamp("2026-03-02")
    rows = pd.DataFrame({"date": [day], "feature_date": [day], "close": [251.0], "y_price": [253.0], "xd_amount": [0.0]})
    for round_name, target, asof in (("afternoon", day, "2026-03-02 12:46"), ("morning", day + pd.Timedelta("1D"), "2026-03-03 09:16")):
        meta, imgs = I.build(round_name, 30, bars=g, rows=rows)
        assert meta["forecast"].sum() == 1
        live = I.forecast_image(round_name, g, target, pd.Timestamp(asof, tz=TZ))
        assert np.array_equal(imgs[meta["forecast"].values][0], live)


def test_incomplete_session_gives_no_picture():
    g, day = day_bars(), pd.Timestamp("2026-03-02")
    assert I.forecast_image("afternoon", g[g.index.strftime("%H:%M") < "11:00"], day, pd.Timestamp("2026-03-02 12:46", tz=TZ)) is None


def test_network_size_and_save_load(tmp_path):
    nets = [N.CandleCNN().eval() for _ in N.SEEDS]
    assert sum(p.numel() for p in nets[0].parameters()) == 23585
    x = np.random.default_rng(0).integers(0, 2, (2, 32, 90)).astype(np.uint8)
    N.save(nets, N.Config(), tmp_path / "m.pt")
    again, cfg = N.load(tmp_path / "m.pt")
    assert cfg == N.Config() and np.array_equal(N.predict(nets, x), N.predict(again, x))
