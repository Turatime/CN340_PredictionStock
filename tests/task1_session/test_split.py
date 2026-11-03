import numpy as np
import pandas as pd

from advanc.ml.task1_session.features.build import price_at
from advanc.ml.task1_session import split


def test_price_at_empty_returns_nan():
    bars = pd.DataFrame({"close": [], "end": pd.to_datetime([], utc=True).tz_convert("Asia/Bangkok")})
    cuts = pd.DatetimeIndex(["2024-03-01 09:00", "2024-03-02 09:00", "2024-03-03 09:00"]).tz_localize("Asia/Bangkok")
    out = price_at(bars, cuts)
    assert out.shape == (3,) and np.isnan(out).all()


def test_part_boundaries():
    days = pd.to_datetime(["2026-04-29", "2026-04-30", "2026-10-28", "2026-10-29"])
    assert list(split.part(days)) == ["train", "val", "val", "test"]
