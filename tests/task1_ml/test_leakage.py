"""Leakage audit of every candidate feature (old groups + research), both stocks, both rounds.

Every bar that STARTS at or after the forecast time gets prices 20% higher and volume x3 (all sources: the
stock, SET50, futures, world markets, sector index). The features of the forecast day must
not change; a later day must change (so the perturbation really reaches the data).
Forecast time: morning round 09:00 of the target day (world prices are read up to 09:00),
afternoon round 12:30 of the target day.
Also: feature selection, tuning and lambda of a fold see only rows before the fold.
"""
import numpy as np
import pandas as pd
import pytest

import advanc.ml.task1_session.data.dataset as DS
import task1_ml.features as F
from advanc.ml.task1_session.data.daily import load_bars as real_load_bars
from task1_ml import core as C

CUT = {"morning": "09:00", "afternoon": "12:30"}


def rows_with_cut(monkeypatch, ticker, round_name, cut):
    def load(name="ADVANC", interval="1h", *a, **k):
        b = real_load_bars(name, interval, *a, **k)
        if cut is None:
            return b
        late = b.index >= cut
        b = b.copy()
        b.loc[late, ["open", "high", "low", "close"]] *= 1.2
        b.loc[late, "volume"] *= 3.0
        return b
    monkeypatch.setattr(DS, "load_bars", load)
    monkeypatch.setattr(F, "load_bars", load)
    return C._rows.__wrapped__(ticker, round_name).set_index("date")


@pytest.mark.parametrize("ticker", C.TICKERS)
@pytest.mark.parametrize("round_name", C.ROUNDS)
@pytest.mark.parametrize("day", ["2026-03-17", "2026-08-13"])
def test_features_do_not_see_after_forecast_time(monkeypatch, ticker, round_name, day):
    d = pd.Timestamp(day)
    cut = pd.Timestamp(f"{day} {CUT[round_name]}").tz_localize("Asia/Bangkok")
    feats = C.candidates(round_name)
    base = rows_with_cut(monkeypatch, ticker, round_name, None)
    pert = rows_with_cut(monkeypatch, ticker, round_name, cut)
    a = base.loc[d, feats].astype(float)
    b = pert.loc[d, feats].astype(float)
    changed = [f for f in feats if not np.isclose(a[f], b[f], equal_nan=True)]
    assert changed == [], f"{ticker} {round_name} {day}: features use data after {CUT[round_name]}: {changed}"
    later = base.index[base.index > d][5]
    assert not np.allclose(base.loc[later, feats].astype(float), pert.loc[later, feats].astype(float),
                           equal_nan=True), "perturbation did not reach the data"


def synth(n=300, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-01", periods=n)
    f = rng.normal(size=(n, 4))
    ret = 30 * f[:, 0] + rng.normal(scale=40, size=n)
    close = np.full(n, 250.0)
    return pd.DataFrame({"date": days, "round": "afternoon", "close": close,
                         "y_price": np.round(close * (1 + ret / 1e4)), "y_ret_bps": ret,
                         **{f"f{i}": f[:, i] for i in range(4)}})


def test_selection_tuning_lambda_use_only_rows_before_fold():
    f = synth()
    start = f["date"].iloc[260]

    def decide(frame):
        hist = C.recent(frame, start)
        feats = C.select_features(hist, ["f0", "f1", "f2", "f3"], 60)
        prm = {m: C.tune(hist, feats, m, 60) for m in ("Ridge", "RandomForest")}
        return feats, C.add_lambdas(hist, feats, prm, 60)

    a = decide(f)
    g = f.copy()
    late = g["date"] >= start
    g.loc[late, "y_ret_bps"] = 9000.0       # future targets and features made absurd
    g.loc[late, "y_price"] = 999.0
    g.loc[late, ["f0", "f1", "f2", "f3"]] = 50.0
    assert decide(g) == a
    assert C.recent(f, start)["date"].max() < start
