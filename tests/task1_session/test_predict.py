import pandas as pd
import pytest

from advanc.ml.task1_session import predict as P
from advanc.ml.task1_session import select as S
from advanc.ml.task1_session import finalists as F
from advanc.ml.task1_session.data.dataset import build_dataset, load_sources

AFT = {"method": "ml", "classifier": "Logit", "interval": "30m", "groups": ["base", "detail"],
       "features": ["morn_ret_today", "last30_ret", "h_ret_1d"]}
MORN = {"method": "ml", "classifier": "Logit", "interval": "1h", "groups": ["base"],
        "features": ["ret_1d", "rsi_14", "dist_high_20"]}


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setitem(S.GRIDS, "Logit", [{"C": 0.05}])


def test_afternoon_partial_day():
    out = P.forecast("afternoon", AFT, pd.Timestamp("2026-10-28 12:46", tz="Asia/Bangkok"))
    assert out["target_date"] == "2026-10-28" and out["base"] == 338.0
    assert out["price"] == out["base"] + out["steps"] and float(out["price"]).is_integer()


def test_morning_xd_base():
    out = P.forecast("morning", MORN, pd.Timestamp("2026-02-27 09:15", tz="Asia/Bangkok"))
    day = build_dataset(load_sources("1h"), "morning", ["ret_1d"]).set_index("date")
    assert out["target_date"] == "2026-02-27"
    assert out["base"] == pytest.approx(day.loc["2026-02-27", "base_raw"] - 27.41)


def test_unknown_feature_fails():
    with pytest.raises(SystemExit):
        P.forecast("afternoon", {**AFT, "features": ["no_such_feature"]}, pd.Timestamp("2026-10-28 12:46", tz="Asia/Bangkok"))


def test_matches_research_path():
    d = pd.Timestamp("2026-10-28")
    out = P.forecast("afternoon", AFT, pd.Timestamp("2026-10-28 12:46", tz="Asia/Bangkok"))
    f = build_dataset(load_sources("30m"), "afternoon", AFT["features"]).sort_values("date").reset_index(drop=True)
    past, rows = f[f["date"] < d].reset_index(drop=True), f[f["date"] == d].reset_index(drop=True)
    tuned = F.tune(past, AFT["features"], "Logit")
    q, value = F.fit_shrunk_probs(past, rows, AFT["features"], "Logit", tuned)
    assert out["price"] == F.grid_price(rows, q, value, tuned["tau"])[0]


def test_morning_after_open_refuses():
    # at 18:00 the bars of 2026-10-28 exist, so a "morning" row for 2026-10-28 would use that day's own data
    with pytest.raises(SystemExit):
        P.forecast("morning", MORN, pd.Timestamp("2026-10-28 18:00", tz="Asia/Bangkok"))


def test_morning_evening_before_with_target():
    out = P.forecast("morning", MORN, pd.Timestamp("2026-10-27 18:00", tz="Asia/Bangkok"), pd.Timestamp("2026-10-28"))
    assert out["target_date"] == "2026-10-28" and out["base"] == 335.0


def test_missing_live_feature_falls_back_to_naive():
    # fut_basis_chg is empty on 2026-10-01, so the live row has a NaN: send naive instead of nothing
    cfg = {**AFT, "groups": ["base", "detail", "market", "world", "extra"], "features": ["morn_ret_today", "fut_basis_chg"]}
    out = P.forecast("afternoon", cfg, pd.Timestamp("2026-10-01 12:46", tz="Asia/Bangkok"))
    assert out["method"] == "naive-fallback" and out["steps"] == 0 and "fut_basis_chg" in out["note"]
