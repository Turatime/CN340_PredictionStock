"""Task 1 ML: no future data, the price rule, and the live row equals the training row."""
import importlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

STOCKS = ("advanc", "kbank")
CUT = {"morning": "09:00", "afternoon": "12:30"}     # when each round is forecast


def mod(stock, name):
    return importlib.import_module(f"task1_price_{stock}.{name}")


def perturbed(src, cut):
    """Every bar that starts at or after `cut` gets 20% higher prices and 3 times the volume."""
    def change(b):
        b = b.copy()
        late = b.index >= cut
        b.loc[late, ["open", "high", "low", "close"]] *= 1.2
        b.loc[late, "volume"] *= 3.0
        return b
    return type(src)(change(src.stock), change(src.detail), change(src.market), change(src.sector),
                     {k: change(v) for k, v in src.world.items()}, src.dividends)


@pytest.mark.parametrize("stock", STOCKS)
@pytest.mark.parametrize("round_name", ["morning", "afternoon"])
def test_features_never_read_bars_after_the_forecast_time(stock, round_name):
    R, F = mod(stock, "ml.rows"), mod(stock, "ml.features")
    src, feats = R.load_sources(round_name), F.candidates(round_name)
    base = R.build_rows(round_name, src).set_index("date")[feats].astype(float)
    for day in ("2026-03-17", "2026-08-13"):
        cut = pd.Timestamp(f"{day} {CUT[round_name]}", tz="Asia/Bangkok")
        new = R.build_rows(round_name, perturbed(src, cut)).set_index("date")[feats].astype(float)
        d = pd.Timestamp(day)
        changed = [f for f in feats if not np.isclose(base.loc[d, f], new.loc[d, f], equal_nan=True)]
        assert changed == [], f"{stock} {round_name} {day}: {changed}"
        later = base.index[base.index > d][5]
        assert not np.allclose(base.loc[later], new.loc[later], equal_nan=True)     # the change did reach the data


@pytest.mark.parametrize("stock", STOCKS)
@pytest.mark.parametrize("round_name,asof", [("morning", "09:16"), ("afternoon", "12:46")])
def test_live_row_equals_the_training_row(stock, round_name, asof):
    P, R, F = mod(stock, "predict"), mod(stock, "ml.rows"), mod(stock, "ml.features")
    day = pd.Timestamp("2026-11-05")
    live = P.live_row(round_name, day, pd.Timestamp(f"2026-11-05 {asof}", tz="Asia/Bangkok"))
    past = R.build_rows(round_name)
    past = past[past["date"] == day]
    cols = ["close"] + F.candidates(round_name)
    a, b = live[cols].astype(float).iloc[0], past[cols].astype(float).iloc[0]
    assert [c for c in cols if not np.isclose(a[c], b[c], equal_nan=True)] == []


def synth(n=300):
    rng = np.random.default_rng(0)
    f = rng.normal(size=(n, 4))
    ret = 30 * f[:, 0] + rng.normal(scale=40, size=n)
    return pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=n), "round": "morning", "close": 250.0,
                         "y_price": np.round(250 * (1 + ret / 1e4)), "y_ret_bps": ret, **{f"f{i}": f[:, i] for i in range(4)}})


@pytest.mark.parametrize("stock", STOCKS)
def test_selection_and_fit_ignore_the_future(stock):
    E = mod(stock, "ml.engine")
    f = synth()
    start = f["date"].iloc[260]

    def run(frame):
        hist = E.before(frame, start, 250)
        feats = E.select_features(hist, ["f0", "f1", "f2", "f3"], 60)
        return feats, E.fit(frame, feats, "HistGB", E.PARAMS["HistGB"], start).predict(f[feats].values[260:265])

    g = f.copy()
    g.loc[g["date"] >= start, ["y_ret_bps", "y_price", "f0", "f1", "f2", "f3"]] = 999.0
    (a, pa), (b, pb) = run(f), run(g)
    assert a == b and np.array_equal(pa, pb)


def test_inner_folds_keep_a_five_day_gap():
    E = mod("advanc", "ml.engine")
    d = np.array(pd.bdate_range("2025-01-01", periods=120), dtype="datetime64[ns]")
    for val, last_fit in E.inner_splits(d):
        assert ((d > last_fit) & (d < val[0])).sum() == 5


def test_ridge_matches_sklearn():
    E = mod("advanc", "ml.engine")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 7)) * rng.uniform(0.1, 50, size=7)
    y = X @ rng.normal(size=7) + rng.normal(size=200)
    Xs = StandardScaler().fit_transform(X)
    for a in (0.1, 10.0, 1000.0):
        assert np.allclose(E.Ridge(a).fit(X, y).predict(X), Ridge(alpha=a).fit(Xs, y).predict(Xs), atol=1e-8)


def test_stacked_rows():
    E = mod("advanc", "ml.engine")
    cols = E.stacked_columns(["ret_1d", "spx_ovn"], ["h_ret_1d", "morn_ret_today"])
    assert cols == ["session", "s__ret_1d", "m__spx_ovn", "a__morn_ret_today"]
    m = E.to_stacked(pd.DataFrame({"ret_1d": [1.0], "spx_ovn": [7.0]}), "morning", cols)
    a = E.to_stacked(pd.DataFrame({"h_ret_1d": [-1.0], "morn_ret_today": [5.0]}), "afternoon", cols)
    assert m.values.tolist() == [[0.0, 1.0, 7.0, 0.0]] and a.values.tolist() == [[1.0, -1.0, 0.0, 5.0]]


@pytest.mark.parametrize("stock", STOCKS)
def test_price_is_on_the_set_tick_and_base_is_never_chosen_on_purpose(stock):
    E, C = mod(stock, "ml.engine"), mod(stock, "config")
    assert E.price([342.0, 99.9], [100.0, 10.0], 1.0).tolist() == [345.0, 100.0]
    assert set(C.LAMBDAS) == set(C.ML_MODEL.values())
    assert min(min(v) for v in C.LAMBDAS.values()) > 0


@pytest.mark.parametrize("stock,first", [("advanc", "HistGB"), ("kbank", "CNN")])
def test_forecast_sends_the_chosen_model_and_never_the_base_in_its_place(monkeypatch, stock, first):
    P = mod(stock, "predict")
    day, asof = pd.Timestamp("2026-11-05"), pd.Timestamp("2026-11-05 09:16", tz="Asia/Bangkok")

    def fails(*a):
        raise ValueError("no bars")

    sent, other = ("cnn_move", "ml_move") if first == "CNN" else ("ml_move", "cnn_move")
    monkeypatch.setattr(P, other, fails)               # must not be needed
    monkeypatch.setattr(P, sent, lambda *a: 100.0)
    out = P.forecast("morning", day, asof)
    assert out["method"] == first and out["price"] == out["base"] + out["steps"] and out["steps"] != 0
    monkeypatch.setattr(P, sent, fails)
    with pytest.raises(SystemExit, match="nothing sent"):
        P.forecast("morning", day, asof)


@pytest.mark.parametrize("folder", ["task1_price_advanc", "task1_price_kbank", "task2_UpDown_advanc", "task2_UpDown_kbank"])
def test_model_folder_holds_only_the_models_that_are_sent(folder):
    d = importlib.import_module(f"{folder}.config").MODEL_DIR
    info = json.loads((d / "info.json").read_text())
    parts = info.get("rounds") or info["sessions"]
    assert set(parts) == {"morning", "afternoon"}
    assert {p.name for p in d.iterdir() if not p.name.startswith(".")} == {"info.json"} | {v["file"] for v in parts.values()}
