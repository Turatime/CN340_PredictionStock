import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from advanc.ml.task1_session.evaluation.extra import round_to_tick
from task1_ml import core as C
from task1_ml.features import _stock_days, history_research
from task1_ml.ridge import OwnRidge


def synth(n=300, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2024-01-01", periods=n)
    f1, f2 = rng.normal(size=n), rng.normal(size=n)
    ret = 30 * f1 + rng.normal(scale=40, size=n)
    close = np.full(n, 250.0)
    return pd.DataFrame({"date": days, "round": "afternoon", "close": close,
                         "y_price": np.round(close * (1 + ret / 1e4)), "y_ret_bps": ret, "f1": f1, "f2": f2})


def test_own_ridge_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 7)) * rng.uniform(0.1, 50, size=7)
    y = X @ rng.normal(size=7) + rng.normal(size=200)
    Xs = StandardScaler().fit_transform(X)
    for a in (0.1, 10.0, 1000.0):
        mine, ref = OwnRidge(a).fit(X, y), Ridge(alpha=a).fit(Xs, y)
        assert np.allclose(mine.coef_, ref.coef_, atol=1e-8)
        assert np.allclose(mine.predict(X), ref.predict(Xs), atol=1e-8)


@pytest.mark.parametrize("model", ["Ridge", "RandomForest", "StepLogit"])
def test_walk_forward_ignores_future_rows(model):
    f = synth()
    days = list(f["date"].iloc[100:105])
    a = C.walk_forward(f, ["f1", "f2"], days, [model], window=None)[model]
    g = f.copy()
    late = g["date"] >= days[0]
    g.loc[late, "y_ret_bps"] = 5000.0
    g.loc[late, "y_price"] = 999.0
    b = C.walk_forward(g, ["f1", "f2"], days, [model], window=None)[model]
    assert np.array_equal(a, b)


def test_window_drops_old_rows():
    f = synth()
    days = list(f["date"].iloc[100:105])
    a = C.walk_forward(f, ["f1"], days, ["Ridge"], window=20)["Ridge"]
    g = f.copy()
    g.loc[:79, "y_ret_bps"] = -9000.0
    b = C.walk_forward(g, ["f1"], days, ["Ridge"], window=20)["Ridge"]
    assert np.array_equal(a, b)


def test_window_longer_than_history_raises():
    f = synth()
    with pytest.raises(ValueError):
        C.walk_forward(f, ["f1"], list(f["date"].iloc[10:15]), ["Ridge"], window=20)


def test_prices_on_tick_grid_and_empty_feats_is_naive():
    f = synth()
    days = list(f["date"].iloc[150:170])
    out = C.walk_forward(f, ["f1"], days, ["Ridge", "Ensemble"], window=60)
    for p in out.values():
        assert np.allclose(p, np.round(p))  # tick 1.00 at 200-399 baht
    naive = C.walk_forward(f, [], days, ["Ridge"], window=60)["Ridge"]
    assert np.array_equal(naive, f["close"].iloc[150:170].values)


def test_step_logit_missing_classes():
    f = synth()
    f["y_price"] = f["close"] + (f["f1"] > 0)  # only steps 0 and +1
    out = C.walk_forward(f, ["f1"], list(f["date"].iloc[100:110]), ["StepLogit"], window=40)["StepLogit"]
    assert ((out >= 250) & (out <= 251)).all()


def test_eval_days_common_and_history():
    a = synth(300)
    b = a.drop(index=150)
    days = C.eval_days([a, b], min_history=125, end=pd.Timestamp("2030-01-01"))
    assert a["date"].iloc[150] not in days
    assert days[0] == a["date"].iloc[125]


def test_inner_splits_embargo():
    d = np.array(pd.bdate_range("2025-01-01", periods=120), dtype="datetime64[ns]")
    for val, last_fit in C.inner_splits(d, embargo=5):
        between = d[(d > last_fit) & (d < val[0])]
        assert len(between) == 5


def test_make_folds_contiguous():
    f = C.make_folds(list(range(203)))
    assert len(f) == 5 and sum(map(len, f)) == 203 and all(a[-1] < b[0] for a, b in zip(f, f[1:]))


def test_stack_blocks_and_shared():
    m = synth(50).assign(round="morning", ret_1d=1.0, gap_avg20=2.0, dow=3, spx_ovn=7.0)
    a = synth(50).assign(h_ret_1d=-1.0, morn_ret_today=5.0, dow=3)
    st, cols = C.stack(m, a, ["ret_1d", "spx_ovn"], ["h_ret_1d", "morn_ret_today"])
    assert set(cols) == {"session", "s__ret_1d", "m__spx_ovn", "a__morn_ret_today"}
    assert (st.groupby("date").size() == 2).all()
    assert (st.loc[st.session == 0, "s__ret_1d"] == 1.0).all() and (st.loc[st.session == 1, "s__ret_1d"] == -1.0).all()
    assert (st.loc[st.session == 0, "a__morn_ret_today"] == 0).all()
    assert (st.loc[st.session == 1, "m__spx_ovn"] == 0).all()


def test_research_history_uses_past_only():
    raw, adj = _stock_days("ADVANC")
    d = adj.index[-30]
    full = history_research(adj, raw, None).loc[d]
    cut = history_research(adj[adj.index <= d], raw[raw.index <= d], None).loc[d]
    assert np.allclose(full.values.astype(float), cut.values.astype(float), equal_nan=True)


def test_pick_lambda_prefers_naive_on_noise_and_tie():
    rng = np.random.default_rng(1)
    close = np.full(200, 300.0)
    y = close + rng.integers(-2, 3, size=200)
    assert C.pick_lambda(y, close, rng.normal(scale=2.0, size=200)) == 0.0   # random moves hurt
    assert C.pick_lambda(y, close, np.zeros(200)) == 0.0                     # all tie -> smallest
    perfect = (y - close).astype(float)
    lam = C.pick_lambda(y, close, perfect)                                   # 0.75 already rounds exactly
    assert lam > 0 and np.array_equal(round_to_tick(close + lam * perfect), y)


def test_walk_forward_applies_lambda():
    f = synth()
    days = list(f["date"].iloc[150:160])
    zero = C.walk_forward(f, ["f1"], days, ["Ridge"], 60, {"Ridge": {"lam": 0.0}})["Ridge"]
    assert np.array_equal(zero, f["close"].iloc[150:160].values)


def test_decorrelate_keeps_one_of_a_duplicate_pair():
    f = synth()
    f["f1_copy"] = f["f1"] * 2 + 0.001
    kept = C.decorrelate(f, ["f1", "f1_copy", "f2"], 0.8)
    assert "f2" in kept and len([c for c in kept if c.startswith("f1")]) == 1
    assert C.decorrelate(f, ["f1", "f1_copy", "f2"], None) == ["f1", "f1_copy", "f2"]


def test_select_features_respects_cap():
    f = synth()
    rng = np.random.default_rng(3)
    for i in range(10):
        f[f"g{i}"] = f["y_ret_bps"] * rng.uniform(0.1, 1) + rng.normal(scale=60, size=len(f))  # all informative
    feats = C.select_features(f, [f"g{i}" for i in range(10)], None, max_feats=3)
    assert 1 <= len(feats) <= 3
