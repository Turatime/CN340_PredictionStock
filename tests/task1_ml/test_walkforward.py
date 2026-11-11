import pandas as pd

from task1_ml.walkforward import choose, stable_table


def summ(rows):
    return pd.DataFrame([{"ticker": "KBANK", "round": "morning", "live_ratio": 1.0, "live_n": 10, **r} for r in rows])


def test_choose_needs_one_se_below_naive():
    s = summ([{"approach": "separate", "model": "Ridge", "dev_ratio": 0.98, "se": 0.010},
              {"approach": "unified", "model": "RandomForest", "dev_ratio": 0.97, "se": 0.035},
              {"approach": "separate", "model": "StepLogit", "dev_ratio": 0.50, "se": 0.0}])
    c = choose(s)["KBANK"]["morning"]
    assert c["use"] == "Ridge" and c["approach"] == "separate"


def test_choose_falls_back_to_naive():
    s = summ([{"approach": "separate", "model": "Ridge", "dev_ratio": 0.995, "se": 0.010}])
    assert choose(s)["KBANK"]["morning"]["use"] == "naive"


def test_stable_table_counts_dev_folds_only():
    sel = [{"ticker": "ADVANC", "period": str(i), "morning": ["gap"] if i < 4 else [], "afternoon": []}
           for i in range(1, 6)] + [{"ticker": "ADVANC", "period": "live", "morning": ["gap"], "afternoon": []}]
    t = stable_table(sel)
    assert int(t.loc[t.feature == "gap", "n_folds"].iloc[0]) == 3
