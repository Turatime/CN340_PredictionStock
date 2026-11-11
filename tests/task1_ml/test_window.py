import pandas as pd

from task1_ml.window import pick_window


def table(pooled: dict, folds_at: dict, model="Ridge"):
    rows = []
    for w, r in pooled.items():
        rows.append({"model": model, "window": w, "fold": "all", "ratio": r})
        for i, fr in enumerate(folds_at.get(w, [r] * 5), 1):
            rows.append({"model": model, "window": w, "fold": i, "ratio": fr})
    return pd.DataFrame(rows)


def test_pick_lowest_point_and_one_se():
    t = table({"20": 0.96, "40": 0.97, "60": 0.95, "80": 0.96, "125": 0.99, "all": 1.00},
              {"60": [0.90, 0.93, 0.95, 0.97, 1.00]})  # SE = 0.0170 -> limit 0.9670
    p = pick_window(t)
    assert p["window"] == "60" and p["window_1se"] == "20"


def test_pick_ignores_reference_model():
    t = pd.concat([table({"20": 1.0, "60": 0.95, "all": 0.99}, {}),
                   table({"20": 0.50, "60": 1.0, "all": 1.0}, {}, model="StepLogit")])
    assert pick_window(t)["window"] == "60"


def test_all_counts_as_longest():
    t = table({"125": 0.97, "all": 0.97}, {})
    assert pick_window(t)["window_1se"] == "125"
