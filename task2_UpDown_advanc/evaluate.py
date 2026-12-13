"""Score the ML model and the CNN day by day: train on every earlier day, predict the next one.

    python -m task2_UpDown_<stock>.evaluate [--until 2026-10-28]

Writes results/scores.csv and results/predictions.csv. "always_not_up" is the simplest answer to
beat; it is shown for comparison and never sent.
"""
import argparse

import numpy as np
import pandas as pd

from .cnn import model as CNN
from .config import MIN_TRAIN, RESULTS_DIR, SESSIONS, TICKER
from .dataset import build, load_bars
from .ml import model as ML


def walk_forward(d):
    n, y = len(d["y"]), d["y"]
    out = []
    for i in range(MIN_TRAIN, n):
        out.append({"date": d["dates"][i], "y": int(y[i]),
                    "ml": float(ML.prob_up(ML.fit(d["X"][:i], y[:i]), d["X"][i:i + 1])[0]),
                    "cnn": float(CNN.prob_up(CNN.fit(d["seq"][:i], y[:i]), d["seq"][i:i + 1])[0])})
    return pd.DataFrame(out)


def metrics(y, up):
    tp, fp, fn = int((up & (y == 1)).sum()), int((up & (y == 0)).sum()), int((~up & (y == 1)).sum())
    tn = len(y) - tp - fp - fn
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {"accuracy": (tp + tn) / len(y), "f1_up": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
            "mcc": (tp * tn - fp * fn) / den if den else 0.0, "n": len(y)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--until", default="2026-10-28", help="last test day")
    a = ap.parse_args()
    bars = load_bars()
    data = build(bars[bars.date <= pd.Timestamp(a.until).date()])
    scores, preds = [], []
    for s in SESSIONS:
        p = walk_forward(data[s]).assign(session=s)
        preds.append(p)
        y = p["y"].to_numpy()
        for k in ("ml", "cnn"):
            scores.append({"ticker": TICKER, "session": s, "kind": k, **metrics(y, p[k].to_numpy() > 0.5)})
        scores.append({"ticker": TICKER, "session": s, "kind": "always_not_up", **metrics(y, np.zeros(len(y), bool))})
    pd.concat(preds).to_csv(RESULTS_DIR / "predictions.csv", index=False)
    t = pd.DataFrame(scores).round(4)
    t.to_csv(RESULTS_DIR / "scores.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
