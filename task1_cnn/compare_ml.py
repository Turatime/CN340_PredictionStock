"""Forecasts of the best ML model of each stock and round, to compare the CNN with.

"Best ML" = the model task1_ml chose (choice.json "use"), or when it chose naive, the best
model it tried ("best_tried"). Same days, base and target as the CNN.

    python -m task1_cnn.compare_ml --ml-dir task1_ml/results/walkforward/v3 \
        --ml-dir task1_ml/results/walkforward/v3-div      # a later dir replaces the stocks it has
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from task1_ml import core as C

DEFAULT_DIR = C.RESULTS / "walkforward" / "v3"
OUT = Path(__file__).resolve().parent / "results" / "ml_best.csv"


def best_ml(ml_dir: Path) -> pd.DataFrame:
    choice = json.loads((ml_dir / "choice.json").read_text())["choice"]
    pred = pd.read_csv(ml_dir / "predictions.csv", parse_dates=["date"])
    out = []
    for t, d in choice.items():
        for r, c in d.items():
            if c["use"] != "naive":
                model, approach = c["use"], c["approach"]
            else:
                model, approach = c["best_tried"].rstrip(")").split(" (")
            ap = approach if approach == "unified" else f"separate:{r}"
            g = pred[(pred["ticker"] == t) & (pred["round"] == r) & (pred["model"] == model) & (pred["approach"] == ap)]
            out.append(g[["ticker", "round", "period", "date", "close", "y_price", "pred"]]
                       .assign(label=f"{model} ({approach})", ml_use=c["use"]))
    return pd.concat(out, ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ml-dir", action="append", default=None)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    frames = [best_ml(Path(d)) for d in (a.ml_dir or [str(DEFAULT_DIR)])]
    df = frames[0]
    for f in frames[1:]:
        df = pd.concat([df[~df["ticker"].isin(f["ticker"].unique())], f], ignore_index=True)
    df["period"] = df["period"].astype(str)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby(["ticker", "round", "label"]).size())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
