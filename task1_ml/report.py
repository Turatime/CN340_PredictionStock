"""Tables of every result file in one markdown page: task1_ml/results/REPORT.md

    python -m task1_ml.report
"""
from __future__ import annotations

import json

import pandas as pd

from task1_ml import core as C

ORDER = ["20", "40", "60", "80", "125", "all"]


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def window_section(tag: str) -> str:
    d = C.RESULTS / "window" / tag
    chosen = json.loads((d / "chosen.json").read_text())
    parts = [f"## Window study {tag}\n"]
    for t in C.TICKERS:
        for r in C.ROUNDS:
            tab = pd.read_csv(d / f"{t}_{r}.csv", dtype={"window": str})
            p = tab[tab["fold"].astype(str) == "all"].pivot(index="model", columns="window", values="ratio")
            p = p[[w for w in ORDER if w in p.columns]].reset_index()
            c = chosen[t][r]
            pick = c.get("window")
            parts.append(f"**{t} {r}** (ratio = RMSE / naive RMSE, pooled over 5 folds; picked: {pick})"
                         f" ![]({'window/' + tag + '/' + t + '_' + r + '.png'})\n\n{md(p)}\n")
    return "\n".join(parts)


def walkforward_section(tag: str) -> str:
    d = C.RESULTS / "walkforward" / tag
    s = pd.read_csv(d / "summary.csv")
    choice = json.loads((d / "choice.json").read_text())
    parts = [f"## Walk-forward {tag} (feature selection + tuning per fold)\n",
             f"Windows: `{json.dumps(choice['windows'])}`  Settings: `{json.dumps(choice.get('settings', {}))}`"
             f"  ![](walkforward/{tag}/summary.png)\n"]
    for (t, r), g in s.groupby(["ticker", "round"]):
        g = g[["approach", "model", "dev_ratio", "se", "fold1", "fold2", "fold3", "fold4", "fold5", "live_ratio", "live_n"]]
        parts.append(f"**{t} {r}**: choice = `{json.dumps(choice['choice'][t][r], default=str)}`\n\n{md(g)}\n")
    f = pd.read_csv(d / "features_by_fold.csv")
    f = f[f["n_folds"] >= 3][["ticker", "round", "feature", "group", "n_folds"]]
    parts.append("### Features picked in at least 3 of 5 folds\n\n" + md(f) + "\n")
    return "\n".join(parts)


SPLIT = "2026-04-29"  # end of the old train period; the old live config was judged on the days after it


def _ratio(x: pd.DataFrame) -> float:
    return C.scores(x["y_price"], x["pred"], x["close"])["ratio"]


def direction_table(pred: pd.DataFrame, models=("Ridge",)) -> pd.DataFrame:
    """How often a model moves away from naive, and whether the move has the right sign."""
    pred = pred.assign(approach=pred["approach"].str.replace(r":.*", "", regex=True))
    rows = []
    for (t, r, a, m), g in pred[pred["model"].isin(models)].groupby(["ticker", "round", "approach", "model"]):
        for period, x in (("dev", g[g["period"] != "live"]), ("live", g[g["period"] == "live"])):
            moved = x["pred"] != x["close"]
            real = (x["y_price"] - x["close"]).apply(lambda v: (v > 0) - (v < 0))
            said = (x["pred"] - x["close"]).apply(lambda v: (v > 0) - (v < 0))
            n = int(moved.sum())
            right = float((said[moved] == real[moved]).mean()) if n else float("nan")
            wrong = float((said[moved] == -real[moved]).mean()) if n else float("nan")
            row = {"set": f"{t} {r}", "approach": a, "model": m, "period": period, "days": len(x),
                   "days_moved": n, "right_direction": right, "wrong_direction": wrong, "ratio": _ratio(x)}
            if period == "dev":
                d = pd.to_datetime(x["date"])
                row[f"ratio_to_{SPLIT}"] = _ratio(x[d <= SPLIT])
                row[f"ratio_after_{SPLIT}"] = _ratio(x[d > SPLIT])
            rows.append(row)
    return pd.DataFrame(rows)


def real_moves(pred: pd.DataFrame) -> pd.DataFrame:
    # y_price and close are the same for every model; read them from one
    g = pred[(pred["model"] == "Ridge") & pred["approach"].str.startswith("separate") & (pred["period"] != "live")]
    out = []
    for (t, r), x in g.groupby(["ticker", "round"]):
        mv = (x["y_price"] - x["close"]).abs()
        out.append({"set": f"{t} {r}", "days": len(x), "share_unchanged": float((mv == 0).mean()),
                    "mean_abs_move_baht": float(mv.mean())})
    return pd.DataFrame(out)


def direction_section(tag: str) -> str:
    pred = pd.read_csv(C.RESULTS / "walkforward" / tag / "predictions.csv")
    d = direction_table(pred)
    d.to_csv(C.RESULTS / "walkforward" / tag / "ridge_direction.csv", index=False)
    return (f"## Ridge: how often it moves and in which direction ({tag})\n\n"
            "days_moved = days the price sent differs from naive; right/wrong_direction = share of those days "
            "with the same/opposite sign as the real move (the rest: the real price did not move). "
            f"ratio_to/after_{SPLIT}: dev days before/after the end of the old train period.\n\n"
            f"{md(d)}\n\n### Real moves (dev days)\n\n{md(real_moves(pred))}\n")


def main():
    page = ["# Task 1 ML results (generated by task1_ml/report.py)\n",
            "ratio < 1 beats naive. dev = folds 1-5 (184 days, 2026-01-20..2026-10-28). "
            "live = 2026-10-29..2026-11-11, never used to choose anything.\n"]
    for tag in ("v3", "v2", "v1"):
        if (C.RESULTS / "walkforward" / tag / "summary.csv").exists():
            page.append(walkforward_section(tag))
    for tag in ("v3", "v2"):
        if (C.RESULTS / "walkforward" / tag / "predictions.csv").exists():
            page.append(direction_section(tag))
    for tag in ("v3", "v2"):
        f = C.RESULTS / "walkforward" / tag / "overfit_summary.csv"
        if f.exists():
            page.append(f"## Overfitting check {tag} (train vs test, lambda = 1 unless test_lam)\n\n"
                        f"{md(pd.read_csv(f))}\n")
    for tag in ("v2", "v1"):
        if (C.RESULTS / "window" / tag / "chosen.json").exists():
            page.append(window_section(tag))
    (C.RESULTS / "REPORT.md").write_text("\n".join(page))
    print(C.RESULTS / "REPORT.md")


if __name__ == "__main__":
    main()
