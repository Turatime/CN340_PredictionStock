"""Steps B, C, D of task1_cnn/FLOW.md.

For each stock and round, with the window W chosen in step A (results/window/full/chosen.json):

B  At the start of every period (folds 1-5, then live) compare the default config with seven
   variants on the 20 days just before the period (fit on the W days before those
   20 days, exactly like a block; before fold 1 there may be fewer than W days of 5m data, then
   every earlier day is used): lr 3e-4, width 8, head "flat" (keeps position), 15 bars,
   training only on full images (30 or 15 bars), and training only on the forecast-time image of
   each past day (1 image per day, exactly the input used to forecast).
   Score = squared error of the price before rounding, per day. A variant replaces the default
   only if its mean improvement is larger than 1 SE of the daily differences; if several do,
   the largest improvement wins. Nothing after the period start is used.
C  Forecast the 5 folds in blocks of 5 days (refit every 5 days, the same as task1_ml) with
   the config of that fold. (Step A refits every 20 days to keep its 6 windows affordable.)
D  The 10 untouched days (2026-10-29 .. 11-11): refit before every day, as task1_ml does,
   config tuned at the start of the period, run once.

    python -m task1_cnn.walkforward [--jobs 7]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from task1_cnn import data as D
from task1_cnn import engine as E
from task1_cnn.model import Config
from task1_ml import core as C

VARIANTS = [Config(), Config(lr=3e-4), Config(width=8), Config(head="flat"), Config(n_bars=15),
            # same input at train and forecast: only full images, or only the forecast-time image
            Config(train_on="full"), Config(n_bars=15, train_on="full"), Config(train_on="forecast")]
INNER = 20
BLOCK = 5           # refit every 5 days in folds 1-5, as task1_ml (core.STEP)
LIVE_BLOCK = 1      # refit every day in the live check, as task1_ml
ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "walkforward"


def parse_w(w):
    return None if w in (None, "all") else int(w)


def _run(ticker, round_name, cfg, w, block, part, extra, seeds=E.SEEDS, strict=True):
    import torch
    torch.set_num_threads(1)
    if part.exists():
        return pd.read_csv(part, parse_dates=["date"])
    t0 = time.time()
    r = E.run_block(ticker, round_name, cfg, w, block, seeds, strict)
    p = r["pred"].assign(ticker=ticker, round=round_name, config=cfg.name(), window="all" if w is None else str(w),
                         epochs="/".join(map(str, r["epochs"])), fit_days=r["fit_days"],
                         train_images=r["train_images"], secs=round(time.time() - t0, 1), **extra)
    p.to_csv(part, index=False)
    return p


def inner_days(ticker: str, round_name: str, start, n: int = INNER) -> list:
    meta, _ = E.dataset(ticker, round_name, 30)
    d = np.unique(meta.loc[meta["forecast"], "date"].values)
    return [pd.Timestamp(x) for x in d[d < np.datetime64(pd.Timestamp(start))][-n:]]


def choose(tune: pd.DataFrame) -> tuple:
    """(chosen config name, table) from the inner-day forecasts of every variant."""
    err = {c: g.sort_values("date").pipe(lambda x: x["y_price"] - (x["base"] + x["move"])).values
           for c, g in tune.groupby("config")}
    base = err["default"] ** 2
    rows = []
    for c, e in err.items():
        d = base - e ** 2
        se = float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else np.inf
        rows.append({"config": c, "rmse": float(np.sqrt(np.mean(e ** 2))), "gain": float(np.mean(d)), "se": se,
                     "passes": c != "default" and float(np.mean(d)) > se})
    t = pd.DataFrame(rows)
    ok = t[t["passes"]]
    pick = "default" if ok.empty else ok.loc[ok["gain"].idxmax(), "config"]
    t["chosen"] = t["config"] == pick
    return pick, t


def summarize(pred: pd.DataFrame, folds: list, ml: pd.DataFrame | None) -> pd.DataFrame:
    from advanc.ml.task1_session.evaluation.extra import diebold_mariano
    rows = []
    for (t, r), g in pred.groupby(["ticker", "round"]):
        g = E.priced(g.sort_values("date"))
        dev, live = g[g["period"] != "live"], g[g["period"] == "live"]
        tab = C.fold_table(dev["date"].values, dev["y_price"].values, dev["pred"].values, dev["base"].values, folds)
        per = tab[tab["fold"].astype(str) != "all"]["ratio"].values
        pooled = tab[tab["fold"].astype(str) == "all"].iloc[0]
        raw = C.scores(dev["y_price"].values, dev["pred_raw"].values, dev["base"].values)
        lv = C.scores(live["y_price"].values, live["pred"].values, live["base"].values) if len(live) else {}
        moved = dev["pred"].values != dev["base"].values
        hit = np.sign(dev["pred"].values - dev["base"].values) == np.sign(dev["y_price"].values - dev["base"].values)
        row = {"ticker": t, "round": r, "window": g["window"].iloc[0],
               **{f"fold{i}": float(v) for i, v in enumerate(per, 1)},
               "ratio": float(pooled["ratio"]), "se": C.one_se(per), "rmse": float(pooled["rmse"]),
               "naive_rmse": float(pooled["naive_rmse"]), "raw_ratio": raw["ratio"],
               "dm_p_vs_naive": diebold_mariano(dev["y_price"].values, dev["pred"].values, dev["base"].values)["p_value"],
               "days_moved": int(moved.sum()), "hit_when_moved": float(hit[moved].mean()) if moved.any() else np.nan,
               "live_ratio": lv.get("ratio", np.nan), "live_n": lv.get("n", 0),
               "passes": bool(pooled["ratio"] < 1 - C.one_se(per))}
        if ml is not None:
            m = ml[(ml["ticker"] == t) & (ml["round"] == r)]
            if len(m):
                mm = m[m["period"] != "live"].set_index("date").reindex(dev["date"].values)
                if not np.allclose(mm["close"].values, dev["base"].values):
                    bad = dev["date"].values[~np.isclose(mm["close"].values, dev["base"].values)]
                    raise ValueError(f"{t} {r}: ML base differs from the CNN base on {len(bad)} days, e.g. {bad[:3]}")
                row.update({"ml_model": m["label"].iloc[0], "ml_ratio": C.scores(dev["y_price"].values, mm["pred"].values,
                                                                                  dev["base"].values)["ratio"],
                            "dm_p_vs_ml": diebold_mariano(dev["y_price"].values, dev["pred"].values,
                                                          mm["pred"].values)["p_value"]})
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--windows", default=str(ROOT / "window" / "full" / "chosen.json"))
    ap.add_argument("--ml", default=None, help="csv of the ML forecasts to compare with (task1_cnn.compare_ml)")
    ap.add_argument("--tickers", nargs="+", default=list(C.TICKERS))
    ap.add_argument("--rounds", nargs="+", default=list(C.ROUNDS))
    ap.add_argument("--fast", action="store_true", help="smoke run: W = 20, 1 seed, 3 epochs, into results/walkforward_fast")
    a = ap.parse_args(argv)
    global OUT, VARIANTS
    seeds = E.SEEDS
    if a.fast:
        from dataclasses import replace
        OUT = ROOT / "walkforward_fast"
        VARIANTS = [replace(c, max_epochs=3) for c in VARIANTS]
        seeds = (0,)
        chosen_w = {t: {r: {"window": 20} for r in C.ROUNDS} for t in C.TICKERS}
    else:
        chosen_w = json.loads(Path(a.windows).read_text())
    days, folds, live = D.periods()
    periods = [(str(i), f) for i, f in enumerate(folds, 1)] + [("live", live)]
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    for t in a.tickers:
        for r in a.rounds:
            for n in sorted({c.n_bars for c in VARIANTS}):
                D.load(t, r, n)
    sets = [(t, r) for t in a.tickers for r in a.rounds]
    W = {(t, r): parse_w(chosen_w[t][r]["window"]) for t, r in sets}
    t0 = time.time()
    # B: every variant on the 20 days before every period
    jobs = []
    for t, r in sets:
        for pid, pdays in periods:
            inner = inner_days(t, r, pdays[0])
            for cfg in VARIANTS:
                part = OUT / "parts" / f"tune_{t}_{r}_p{pid}_{cfg.name()}.csv"
                jobs.append((t, r, cfg, W[(t, r)], inner, part, {"period": pid}, seeds, False))
    print(f"B: {len(jobs)} tuning blocks", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        tune = pd.concat([f.result() for f in as_completed([ex.submit(_run, *j) for j in jobs])], ignore_index=True)
    tune["period"] = tune["period"].astype(str)
    tune.to_csv(OUT / "tuning_forecasts.csv", index=False)
    picks, tables = {}, []
    for (t, r, pid), g in tune.groupby(["ticker", "round", "period"]):
        pick, tab = choose(g)
        picks[(t, r, str(pid))] = pick
        tables.append(tab.assign(ticker=t, round=r, period=str(pid)))
    pd.concat(tables).to_csv(OUT / "tuning.csv", index=False)
    print(f"B done {time.time() - t0:.0f}s: " + ", ".join(f"{k[0]} {k[1]} p{k[2]}={v}" for k, v in picks.items()
                                                     if v != "default"), flush=True)
    by_name = {c.name(): c for c in VARIANTS}
    # C and D
    jobs = []
    for t, r in sets:
        for pid, pdays in periods:
            cfg = by_name[picks[(t, r, pid)]]
            for j, b in enumerate(E.blocks(pdays, BLOCK if pid != "live" else LIVE_BLOCK)):
                part = OUT / "parts" / f"pred_{t}_{r}_p{pid}b{j}_{cfg.name()}.csv"
                jobs.append((t, r, cfg, W[(t, r)], b, part, {"period": pid}, seeds))
    print(f"C+D: {len(jobs)} blocks", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        pred = pd.concat([f.result() for f in as_completed([ex.submit(_run, *j) for j in jobs])], ignore_index=True)
    pred["period"] = pred["period"].astype(str)
    pred = E.priced(pred.sort_values(["ticker", "round", "date"]))
    pred.to_csv(OUT / "predictions.csv", index=False)
    ml = pd.read_csv(a.ml, parse_dates=["date"]) if a.ml else None
    summary = summarize(pred, folds, ml)
    summary.to_csv(OUT / "summary.csv", index=False)
    (OUT / "choice.json").write_text(json.dumps({f"{t} {r} {p}": v for (t, r, p), v in picks.items()}, indent=2))
    print(summary.to_string(), flush=True)
    print(f"done {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
