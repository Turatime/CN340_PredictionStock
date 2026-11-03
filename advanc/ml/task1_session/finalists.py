"""Finalists on val, then the frozen live config.

Finalists per round: the Logit, RandomForest and HistGB candidates of select.py, their
average (mean of the three classifiers' probabilities), and the CNN of
cnn/task1_session/clean.py. Each is run walk-forward over the val days
(config.TRAIN_END < day <= config.VAL_END): ML refits every 5 days and re-tunes its grid,
move threshold and shrink on the refit's own past only (3 expanding folds); the CNN refits
every 20 days. The lowest val RMSE wins the round; if no finalist beats naive on val, the
round sends naive. Nothing here reads a day after VAL_END.

Writes results/live/config.json (read by predict.py), VAL.md, val_predictions.csv.

    python -m advanc.ml.task1_session.finalists [--jobs 6] [--skip-cnn]

Each finalist's val predictions are cached in results/live/cache/ by its spec, so a rerun
(for example once the CNN screen is done) only runs what changed.
"""
from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from advanc.ml.task1_price.data.splits import day_folds
from advanc.ml.task1_price.evaluation.report import md_table
from advanc.ml.task1_session import select as S
from advanc.ml.task1_session import ticks as T
from advanc.ml.task1_session.config import RESULTS_DIR, ROUNDS, TICKER, TRAIN_END, VAL_END
from advanc.ml.task1_session.data.dataset import build_dataset, load_sources
from advanc.ml.task1_session.evaluation.extra import diebold_mariano, tick_size
from advanc.ml.task1_session.split import val_days

OUT = RESULTS_DIR / "live"
ML_STEP, CNN_STEP = 5, 20
CNN_RESULTS = RESULTS_DIR.parents[2] / "cnn" / "task1_session" / "results" / "clean"


def tune(past: pd.DataFrame, feats: list, name: str) -> dict:
    """Best grid params, tau and shrink for `name` by walk-forward CV inside `past`."""
    folds = day_folds(past["date"].dt.date, [d.date() for d in sorted(past["date"])])
    best = None
    for params in S.GRIDS[name]:
        scored = S.score_probs(past, feats, name, params, folds)
        for tau in S.TAUS:
            for shrink in S.SHRINKS:
                r = S.ratio(past, scored, tau, shrink)
                if best is None or r < best["cv_ratio"] - 1e-9:
                    best = {"params": params, "tau": tau, "shrink": shrink, "cv_ratio": r}
    return best


def fit_shrunk_probs(past: pd.DataFrame, rows: pd.DataFrame, feats: list, name: str, tuned: dict):
    """Probabilities of the rows after the shrink, and each class's value."""
    _, k = T.steps(past)
    p, prior, value = S.fit_probs(name, tuned["params"], past[feats].values, k, rows[feats].values)
    return (1 - tuned["shrink"]) * p + tuned["shrink"] * prior, value


def grid_price(rows: pd.DataFrame, q: np.ndarray, value: np.ndarray, tau: float) -> np.ndarray:
    base = rows["close"].values.astype(float)
    tick = np.array([tick_size(x) for x in base])
    return T.answer(q, np.tile(value, (len(rows), 1)), base, tick, tau)


def ml_frame(round_name: str, cand: dict) -> pd.DataFrame:
    f = build_dataset(load_sources(cand["interval"]), round_name, cand["features"])
    return f.sort_values("date").reset_index(drop=True)


def ml_walk_forward(round_name: str, cand: dict, days: list) -> pd.DataFrame:
    """Per val day: shrunk probs (as a list), class values, tau, price."""
    f, feats, name = ml_frame(round_name, cand), cand["features"], cand["classifier"]
    out = []
    for start in range(0, len(days), ML_STEP):
        block = days[start:start + ML_STEP]
        past = f[f["date"] < block[0]].reset_index(drop=True)
        rows = f[f["date"].isin(block)].reset_index(drop=True)
        assert past["date"].max() < block[0] and rows["date"].max() <= pd.Timestamp(VAL_END)
        tuned = tune(past, feats, name)
        q, value = fit_shrunk_probs(past, rows, feats, name, tuned)
        price = grid_price(rows, q, value, tuned["tau"])
        for i, r in rows.iterrows():
            out.append({"date": r["date"], "y_price": r["y_price"], "naive": r["close"], "pred": price[i],
                        "q": q[i].tolist(), "value": value.tolist(), "tau": tuned["tau"],
                        "params": json.dumps(tuned["params"]), "shrink": tuned["shrink"]})
    return pd.DataFrame(out)


def cnn_walk_forward(round_name: str, cfg: dict, days: list) -> pd.DataFrame:
    from advanc.cnn.task1_session.clean import fit_predict, samples
    s, last = samples(round_name, cfg["interval"], cfg["n_bars"])
    out = []
    for start in range(0, len(days), CNN_STEP):
        block = [d for d in days[start:start + CNN_STEP] if d in last.index]
        price = fit_predict(s, last, cfg, block[0], block)
        for d, p in zip(block, price):
            out.append({"date": d, "pred": p})
    return pd.DataFrame(out)


def _job(args):
    warnings.filterwarnings("ignore")
    round_name, kind, spec = args
    name = "CNN" if kind == "cnn" else spec["classifier"]
    cache = OUT / "cache" / f"{round_name}_{name}.pkl"
    key = json.dumps(spec, sort_keys=True, default=str)
    if cache.exists():
        hit = pd.read_pickle(cache)
        if hit.attrs.get("spec") == key:
            return round_name, name, hit
    days = val_days(round_name)
    df = cnn_walk_forward(round_name, spec, days) if kind == "cnn" else ml_walk_forward(round_name, spec, days)
    df.attrs["spec"] = key
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return round_name, name, df


def score(y, pred, naive, rng) -> dict:
    y, pred, naive = (np.asarray(v, dtype=float) for v in (y, pred, naive))
    r = np.sqrt(np.mean((y - pred) ** 2)) / np.sqrt(np.mean((y - naive) ** 2))
    idx = np.arange(len(y))
    boot = []
    for _ in range(2000):
        s = rng.choice(idx, len(idx))
        boot.append(np.sqrt(np.mean((y[s] - pred[s]) ** 2)) / np.sqrt(np.mean((y[s] - naive[s]) ** 2)))
    move = pred - naive
    luck = np.mean([np.sqrt(np.mean((y - naive - rng.permutation(move)) ** 2)) / np.sqrt(np.mean((y - naive) ** 2)) <= r
                    for _ in range(2000)])
    return {"val_ratio": r, "dm_p": diebold_mariano(y, pred, naive)["p_value"], "boot_lo": np.percentile(boot, 5),
            "boot_hi": np.percentile(boot, 95), "luck_p": float(luck), "days_moved": int(np.count_nonzero(move))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--skip-cnn", action="store_true")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    cands = {r: json.loads((RESULTS_DIR / "select" / f"{r}.json").read_text())["candidates"] for r in ROUNDS}
    jobs = [(r, "ml", c) for r in ROUNDS for c in cands[r]]
    if not args.skip_cnn:
        jobs += [(r, "cnn", json.loads((CNN_RESULTS / f"{r}.json").read_text())["chosen"]) for r in ROUNDS]
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        results = list(ex.map(_job, jobs))

    rng = np.random.default_rng(0)
    config, lines, preds = {}, [f"# {TICKER} Task 1 finalists on val ({TRAIN_END} < day <= {VAL_END})", "",
                                "Written by `finalists.py`. `val_ratio` = RMSE / naive RMSE. `boot` = 90% bootstrap "
                                "interval. `luck_p` = share of random reshuffles of the same moves that do as well.", ""], []
    for r in ROUNDS:
        res = {name: df.set_index("date") for rr, name, df in results if rr == r}
        ml_names = [c["classifier"] for c in cands[r]]
        base = res[ml_names[0]]
        y, naive = base["y_price"], base["naive"]
        table = {name: res[name]["pred"].reindex(y.index) for name in res}
        # the average of the three classifiers: mean probabilities, mean class values, median tau
        common = y.index
        q = np.mean([np.vstack(res[n].loc[common, "q"].values) for n in ml_names], axis=0)
        value = np.mean([np.vstack(res[n].loc[common, "value"].values) for n in ml_names], axis=0)
        tau = np.median([res[n].loc[common, "tau"].values for n in ml_names], axis=0)
        tick = np.array([tick_size(x) for x in naive])
        e = (q * value).sum(axis=1)
        table["Average"] = pd.Series(naive.values + tick * np.sign(e) * np.maximum(0, np.ceil(np.abs(e) - tau)), index=common)
        rows = []
        for name, pred in table.items():
            ok = pred.notna()
            sc = score(y[ok], pred[ok], naive[ok], rng)
            rows.append({"finalist": name, "days": int(ok.sum()), **sc})
            preds.append(pd.DataFrame({"round": r, "finalist": name, "date": y.index, "y_price": y.values,
                                       "naive": naive.values, "pred": pred.values}))
        df = pd.DataFrame(rows).sort_values("val_ratio").reset_index(drop=True)
        win = df.iloc[0]
        lines += [f"## {r} round", "", md_table(df), ""]
        if win["val_ratio"] >= 1.0:
            config[r] = {"method": "naive", "val_ratio": 1.0, "reason": "no finalist beat naive on val"}
        elif win["finalist"] == "CNN":
            cfg = json.loads((CNN_RESULTS / f"{r}.json").read_text())["chosen"]
            config[r] = {"method": "cnn", **{k: cfg[k] for k in ("interval", "n_bars", "lr")}, "refit_every_days": CNN_STEP}
        elif win["finalist"] == "Average":
            config[r] = {"method": "average", "members": cands[r]}
        else:
            config[r] = {"method": "ml", **next(c for c in cands[r] if c["classifier"] == win["finalist"])}
        config[r].update({"chosen_on": f"val {TRAIN_END}..{VAL_END}", "val_ratio": float(win["val_ratio"]),
                          "val_dm_p": float(win["dm_p"]) if win["finalist"] != "naive" else None,
                          "val_boot": [float(win["boot_lo"]), float(win["boot_hi"])]})
        lines += [f"**{r}: {config[r]['method']} ({win['finalist']})**, val {win['val_ratio']:.3f}", ""]
    (OUT / "config.json").write_text(json.dumps(config, indent=2, default=str))
    (OUT / "VAL.md").write_text("\n".join(lines))
    pd.concat(preds).to_csv(OUT / "val_predictions.csv", index=False)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
