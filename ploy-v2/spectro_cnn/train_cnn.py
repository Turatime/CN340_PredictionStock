"""
Spectrogram + CNN for Tasks 1-3 (ADVANC). Same targets, same train/val/test dates and
same metrics as the ML branch (src/train_task{1,2,3}_*.py).

Task 1  next-day close : CNN predicts next-day % RETURN, converted back with
                         pred_price = close_today * (1 + pred_return)   (same as ML)
Task 2  next-day up/down: CNN outputs P(up); positive class weighted like the ML
                         'balanced' models; decision threshold tuned on VAL
                         (grid 0.30-0.70, best F1 -- the same metric the ML winner uses)
Task 3  next-day even/odd of the rounded close: CNN + 2 scalar inputs about today's close
                         (parity of today's rounded close, fractional part), threshold 0.5

Discipline: fit on TRAIN only; VAL picks the epoch (early stopping) and the Task-2
threshold; TEST is only predicted, once, with the frozen models. Each task averages N_SEEDS
networks.

Usage:
    python spectro_cnn/train_cnn.py [--mode team|strict] [--ticker ADVANC] [--seeds 5]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import config  # noqa: E402
from evaluation import evaluate_classification, evaluate_regression, format_metrics  # noqa: E402
from cnn import fit_one, sigmoid  # noqa: E402
from spectro import build_all, select_samples  # noqa: E402

RESULTS = HERE / "results"
THRESH_GRID = np.round(np.arange(0.30, 0.701, 0.01), 2)


def best_threshold(y, proba):
    """Max F1 on val; ties -> closest to 0.5."""
    best = None
    for t in THRESH_GRID:
        f1 = evaluate_classification(y, (proba >= t).astype(int))["F1"]
        key = (f1, -abs(t - 0.5))
        if best is None or key > best[0]:
            best = (key, float(t))
    return best[1]


def prepare(ticker: str, mode: str):
    df, X, idx = build_all(ticker)
    masks = select_samples(df, idx, mode)
    close = df["Close"].to_numpy()[idx]
    lab = {
        "price_next": df[config.TARGET_CLOSE_PRICE].to_numpy()[idx],
        "up": df[config.TARGET_UP_DOWN].to_numpy()[idx],
        "eo": df[config.TARGET_EVEN_ODD].to_numpy()[idx],
    }
    for k, v in lab.items():
        used = np.zeros(len(idx), bool)
        for m in masks.values():
            used |= m
        assert not np.isnan(v[used]).any(), f"NaN label {k}"
    ret = (lab["price_next"] - close) / close
    aux3 = np.stack([(np.round(close) % 2), close - np.floor(close)], axis=1).astype(np.float32)

    # per-channel standardisation fitted on TRAIN images only
    tr = masks["train"]
    mu = X[tr].mean(axis=(0, 2, 3), keepdims=True)
    sd = X[tr].std(axis=(0, 2, 3), keepdims=True) + 1e-8
    Xn = ((X - mu) / sd).astype(np.float32)
    return dict(df=df, idx=idx, X=Xn, masks=masks, close=close, ret=ret, lab=lab, aux3=aux3,
                dates=df["Date"].to_numpy()[idx])


def run(ticker="ADVANC", mode="team", n_seeds=5, verbose=True, pool_t=8):
    P = prepare(ticker, mode)
    m, X, close = P["masks"], P["X"], P["close"]
    tr, va, te = m["train"], m["val"], m["test"]
    if verbose:
        print(f"[{ticker} / {mode}] samples: train={tr.sum()} val={va.sum()} test={te.sum()} | "
              f"image tensor {X.shape[1:]}  train {P['dates'][tr][0]!s:.10} .. {P['dates'][tr][-1]!s:.10} | "
              f"val {P['dates'][va][0]!s:.10} .. {P['dates'][va][-1]!s:.10} | test {P['dates'][te][0]!s:.10} .. {P['dates'][te][-1]!s:.10}")

    rows, out = [], {}

    def add(task, name, split, metrics):
        rows.append({"Ticker": ticker, "Mode": mode, "Task": task, "Model": name, "Split": split, **metrics})

    # ------------------------------ Task 1 ------------------------------
    r_mu, r_sd = P["ret"][tr].mean(), P["ret"][tr].std()
    y = ((P["ret"] - r_mu) / r_sd).astype(np.float32)
    runs = [fit_one("reg", X[tr], y[tr], X[va], y[va], X[te], seed=s, pool_t=pool_t) for s in range(n_seeds)]
    pv = np.mean([r["val"] for r in runs], axis=0) * r_sd + r_mu
    pt = np.mean([r["test"] for r in runs], axis=0) * r_sd + r_mu
    t1_epochs = [r["epoch"] for r in runs]
    for split, mask, pred in (("val", va, pv), ("test", te, pt)):
        true_price = P["lab"]["price_next"][mask]
        add("T1 price", "CNN", split, evaluate_regression(true_price, close[mask] * (1 + pred)))
        add("T1 price", "No-change baseline", split, evaluate_regression(true_price, close[mask]))
    out["t1"] = {
        "dates": P["dates"][va], "close_val": close[va], "actual_price": P["lab"]["price_next"][va],
        "models": {"CNN": {"pred_return": pv}}, "best_model_name": "CNN",
        "test": {"dates": P["dates"][te], "close": close[te], "actual_price": P["lab"]["price_next"][te],
                 "pred_return": {"CNN": pt}},
    }

    # ------------------------------ Task 2 ------------------------------
    y2 = P["lab"]["up"]
    n_up, n_dn = (y2[tr] == 1).sum(), (y2[tr] == 0).sum()
    runs = [fit_one("clf", X[tr], y2[tr], X[va], y2[va], X[te], seed=s, pos_weight=n_dn / n_up, pool_t=pool_t) for s in range(n_seeds)]
    qv = np.mean([sigmoid(r["val"]) for r in runs], axis=0)
    qt = np.mean([sigmoid(r["test"]) for r in runs], axis=0)
    thr = best_threshold(y2[va], qv)
    t2_epochs = [r["epoch"] for r in runs]
    for split, mask, q in (("val", va, qv), ("test", te, qt)):
        yy = y2[mask].astype(int)
        add("T2 direction", f"CNN (thr={thr:.2f} tuned on val)", split, evaluate_classification(yy, (q >= thr).astype(int)))
        add("T2 direction", "CNN (thr=0.50)", split, evaluate_classification(yy, (q >= 0.5).astype(int)))
        add("T2 direction", "Always-up baseline", split, evaluate_classification(yy, np.ones_like(yy)))
    out["t2"] = {
        "dates": P["dates"][va], "models": {"CNN": {"proba_up": qv}}, "best_model_name": "CNN",
        "test": {"dates": P["dates"][te], "close": close[te], "proba_up": {"CNN": qt}},
        "threshold": thr,
    }

    # ------------------------------ Task 3 ------------------------------
    y3 = P["lab"]["eo"]
    A = P["aux3"]
    runs = [fit_one("clf", X[tr], y3[tr], X[va], y3[va], X[te], A[tr], A[va], A[te], seed=s, pool_t=pool_t) for s in range(n_seeds)]
    sv = np.mean([sigmoid(r["val"]) for r in runs], axis=0)
    st = np.mean([sigmoid(r["test"]) for r in runs], axis=0)
    t3_epochs = [r["epoch"] for r in runs]
    maj = int(round(y3[tr].mean()))
    for split, mask, s_ in (("val", va, sv), ("test", te, st)):
        yy = y3[mask].astype(int)
        add("T3 even/odd", "CNN (thr=0.50)", split, evaluate_classification(yy, (s_ >= 0.5).astype(int)))
        add("T3 even/odd", f"Train-majority baseline (always {maj})", split, evaluate_classification(yy, np.full_like(yy, maj)))
        add("T3 even/odd", "Same-parity-as-today baseline", split,
            evaluate_classification(yy, (A[mask][:, 0] == 0).astype(int)))  # label 1 = even rounded price
    out["t3"] = {"dates": P["dates"][va], "proba_even_val": sv, "proba_even_test": st}

    res = pd.DataFrame(rows)
    res["Epochs_best_per_seed"] = ""
    res.loc[res["Task"].eq("T1 price") & res["Model"].eq("CNN"), "Epochs_best_per_seed"] = str(t1_epochs)
    res.loc[res["Task"].eq("T2 direction") & res["Model"].str.startswith("CNN (thr=0.5"), "Epochs_best_per_seed"] = str(t2_epochs)
    res.loc[res["Task"].eq("T3 even/odd") & res["Model"].eq("CNN (thr=0.50)"), "Epochs_best_per_seed"] = str(t3_epochs)
    out["results"] = res
    out["samples"] = {k: int(v.sum()) for k, v in m.items()}

    # per-day predictions, handy for the report
    preds = []
    for split, mask, pr, q2, q3 in (("val", va, pv, qv, sv), ("test", te, pt, qt, st)):
        preds.append(pd.DataFrame({"Date": P["dates"][mask], "Split": split, "Close": close[mask],
                                   "Actual_Next_Close": P["lab"]["price_next"][mask], "CNN_pred_return": pr,
                                   "CNN_P_up": q2, "Actual_Up": y2[mask], "CNN_P_even": q3, "Actual_Even": y3[mask]}))
    out["predictions"] = pd.concat(preds, ignore_index=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="team", choices=["team", "strict"])
    ap.add_argument("--ticker", default="ADVANC")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--pool_t", type=int, default=8, help="time slots kept before the head (1 = v1 global pooling)")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    out = run(a.ticker, a.mode, a.seeds, pool_t=a.pool_t)
    res = out["results"]
    res.to_csv(RESULTS / f"cnn_{a.ticker}_{a.mode}_pool{a.pool_t}_tasks123.csv", index=False)
    out["predictions"].to_csv(RESULTS / f"cnn_{a.ticker}_{a.mode}_pool{a.pool_t}_predictions.csv", index=False)
    for (task, split), g in res.groupby(["Task", "Split"], sort=False):
        print(f"\n{task} -- {split}")
        for _, r in g.iterrows():
            met = {k: r[k] for k in ("MAE", "RMSE", "R2", "Accuracy", "Precision", "Recall", "F1") if k in r and pd.notna(r[k])}
            print(f"  {r['Model']:42s} {format_metrics(met)}")


if __name__ == "__main__":
    main()
