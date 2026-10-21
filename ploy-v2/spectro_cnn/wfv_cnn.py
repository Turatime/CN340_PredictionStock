"""
Spectrogram (CWT) + CNN under the team's 3-fold rolling walk-forward (vendor_wfv/wfv_team.py).

Same folds, same embargo mechanics, same inner 80/20 split, same threshold grid, same row
alignment as the ML branch. Per fold:
  1. slice train/test with wfv_team.slice_fold (drops last EMBARGO rows of train)
  2. inner split (wfv_team.inner_split): CNN trained on inner-train, early-stopped on inner-val
     -> best epoch per seed, inner-val predictions (Task 2/3 threshold, Task 4 cap/hurdles)
  3. refit on the FULL embargoed train window for the median best epoch (no val, no peeking)
  4. predict the test year once.
Image channels are standardised with statistics of the training set used at each stage.

Embargo: 5 (team) = main result; 63 (strict) = no 64-day image window overlaps across train/test.

Usage: python spectro_cnn/wfv_cnn.py [--embargo 5|63] [--seeds 5]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pywt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "src", HERE, HERE / "vendor_wfv"):
    sys.path.insert(0, str(p))
import config  # noqa: E402
import wfv_team as W  # noqa: E402
from cnn import fit_fixed, fit_one, sigmoid  # noqa: E402
from evaluation import evaluate_classification, evaluate_regression  # noqa: E402
from spectro import CHANNELS, SCALES, WAVELET, WIN, _z  # noqa: E402

TICKER = "ADVANC"
RESULTS = HERE / "results"
GRID = np.arange(0.30, 0.71, 0.025)


# ----------------------------- images on the raw series -----------------------------
def build_images(ticker):
    raw = pd.read_csv(config.RAW_DATA_DIR / config.RAW_FILENAME_TEMPLATE.format(ticker=ticker), parse_dates=["Date"])
    raw = raw.sort_values("Date").reset_index(drop=True)
    raw["return_1d"] = raw["Close"].pct_change()
    raw["dlogvol"] = np.log1p(raw["Volume"]).diff()
    raw["range_pct"] = (raw["High"] - raw["Low"]) / raw["Close"]
    imgs = {}
    for end in range(WIN, len(raw)):                    # row 0 has NaN return -> first full window ends at row WIN
        chans = []
        for c in CHANNELS:
            x = raw[c].to_numpy()[end - WIN + 1:end + 1]
            assert not np.isnan(x).any()
            coef, _ = pywt.cwt(_z(x), SCALES, WAVELET)
            chans.append(np.abs(coef))
        imgs[raw["Date"].iloc[end]] = np.stack(chans).astype(np.float32)   # uses rows <= end only
    return imgs


def with_images(df, imgs):
    keep = df["Date"].isin(imgs.keys()).to_numpy()
    d = df[keep].reset_index(drop=True)
    X = np.stack([imgs[t] for t in d["Date"]])
    return d, X


def standardise(Xfit, *others):
    mu = Xfit.mean(axis=(0, 2, 3), keepdims=True)
    sd = Xfit.std(axis=(0, 2, 3), keepdims=True) + 1e-8
    return [((a - mu) / sd).astype(np.float32) for a in (Xfit, *others)]


def aux3(d):
    c = d["Close"].to_numpy()
    return np.stack([np.round(c) % 2, c - np.floor(c)], axis=1).astype(np.float32)


def best_thr(y, p):
    best, bt = -1.0, 0.5
    for t in GRID:
        f = evaluate_classification(y, (p >= t).astype(int))["F1"]
        if f > best:
            best, bt = f, float(t)
    return bt


def ens(runs, key, fn=lambda z: z):
    return np.mean([fn(r[key]) for r in runs], axis=0)


# ----------------------------------- per fold -----------------------------------
def run_fold(full, imgs, fold, n_seeds, pool_t=8):
    tr_w, te_w = W.slice_fold(full, fold)
    tr_w, Xtr_raw = with_images(tr_w, imgs)
    te_w, Xte_raw = with_images(te_w, imgs)
    n_in = int(len(tr_w) * W.INNER_TRAIN_FRACTION)
    in_end = max(n_in - W.EMBARGO_DAYS, 1)
    # same row logic as wfv_team.inner_split, applied on the image-bearing rows
    itr, iva = tr_w.iloc[:in_end].reset_index(drop=True), tr_w.iloc[n_in:].reset_index(drop=True)
    Xi_tr_raw, Xi_va_raw = Xtr_raw[:in_end], Xtr_raw[n_in:]

    def lab(d):
        c = d["Close"].to_numpy()
        pn = d[config.TARGET_CLOSE_PRICE].to_numpy()
        return dict(c=c, pn=pn, ret=(pn - c) / c, up=d[config.TARGET_UP_DOWN].to_numpy(), eo=d[config.TARGET_EVEN_ODD].to_numpy())

    L_in, L_iv, L_full, L_te = lab(itr), lab(iva), lab(tr_w), lab(te_w)
    # inner-stage images (stats from inner-train) and refit-stage images (stats from full train)
    Xa_tr, Xa_va = standardise(Xi_tr_raw, Xi_va_raw)
    Xb_tr, Xb_te = standardise(Xtr_raw, Xte_raw)
    A_in, A_iv, A_full, A_te = aux3(itr), aux3(iva), aux3(tr_w), aux3(te_w)

    out = {"fold": fold["fold"], "test_year": fold["test_start"][:4], "n_train": len(tr_w), "n_inner_train": len(itr),
           "n_inner_val": len(iva), "n_test": len(te_w), "winner": "CNN"}

    # ---- Task 1
    mu, sd = L_in["ret"].mean(), L_in["ret"].std()
    mu2, sd2 = L_full["ret"].mean(), L_full["ret"].std()
    runs = [fit_one("reg", Xa_tr, ((L_in["ret"] - mu) / sd).astype(np.float32), Xa_va, ((L_iv["ret"] - mu) / sd).astype(np.float32),
                    Xa_va[:1], seed=s, pool_t=pool_t) for s in range(n_seeds)]
    ep = max(3, int(np.median([r["epoch"] for r in runs])))
    inner_pred = ens(runs, "val") * sd + mu
    fin = [fit_fixed("reg", Xb_tr, ((L_full["ret"] - mu2) / sd2).astype(np.float32), Xb_te, seed=s, epochs=ep, pool_t=pool_t) for s in range(n_seeds)]
    pred_ret = ens(fin, "test") * sd2 + mu2
    m1 = evaluate_regression(L_te["pn"], L_te["c"] * (1 + pred_ret))
    base1 = evaluate_regression(L_te["pn"], L_te["c"])
    t1 = {**out, "epochs": ep, **m1, "_dates": te_w["Date"].values, "_pred_return": pred_ret, "_actual_return": L_te["ret"],
          "_close_today": L_te["c"], "_actual_price": L_te["pn"], "_inner_pred_return": inner_pred, "_inner_actual_return": L_iv["ret"],
          "_baseline_MAE": base1["MAE"]}

    # ---- Task 2
    y, yv = L_in["up"], L_iv["up"]
    pw = (y == 0).sum() / max((y == 1).sum(), 1)
    runs = [fit_one("clf", Xa_tr, y, Xa_va, yv, Xa_va[:1], seed=s, pos_weight=pw, pool_t=pool_t) for s in range(n_seeds)]
    ep = max(3, int(np.median([r["epoch"] for r in runs])))
    q_in = ens(runs, "val", sigmoid)
    thr = best_thr(yv.astype(int), q_in)
    yf = L_full["up"]
    pwf = (yf == 0).sum() / max((yf == 1).sum(), 1)
    fin = [fit_fixed("clf", Xb_tr, yf, Xb_te, seed=s, epochs=ep, pos_weight=pwf, pool_t=pool_t) for s in range(n_seeds)]
    q_te = ens(fin, "test", sigmoid)
    yt = L_te["up"].astype(int)
    m2 = evaluate_classification(yt, (q_te >= thr).astype(int))
    b2 = evaluate_classification(yt, np.ones_like(yt))
    t2 = {**out, "epochs": ep, "threshold": thr, **m2, "_dates": te_w["Date"].values, "_proba_up": q_te,
          "_inner_proba_up": q_in, "_inner_actual_return": L_iv["ret"], "_baseline_F1": b2["F1"], "_baseline_Acc": b2["Accuracy"]}

    # ---- Task 3
    y, yv = L_in["eo"], L_iv["eo"]
    runs = [fit_one("clf", Xa_tr, y, Xa_va, yv, Xa_va[:1], A_in, A_iv, A_iv[:1], seed=s, pool_t=pool_t) for s in range(n_seeds)]
    ep = max(3, int(np.median([r["epoch"] for r in runs])))
    q_in = ens(runs, "val", sigmoid)
    thr3 = best_thr(yv.astype(int), q_in)
    fin = [fit_fixed("clf", Xb_tr, L_full["eo"], Xb_te, A_full, A_te, seed=s, epochs=ep, pool_t=pool_t) for s in range(n_seeds)]
    q3 = ens(fin, "test", sigmoid)
    y3 = L_te["eo"].astype(int)
    m3 = evaluate_classification(y3, (q3 >= thr3).astype(int))
    maj = int(round(L_full["eo"].mean()))
    b3 = evaluate_classification(y3, np.full_like(y3, maj))
    t3 = {**out, "epochs": ep, "threshold": thr3, **m3, "_baseline_F1": b3["F1"], "_baseline_Acc": b3["Accuracy"]}
    return t1, t2, t3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embargo", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--pool_t", type=int, default=8)
    a = ap.parse_args()
    W.EMBARGO_DAYS = a.embargo
    RESULTS.mkdir(exist_ok=True)
    full = W.load_full_series(TICKER)
    imgs = build_images(TICKER)
    res = {"t1": [], "t2": [], "t3": []}
    for f in W.FOLDS:
        t1, t2, t3 = run_fold(full, imgs, f, a.seeds, a.pool_t)
        for k, v in zip(("t1", "t2", "t3"), (t1, t2, t3)):
            res[k].append(v)
        print(f"[embargo {a.embargo}] fold {f['fold']} test {t1['test_year']}: n_train={t1['n_train']} n_test={t1['n_test']} | "
              f"T1 MAE {t1['MAE']:.3f} (no-change {t1['_baseline_MAE']:.3f}) | T2 acc {t2['Accuracy']:.1f} F1 {t2['F1']:.1f} thr {t2['threshold']:.3f} "
              f"(always-up {t2['_baseline_Acc']:.1f}/{t2['_baseline_F1']:.1f}) | T3 acc {t3['Accuracy']:.1f} (majority {t3['_baseline_Acc']:.1f})", flush=True)
    rows = []
    for k, name in (("t1", "T1 price"), ("t2", "T2 direction"), ("t3", "T3 even/odd")):
        for r in res[k]:
            rows.append({"Task": name, "embargo": a.embargo, **{x: y for x, y in r.items() if not x.startswith("_")},
                         **{x[1:]: y for x, y in r.items() if x in ("_baseline_MAE", "_baseline_F1", "_baseline_Acc")}})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"wfv_cnn_{TICKER}_embargo{a.embargo}_per_fold.csv", index=False)
    print(df.drop(columns=["winner"]).round(3).to_string(index=False))
    import pickle
    keep = {k: [{x: y for x, y in r.items() if x.startswith("_") or x in ("fold", "threshold", "winner")} for r in v] for k, v in res.items()}
    with open(RESULTS / f"wfv_cnn_{TICKER}_embargo{a.embargo}_preds.pkl", "wb") as fh:
        pickle.dump(keep, fh)


if __name__ == "__main__":
    main()
