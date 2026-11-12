"""Score the picture-CNN with accuracy / F1 / MCC and compare with Logistic (k=0) on the SAME rows.
Usage: python3 analyze_candle.py candle_out/candle_predictions.csv sweep_predictions.csv
Needs only numpy + pandas."""
import sys
import numpy as np, pandas as pd
cnn = pd.read_csv(sys.argv[1]); sw = pd.read_csv(sys.argv[2])
lg = sw[(sw.k == 0) & (sw.model == "logreg")]
key = ["stock", "session", "date"]
m = cnn.merge(lg[key + ["pred", "prob"]].rename(columns={"pred": "pred_lr", "prob": "prob_lr"}), on=key, how="left")
const = pd.Series(0, index=m.index)
HOLD0, HOLD1 = "2026-10-29", "2026-11-06"
m["period"] = np.where(m.date <= "2026-10-28", "DEV", np.where(m.date <= HOLD1, "HOLDOUT", "LATER"))

def mcc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = ((y == 1) & (p == 1)).sum(); tn = ((y == 0) & (p == 0)).sum(); fp = ((y == 0) & (p == 1)).sum(); fn = ((y == 1) & (p == 0)).sum()
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return (tp * tn - fp * fn) / den if den else 0.0
def f1(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = ((y == 1) & (p == 1)).sum(); fp = ((y == 0) & (p == 1)).sum(); fn = ((y == 1) & (p == 0)).sum()
    return 100 * 2 * tp / (2 * tp + fp + fn) if tp else 0.0
def boot_mcc(g, col, n=2000, seed=0):
    rng = np.random.default_rng(seed); days = g.date.unique(); by = {d: g[g.date == d] for d in days}; out = []
    for _ in range(n):
        s = pd.concat([by[d] for d in rng.choice(days, len(days))]); out.append(mcc(s.y, s[col]))
    return np.percentile(out, [2.5, 97.5])

rows = []
for per in ["DEV", "HOLDOUT", "LATER", "ALL"]:
    g = m if per == "ALL" else m[m.period == per]
    if len(g) == 0: continue
    for name, col in [("picture-CNN", "pred"), ("Logistic k=0", "pred_lr")]:
        h = g.dropna(subset=[col]); lo, hi = boot_mcc(h, col)
        rows.append(dict(period=per, model=name, n=len(h), acc=round((h.y == h[col]).mean() * 100, 1), F1_up=round(f1(h.y, h[col]), 1),
                         MCC=round(mcc(h.y, h[col]), 3), MCC_lo=round(lo, 3), MCC_hi=round(hi, 3), predicted_up_pct=round(h[col].mean() * 100)))
    rows.append(dict(period=per, model="always not up", n=len(g), acc=round((g.y == 0).mean() * 100, 1), F1_up=0.0, MCC=0.0, MCC_lo=0, MCC_hi=0, predicted_up_pct=0))
    rows.append(dict(period=per, model="always up", n=len(g), acc=round((g.y == 1).mean() * 100, 1), F1_up=round(f1(g.y, np.ones(len(g))), 1), MCC=0.0, MCC_lo=0, MCC_hi=0, predicted_up_pct=100))
res = pd.DataFrame(rows); pd.set_option("display.width", 200); print(res.to_string(index=False))
res.to_csv("candle_summary.csv", index=False)
dev = res[(res.period == "DEV") & (res.model == "picture-CNN")].iloc[0]; hold = res[(res.period == "HOLDOUT") & (res.model == "picture-CNN")]
ok = dev.MCC_lo > 0 and len(hold) and hold.iloc[0].MCC > 0
print("\nPredeclared rule: DEV MCC interval above 0 AND HOLDOUT MCC > 0  ->", "SIGNAL" if ok else "NO SIGNAL (report as such)")
