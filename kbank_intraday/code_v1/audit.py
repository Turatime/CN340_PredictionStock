"""Audit: (1) leakage perturbation test  (2) recompute metrics independently from saved predictions."""
import numpy as np, pandas as pd, glob
from dataset import build, load_bars

def perturb(src, dst, date, hm_from):
    d = pd.read_csv(src)
    t = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Bangkok")
    m = (t.dt.date == date) & ((t.dt.hour * 60 + t.dt.minute) >= hm_from)
    for c in ["open", "high", "low", "close"]:
        d.loc[m, c] = d.loc[m, c] * 1.7          # wild afternoon move
    d.loc[m, "volume"] = d.loc[m, "volume"] * 9
    d.to_csv(dst, index=False)

for tk in ["KBANK", "ADVANC"]:
    base = build(f"{tk}_5m.csv")
    dates = base["afternoon"]["dates"]
    target = dates[40]
    perturb(f"{tk}_5m.csv", f"/tmp/{tk}_pert.csv", target, 835)   # change ONLY today's afternoon bars
    pert = build(f"/tmp/{tk}_pert.csv")
    # afternoon model: features/sequence for `target` must NOT change (afternoon bars not known at 13:00)
    i = base["afternoon"]["dates"].index(target)
    ok_a = np.allclose(base["afternoon"]["X"][i], pert["afternoon"]["X"][i]) and np.allclose(base["afternoon"]["seq"][i], pert["afternoon"]["seq"][i])
    # morning model: features for `target` (needs yesterday and before) must NOT change either
    j = base["morning"]["dates"].index(target)
    ok_m = np.allclose(base["morning"]["X"][j], pert["morning"]["X"][j]) and np.allclose(base["morning"]["seq"][j], pert["morning"]["seq"][j])
    # control: NEXT day's morning features SHOULD change (they legitimately use today's afternoon)
    nxt = base["morning"]["dates"][j + 1]
    jn = j + 1
    changed = not np.allclose(base["morning"]["X"][jn], pert["morning"]["X"][jn])
    # label of target afternoon should change (control that the perturbation actually did something)
    lab_changed = base["afternoon"]["y"][i] != pert["afternoon"]["y"][i] or not np.isclose(base["summary"].loc[target, "a_close"], pert["summary"].loc[target, "a_close"])
    print(f"{tk}: afternoon feats unchanged={ok_a} | morning feats unchanged={ok_m} | next-morning feats changed (expected True)={changed} | perturbation took effect={lab_changed}")

# independent metric recomputation
for f in sorted(glob.glob("results/*_predictions.csv")):
    t = pd.read_csv(f)
    y = t.y_true.values
    out = []
    for k in ["always_not_up", "prev_label", "logreg", "ann", "cnn"]:
        p = t[f"pred_{k}"].values
        tp = ((p == 1) & (y == 1)).sum(); fp = ((p == 1) & (y == 0)).sum(); fn = ((p == 0) & (y == 1)).sum()
        out.append(f"{k}: acc={np.mean(p==y):.3f} f1={2*tp/max(2*tp+fp+fn,1):.3f}")
    print(f.split('/')[-1], "| n=", len(t), "|", "; ".join(out))
