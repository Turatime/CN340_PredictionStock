"""Leakage audit: change ONLY future bars of one day and check which features move.

Expected:
  * afternoon-model features of day D   do NOT change when D's afternoon bars are edited
  * morning-model   features of day D   do NOT change either (they only use D-1 and earlier)
  * morning-model   features of day D+1 DO change (they legitimately use D's afternoon)   <- control
"""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from dataset import build

HERE = Path(__file__).resolve().parent


def find_data(ticker):
    for base in (HERE / "data", HERE):
        p = base / f"{ticker}_5m.csv"
        if p.exists():
            return p
    raise FileNotFoundError(ticker)


def perturb(src, dst, date, hm_from):
    d = pd.read_csv(src)
    t = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Bangkok")
    m = (t.dt.date == date) & ((t.dt.hour * 60 + t.dt.minute) >= hm_from)
    for c in ["open", "high", "low", "close"]:
        d.loc[m, c] = d.loc[m, c] * 1.7          # wild afternoon move
    d.loc[m, "volume"] = d.loc[m, "volume"] * 9
    d.to_csv(dst, index=False)


all_ok = True
for tk in ["KBANK", "ADVANC"]:
    src = find_data(tk)
    base = build(str(src))
    target = base["afternoon"]["dates"][40]
    tmp = Path(tempfile.gettempdir()) / f"{tk}_pert.csv"
    perturb(src, tmp, target, 835)               # change ONLY today's afternoon bars (13:55 onwards)
    pert = build(str(tmp))
    i = base["afternoon"]["dates"].index(target)
    ok_a = np.allclose(base["afternoon"]["X"][i], pert["afternoon"]["X"][i]) and np.allclose(base["afternoon"]["seq"][i], pert["afternoon"]["seq"][i])
    j = base["morning"]["dates"].index(target)
    ok_m = np.allclose(base["morning"]["X"][j], pert["morning"]["X"][j]) and np.allclose(base["morning"]["seq"][j], pert["morning"]["seq"][j])
    changed = not np.allclose(base["morning"]["X"][j + 1], pert["morning"]["X"][j + 1])
    took_effect = not np.isclose(base["summary"].loc[target, "a_close"], pert["summary"].loc[target, "a_close"])
    ok = ok_a and ok_m and changed and took_effect
    all_ok &= ok
    print(f"{tk} [{target}]: afternoon feats unchanged={ok_a} | morning feats unchanged={ok_m} | "
          f"next-morning feats changed (control, expected True)={changed} | perturbation took effect={took_effect} -> {'PASS' if ok else 'FAIL'}")
print("AUDIT", "PASS" if all_ok else "FAIL")
