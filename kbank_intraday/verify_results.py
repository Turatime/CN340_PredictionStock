"""Independent re-computation of every reported number from the saved prediction files.

This script does NOT import run_wfv.py's metric functions: accuracy / precision / recall / F1 / per-fold
accuracy are recomputed here from scratch and compared with what the JSON files say.
It also checks the fold structure (train strictly before test, window sizes, every test day used once).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from dataset import build

HERE = Path(__file__).resolve().parent
PRED = ["always_not_up", "always_up", "prev_label", "logreg", "ann", "cnn"]
fails, checks = [], 0


def check(cond, msg):
    global checks
    checks += 1
    if not cond:
        fails.append(msg)


def data_path(tk):
    for base in (HERE / "data", HERE):
        if (base / f"{tk}_5m.csv").exists():
            return base / f"{tk}_5m.csv"


for run_dir in sorted(p for p in (HERE / "results").iterdir() if p.is_dir()):
    for js in sorted(run_dir.glob("*_results.json")):
        res = json.loads(js.read_text())
        tk = js.name.split("_")[0]
        cfg = res.get("_config")
        built = build(str(data_path(tk)))
        for sess in ["afternoon", "morning"]:
            t = pd.read_csv(run_dir / f"{tk}_{sess}_predictions.csv")
            y = t.y_true.to_numpy()
            n = len(y)
            sizes = [f["n_test"] for f in res["_folds"][sess]] if "_folds" in res else None
            if sizes:
                check(sum(sizes) == n, f"{run_dir.name}/{tk}/{sess}: fold sizes do not add up to {n}")
                bounds = np.cumsum([0] + sizes)
            legacy = "_folds" not in res          # run 1 files (first version of the script): fewer baselines, no fold stats
            for k in PRED:
                if f"pred_{k}" not in t.columns:
                    continue
                p = t[f"pred_{k}"].to_numpy()
                tp = sum(1 for a, b in zip(p, y) if a == 1 and b == 1)
                fp = sum(1 for a, b in zip(p, y) if a == 1 and b == 0)
                fn = sum(1 for a, b in zip(p, y) if a == 0 and b == 1)
                acc_ = sum(1 for a, b in zip(p, y) if a == b) / n
                f1_ = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                prec = tp / (tp + fp) if tp + fp else 0.0
                rec = tp / (tp + fn) if tp + fn else 0.0
                j = res[sess][k]
                tag = f"{run_dir.name}/{tk}/{sess}/{k}"
                check(abs(j["acc"] - acc_) < 1e-12, f"{tag}: acc {j['acc']} vs {acc_}")
                check(abs(j["f1_up"] - f1_) < 1e-12, f"{tag}: f1 {j['f1_up']} vs {f1_}")
                check(abs(j["precision"] - prec) < 1e-12 and abs(j["recall"] - rec) < 1e-12, f"{tag}: precision/recall")
                if sizes:
                    per = [np.mean(p[a:b] == y[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
                    check(abs(j["acc_fold_mean"] - np.mean(per)) < 1e-12, f"{tag}: mean of folds")
                    check(abs(j["acc_fold_min"] - min(per)) < 1e-12 and abs(j["acc_fold_max"] - max(per)) < 1e-12, f"{tag}: fold range")
            if not legacy:
                check(res[sess]["coin_flip"]["acc"] == 0.5, f"{run_dir.name}/{tk}/{sess}: coin flip")
            # structure of folds + expected accuracy of "random guess with the training share of ups"
            if "_folds" in res:
                d = built[sess]
                date_to_y = dict(zip([str(x) for x in d["dates"]], d["y"]))
                all_dates = [str(x) for x in d["dates"]]
                exp, seen = [], []
                prev_test_to = None
                for f in res["_folds"][sess]:
                    check(f["train_to"] < f["test_from"], f"{run_dir.name}/{tk}/{sess}: train not before test in fold {f['fold']}")
                    if cfg["window"] == "rolling":
                        check(f["n_train"] == cfg["window_days"], f"{run_dir.name}/{tk}/{sess}: rolling window size fold {f['fold']}")
                    else:
                        check(f["train_from"] == all_dates[0], f"{run_dir.name}/{tk}/{sess}: expanding window start fold {f['fold']}")
                    tr_days = [x for x in all_dates if f["train_from"] <= x <= f["train_to"]]
                    check(len(tr_days) == f["n_train"], f"{run_dir.name}/{tk}/{sess}: n_train fold {f['fold']}")
                    q = np.mean([date_to_y[x] for x in tr_days])
                    te_days = [x for x in all_dates if f["test_from"] <= x <= f["test_to"]]
                    check(len(te_days) == f["n_test"], f"{run_dir.name}/{tk}/{sess}: n_test fold {f['fold']}")
                    exp += [q if date_to_y[x] == 1 else 1 - q for x in te_days]
                    seen += te_days
                check(seen == [str(x) for x in t.date], f"{run_dir.name}/{tk}/{sess}: test days differ from prediction file")
                check(len(set(seen)) == len(seen), f"{run_dir.name}/{tk}/{sess}: a test day is used twice")
                check(abs(res[sess]["random_by_train_share"]["acc"] - np.mean(exp)) < 1e-12, f"{run_dir.name}/{tk}/{sess}: random_by_train_share")
        print(f"checked {run_dir.name}/{js.name}")

print(f"\n{checks} checks, {len(fails)} failures")
for m in fails[:20]:
    print("FAIL:", m)
print("VERIFY", "PASS" if not fails else "FAIL")
sys.exit(1 if fails else 0)
