"""
cnn/common/wfv.py
-------------------------------------------------------------------------
Walk-Forward ของ CNN (ขั้นตอนเดียวกับ run.py ของ task เดิม แต่ "โมเดลผู้เข้าแข่งขัน" = CNN บนรูปแต่ละแบบ)
ต่อ 1 fold:
  1) ฝึก CNN ของทุกแบบรูปบน Inner-Train (ทุก seed) + early stopping บน Inner-Val
  2) เลือกแบบรูปผู้ชนะ = Inner-Val loss เฉลี่ยต่ำสุด (ไม่ดู Test)
  3) ฝึกใหม่บน Train-Full ด้วยจำนวน epoch จากข้อ 1 แล้วทำนาย Test ครั้งเดียว
     (แบบรูปที่ไม่ชนะก็ทำนาย Test ด้วย แต่ใช้ทำกราฟเทียบเท่านั้น เหมือน model comparison ของ task เดิม)
- Normalize รูปด้วย mean/std ของชุดที่ใช้ฝึกเท่านั้น
- Task 1: standardize target ด้วย mean/std ของชุดฝึก แล้วแปลงกลับตอนทำนาย
-------------------------------------------------------------------------
"""

import numpy as np

from .splits import wfv_splits
from .trainer import SEEDS, predict, train_one


def _stats(X, y, idx, kind):
    mu, sd = float(X[idx].mean()), float(X[idx].std()) + 1e-8
    if kind == "reg":
        return mu, sd, float(y[idx].mean()), float(y[idx].std()) + 1e-12
    return mu, sd, 0.0, 1.0


def run_walk_forward(data, kind, seeds=SEEDS, log=print):
    """
    data: {method: {"X": (N,1,H,W), "y": (N,), "dates": (N,)}} ทุก method ต้องมีวันที่ชุดเดียวกัน
    คืน list ต่อ fold: split, ผล inner-val ของทุกแบบรูป, ผู้ชนะ, คำทำนาย Test, โมเดลสุดท้าย
    """
    methods = list(data)
    dates = data[methods[0]]["dates"]
    y = data[methods[0]]["y"].astype(np.float32)
    for m in methods:
        assert np.array_equal(data[m]["dates"], dates) and np.array_equal(data[m]["y"], data[methods[0]]["y"])

    results = []
    for s in wfv_splits(dates):
        log(f"\n▶️ [FOLD {s['fold']}/3] {s['label']}: Inner-Train {len(s['inner_train'])} | "
            f"Inner-Val {len(s['inner_val'])} | Train-Full {len(s['train_full'])} | Test {len(s['test'])} days")

        inner = {}
        it, iv = s["inner_train"], s["inner_val"]
        for m in methods:
            X = data[m]["X"]
            mu, sd, ymu, ysd = _stats(X, y, it, kind)
            fits = [train_one((X[it] - mu) / sd, (y[it] - ymu) / ysd, kind, seed,
                              (X[iv] - mu) / sd, (y[iv] - ymu) / ysd) for seed in range(seeds)]
            inner[m] = {"val_loss": float(np.mean([f["best_val"] for f in fits])),
                        "best_epoch": int(np.median([f["best_epoch"] for f in fits])),
                        "history": fits[0]["history"], "best_epoch_seed0": fits[0]["best_epoch"]}
            log(f"   • CNN-{m:6s} Inner-Val loss = {inner[m]['val_loss']:.4f} (best epoch ≈ {inner[m]['best_epoch']})")
        winner = min(methods, key=lambda m: inner[m]["val_loss"])
        log(f"   🏆 Inner Validation Winner: CNN-{winner}")

        test_pred, final = {}, {}
        tf, te = s["train_full"], s["test"]
        for m in methods:
            X = data[m]["X"]
            mu, sd, ymu, ysd = _stats(X, y, tf, kind)
            models = [train_one((X[tf] - mu) / sd, (y[tf] - ymu) / ysd, kind, seed,
                                epochs=inner[m]["best_epoch"])["model"] for seed in range(seeds)]
            p = predict(models, (X[te] - mu) / sd, kind)
            test_pred[m] = p * ysd + ymu if kind == "reg" else p
            final[m] = {"models": models, "mu": mu, "sd": sd, "ymu": ymu, "ysd": ysd}
        results.append({"split": s, "inner": inner, "winner": winner, "test_pred": test_pred, "final": final})
    return results
