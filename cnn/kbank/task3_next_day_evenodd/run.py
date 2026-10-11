"""
cnn/kbank/task3_next_day_evenodd/run.py
-------------------------------------------------------------------------
Task 3 (Next-Day) ด้วย 2D CNN: ณ สิ้นวัน t ทาย "หลักบาทของราคาปิดจริงพรุ่งนี้ floor(Close_Raw) เป็นเลขคู่หรือคี่" (1 = คู่, 0 = คี่) จากรูปราคาย้อนหลัง
3-Fold Rolling Walk-Forward (เหมือน task3_next_day_evenodd เดิม):
  Fold 1: Train 2021-2023 -> Test 2024 | Fold 2: Train 2022-2024 -> Test 2025 | Fold 3: Train 2023-2025 -> Test 2026
  - Embargo 5 วัน ระหว่าง Train/Test และ Inner-Train/Inner-Val
  - Inner-Train 80% / Inner-Val 20%: ฝึก CNN บนรูปทั้ง 4 แบบ + early stopping -> เลือกแบบรูปที่ val loss ต่ำสุด
  - ฝึกใหม่บน Train-Full แล้วทดสอบบน Test ครั้งเดียว | เทียบ Naive Majority (ทายคลาสที่เจอบ่อยสุดใน train ทุกวัน)
Output:
  backtest/  oos_predictions_KBANK.csv, wfv_splits, fold_summary, model_comparison, yearly diagnostic
  plots/     confusion matrix, yearly diagnostic, model comparison, training curves, conv filters, feature maps
  models/    โมเดล Fold 3 (production) + ตารางโครงสร้าง CNN
  README.md  ส่วนผลลัพธ์อัปเดตอัตโนมัติ
ใช้: <python ของ venv CNN> cnn/kbank/task3_next_day_evenodd/run.py
-------------------------------------------------------------------------
"""

import glob
import os
import sys
import time

import numpy as np
import pandas as pd

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
CNN_DIR = os.path.dirname(os.path.dirname(TASK_DIR))
PROJECT_ROOT = os.path.dirname(CNN_DIR)
for p in (PROJECT_ROOT, CNN_DIR, TASK_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.cnn_model import save_artifact                     # noqa: E402
from common.metrics import class_metrics, confusion            # noqa: E402
from common.report import md_table, update_readme              # noqa: E402
from common.splits import split_table                          # noqa: E402
from common.trainer import MAX_EPOCHS, PATIENCE, SEEDS         # noqa: E402
from common.wfv import run_walk_forward                        # noqa: E402
from features import CLASS_LABELS, KIND, load_task3_dataset    # noqa: E402
from models import architecture_report, get_task3_cnn_candidates  # noqa: E402
from visualization import (plot_confusion_matrix, plot_conv_filters, plot_feature_maps,  # noqa: E402
                           plot_method_comparison, plot_training_curves, plot_yearly_evenodd)
from backtest import analyze_evenodd_errors_for_ticker       # noqa: E402

TICKER = "KBANK"
TITLE = "Task 3 Next-Day Even/Odd (CNN)"
COLS = ["Test Acc (%)", "Balanced Acc (%)", "F1-Score (%)", "Precision (%)", "Recall (%)", "AUC", "Naive Majority (%)", "p-value"]


def main():
    t0 = time.time()
    out_bt, out_plots, out_models = (os.path.join(TASK_DIR, d) for d in ("backtest", "plots", "models"))
    for d in (out_bt, out_plots, out_models):
        os.makedirs(d, exist_ok=True)
    print(f"\n{'=' * 75}\n🎲 TASK 3 (NEXT-DAY EVEN/ODD) CNN: 3-FOLD ROLLING WALK-FORWARD - [{TICKER}]\n{'=' * 75}")

    # 1. โหลดรูป + target
    data, table = load_task3_dataset(TICKER)
    methods = list(data)
    y_all = data[methods[0]]["y"]
    print(f" 📂 {len(table)} รูปต่อแบบ ({table['Date'].iloc[0]:%Y-%m-%d} .. {table['Date'].iloc[-1]:%Y-%m-%d}) | "
          f"เลขคู่ {y_all.mean() * 100:.1f}%")
    print(f" 🧠 Candidates: {list(get_task3_cnn_candidates())} | seeds={SEEDS}, max epochs={MAX_EPOCHS}, patience={PATIENCE}")

    # 2. Train / Val / Test
    splits = split_table(table["Date"].values)
    splits.to_csv(os.path.join(out_bt, f"wfv_splits_{TICKER}.csv"), index=False)
    print("\n📅 Train / Val / Test ของแต่ละ fold:\n" + splits.to_string(index=False))

    # 3. Walk-Forward
    results = run_walk_forward(data, KIND)

    # 4. วัดผลบน Test
    fold_rows, oos_parts, comp = [], [], {m: {} for m in methods}
    for r in results:
        s, w = r["split"], r["winner"]
        te, y_tr = s["test"], y_all[s["train_full"]]
        y_te = y_all[te].astype(int)
        for m in methods:
            comp[m][f"Fold {s['fold']}"] = class_metrics(y_te, r["test_pred"][m], y_tr)[0]["Balanced Acc (%)"]
        prob = r["test_pred"][w]
        met, pred = class_metrics(y_te, prob, y_tr)
        print(f"   🎯 {s['label']} CNN-{w}: Acc = {met['Test Acc (%)']:.1f}% | Bal Acc = {met['Balanced Acc (%)']:.1f}% | "
              f"F1 = {met['F1-Score (%)']:.1f}% | AUC = {met['AUC']:.3f} | Naive Majority = {met['Naive Majority (%)']:.1f}%")
        fold_rows.append({"Fold": s["label"], "Train Days": len(s["train_full"]), "Test Days": len(te),
                          "Winner (Inner-Val)": f"CNN-{w}", "Inner-Val Loss": r["inner"][w]["val_loss"], **met})
        nxt = table["Y_Close_Next"].values[te]
        raw_nxt = table["Y_Close_Raw_Next"].values[te]
        oos_parts.append(pd.DataFrame({
            "Date": table["Date"].iloc[te].dt.strftime("%Y-%m-%d").values,
            "Close_Current": np.round(table["Close_Current"].values[te], 4), "Y_Close_Next": np.round(nxt, 4),
            "Y_Close_Raw_Next": raw_nxt, "Baht_Floor_Next": np.floor(raw_nxt).astype(int), "Actual_EvenOdd": y_te,
            "Prob_Even": np.round(prob, 4), "Pred_EvenOdd": pred,
            "Correct": (pred == y_te).astype(int), "Fold": s["fold"], "Winner_Model": f"CNN-{w}"}))

    df_fold = pd.DataFrame(fold_rows)
    oos = pd.concat(oos_parts, ignore_index=True)
    oos.to_csv(os.path.join(out_bt, f"oos_predictions_{TICKER}.csv"), index=False)
    df_fold.to_csv(os.path.join(out_bt, f"fold_summary_{TICKER}.csv"), index=False)

    chosen = {m: ",".join(str(r["split"]["fold"]) for r in results if r["winner"] == m) for m in methods}
    df_comp = pd.DataFrame(comp).T
    df_comp["Avg"] = df_comp.mean(axis=1)
    df_comp["Chosen (folds)"] = pd.Series(chosen)
    df_comp.to_csv(os.path.join(out_bt, f"model_comparison_{TICKER}.csv"))

    print(f"\n{'=' * 85}\n📊 SUMMARY [{TICKER}]\n{'=' * 85}")
    print(df_fold[["Fold", "Winner (Inner-Val)"] + COLS].to_string(index=False))
    print(f"  ⭐ Mean: Acc = {df_fold['Test Acc (%)'].mean():.1f}% (Naive Majority {df_fold['Naive Majority (%)'].mean():.1f}%) | "
          f"Bal Acc = {df_fold['Balanced Acc (%)'].mean():.1f}% | AUC = {df_fold['AUC'].mean():.3f} | OOS {len(oos)} วัน")

    # 5. กราฟ
    fold3 = results[-1]
    w3 = fold3["winner"]
    final3 = fold3["final"][w3]
    x_last = (data[w3]["X"][fold3["split"]["test"][-1]] - final3["mu"]) / final3["sd"]
    cm = confusion(oos["Actual_EvenOdd"], oos["Pred_EvenOdd"])
    all_met = class_metrics(oos["Actual_EvenOdd"].values, oos["Prob_Even"].values, oos["Actual_EvenOdd"].values)[0]
    plot_confusion_matrix(cm, CLASS_LABELS, {k: all_met[k] for k in ("Test Acc (%)", "Balanced Acc (%)", "F1-Score (%)",
                                                                      "Precision (%)", "Recall (%)")},
                          os.path.join(out_plots, f"{TICKER}_cm_evenodd_next_day.png"),
                          f"{TICKER} Task 3 CNN: confusion matrix, OOS {len(oos)} days (2024-2026)")
    plot_method_comparison(df_comp, "Test Balanced Acc (%)", os.path.join(out_plots, f"{TICKER}_model_comparison.png"),
                           f"{TICKER} Task 3 CNN: test balanced accuracy by image type", baseline=50.0,
                           baseline_label="Naive / random (balanced acc)")
    plot_training_curves(results, TICKER, TITLE, os.path.join(out_plots, f"{TICKER}_training_curves.png"))
    plot_conv_filters(final3["models"][0], os.path.join(out_plots, f"{TICKER}_conv1_filters.png"),
                      f"{TICKER} Task 3: learned 3x3 filters of conv1 (Fold 3 model, CNN-{w3})")
    plot_feature_maps(final3["models"][0], x_last, w3, os.path.join(out_plots, f"{TICKER}_feature_maps.png"),
                      f"{TICKER} Task 3: feature maps for {oos['Date'].iloc[-1]} (CNN-{w3}, Fold 3 model)")

    # 6. บันทึกโมเดล Fold 3 + โครงสร้าง
    for old in glob.glob(os.path.join(out_models, f"{TICKER}_task3_cnn_*.pt")):
        os.remove(old)
    art_path = os.path.join(out_models, f"{TICKER}_task3_cnn_{w3}_fold3.pt")
    save_artifact(art_path, final3, w3, data[w3]["X"].shape[-2:], task="task3_next_day_evenodd", kind=KIND,
                  target="Y_EvenOdd_Next", train_end=fold3["split"]["train_end"])
    arch = architecture_report({m: data[m]["X"].shape[-2:] for m in methods})
    with open(os.path.join(out_models, f"architecture_{TICKER}.md"), "w", encoding="utf-8") as f:
        f.write(f"# โครงสร้าง CNN ({TICKER} Task 3)\n\n{arch}")
    print(f" 💾 Saved Fold 3 model: {os.path.relpath(art_path, PROJECT_ROOT)}")

    # 7. Diagnostic รายปี (รวมสัดส่วนราคาที่ตรงช่องราคา SET)
    yearly = analyze_evenodd_errors_for_ticker(TICKER, oos, out_bt)
    plot_yearly_evenodd(yearly, TICKER, os.path.join(out_plots, f"{TICKER}_yearly_diagnostic.png"))

    # 8. README
    show = df_fold[["Fold", "Winner (Inner-Val)"] + COLS].copy()
    show.loc[len(show)] = ["**Mean**", ""] + [df_fold[c].mean() for c in COLS]
    comp_show = df_comp.reset_index().rename(columns={"index": "แบบรูป"})
    comp_show["แบบรูป"] = "CNN-" + comp_show["แบบรูป"]
    body = f"""_อัปเดตอัตโนมัติโดย run.py · {pd.Timestamp.now():%Y-%m-%d %H:%M} · seeds={SEEDS}, max epochs={MAX_EPOCHS}, patience={PATIENCE}_

### ผลบน Test ของแบบรูปที่ชนะ Inner-Val (OOS {len(oos)} วัน)
{md_table(show, fmt="{:.2f}")}

### เทียบ CNN บนรูปแต่ละแบบ (Test Balanced Accuracy % · ใช้ดูเท่านั้น ไม่ได้ใช้เลือกโมเดล)
{md_table(comp_show, fmt="{:.2f}")}

### รายปี: สัดส่วนเลขคู่, ความแม่น, สัดส่วนราคาดิบที่ตรงช่องราคา SET (ควร = 100%) และวันที่ราคาลงท้าย .50
{md_table(yearly, fmt="{:.1f}")}

### กราฟ
![confusion matrix](plots/{TICKER}_cm_evenodd_next_day.png)
![yearly](plots/{TICKER}_yearly_diagnostic.png)
![model comparison](plots/{TICKER}_model_comparison.png)
![training curves](plots/{TICKER}_training_curves.png)
![conv1 filters](plots/{TICKER}_conv1_filters.png)
![feature maps](plots/{TICKER}_feature_maps.png)
"""
    update_readme(os.path.join(TASK_DIR, "README.md"), body)
    print(f"\n ✅ เสร็จใน {(time.time() - t0) / 60:.1f} นาที | README.md อัปเดตแล้ว")


if __name__ == "__main__":
    main()
