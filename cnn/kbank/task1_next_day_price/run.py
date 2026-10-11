"""
cnn/kbank/task1_next_day_price/run.py
-------------------------------------------------------------------------
Task 1 (Next-Day) ด้วย 2D CNN: ณ สิ้นวัน t ทำนายราคาปิดวันถัดไป Close_{t+1} จาก "รูป" ของราคาย้อนหลัง
3-Fold Rolling Walk-Forward (เหมือน task1_next_day_price เดิม):
  Fold 1: Train 2021-2023 -> Test 2024 | Fold 2: Train 2022-2024 -> Test 2025 | Fold 3: Train 2023-2025 -> Test 2026
  - Embargo 5 วัน ระหว่าง Train/Test และ Inner-Train/Inner-Val
  - Inner-Train 80% / Inner-Val 20%: ฝึก CNN บนรูปทั้ง 4 แบบ + early stopping -> เลือกแบบรูปที่ val loss ต่ำสุด
  - ฝึกใหม่บน Train-Full แล้วทดสอบบน Test ครั้งเดียว | เทียบ Naive (No-Change: Close_{t+1} = Close_t)
Output:
  backtest/  oos_predictions_KBANK.csv (ให้ task4 ใช้), wfv_splits, fold_summary, model_comparison, error/break-even
  plots/     actual vs pred, model comparison, training curves, conv filters, feature maps
  models/    โมเดล Fold 3 (production) + ตารางโครงสร้าง CNN
  README.md  ส่วนผลลัพธ์อัปเดตอัตโนมัติ
ใช้: <python ของ venv CNN> cnn/kbank/task1_next_day_price/run.py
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
from common.metrics import price_metrics                       # noqa: E402
from common.report import md_table, update_readme              # noqa: E402
from common.splits import split_table                          # noqa: E402
from common.trainer import MAX_EPOCHS, PATIENCE, SEEDS         # noqa: E402
from common.wfv import run_walk_forward                        # noqa: E402
from features import KIND, load_task1_dataset                  # noqa: E402
from models import architecture_report, get_task1_cnn_candidates  # noqa: E402
from visualization import (plot_actual_vs_pred_price_next_day, plot_conv_filters,  # noqa: E402
                           plot_feature_maps, plot_method_comparison, plot_training_curves)
from backtest import analyze_next_day_errors_for_ticker        # noqa: E402

TICKER = "KBANK"
TITLE = "Task 1 Next-Day Price (CNN)"


def main():
    t0 = time.time()
    out_bt, out_plots, out_models = (os.path.join(TASK_DIR, d) for d in ("backtest", "plots", "models"))
    for d in (out_bt, out_plots, out_models):
        os.makedirs(d, exist_ok=True)
    print(f"\n{'=' * 75}\n🚀 TASK 1 (NEXT-DAY) CNN: 3-FOLD ROLLING WALK-FORWARD - [{TICKER}]\n{'=' * 75}")

    # 1. โหลดรูป + target
    data, table = load_task1_dataset(TICKER)
    methods = list(data)
    print(f" 📂 {len(table)} รูปต่อแบบ ({table['Date'].iloc[0]:%Y-%m-%d} .. {table['Date'].iloc[-1]:%Y-%m-%d})")
    print(f" 🧠 Candidates: {list(get_task1_cnn_candidates())} | seeds={SEEDS}, max epochs={MAX_EPOCHS}, patience={PATIENCE}")

    # 2. Train / Val / Test
    splits = split_table(table["Date"].values)
    splits.to_csv(os.path.join(out_bt, f"wfv_splits_{TICKER}.csv"), index=False)
    print("\n📅 Train / Val / Test ของแต่ละ fold:\n" + splits.to_string(index=False))

    # 3. Walk-Forward: เลือกแบบรูปด้วย Inner-Val -> ฝึก Train-Full -> ทดสอบ Test
    results = run_walk_forward(data, KIND)

    # 4. วัดผลบน Test
    fold_rows, oos_parts, comp = [], [], {m: {} for m in methods}
    for r in results:
        s, w = r["split"], r["winner"]
        te = s["test"]
        close, y_price = table["Close_Current"].values[te], table["Y_Close_Next"].values[te]
        for m in methods:
            comp[m][f"Fold {s['fold']}"] = price_metrics(close, y_price, r["test_pred"][m])[0]["Test RMSE"]
        met, pred_price, a_dir, p_dir = price_metrics(close, y_price, r["test_pred"][w])
        print(f"   🎯 {s['label']} CNN-{w}: RMSE = {met['Test RMSE']:.3f} THB (Naive {met['Naive RMSE']:.3f}) | "
              f"MAE = {met['Test MAE']:.3f} | Dir Acc = {met['Dir Acc (%)']:.1f}%")
        fold_rows.append({"Fold": s["label"], "Train Days": len(s["train_full"]), "Test Days": len(te),
                          "Winner (Inner-Val)": f"CNN-{w}", "Inner-Val Loss": r["inner"][w]["val_loss"], **met})
        oos_parts.append(pd.DataFrame({
            "Date": table["Date"].iloc[te].dt.strftime("%Y-%m-%d").values,
            "Close_Current": np.round(close, 4), "Y_Close_Next": np.round(y_price, 4),
            "Pred_Close_Next": np.round(pred_price, 4), "Abs_Price_Error": np.round(np.abs(y_price - pred_price), 4),
            "Actual_Return_%": np.round((y_price - close) / close * 100, 4),
            "Pred_Return_%": np.round(r["test_pred"][w] * 100, 4),
            "Actual_Direction": a_dir, "Pred_Direction": p_dir, "Direction_Match": (a_dir == p_dir).astype(int),
            "Fold": s["fold"], "Winner_Model": f"CNN-{w}"}))

    df_fold = pd.DataFrame(fold_rows)
    oos = pd.concat(oos_parts, ignore_index=True)
    oos.to_csv(os.path.join(out_bt, f"oos_predictions_{TICKER}.csv"), index=False)
    df_fold.to_csv(os.path.join(out_bt, f"fold_summary_{TICKER}.csv"), index=False)

    chosen = {m: ",".join(str(r["split"]["fold"]) for r in results if r["winner"] == m) for m in methods}
    df_comp = pd.DataFrame(comp).T
    df_comp["Avg"] = df_comp.mean(axis=1)
    df_comp["Chosen (folds)"] = pd.Series(chosen)
    df_comp.to_csv(os.path.join(out_bt, f"model_comparison_{TICKER}.csv"))
    naive_avg = df_fold["Naive RMSE"].mean()

    print(f"\n{'=' * 85}\n📊 SUMMARY [{TICKER}]\n{'=' * 85}")
    print(df_fold[["Fold", "Winner (Inner-Val)", "Test RMSE", "Test MAE", "Dir Acc (%)", "Naive RMSE", "Beat Naive (฿)"]]
          .to_string(index=False))
    print(f"  ⭐ Mean: RMSE = {df_fold['Test RMSE'].mean():.3f} ± {df_fold['Test RMSE'].std():.3f} THB "
          f"(Naive {naive_avg:.3f}) | Dir Acc = {df_fold['Dir Acc (%)'].mean():.1f}% | OOS {len(oos)} วัน")

    # 5. กราฟ
    fold3 = results[-1]
    w3 = fold3["winner"]
    final3 = fold3["final"][w3]
    x_last = (data[w3]["X"][fold3["split"]["test"][-1]] - final3["mu"]) / final3["sd"]
    plot_actual_vs_pred_price_next_day(oos, TICKER, os.path.join(out_plots, f"{TICKER}_actual_vs_pred_price_next_day.png"))
    plot_method_comparison(df_comp, "Test RMSE (THB)", os.path.join(out_plots, f"{TICKER}_model_comparison.png"),
                           f"{TICKER} Task 1 CNN: test RMSE by image type", baseline=naive_avg,
                           baseline_label="Naive (No-Change)", lower_is_better=True)
    plot_training_curves(results, TICKER, TITLE, os.path.join(out_plots, f"{TICKER}_training_curves.png"))
    plot_conv_filters(final3["models"][0], os.path.join(out_plots, f"{TICKER}_conv1_filters.png"),
                      f"{TICKER} Task 1: learned 3x3 filters of conv1 (Fold 3 model, CNN-{w3})")
    plot_feature_maps(final3["models"][0], x_last, w3, os.path.join(out_plots, f"{TICKER}_feature_maps.png"),
                      f"{TICKER} Task 1: feature maps for {oos['Date'].iloc[-1]} (CNN-{w3}, Fold 3 model)")

    # 6. บันทึกโมเดล Fold 3 + โครงสร้าง
    for old in glob.glob(os.path.join(out_models, f"{TICKER}_task1_cnn_*.pt")):
        os.remove(old)
    art_path = os.path.join(out_models, f"{TICKER}_task1_cnn_{w3}_fold3.pt")
    save_artifact(art_path, final3, w3, data[w3]["X"].shape[-2:], task="task1_next_day_price", kind=KIND,
                  target="Y_Return_Next", train_end=fold3["split"]["train_end"])
    arch = architecture_report({m: data[m]["X"].shape[-2:] for m in methods})
    with open(os.path.join(out_models, f"architecture_{TICKER}.md"), "w", encoding="utf-8") as f:
        f.write(f"# โครงสร้าง CNN ({TICKER} Task 1)\n\n{arch}")
    print(f" 💾 Saved Fold 3 model: {os.path.relpath(art_path, PROJECT_ROOT)}")

    # 7. Diagnostic + Break-even
    be = analyze_next_day_errors_for_ticker(TICKER, oos, out_bt)

    # 8. README
    show = df_fold[["Fold", "Winner (Inner-Val)", "Test RMSE", "Test MAE", "Dir Acc (%)", "Naive RMSE", "Beat Naive (฿)"]].copy()
    show.loc[len(show)] = ["**Mean**", "", df_fold["Test RMSE"].mean(), df_fold["Test MAE"].mean(),
                           df_fold["Dir Acc (%)"].mean(), naive_avg, df_fold["Beat Naive (฿)"].mean()]
    comp_show = df_comp.reset_index().rename(columns={"index": "แบบรูป"})
    comp_show["แบบรูป"] = "CNN-" + comp_show["แบบรูป"]
    body = f"""_อัปเดตอัตโนมัติโดย run.py · {pd.Timestamp.now():%Y-%m-%d %H:%M} · seeds={SEEDS}, max epochs={MAX_EPOCHS}, patience={PATIENCE}_

### ผลบน Test ของแบบรูปที่ชนะ Inner-Val (OOS {len(oos)} วัน, หน่วยบาท)
{md_table(show)}

### เทียบ CNN บนรูปแต่ละแบบ (Test RMSE บาท · ใช้ดูเท่านั้น ไม่ได้ใช้เลือกโมเดล)
{md_table(comp_show)}

### Break-even (Long-only ถือข้ามคืน, หักค่าคอม + slippage)
{md_table(be, fmt="{:,.2f}")}

### กราฟ
![actual vs pred](plots/{TICKER}_actual_vs_pred_price_next_day.png)
![model comparison](plots/{TICKER}_model_comparison.png)
![training curves](plots/{TICKER}_training_curves.png)
![conv1 filters](plots/{TICKER}_conv1_filters.png)
![feature maps](plots/{TICKER}_feature_maps.png)
"""
    update_readme(os.path.join(TASK_DIR, "README.md"), body)
    print(f"\n ✅ เสร็จใน {(time.time() - t0) / 60:.1f} นาที | README.md อัปเดตแล้ว")


if __name__ == "__main__":
    main()
