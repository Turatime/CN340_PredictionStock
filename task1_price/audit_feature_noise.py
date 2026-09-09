# task1_price/audit_feature_noise.py
"""
task1_price/audit_feature_noise.py
-------------------------------------------------------------------------
ระบบวินิจฉัยและสแกนหาสัญญาณรบกวน (Feature Noise Diagnostic) เฉพาะ Task 1 (Price Regression)
เครื่องมือ:
1. Multicollinearity Matrix (|r| >= 0.85) ดักจับฟีเจอร์ที่ซ้ำซ้อนกันเอง
2. Mutual Information (MI Ranking) หาความสัมพันธ์กับ Y_Price_Return
3. Drop-Column (Leave-One-Out) Test ทดสอบตัดออกทีละตัวบน Validation Set (วัดผลด้วย RMSE บาท)
4. สร้างภาพสรุปการวินิจฉัย Noise บันทึกลง plots/{TICKER}_feature_noise_audit.png
-------------------------------------------------------------------------
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mean_squared_error

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from features.task_features import build_features, get_feature_columns
from models.model_factory import get_task1_models


def plot_noise_audit_task1(ticker: str, mi_series: pd.Series, drop_results: list, high_corr_pairs: list, output_path: str):
    """สร้างภาพกราฟการวินิจฉัย Noise 2 มิติ (Mutual Information + Leave-One-Out Δ RMSE)"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, max(7.0, len(mi_series) * 0.38)), dpi=300)
    
    # --- 1. Left Subplot: Mutual Information ---
    sorted_mi = mi_series.sort_values(ascending=True)
    mi_colors = []
    for val in sorted_mi.values:
        if val <= 0.005:
            mi_colors.append("#dc3545")  # Red: Noise / Zero Signal
        elif val <= 0.02:
            mi_colors.append("#ffaa00")  # Amber: Weak Signal
        else:
            mi_colors.append("#007bff")  # Blue: Strong Signal
            
    bars1 = ax1.barh(sorted_mi.index, sorted_mi.values, color=mi_colors, edgecolor="#333333", linewidth=0.6)
    ax1.set_title(f"[{ticker}] 1. Mutual Information with Y_Price_Return\n(Higher is Stronger Information)", fontsize=11, fontweight="bold", pad=12)
    ax1.set_xlabel("Mutual Information Score", fontsize=10, fontweight="bold")
    ax1.grid(True, axis="x", linestyle=":", alpha=0.6)
    
    # Values on bars
    for bar in bars1:
        w = bar.get_width()
        ax1.text(w + max(sorted_mi.values) * 0.015, bar.get_y() + bar.get_height()/2, f"{w:.4f}",
                 va="center", ha="left", fontsize=7.5, color="#222222")
    ax1.set_xlim(0, max(sorted_mi.values) * 1.18)

    # --- 2. Right Subplot: Leave-One-Out Impact (Δ RMSE) ---
    df_drop = pd.DataFrame(drop_results)
    df_drop = df_drop.sort_values(by="diff", ascending=True)  # Harmful (negative diff) at top
    
    drop_colors = []
    for diff in df_drop["diff"].values:
        if diff < -0.005:
            drop_colors.append("#dc3545")  # Red: Harmful Noise (ตัดออกแล้ว RMSE ลดลง)
        elif diff <= 0.005:
            drop_colors.append("#ffbb33")  # Yellow: Neutral / Redundant
        else:
            drop_colors.append("#28a745")  # Green: Essential Signal (ตัดออกแล้ว RMSE พุ่งขึ้น)
            
    bars2 = ax2.barh(df_drop["feature"], df_drop["diff"], color=drop_colors, edgecolor="#333333", linewidth=0.6)
    ax2.axvline(0, color="#333333", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.set_title(f"[{ticker}] 2. Leave-One-Out Degradation Impact (Δ Val RMSE)\n(Left = Harmful Noise | Right = Essential Signal)", fontsize=11, fontweight="bold", pad=12)
    ax2.set_xlabel("Change in RMSE (THB) when Feature is Omitted", fontsize=10, fontweight="bold")
    min_diff = df_drop["diff"].min()
    max_diff = df_drop["diff"].max()
    x_left = min(min_diff * 1.45, -0.012)
    x_right = max(max_diff * 1.35, 0.012)
    ax2.set_xlim(x_left, x_right)

    # Values on bars
    for bar in bars2:
        w = bar.get_width()
        span = x_right - x_left
        pos_x = w + (span * 0.015 if w >= 0 else -span * 0.015)
        align = "left" if w >= 0 else "right"
        ax2.text(pos_x, bar.get_y() + bar.get_height()/2, f"{w:+.4f} THB",
                 va="center", ha=align, fontsize=7.5, color="#222222")

    # Legend / Callout box for High Multicollinearity (placed in ax1 empty lower-right space)
    corr_text = "[!] Multicollinearity (|r| >= 0.85):\n"
    if high_corr_pairs:
        for f1, f2, r in high_corr_pairs[:4]:
            corr_text += f"- {f1} <-> {f2} ({r:.2f})\n"
    else:
        corr_text += "- None (> 0.85)\n"
    corr_text += "\nLegend:\n[+] Essential Signal\n[=] Neutral / Redundant\n[-] Harmful Noise"

    ax1.text(0.97, 0.05, corr_text, transform=ax1.transAxes, fontsize=8.0,
             verticalalignment="bottom", horizontalalignment="right",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#ffffff", edgecolor="#dc3545", alpha=0.95))

    plt.suptitle(f"[{ticker}] TASK 1: FEATURE NOISE & REDUNDANCY AUDIT REPORT", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path)
    plt.close()
    print(f" 🖼️ Saved Feature Noise Audit Chart: {output_path}")


def audit_task1(ticker: str = "KBANK"):
    print(f"\n" + "="*75)
    print(f"📈 [TASK 1: PRICE REGRESSION] FEATURE NOISE AUDIT: [{ticker}]")
    print("="*75)

    train_csv = os.path.join(DATA_DIR, f"{ticker}_train_2021_2024.csv")
    val_csv = os.path.join(DATA_DIR, f"{ticker}_val_2025_Jan_Oct.csv")

    df_train_raw = pd.read_csv(train_csv)
    df_val_raw = pd.read_csv(val_csv)

    tick_size = 0.50 if ticker == "ADVANC" else 1.00
    df_train = build_features(df_train_raw, tick_size=tick_size)
    df_val = build_features(df_val_raw, tick_size=tick_size)
    features = get_feature_columns(ticker)

    X_train = df_train[features]
    y_train_ret = df_train["Y_Price_Return"]
    y_train_p = df_train["Y_Price"]
    close_prev_tr = df_train["Close_prev"]

    X_val = df_val[features]
    y_val_ret = df_val["Y_Price_Return"]
    y_val_p = df_val["Y_Price"]
    close_prev_val = df_val["Close_prev"]

    # 1. Multicollinearity Check (|r| >= 0.85)
    corr_matrix = X_train.corr().abs()
    high_corr_pairs = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            f1, f2 = features[i], features[j]
            r = corr_matrix.loc[f1, f2]
            if r >= 0.85:
                high_corr_pairs.append((f1, f2, r))

    print(f"\n1️⃣ MULTICOLLINEARITY & REDUNDANCY AUDIT (|r| >= 0.85):")
    if high_corr_pairs:
        for f1, f2, r in sorted(high_corr_pairs, key=lambda x: x[2], reverse=True):
            print(f"  ⚠️ คู่ซ้ำซ้อน: {f1:20s} <--> {f2:20s} (Correlation = {r:.3f})")
    else:
        print("  🟢 ไม่พบคู่ตัวแปรที่มีความซ้ำซ้อนเกิน 0.85")

    # 2. Mutual Information with Target Return
    mi = mutual_info_regression(X_train, y_train_ret, random_state=42)
    mi_series = pd.Series(mi, index=features).sort_values()

    print(f"\n2️⃣ MUTUAL INFORMATION (MI) RANKING (Signal with Target):")
    for f_name, score in mi_series.items():
        tag = "🔴 [Zero Signal/Noise]" if score <= 0.005 else ("🟡 [Weak]" if score <= 0.02 else "🟢 [Signal]")
        print(f"  • {f_name:22s} : MI = {score:.5f}  {tag}")

    # 3. Drop-Column Impact Test on Winner Model
    models = get_task1_models(ticker=ticker)
    winner_name = "CatBoost" if ticker == "KBANK" else "RandomForest"
    base_model = models[winner_name]

    base_model.fit(X_train, y_train_ret)
    pred_base_ret = base_model.predict(X_val)
    pred_base_price = close_prev_val * (1.0 + pred_base_ret)
    base_val_rmse = np.sqrt(mean_squared_error(y_val_p, pred_base_price))

    print(f"\n3️⃣ DROP-COLUMN (LEAVE-ONE-OUT) TEST (Winner: {winner_name}):")
    print(f"  * Baseline Val RMSE (ใช้ครบทุกตัว): {base_val_rmse:.4f} บาท")
    print("  " + "-"*75)
    print("  ตัด Feature ตัวนี้ออก | Val RMSE หลังตัด | ผลต่าง (Δ RMSE) | การประเมินสถานะ")
    print("  " + "-"*75)

    drop_results = []
    for col in features:
        sub_cols = [c for c in features if c != col]
        m = get_task1_models(ticker=ticker)[winner_name]
        m.fit(X_train[sub_cols], y_train_ret)
        p_ret = m.predict(X_val[sub_cols])
        p_price = close_prev_val * (1.0 + p_ret)
        sub_rmse = np.sqrt(mean_squared_error(y_val_p, p_price))
        diff = sub_rmse - base_val_rmse

        if diff < -0.005:
            tag = "🔴 [HARMFUL NOISE! ตัดออกแล้วแม่นขึ้น]"
        elif diff <= 0.005:
            tag = "🟡 [NEUTRAL NOISE / ส่วนเกิน]"
        else:
            tag = "🟢 [ESSENTIAL SIGNAL / ตัวหลัก]"

        print(f"  ตัด {col:20s} | {sub_rmse:.4f} บาท     | {diff:+.4f} บ.      | {tag}")
        drop_results.append({"feature": col, "sub_rmse": sub_rmse, "diff": diff, "tag": tag})
    print("  " + "-"*75)

    # 4. Save visualization image
    chart_file = os.path.join(PLOTS_DIR, f"{ticker}_feature_noise_audit.png")
    plot_noise_audit_task1(ticker, mi_series, drop_results, high_corr_pairs, chart_file)


if __name__ == "__main__":
    for t in ["KBANK", "ADVANC"]:
        audit_task1(t)
