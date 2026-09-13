"""
task1_price/run_rfe_importance_pruning.py
-------------------------------------------------------------------------
การตัดฟีเจอร์ตามลำดับ % Feature Importance จากน้อยที่สุดไปหามากที่สุด (RFE / Importance Ranking Pruning)
สำหรับโจทย์ Task 1: ทำนายราคาปิด ADVANC
พร้อมระบุชื่อฟีเจอร์ในแต่ละ Step และพล็อตกราฟประสิทธิภาพอย่างละเอียด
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
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots")
BACKTEST_DIR = os.path.join(CURRENT_DIR, "backtest")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(BACKTEST_DIR, exist_ok=True)

if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from features import build_features, get_feature_columns


import traceback

def run_rfe_importance_task1(ticker: str = "ADVANC"):
    try:
        _run_impl(ticker)
    except Exception as e:
        with open(os.path.join(CURRENT_DIR, "error.log"), "w") as f:
            traceback.print_exc(file=f)
        raise

def _run_impl(ticker: str = "ADVANC"):
    print("=" * 75)
    print(f"🔍 [TASK 1: PRICE] RFE / FEATURE IMPORTANCE PRUNING: [{ticker}]")
    print("=" * 75)

    train_csv = os.path.join(DATA_DIR, f"{ticker}_train_2021_2024.csv")
    val_csv = os.path.join(DATA_DIR, f"{ticker}_val_2025_jan_oct.csv")

    df_train_raw = pd.read_csv(train_csv)
    df_val_raw = pd.read_csv(val_csv)

    tick_size = 0.50 if ticker == "ADVANC" else 1.00
    df_train = build_features(df_train_raw, tick_size=tick_size)
    df_val = build_features(df_val_raw, tick_size=tick_size)

    feature_cols = get_feature_columns(ticker).copy()
    n_features = len(feature_cols)

    X_train = df_train[feature_cols].values
    y_train_ret = df_train['Y_Price_Return'].values
    y_train_price = df_train['Y_Price'].values
    close_prev_train = df_train['Close_prev'].values

    X_val = df_val[feature_cols].values
    y_val_price = df_val['Y_Price'].values
    close_prev_val = df_val['Close_prev'].values

    # 1. เทรนโมเดลแชมเปียน (RandomForest) บนฟีเจอร์ครบ 20 ตัวเพื่อดึง % Feature Importance
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    rf_full = RandomForestRegressor(n_estimators=250, max_depth=5, min_samples_split=4, random_state=42, n_jobs=-1)
    rf_full.fit(X_train_scaled, y_train_ret)

    importances = rf_full.feature_importances_
    importances_pct = (importances / np.sum(importances)) * 100.0

    df_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance_pct': importances_pct
    }).sort_values('importance_pct', ascending=True)  # เรียงจากน้อยไปมาก (ตัวแรกคือน้อยสุดที่จะถูกตัดก่อน)

    print("\n📊 1. การจัดอันดับ % Feature Importance (เรียงจากน้อยสุด -> มากสุด เพื่อเตรียมตัดออก):")
    print("-" * 75)
    print(f"{'Rank':<5} | {'Feature Name':<25} | {'Importance (%)':<15} | {'Elimination Order'}")
    print("-" * 75)
    for idx, row in enumerate(df_importance.itertuples(), 1):
        print(f"#{idx:<4} | {row.feature:<25} | {row.importance_pct:6.2f}%         | Step {idx} (ตัดออกลำดับที่ {idx})")
    print("-" * 75)

    # 2. เริ่มการตัดออกทีละตัวตามลำดับ % น้อยสุด -> มากสุด (Step-by-Step Pruning)
    pruning_order = df_importance['feature'].tolist()
    
    steps_records = []
    current_features = feature_cols.copy()

    # Step 0: ครบ 20 ฟีเจอร์
    pred_val_ret = rf_full.predict(X_val_scaled)
    pred_val_price = close_prev_val * (1.0 + pred_val_ret)
    rmse_step0 = np.sqrt(mean_squared_error(y_val_price, pred_val_price))

    steps_records.append({
        'step': 0,
        'removed_feature': '(None - Full 20 Features)',
        'importance_pct': 0.0,
        'k_features': len(current_features),
        'val_rmse': rmse_step0,
        'diff_from_base': 0.0,
        'status': 'Baseline (All Features)'
    })

    print(f"\n🚀 Step  0: ใช้ครบ {len(current_features)} ฟีเจอร์ -> Val RMSE = {rmse_step0:.3f} บาท (Baseline)")

    for step_num, feat_to_remove in enumerate(pruning_order[:-1], 1):
        feat_pct = df_importance.loc[df_importance['feature'] == feat_to_remove, 'importance_pct'].values[0]
        current_features.remove(feat_to_remove)
        
        # คัดเลือกเฉพาะคอลัมน์ที่เหลือ
        feat_indices = [feature_cols.index(f) for f in current_features]
        X_tr_sub = X_train_scaled[:, feat_indices]
        X_v_sub = X_val_scaled[:, feat_indices]

        # เทรนใหม่บนชุดฟีเจอร์ที่เหลือ
        rf_sub = RandomForestRegressor(n_estimators=250, max_depth=5, min_samples_split=4, random_state=42, n_jobs=-1)
        rf_sub.fit(X_tr_sub, y_train_ret)

        pred_v_ret = rf_sub.predict(X_v_sub)
        pred_v_price = close_prev_val * (1.0 + pred_v_ret)
        val_rmse = np.sqrt(mean_squared_error(y_val_price, pred_v_price))

        diff_from_base = val_rmse - rmse_step0
        status_str = "🟢 ดีขึ้น (ลด Error)" if diff_from_base < 0 else "🔴 แย่ลง (Error เพิ่ม)"

        steps_records.append({
            'step': step_num,
            'removed_feature': feat_to_remove,
            'importance_pct': feat_pct,
            'k_features': len(current_features),
            'val_rmse': val_rmse,
            'diff_from_base': diff_from_base,
            'status': status_str
        })

        print(f"Step {step_num:2d}: ตัดออก -> {feat_to_remove:<24} ({feat_pct:5.2f}%) | เหลือ {len(current_features):2d} ฟีเจอร์ | Val RMSE = {val_rmse:.3f} บาท ({diff_from_base:+.3f} บ.) {status_str}")

    df_results = pd.DataFrame(steps_records)
    best_step_row = df_results.loc[df_results['val_rmse'].idxmin()]

    # บันทึก Markdown Table
    md_table_path = os.path.join(PLOTS_DIR, f"{ticker}_rfe_results_table.md")
    with open(md_table_path, "w", encoding="utf-8") as f:
        f.write(f"# 📊 ผลการตัดฟีเจอร์ตาม % Feature Importance จากน้อยสุดไปหามากสุด [{ticker}]\n\n")
        f.write("| Step | ฟีเจอร์ที่ตัดออก (Removed Feature) | Importance (%) | ฟีเจอร์ที่เหลือ (k) | Validation RMSE (บาท) | ส่วนต่างจากเดิม (Δ RMSE) | สถานะ |\n")
        f.write("| :---: | :--- | :---: | :---: | :---: | :---: | :--- |\n")
        for row in df_results.itertuples():
            f.write(f"| {row.step} | `{row.removed_feature}` | {row.importance_pct:.2f}% | {row.k_features} | **{row.val_rmse:.3f}** | {row.diff_from_base:+.3f} | {row.status} |\n")
        f.write(f"\n\n**🏆 จุดที่ตัดแล้วทำผลงานได้ดีที่สุด:** Step {int(best_step_row['step'])} (เหลือ {int(best_step_row['k_features'])} ฟีเจอร์ | Val RMSE = {best_step_row['val_rmse']:.3f} บาท)\n")

    print("\n" + "=" * 75)
    print(f"🏆 จุดที่ดีที่สุด (Optimal Sweet Spot): Step {int(best_step_row['step'])}")
    print(f"• ตัดฟีเจอร์ที่มีผลน้อยสุดทิ้งไป {int(best_step_row['step'])} ตัว")
    print(f"• เหลือฟีเจอร์สำคัญ {int(best_step_row['k_features'])} ตัว")
    print(f"• ทำ Validation RMSE ต่ำสุด = {best_step_row['val_rmse']:.3f} บาท")
    print("=" * 75)

    # บันทึกไฟล์ CSV สรุปผล
    csv_out = os.path.join(BACKTEST_DIR, f"rfe_importance_ranking_{ticker}.csv")
    df_results.to_csv(csv_out, index=False)
    print(f"\n💾 Saved Report CSV: {csv_out}")

    # 3. พล็อตกราฟ 2 มิติอย่างละเอียด พร้อมระบุชื่อ Feature ในกราฟ
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8.5), dpi=300)

    # Panel 1 (ซ้าย): ใส่เลขหน้าฟีเจอร์ เช่น "#1 ROC_1D", "#2 Lag2_Return"
    df_importance['feature_label'] = [f"#{i+1} {f}" for i, f in enumerate(df_importance['feature'])]
    bars = ax1.barh(df_importance['feature_label'], df_importance['importance_pct'], 
                    color='#42A5F5', edgecolor='#1565C0', linewidth=0.8)
    
    # ไฮไลต์สีแท่งที่ถูกตัดแล้วทำให้ RMSE ดีขึ้น
    optimal_cut_step = int(best_step_row['step'])
    for i, bar in enumerate(bars):
        if i < optimal_cut_step:
            bar.set_color('#EF5350')  # สีแดง = ตัวที่ควรตัดออก (Noise / ลำดับต้นๆ)
            bar.set_edgecolor('#B71C1C')
        else:
            bar.set_color('#66BB6A')  # สีเขียว = ตัวที่มีประโยชน์สูงที่ควรเก็บไว้
            bar.set_edgecolor('#1B5E20')

    ax1.set_title(f"[{ticker}] 1. Feature Importance (%) & Elimination Order\n(Red = Pruned First | Green = Retained Essential Signals)", 
                  fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlabel("Feature Importance (%)", fontsize=11, fontweight='bold')
    ax1.grid(True, axis='x', linestyle=':', alpha=0.6)

    for i, (bar, row) in enumerate(zip(bars, df_importance.itertuples())):
        w = bar.get_width()
        ax1.text(w + 0.2, bar.get_y() + bar.get_height() / 2, 
                 f"{w:.2f}% (Step {i+1})", va='center', ha='left', fontsize=8.5, fontweight='bold', color='#333333')
    ax1.set_xlim(0, max(df_importance['importance_pct']) * 1.25)

    # Panel 2 (ขวา): Trajectory กราฟเส้น RMSE เมื่อตัดฟีเจอร์ออกทีละตัว
    ax2.plot(df_results['k_features'], df_results['val_rmse'], 
             marker='o', linewidth=2.5, color='#1E88E5', label='Validation RMSE (THB)')
    ax2.scatter([best_step_row['k_features']], [best_step_row['val_rmse']], 
                color='#FF8C00', s=160, zorder=5, label=f"Optimal Pruning (k={int(best_step_row['k_features'])}, RMSE={best_step_row['val_rmse']:.3f} บ.)")

    # แปะหมายเลขฟีเจอร์แทนชื่อยาวๆ เพื่อไม่ให้ทับกัน (เช่น "- #1 (1.1%)", "- #2 (1.2%)")
    for idx, row in df_results.iterrows():
        if row['step'] > 0 and (row['step'] in [1, 2, optimal_cut_step, max(1, n_features - 5), max(1, n_features - 2)]):
            k_val = int(row['k_features'])
            rmse_val = row['val_rmse']
            ax2.annotate(f"- #{int(row['step'])}\n({row['importance_pct']:.1f}%)", 
                         xy=(k_val, rmse_val), xytext=(k_val, rmse_val + 0.025),
                         fontsize=8.5, fontweight='bold', color='#D84315',
                         arrowprops=dict(arrowstyle="->", color='#D84315', lw=1.0),
                         ha='center')

    ax2.axvline(best_step_row['k_features'], color='#FF8C00', linestyle='--', linewidth=1.5)
    ax2.axhline(rmse_step0, color='gray', linestyle=':', label=f"Baseline {n_features} Features ({rmse_step0:.3f} บ.)")

    ax2.set_title(f"[{ticker}] 2. Pruning Trajectory (Removing Lowest % Importance First)\nLower RMSE is Better | Annotations show Cut Feature # (see Left Chart)", 
                  fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel("Number of Remaining Features (k)", fontsize=11, fontweight='bold')
    ax2.set_ylabel("Validation RMSE (Thai Baht)", fontsize=11, fontweight='bold')
    ax2.invert_xaxis()  # แกน X แสดงจาก 20 -> 19 -> ... -> 1
    
    # กำหนดแกน X ให้เป็นเลขจำนวนเต็มเท่านั้น (Integer Ticks)
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=min(n_features, 12)))
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    
    ax2.legend(loc='upper right', framealpha=0.9, fontsize=9.5)
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plot_out = os.path.join(PLOTS_DIR, f"{ticker}_rfe_importance_efficiency.png")
    plt.savefig(plot_out, dpi=300)
    plt.close()
    print(f"🖼️ Saved Plot Chart: {plot_out}")

    return df_results


if __name__ == "__main__":
    for t in ["ADVANC", "KBANK"]:
        run_rfe_importance_task1(t)
