"""
task2_direction/run_rfe_importance_pruning.py
-------------------------------------------------------------------------
Task 2: Y_Direction (Direction Classification: Up/Down)
การตัดฟีเจอร์ตามลำดับ % Feature Importance จากน้อยที่สุดไปหามากที่สุด (RFE / Importance Ranking Pruning)
รองรับทั้ง ADVANC และ KBANK พร้อมระบุชื่อฟีเจอร์ในแต่ละ Step และพล็อตกราฟประสิทธิภาพอย่างละเอียด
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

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


def run_rfe_importance_task2(ticker: str = "ADVANC"):
    print("=" * 75)
    print(f"🎯 [TASK 2: DIRECTION] RFE / FEATURE IMPORTANCE PRUNING: [{ticker}]")
    print("=" * 75)

    train_csv = os.path.join(DATA_DIR, f"{ticker}_train_2021_2024.csv")
    val_csv = os.path.join(DATA_DIR, f"{ticker}_val_2025_Jan_Oct.csv")
    if not os.path.exists(val_csv):
        val_csv = os.path.join(DATA_DIR, f"{ticker}_val_2025_jan_oct.csv")

    df_train_raw = pd.read_csv(train_csv)
    df_val_raw = pd.read_csv(val_csv)

    tick_size = 0.50 if ticker == "ADVANC" else 1.00
    df_train = build_features(df_train_raw, tick_size=tick_size)
    df_val = build_features(df_val_raw, tick_size=tick_size)

    feature_cols = get_feature_columns(ticker).copy()
    n_features = len(feature_cols)

    X_train = df_train[feature_cols].values
    y_train = df_train['Y_Direction'].values

    X_val = df_val[feature_cols].values
    y_val = df_val['Y_Direction'].values

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # 1. เทรนโมเดล RandomForest บนฟีเจอร์ครบทุกตัวเพื่อดึง % Feature Importance
    rf_full = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_split=4, random_state=42, n_jobs=-1)
    rf_full.fit(X_train_scaled, y_train)

    importances = rf_full.feature_importances_
    importances_pct = (importances / np.sum(importances)) * 100.0

    df_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance_pct': importances_pct
    }).sort_values('importance_pct', ascending=True)  # เรียงจากน้อยไปมาก

    print("\n📊 1. การจัดอันดับ % Feature Importance (เรียงจากน้อยสุด -> มากสุด เพื่อเตรียมตัดออก):")
    print("-" * 75)
    print(f"{'Rank':<5} | {'Feature Name':<25} | {'Importance (%)':<15} | {'Elimination Order'}")
    print("-" * 75)
    for idx, row in enumerate(df_importance.itertuples(), 1):
        print(f"#{idx:<4} | {row.feature:<25} | {row.importance_pct:6.2f}%         | Step {idx} (ตัดออกลำดับที่ {idx})")
    print("-" * 75)

    # 2. เริ่มการตัดออกทีละตัวตามลำดับ % น้อยสุด -> มากสุด
    pruning_order = df_importance['feature'].tolist()
    steps_records = []
    current_features = feature_cols.copy()

    # Step 0: ครบทุกฟีเจอร์
    pred_val_0 = rf_full.predict(X_val_scaled)
    acc_step0 = accuracy_score(y_val, pred_val_0) * 100
    f1_step0 = f1_score(y_val, pred_val_0, zero_division=0) * 100

    steps_records.append({
        'step': 0,
        'removed_feature': f'(None - Full {n_features} Features)',
        'importance_pct': 0.0,
        'k_features': len(current_features),
        'val_accuracy': acc_step0,
        'val_f1': f1_step0,
        'diff_from_base': 0.0,
        'status': 'Baseline (All Features)'
    })

    print(f"\n🚀 Step  0: ใช้ครบ {len(current_features)} ฟีเจอร์ -> Val Accuracy = {acc_step0:.2f}% | F1 = {f1_step0:.2f}% (Baseline)")

    for step_num, feat_to_remove in enumerate(pruning_order[:-1], 1):
        feat_pct = df_importance.loc[df_importance['feature'] == feat_to_remove, 'importance_pct'].values[0]
        current_features.remove(feat_to_remove)

        feat_indices = [feature_cols.index(f) for f in current_features]
        X_tr_sub = X_train_scaled[:, feat_indices]
        X_v_sub = X_val_scaled[:, feat_indices]

        rf_sub = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_split=4, random_state=42, n_jobs=-1)
        rf_sub.fit(X_tr_sub, y_train)

        pred_v = rf_sub.predict(X_v_sub)
        val_acc = accuracy_score(y_val, pred_v) * 100
        val_f1 = f1_score(y_val, pred_v, zero_division=0) * 100

        diff_from_base = val_acc - acc_step0
        status_str = "🟢 แม่นยำขึ้น (+Acc)" if diff_from_base > 0 else ("🟡 เท่าเดิม" if diff_from_base == 0 else "🔴 แย่ลง (-Acc)")

        steps_records.append({
            'step': step_num,
            'removed_feature': feat_to_remove,
            'importance_pct': feat_pct,
            'k_features': len(current_features),
            'val_accuracy': val_acc,
            'val_f1': val_f1,
            'diff_from_base': diff_from_base,
            'status': status_str
        })

        print(f"Step {step_num:2d}: ตัดออก -> {feat_to_remove:<22} ({feat_pct:5.2f}%) | เหลือ {len(current_features):2d} ฟีเจอร์ | Val Acc = {val_acc:.2f}% ({diff_from_base:+.2f}%) | F1 = {val_f1:.2f}% {status_str}")

    df_results = pd.DataFrame(steps_records)
    best_step_row = df_results.loc[df_results['val_accuracy'].idxmax()]

    # บันทึก Markdown Table
    md_table_path = os.path.join(PLOTS_DIR, f"{ticker}_rfe_results_table.md")
    with open(md_table_path, "w", encoding="utf-8") as f:
        f.write(f"# 🎯 ผลการตัดฟีเจอร์ตาม % Feature Importance จากน้อยสุดไปหามากสุด [{ticker}] - Task 2 (Direction)\n\n")
        f.write("| Step | ฟีเจอร์ที่ตัดออก (Removed Feature) | Importance (%) | ฟีเจอร์ที่เหลือ (k) | Val Accuracy (%) | Val F1 (%) | ส่วนต่างจากเดิม (Δ Acc) | สถานะ |\n")
        f.write("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |\n")
        for row in df_results.itertuples():
            f.write(f"| {row.step} | `{row.removed_feature}` | {row.importance_pct:.2f}% | {row.k_features} | **{row.val_accuracy:.2f}%** | {row.val_f1:.2f}% | {row.diff_from_base:+.2f}% | {row.status} |\n")
        f.write(f"\n\n**🏆 จุดที่ตัดแล้วทำผลงานได้ดีที่สุด:** Step {int(best_step_row['step'])} (เหลือ {int(best_step_row['k_features'])} ฟีเจอร์ | Val Accuracy = {best_step_row['val_accuracy']:.2f}% | F1 = {best_step_row['val_f1']:.2f}%)\n")

    print("\n" + "=" * 75)
    print(f"🏆 จุดที่ดีที่สุด (Optimal Sweet Spot): Step {int(best_step_row['step'])}")
    print(f"• ตัดฟีเจอร์ที่มีผลน้อยสุดทิ้งไป {int(best_step_row['step'])} ตัว")
    print(f"• เหลือฟีเจอร์สำคัญ {int(best_step_row['k_features'])} ตัว")
    print(f"• ทำ Validation Accuracy สูงสุด = {best_step_row['val_accuracy']:.2f}% (F1: {best_step_row['val_f1']:.2f}%)")
    print("=" * 75)

    # บันทึกไฟล์ CSV
    csv_out = os.path.join(BACKTEST_DIR, f"rfe_importance_ranking_{ticker}.csv")
    df_results.to_csv(csv_out, index=False)
    print(f"\n💾 Saved Report CSV: {csv_out}")

    # 3. พล็อตกราฟ 2 มิติ
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8.5), dpi=300)

    # Panel 1: Bar chart % Feature Importance พร้อมเลขนำหน้า "#1 ROC_5D", "#2 Dist_EMA10"
    df_importance['feature_label'] = [f"#{i+1} {f}" for i, f in enumerate(df_importance['feature'])]
    bars = ax1.barh(df_importance['feature_label'], df_importance['importance_pct'], 
                    color='#42A5F5', edgecolor='#1565C0', linewidth=0.8)
    
    optimal_cut_step = int(best_step_row['step'])
    for i, bar in enumerate(bars):
        if i < optimal_cut_step:
            bar.set_color('#EF5350')  # สีแดง = ตัวที่ตัดทิ้งแล้วดีขึ้น
            bar.set_edgecolor('#B71C1C')
        else:
            bar.set_color('#66BB6A')  # สีเขียว = ตัวที่มีประโยชน์ควรเก็บไว้
            bar.set_edgecolor('#1B5E20')

    ax1.set_title(f"[{ticker}] 1. Feature Importance (%) & Elimination Order (Task 2: Direction)\n(Red = Pruned First | Green = Retained Essential Signals)", 
                  fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlabel("Feature Importance (%)", fontsize=11, fontweight='bold')
    ax1.grid(True, axis='x', linestyle=':', alpha=0.6)

    for i, (bar, row) in enumerate(zip(bars, df_importance.itertuples())):
        w = bar.get_width()
        ax1.text(w + 0.2, bar.get_y() + bar.get_height() / 2, 
                 f"{w:.2f}% (Step {i+1})", va='center', ha='left', fontsize=8.5, fontweight='bold', color='#333333')
    ax1.set_xlim(0, max(df_importance['importance_pct']) * 1.25)

    # Panel 2: Accuracy Trajectory
    ax2.plot(df_results['k_features'], df_results['val_accuracy'], 
             marker='o', linewidth=2.5, color='#1E88E5', label='Validation Accuracy (%)')
    ax2.plot(df_results['k_features'], df_results['val_f1'], 
             marker='s', linewidth=1.8, linestyle='--', color='#26A69A', label='Validation F1-Score (%)')
    
    ax2.scatter([best_step_row['k_features']], [best_step_row['val_accuracy']], 
                color='#FF8C00', s=160, zorder=5, 
                label=f"Optimal Pruning (k={int(best_step_row['k_features'])}, Acc={best_step_row['val_accuracy']:.2f}%)")

    # แปะหมายเลขฟีเจอร์แทนชื่อยาวๆ เพื่อไม่ให้ทับกัน (เช่น "- #1 (1.3%)", "- #4 (2.1%)")
    for idx, row in df_results.iterrows():
        if row['step'] > 0 and (row['step'] in [1, 2, optimal_cut_step, max(1, n_features - 4), max(1, n_features - 2)]):
            k_val = int(row['k_features'])
            acc_val = row['val_accuracy']
            ax2.annotate(f"- #{int(row['step'])}\n({row['importance_pct']:.1f}%)", 
                         xy=(k_val, acc_val), xytext=(k_val, acc_val - 2.0),
                         fontsize=8.5, fontweight='bold', color='#D84315',
                         arrowprops=dict(arrowstyle="->", color='#D84315', lw=1.0),
                         ha='center')

    ax2.axvline(best_step_row['k_features'], color='#FF8C00', linestyle='--', linewidth=1.5)
    ax2.axhline(acc_step0, color='gray', linestyle=':', label=f"Baseline {n_features} Features ({acc_step0:.2f}%)")

    ax2.set_title(f"[{ticker}] 2. Direction Pruning Trajectory (Removing Lowest % Importance First)\nHigher Accuracy is Better | Annotations show Cut Feature # (see Left Chart)", 
                  fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel("Number of Remaining Features (k)", fontsize=11, fontweight='bold')
    ax2.set_ylabel("Accuracy / F1 (%)", fontsize=11, fontweight='bold')
    ax2.invert_xaxis()
    
    # กำหนดแกน X ให้เป็นเลขจำนวนเต็มเท่านั้น (Integer Ticks)
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=min(n_features, 12)))
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    
    ax2.legend(loc='lower left', framealpha=0.9, fontsize=9.5)
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plot_out = os.path.join(PLOTS_DIR, f"{ticker}_rfe_importance_efficiency.png")
    plt.savefig(plot_out, dpi=300)
    plt.close()
    print(f"🖼️ Saved Plot Chart: {plot_out}")

    return df_results


if __name__ == "__main__":
    for t in ["ADVANC", "KBANK"]:
        run_rfe_importance_task2(t)
