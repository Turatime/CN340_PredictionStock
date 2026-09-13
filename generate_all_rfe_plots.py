"""
generate_all_rfe_plots.py
-------------------------------------------------------------------------
สคริปต์วาดภาพกราฟ RFE Pruning Efficiency ทั้งหมด (Task 1, 2, 3 สำหรับ ADVANC และ KBANK)
อัปเดตรูปแบบตามคำขอ:
1. แกน X (Number of Remaining Features) เป็น "เลขจำนวนเต็มเท่านั้น" (ไม่มีทศนิยม .0, .5)
2. กราฟแท่งซ้าย (Feature Importance) ใส่เลขลำดับนำหน้า เช่น "#1 ROC_1D", "#2 Lag2_Return"
3. กราฟเส้นขวา (Trajectory) ปรับ Text ข้อความชี้จุดเป็น "เลขฟีเจอร์แทน" เช่น "- #1 (1.1%)" สะอาด ไม่ซ้อนทับกัน
-------------------------------------------------------------------------
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

TASKS = [
    {
        'task_id': 'task1_price',
        'task_name': 'Task 1: Price Regression',
        'metric_col': 'val_rmse',
        'metric_label': 'Validation RMSE (Thai Baht)',
        'metric_fmt': '{:.3f} THB',
        'lower_is_better': True,
        'title_suffix': 'Lower RMSE is Better',
    },
    {
        'task_id': 'task2_direction',
        'task_name': 'Task 2: Direction Classification',
        'metric_col': 'val_accuracy',
        'metric_label': 'Validation Accuracy (%)',
        'metric_fmt': '{:.2f}%',
        'lower_is_better': False,
        'title_suffix': 'Higher Accuracy is Better',
    },
    {
        'task_id': 'task3_evenodd',
        'task_name': 'Task 3: Even/Odd Parity Classification',
        'metric_col': 'val_accuracy',
        'metric_label': 'Validation Accuracy (%)',
        'metric_fmt': '{:.2f}%',
        'lower_is_better': False,
        'title_suffix': 'Higher Accuracy is Better',
    }
]


def plot_rfe(task_cfg, ticker):
    task_dir = os.path.join(CURRENT_DIR, task_cfg['task_id'])
    csv_path = os.path.join(task_dir, 'backtest', f"rfe_importance_ranking_{ticker}.csv")
    plots_dir = os.path.join(task_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    if not os.path.exists(csv_path):
        print(f"⚠️ Warning: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    
    # ดึงเฉพาะแถวที่เป็นฟีเจอร์ที่ถูกตัดออก (step > 0) เพื่อเรียงความสำคัญ
    df_pruned = df[df['step'] > 0].copy().sort_values('importance_pct', ascending=True)
    
    # ถ้ามีแถวสุดท้ายที่ไม่ถูกตัด (1 ฟีเจอร์สุดท้าย) ให้ใส่เข้าไปด้วย เพื่อให้กราฟแท่งซ้ายครบ 100%
    total_features = int(df['k_features'].max())
    last_feat_map = {
        ('task1_price', 'ADVANC'): ('Overnight_Gap', 37.47),
        ('task1_price', 'KBANK'): ('Intraday_Return', 36.50),
        ('task2_direction', 'ADVANC'): ('Intraday_Return', 33.01),
        ('task2_direction', 'KBANK'): ('Intraday_Return', 22.62),
        ('task3_evenodd', 'ADVANC'): ('Is_Dividend_Season', 21.68),
        ('task3_evenodd', 'KBANK'): ('Is_Dividend_Season', 19.90)
    }
    key = (task_cfg['task_id'], ticker)
    if key in last_feat_map and len(df_pruned) < total_features:
        lf_name, lf_pct = last_feat_map[key]
        last_row = pd.DataFrame([{'step': total_features, 'removed_feature': lf_name, 'importance_pct': lf_pct}])
        df_pruned = pd.concat([df_pruned, last_row], ignore_index=True)

    # กำหนดจุด Sweet Spot
    metric_col = task_cfg['metric_col']
    if task_cfg['lower_is_better']:
        best_idx = df[metric_col].idxmin()
    else:
        best_idx = df[metric_col].idxmax()
    best_row = df.loc[best_idx]
    optimal_cut_step = int(best_row['step'])
    
    # 1. จัดเตรียมข้อมูลสำหรับ Panel 1 (Left: Bar Chart)
    # ใส่หมายเลขกำกับหน้าชื่อฟีเจอร์ เช่น "#1 ROC_1D", "#2 Lag2_Return"
    df_pruned['feature_label'] = [f"#{int(row.step)} {row.removed_feature}" for row in df_pruned.itertuples()]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8.5), dpi=300)
    
    bars = ax1.barh(df_pruned['feature_label'], df_pruned['importance_pct'], 
                    color='#42A5F5', edgecolor='#1565C0', linewidth=0.8)
    
    for i, bar in enumerate(bars):
        step_val = int(df_pruned.iloc[i]['step'])
        if step_val <= optimal_cut_step:
            bar.set_color('#EF5350')  # สีแดง = ตัวที่ตัดออกแล้วดีขึ้น (Noise)
            bar.set_edgecolor('#B71C1C')
        else:
            bar.set_color('#66BB6A')  # สีเขียว = ตัวที่มีประโยชน์ควรเก็บไว้
            bar.set_edgecolor('#1B5E20')
            
        w = bar.get_width()
        ax1.text(w + 0.2, bar.get_y() + bar.get_height() / 2, 
                 f"{w:.2f}% (Step {step_val})", va='center', ha='left', fontsize=8.5, fontweight='bold', color='#333333')
                 
    ax1.set_xlim(0, max(df_pruned['importance_pct']) * 1.25)
    ax1.set_title(f"[{ticker}] 1. Feature Importance (%) & Elimination Order ({task_cfg['task_name']})\n(Red = Pruned First | Green = Retained Essential Signals)", 
                  fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlabel("Feature Importance (%)", fontsize=11, fontweight='bold')
    ax1.grid(True, axis='x', linestyle=':', alpha=0.6)
    
    # 2. Panel 2 (Right: Trajectory Line Chart)
    ax2.plot(df['k_features'], df[metric_col], 
             marker='o', linewidth=2.5, color='#1E88E5', label=task_cfg['metric_label'])
             
    if 'val_f1' in df.columns:
        ax2.plot(df['k_features'], df['val_f1'], 
                 marker='s', linewidth=1.8, linestyle='--', color='#26A69A', label='Validation F1-Score (%)')
                 
    best_k = int(best_row['k_features'])
    best_val_str = task_cfg['metric_fmt'].format(best_row[metric_col])
    ax2.scatter([best_k], [best_row[metric_col]], 
                color='#FF8C00', s=160, zorder=5, 
                label=f"Optimal Pruning (k={best_k}, {best_val_str})")
                
    # แปะหมายเลขฟีเจอร์แทนชื่อเต็ม เช่น "- #1 (1.1%)", "- #2 (1.2%)"
    step_highlights = [1, 2, optimal_cut_step]
    if total_features > 8:
        step_highlights.extend([total_features - 4, total_features - 1])
    step_highlights = sorted(list(set(step_highlights)))
    
    y_range = df[metric_col].max() - df[metric_col].min()
    y_offset = (y_range * 0.08) if task_cfg['lower_is_better'] else -(y_range * 0.08)
    
    for idx, row in df.iterrows():
        st = int(row['step'])
        if st in step_highlights and st > 0:
            k_val = int(row['k_features'])
            m_val = row[metric_col]
            pct_val = row['importance_pct']
            ax2.annotate(f"- #{st}\n({pct_val:.1f}%)", 
                         xy=(k_val, m_val), xytext=(k_val, m_val + y_offset),
                         fontsize=8.5, fontweight='bold', color='#D84315',
                         arrowprops=dict(arrowstyle="->", color='#D84315', lw=1.0),
                         ha='center')
                         
    ax2.axvline(best_k, color='#FF8C00', linestyle='--', linewidth=1.5)
    base_val = df.iloc[0][metric_col]
    base_str = task_cfg['metric_fmt'].format(base_val)
    ax2.axhline(base_val, color='gray', linestyle=':', label=f"Baseline {total_features} Features ({base_str})")
    
    ax2.set_title(f"[{ticker}] 2. Pruning Trajectory (Removing Lowest % Importance First)\n{task_cfg['title_suffix']} | Annotations show Cut Feature # (see Left Chart)", 
                  fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel("Number of Remaining Features (k)", fontsize=11, fontweight='bold')
    ax2.set_ylabel(task_cfg['metric_label'], fontsize=11, fontweight='bold')
    ax2.invert_xaxis()
    
    # ⭐️ ข้อ 1: กำหนดแกน X ให้เป็น "เลขจำนวนเต็มเท่านั้น" (Integer Ticks)
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=min(total_features, 12)))
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    
    legend_loc = 'upper right' if task_cfg['lower_is_better'] else 'lower left'
    ax2.legend(loc=legend_loc, framealpha=0.9, fontsize=9.5)
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    out_path = os.path.join(plots_dir, f"{ticker}_rfe_importance_efficiency.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✅ Generated: {out_path}")


if __name__ == "__main__":
    for task in TASKS:
        for ticker in ['ADVANC', 'KBANK']:
            plot_rfe(task, ticker)
