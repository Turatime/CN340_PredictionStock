"""
task2_direction/visualize.py
-------------------------------------------------------------------------
โมดูลสร้างภาพกราฟวิเคราะห์ผลสำหรับ Task 2: Direction Classification
1. Confusion Matrix & Win Rate Report Heatmap (Down vs Up)
2. All Features Importance Bar Chart (จัดอันดับตัวแปรทั้งหมด)
3. Model Comparison Bar Chart (เปรียบเทียบ Accuracy & F1 ทุกโมเดล)
-------------------------------------------------------------------------
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

plt.style.use('default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 1.0

# พจนานุกรมแปลชื่อตัวแปรให้อ่านเข้าใจง่าย
FEATURE_NAME_MAP = {
    'ROC_1D': '1-Day Return % (ROC 1D)',
    'ROC_3D': '3-Day Return % (ROC 3D)',
    'ROC_5D': '5-Day Return % (ROC 5D)',
    'Intraday_Return': 'Intraday Return % (16:00 vs Open)',
    'Overnight_Gap': 'Overnight Gap % (Open vs Prev Close)',
    'RSI_14': 'RSI 14 Days (Relative Strength)',
    'MACD_Hist': 'MACD Histogram (Momentum Shift)',
    'Dist_EMA5': 'Distance to 5-Day EMA %',
    'Dist_EMA10': 'Distance to 10-Day EMA %',
    'Dist_EMA20': 'Distance to 20-Day EMA %',
    'EMA_Cross_5_20': 'EMA 5/20 Golden Cross Spread %',
    'BB_PercentB': 'Bollinger Band %B Position',
    'BB_Bandwidth': 'Bollinger Band Bandwidth %',
    'Volat_5D': '5-Day Historical Volatility %',
    'Volat_20D': '20-Day Historical Volatility %',
    'ATR_14': 'ATR 14 Days (Average True Range)',
    'Norm_Intraday_Range': 'Normalized Intraday Range (Range / ATR)',
    'Spread_VWAP': 'VWAP Spread % (16:00 vs VWAP)',
    'Vol_Ratio_5D': 'Volume Ratio vs 5-Day Average',
    'Intraday_Range': 'Intraday Trading Range %',
    'Upper_Shadow': 'Upper Candle Shadow %',
    'Lower_Shadow': 'Lower Candle Shadow %',
    'Shadow_Ratio': 'Shadow Ratio (Upper / Lower)',
    'Lag1_Return': 'Lag-1 Day Return %',
    'Price_Velocity': 'Price Velocity (Return Acceleration)',
    'Stoch_K': 'Stochastic %K Oscillator',
    'Stoch_D': 'Stochastic %D Oscillator',
    'CCI_20': 'Commodity Channel Index (CCI 20)',
    'Garman_Klass_Vol': 'Garman-Klass Volatility Estimator',
    'Parkinson_Vol': 'Parkinson Volatility Estimator'
}


def plot_confusion_matrix_with_winrate(y_true: pd.Series, y_pred: np.ndarray, labels: list, ticker: str, task_name: str, output_path: str):
    """1. กราฟ Heatmap แสดง Confusion Matrix พร้อมสรุป Win Rate %, Trades, Correct/Wrong"""
    cm = confusion_matrix(y_true, y_pred)
    total_trades = len(y_true)
    correct_trades = np.sum(np.diag(cm))
    wrong_trades = total_trades - correct_trades
    win_rate = (correct_trades / total_trades) * 100
    f1 = f1_score(y_true, y_pred, zero_division=0) * 100
    prec = precision_score(y_true, y_pred, zero_division=0) * 100
    rec = recall_score(y_true, y_pred, zero_division=0) * 100

    fig, (ax_cm, ax_summary) = plt.subplots(1, 2, figsize=(11.5, 5.5), gridspec_kw={'width_ratios': [1.3, 1]}, dpi=300)

    # ฝั่งซ้าย: Heatmap Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax_cm, annot_kws={"size": 15, "weight": "bold"})

    ax_cm.set_title(f'[{ticker}] Confusion Matrix ({task_name})', fontsize=13, fontweight='bold', pad=12)
    ax_cm.set_xlabel('Predicted Market Outcome', fontsize=11, fontweight='bold')
    ax_cm.set_ylabel('Actual Market Outcome', fontsize=11, fontweight='bold')

    # ฝั่งขวา: สรุป Win Rate % และสถิติการทำนายละเอียด
    ax_summary.axis('off')
    summary_box_text = (
        f"===================================\n"
        f" TRADING PERFORMANCE & F1 REPORT\n"
        f"===================================\n\n"
        f" • Target Task        : {task_name}\n"
        f" • Total Test Sample  : {total_trades} Days\n"
        f" • Correct Predictions : {correct_trades} Days (WIN)\n"
        f" • Wrong Predictions   : {wrong_trades} Days (LOSS)\n\n"
        f" [★] F1-SCORE         : {f1:.2f}%\n"
        f" [!] WIN RATE ACCURACY : {win_rate:.2f}%\n"
        f" • Precision (Quality) : {prec:.2f}%\n"
        f" • Recall (Sensitivity): {rec:.2f}%\n"
        f" [*] PASS STATUS       : {'PASS (>50% Benchmark)' if win_rate >= 50 else 'NEEDS TUNING'}\n\n"
        f" Breakdown:\n"
        f"  - True Positive  (Up): {cm[1,1] if cm.shape==(2,2) else 'N/A'}\n"
        f"  - True Negative  (Down): {cm[0,0] if cm.shape==(2,2) else 'N/A'}\n"
        f"  - False Positive (False Alarm): {cm[0,1] if cm.shape==(2,2) else 'N/A'}\n"
        f"  - False Negative (Missed): {cm[1,0] if cm.shape==(2,2) else 'N/A'}\n"
    )

    ax_summary.text(0.05, 0.5, summary_box_text, transform=ax_summary.transAxes, fontsize=10.5,
                    verticalalignment='center', fontfamily='monospace',
                    bbox=dict(boxstyle='round,pad=0.8', facecolor='#eef7ff', edgecolor='#0055ff', linewidth=1.5))

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path)
    plt.close()
    print(f" 🖼️ Saved Confusion Matrix & Win Rate Chart: {output_path}")


def plot_all_feature_importance(model: any, feature_names: list, X_test: any, y_test: any, ticker: str, output_path: str):
    """2. กราฟแสดง Feature Importance โชว์ตัวแปรทั้งหมด เรียงลำดับจากมากไปน้อย"""
    importances = None
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        coef = model.coef_
        importances = np.abs(coef[0] if coef.ndim > 1 else coef)
    else:
        res = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42)
        importances = np.maximum(0, res.importances_mean)

    if importances is None or len(importances) == 0:
        return

    importances = importances / (np.sum(importances) + 1e-9)
    readable_names = [FEATURE_NAME_MAP.get(f, f) for f in feature_names]
    feat_df = pd.DataFrame({'Feature': readable_names, 'Importance': importances})
    feat_df = feat_df.sort_values(by='Importance', ascending=True)

    fig_height = max(6.5, len(feature_names) * 0.38)
    fig, ax = plt.subplots(figsize=(12, fig_height), dpi=300)
    colors = sns.color_palette("Blues_r", n_colors=len(feat_df))[::-1]

    bars = ax.barh(feat_df['Feature'], feat_df['Importance'], color=colors, edgecolor='#333333', linewidth=0.5)
    ax.set_title(f'[{ticker}] All Influential Features Ranked (Task 2: Y_Direction Classification)', fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel('Relative Importance Weight Score (Sum = 1.0)', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6, axis='x')

    max_val = feat_df['Importance'].max()
    for bar in bars:
        width = bar.get_width()
        ax.text(width + (max_val * 0.01), bar.get_y() + bar.get_height() / 2,
                f'{width:.3f} ({width * 100:.1f}%)', ha='left', va='center', fontsize=9.5, fontweight='bold')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path)
    plt.close()
    print(f" 🖼️ Saved Feature Importance Chart (All Features): {output_path}")


def plot_model_comparison(comparison_df: pd.DataFrame, ticker: str, best_model: str, output_path: str):
    """3. กราฟเปรียบเทียบโมเดลทั้งหมด (Test Accuracy % & F1-Score %)"""
    df_plot = comparison_df.copy()
    models = [idx for idx in df_plot.index if 'Naive' not in idx]
    if 'Naive (Majority)' in df_plot.index:
        models.append('Naive (Majority)')

    def parse_pct(val):
        s = str(val).split('%')[0].split('(')[0].strip()
        try:
            return float(s)
        except Exception:
            return 0.0

    acc_vals = [parse_pct(df_plot.loc[m, 'Test Acc (%)']) for m in models]
    f1_vals = [parse_pct(df_plot.loc[m, 'F1-Score (%)']) if df_plot.loc[m, 'F1-Score (%)'] != '-' else 0.0 for m in models]

    fig, ax = plt.subplots(figsize=(11.5, 5.5), dpi=300)
    x = np.arange(len(models))
    width = 0.35

    colors_acc = ['#ff8800' if m == best_model else '#0055ff' for m in models]
    colors_f1 = ['#ffaa44' if m == best_model else '#55aaff' for m in models]

    r1 = ax.bar(x - width / 2, acc_vals, width, label='Test Accuracy (%)', color=colors_acc, alpha=0.85, edgecolor='#333333')
    r2 = ax.bar(x + width / 2, f1_vals, width, label='F1-Score (%)', color=colors_f1, alpha=0.85, edgecolor='#333333')

    ax.axhline(50, color='#dc3545', linestyle='--', label='Random 50/50 Baseline', alpha=0.7)

    ax.set_title(f'[{ticker}] Task 2: Model Benchmark Comparison on Test Set (Higher is Better)', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Machine Learning Models', fontsize=11, fontweight='bold')
    ax.set_ylabel('Score (%)', fontsize=11, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, fontsize=9.5)
    ax.legend(loc='lower right', frameon=True, facecolor='#ffffff', edgecolor='#cccccc', fontsize=9.5)
    ax.grid(True, axis='y', linestyle=':', alpha=0.6)

    # แสดงตัวเลขบนแท่ง Accuracy (r1) และ F1-Score (r2)
    for bar in r1:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}%', ha='center', va='bottom', fontsize=8.0, fontweight='bold', color='#0044aa')

    for bar in r2:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f'{h:.1f}%', ha='center', va='bottom', fontsize=8.0, fontweight='bold', color='#333333')

    max_score = max(max(acc_vals), max(f1_vals)) if acc_vals and f1_vals else 100
    ax.set_ylim(0, min(100, max_score + 14))

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path)
    plt.close()
    print(f" 🖼️ Saved Model Comparison Chart: {output_path}")


def plot_rfe_importance_efficiency(df_train: pd.DataFrame, df_val: pd.DataFrame, feature_cols: list, ticker: str, output_path: str) -> pd.DataFrame:
    """Feature Importance & Step-by-Step Pruning Trajectory (RFE Efficiency) บน Train/Val Set"""
    n_features = len(feature_cols)

    # 1. Correlation Matrix & Multicollinearity
    corr_matrix = df_train[feature_cols].corr()
    high_corr_pairs = []
    for i in range(len(feature_cols)):
        for j in range(i + 1, len(feature_cols)):
            r_val = corr_matrix.iloc[i, j]
            if abs(r_val) >= 0.85:
                high_corr_pairs.append((feature_cols[i], feature_cols[j], r_val))
    if high_corr_pairs:
        for f1, f2, r in high_corr_pairs:
            print(f"   ⚠️ คู่ที่มี Correlation สูง: {f1} <-> {f2} (r = {r:.3f})")

    X_train = df_train[feature_cols].values
    y_train = df_train['Y_Direction'].values
    X_val = df_val[feature_cols].values
    y_val = df_val['Y_Direction'].values

    # 2. Train Set Feature Importance ด้วย RandomForest
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    rf_full = RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_split=4, random_state=42, n_jobs=-1)
    rf_full.fit(X_train_scaled, y_train)

    importances = rf_full.feature_importances_
    importances_pct = (importances / np.sum(importances)) * 100.0

    df_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance_pct': importances_pct
    }).sort_values('importance_pct', ascending=True)

    # 3. Pruning Trajectory บน Val Set
    pruning_order = df_importance['feature'].tolist()
    steps_records = []
    current_features = feature_cols.copy()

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

    df_results = pd.DataFrame(steps_records)
    best_step_row = df_results.loc[df_results['val_accuracy'].idxmax()]

    # บันทึกไฟล์ CSV ลง backtest
    backtest_dir = os.path.join(os.path.dirname(os.path.dirname(output_path)), "backtest")
    if os.path.exists(backtest_dir):
        csv_out = os.path.join(backtest_dir, f"rfe_importance_ranking_{ticker}.csv")
        df_results.to_csv(csv_out, index=False)

    # 4. พล็อตกราฟ 2 มิติ
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8.5), dpi=300)

    # Panel 1: Bar Chart
    df_importance['feature_label'] = [f"#{i+1} {f}" for i, f in enumerate(df_importance['feature'])]
    bars = ax1.barh(df_importance['feature_label'], df_importance['importance_pct'], 
                    color='#42A5F5', edgecolor='#1565C0', linewidth=0.8)
    
    optimal_cut_step = int(best_step_row['step'])
    for i, bar in enumerate(bars):
        if i < optimal_cut_step:
            bar.set_color('#EF5350')
            bar.set_edgecolor('#B71C1C')
        else:
            bar.set_color('#66BB6A')
            bar.set_edgecolor('#1B5E20')

    date_train_min = str(df_train['Date'].min())[:4] if 'Date' in df_train.columns else '2021'
    date_train_max = str(df_train['Date'].max())[:4] if 'Date' in df_train.columns else '2024'

    ax1.set_title(f"[{ticker}] 1. Feature Importance (%) & Elimination Order\n(Train Set: {date_train_min}–{date_train_max} | Red = Pruned First | Green = Retained)", 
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
    ax2.scatter([best_step_row['k_features']], [best_step_row['val_accuracy']], 
                color='#FF8C00', s=160, zorder=5, label=f"Optimal Pruning (k={int(best_step_row['k_features'])}, Acc={best_step_row['val_accuracy']:.2f}%)")

    for idx, row in df_results.iterrows():
        if row['step'] > 0 and (row['step'] in [1, 2, optimal_cut_step, max(1, n_features - 5), max(1, n_features - 2)]):
            k_val = int(row['k_features'])
            acc_val = row['val_accuracy']
            ax2.annotate(f"- #{int(row['step'])}\n({row['importance_pct']:.1f}%)", 
                         xy=(k_val, acc_val), xytext=(k_val, acc_val + 0.8),
                         fontsize=8.5, fontweight='bold', color='#D84315',
                         arrowprops=dict(arrowstyle="->", color='#D84315', lw=1.0),
                         ha='center')

    ax2.axvline(best_step_row['k_features'], color='#FF8C00', linestyle='--', linewidth=1.5)
    ax2.axhline(acc_step0, color='gray', linestyle=':', label=f"Baseline {n_features} Features ({acc_step0:.2f}%)")

    ax2.set_title(f"[{ticker}] 2. Pruning Trajectory (Evaluated on Val Set: 2025 Jan-Oct)\nHigher Accuracy is Better | Annotations show Cut Feature # (see Left Chart)", 
                  fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel("Number of Remaining Features (k)", fontsize=11, fontweight='bold')
    ax2.set_ylabel("Validation Accuracy (%)", fontsize=11, fontweight='bold')
    ax2.invert_xaxis()
    
    ax2.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=min(n_features, 12)))
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    
    ax2.legend(loc='lower left', framealpha=0.9, fontsize=9.5)
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close()
    print(f" 🖼️ Saved Feature Selection & RFE Efficiency Chart: {output_path}")

    return df_results


if __name__ == "__main__":
    from task2_direction.run import main
    main()

