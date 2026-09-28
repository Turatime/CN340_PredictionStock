"""
task1_price/visualize.py
-------------------------------------------------------------------------
โมดูลสร้างภาพกราฟวิเคราะห์ผลสำหรับ Task 1: Price Regression
1. Actual vs Predicted Price Line Chart + Metric Callout Box
2. All Features Importance Bar Chart (จัดอันดับตัวแปรทั้งหมด)
3. Model Comparison Bar Chart (เปรียบเทียบ RMSE & MAE ทุกโมเดล)
-------------------------------------------------------------------------
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from sklearn.inspection import permutation_importance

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
    'Lag2_Return': 'Lag-2 Day Return %',
    'Lag3_Return': 'Lag-3 Day Return %',
    'Price_Velocity': 'Price Velocity (Return Acceleration)',
    'Garman_Klass_Vol': 'Garman-Klass Volatility Estimator',
    'Parkinson_Vol': 'Parkinson Volatility Estimator',
    'Alpha101_Body_Range': 'Alpha#101 Body/Range (WorldQuant)',
    'Gap_Fill_Ratio': 'Gap Fill Ratio (Kaggle Optiver)',
    'Rogers_Satchell_Vol': 'Rogers-Satchell Volatility',
    'Yang_Zhang_Vol': 'Yang-Zhang Drift-Free Volatility',
    'ADX_14': 'ADX 14 Trend Strength (Qlib)',
    'DMI_Spread': 'DMI Spread (+DI minus -DI)',
    'CMF_20': 'Chaikin Money Flow 20D (CMF)',
    'Amihud_Illiquidity': 'Amihud Illiquidity Ratio'
}



def plot_actual_vs_pred_price(df_test: pd.DataFrame, y_actual: pd.Series, y_pred: pd.Series, ticker: str, output_path: str, fold_info: list = None):
    """1. กราฟเปรียบเทียบราคาจริง vs ราคาทำนาย พร้อมกล่องสรุป Error Metrics และเส้นแบ่ง Walk-Forward Folds"""
    fig, ax = plt.subplots(figsize=(14, 7), dpi=300)

    dates = pd.to_datetime(df_test['Date'])
    actual = np.array(y_actual)
    pred = np.array(y_pred)
    abs_err = np.abs(actual - pred)

    rmse = np.sqrt(np.mean((actual - pred) ** 2))
    mae = np.mean(abs_err)
    mape = np.mean(abs_err / actual) * 100

    ax.plot(dates, actual, label='Actual Closing Price (THB)', color='#0055ff', linewidth=2.2, alpha=0.9)
    ax.plot(dates, pred, label='Model Predicted Price (THB)', color='#ff5500', linestyle='--', linewidth=2.0, alpha=0.9)
    ax.fill_between(dates, actual - abs_err, actual + abs_err, color='#ffaa80', alpha=0.2, label='Absolute Error Band')

    title_suffix = "3-Fold Walk-Forward Out-of-Sample (2024 - 2026)" if fold_info else "Out-of-Sample Test Set"
    ax.set_title(f'[{ticker}] Actual vs Predicted Stock Price — {title_suffix}', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Date', fontsize=11, fontweight='bold')
    ax.set_ylabel('Stock Price (THB)', fontsize=11, fontweight='bold')
    ax.legend(loc='upper left', frameon=True, facecolor='#ffffff', edgecolor='#cccccc', fontsize=11)
    ax.grid(True, linestyle=':', alpha=0.6)
    plt.xticks(rotation=25)

    # Draw vertical divider lines for Folds
    if fold_info:
        y_max = max(actual.max(), pred.max())
        for f in fold_info:
            f_start = pd.to_datetime(f['test_start'])
            if f_start > dates.min():
                ax.axvline(f_start, color='#555555', linestyle=':', linewidth=1.4, alpha=0.8)
                lbl = f.get('label', f"Fold {f['fold']} ({f.get('test_year', '')})")
                ax.text(f_start, y_max * 0.98, f"  {lbl}", fontsize=9.5, fontweight='bold', color='#333333', verticalalignment='top')

    # คำนวณ Directional Trading Metrics (ทายทิศทางขึ้น/ลงจากการทำนายราคา)
    close_prev = df_test['Close_prev'] if 'Close_prev' in df_test.columns else df_test['Close'].shift(1)
    actual_dir = (actual > close_prev).astype(int)
    pred_dir = (pred > close_prev).astype(int)
    dir_f1 = f1_score(actual_dir, pred_dir, zero_division=0) * 100
    dir_acc = accuracy_score(actual_dir, pred_dir) * 100

    metrics_text = (
        f"--- 3-FOLD WFV PERFORMANCE ---\n"
        f"• Continuous OOS: {len(df_test)} Days\n"
        f"• Overall RMSE: {rmse:.2f} THB\n"
        f"• Overall MAE: {mae:.2f} THB\n"
        f"• MAPE (% Error): {mape:.2f}%\n"
        f"• Max Deviation: {abs_err.max():.2f} THB\n\n"
        f"--- DIRECTIONAL METRICS ---\n"
        f"• [★] F1-Score: {dir_f1:.2f}%\n"
        f"• [!] Win Rate / Acc: {dir_acc:.2f}%"
    )
    ax.text(0.98, 0.05, metrics_text, transform=ax.transAxes, fontsize=10.5,
            verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.6', facecolor='#f8f9fa', edgecolor='#28a745', linewidth=1.5))

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path)
    plt.close()
    print(f" 🖼️ Saved Actual vs Predicted Chart: {output_path}")


def plot_rfe_importance_efficiency(df_train: pd.DataFrame, df_val: pd.DataFrame, feature_cols: list, ticker: str, output_path: str):
    """2. กราฟ 2 มิติแสดง Feature Importance Ranking ควบคู่ Pruning Trajectory (ตัดฟีเจอร์หา Sweet Spot)"""
    n_features = len(feature_cols)

    # 1. ตรวจสอบ Multicollinearity (|r| >= 0.85) บน Train Data
    corr_matrix = df_train[feature_cols].corr()
    high_corr_pairs = []
    for i in range(len(feature_cols)):
        for j in range(i + 1, len(feature_cols)):
            r_val = corr_matrix.iloc[i, j]
            if abs(r_val) >= 0.85:
                high_corr_pairs.append((feature_cols[i], feature_cols[j], r_val))

    X_train = df_train[feature_cols].values
    y_train_ret = df_train['Y_Price_Return'].values
    close_prev_train = df_train['Close_prev'].values

    X_val = df_val[feature_cols].values
    y_val_price = df_val['Y_Price'].values
    close_prev_val = df_val['Close_prev'].values

    # 2. คำนวณ Feature Importance บน Train Set (Zero Leakage)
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
    }).sort_values('importance_pct', ascending=True)

    # 3. ตัดฟีเจอร์ทีละตัว (Pruning Trajectory)
    pruning_order = df_importance['feature'].tolist()
    steps_records = []
    current_features = feature_cols.copy()

    pred_val_ret = rf_full.predict(X_val_scaled)
    pred_val_price = close_prev_val * (1.0 + pred_val_ret)
    rmse_step0 = np.sqrt(mean_squared_error(y_val_price, pred_val_price))

    steps_records.append({
        'step': 0,
        'removed_feature': f'(None - Full {n_features} Features)',
        'importance_pct': 0.0,
        'k_features': len(current_features),
        'val_rmse': rmse_step0,
        'diff_from_base': 0.0,
        'status': 'Baseline (All Features)'
    })

    for step_num, feat_to_remove in enumerate(pruning_order[:-1], 1):
        feat_pct = df_importance.loc[df_importance['feature'] == feat_to_remove, 'importance_pct'].values[0]
        current_features.remove(feat_to_remove)

        feat_indices = [feature_cols.index(f) for f in current_features]
        X_tr_sub = X_train_scaled[:, feat_indices]
        X_v_sub = X_val_scaled[:, feat_indices]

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

    df_results = pd.DataFrame(steps_records)
    best_step_row = df_results.loc[df_results['val_rmse'].idxmin()]

    # บันทึก CSV ลง backtest
    backtest_dir = os.path.join(os.path.dirname(os.path.dirname(output_path)), "backtest")
    if os.path.exists(backtest_dir):
        csv_out = os.path.join(backtest_dir, f"rfe_importance_ranking_{ticker}.csv")
        df_results.to_csv(csv_out, index=False)

    # 4. พล็อตกราฟ 2 มิติ
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8.5), dpi=300)

    # Panel 1: Bar chart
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

    # Panel 2: Trajectory
    ax2.plot(df_results['k_features'], df_results['val_rmse'],
             marker='o', linewidth=2.5, color='#1E88E5', label='Validation RMSE (THB)')
    ax2.scatter([best_step_row['k_features']], [best_step_row['val_rmse']],
                color='#FF8C00', s=160, zorder=5, label=f"Optimal Pruning (k={int(best_step_row['k_features'])}, RMSE={best_step_row['val_rmse']:.3f} THB)")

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
    ax2.axhline(rmse_step0, color='gray', linestyle=':', label=f"Baseline {n_features} Features ({rmse_step0:.3f} THB)")

    ax2.set_title(f"[{ticker}] 2. Pruning Trajectory (Evaluated on Val Set: 2025 Jan-Oct)\nLower RMSE is Better | Annotations show Cut Feature # (see Left Chart)",
                  fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel("Number of Remaining Features (k)", fontsize=11, fontweight='bold')
    ax2.set_ylabel("Validation RMSE (Thai Baht)", fontsize=11, fontweight='bold')
    ax2.invert_xaxis()

    ax2.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=min(n_features, 12)))
    ax2.xaxis.set_major_formatter(FormatStrFormatter('%d'))

    ax2.legend(loc='upper right', framealpha=0.9, fontsize=9.5)
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f" 🖼️ Saved Feature Selection & RFE Efficiency Chart: {output_path}")

    return df_results


def plot_model_comparison(comparison_df: pd.DataFrame, ticker: str, best_model: str, output_path: str):
    """3. กราฟเปรียบเทียบโมเดลทั้งหมด (Test RMSE & Test MAE) ข้าม 3-Fold Walk-Forward"""
    df_plot = comparison_df.copy()
    models = [idx for idx in df_plot.index if 'Naive' not in idx]
    if 'Naive (No-Change)' in df_plot.index:
        models.append('Naive (No-Change)')

    rmse_col = next((c for c in ['Avg Test RMSE', 'Mean Test RMSE', 'Test RMSE'] if c in df_plot.columns), df_plot.columns[0])
    mae_col = next((c for c in ['Avg Test MAE (บาท)', 'Mean Test MAE (บาท)', 'Test MAE (บาท)', 'Test MAE'] if c in df_plot.columns), df_plot.columns[1])

    rmse_vals = [float(df_plot.loc[m, rmse_col]) for m in models]
    mae_vals = [float(df_plot.loc[m, mae_col]) for m in models]

    fig, ax = plt.subplots(figsize=(11.5, 5.5), dpi=300)
    x = np.arange(len(models))
    width = 0.35

    colors_rmse = ['#ff8800' if m == best_model else '#0055ff' for m in models]
    colors_mae = ['#ffaa44' if m == best_model else '#55aaff' for m in models]

    r1 = ax.bar(x - width / 2, rmse_vals, width, label='Avg Test RMSE (THB)', color=colors_rmse, alpha=0.85, edgecolor='#333333')
    r2 = ax.bar(x + width / 2, mae_vals, width, label='Avg Test MAE (THB)', color=colors_mae, alpha=0.85, edgecolor='#333333')

    ax.set_title(f'[{ticker}] Task 1: Walk-Forward Model Benchmark Comparison (2024–2026 OOS)', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Machine Learning Models', fontsize=11, fontweight='bold')
    ax.set_ylabel('Error in Thai Baht (THB)', fontsize=11, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, fontsize=10)
    ax.legend(loc='upper right', frameon=True, facecolor='#ffffff', edgecolor='#cccccc', fontsize=10)
    ax.grid(True, axis='y', linestyle=':', alpha=0.6)

    # Label values on bars
    for bar in r1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f'{h:.2f}', ha='center', va='bottom', fontsize=8.0, fontweight='bold', color='#0044aa')

    for bar in r2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f'{h:.2f}', ha='center', va='bottom', fontsize=8.0, fontweight='bold', color='#333333')

    max_val = max(max(rmse_vals), max(mae_vals)) if rmse_vals and mae_vals else 5.0
    ax.set_ylim(0, max_val * 1.18)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path)
    plt.close()
    print(f" 🖼️ Saved Model Comparison Chart: {output_path}")


def main():
    import joblib
    print("=" * 60)
    print("📊 [TASK 1: PRICE] STANDALONE VISUALIZATION RUNNER")
    print("=" * 60)

    import sys
    current_dir = os.path.dirname(os.path.abspath(__file__))
    task_dir = os.path.abspath(os.path.join(current_dir, ".."))
    project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
    if task_dir not in sys.path:
        sys.path.insert(0, task_dir)
    data_dir = os.path.join(project_root, "data")
    models_dir = os.path.join(project_root, "models")
    print("🚀 Running Task 1 3-Fold Walk-Forward Pipeline for Complete Visualizations...")
    from run import main as run_main
    run_main()


if __name__ == "__main__":
    main()
