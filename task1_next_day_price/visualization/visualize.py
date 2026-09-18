"""
task1_next_day_price/visualization/visualize.py
-------------------------------------------------------------------------
โมดูลสร้างภาพกราฟวิเคราะห์ผลสำหรับ Next-Day Close Price Prediction:
1. Actual vs Predicted Next-Day Close Price Line Chart + Metric Callout
2. Feature Importance Bar Chart (จัดอันดับตัวแปรตามความสำคัญในการทายวันถัดไป)
3. Model Comparison Bar Chart (Train vs Val vs Test RMSE & MAE)
4. Cumulative PnL & Break-Even Chart (หักค่าคอมมิชชั่น 0.157% + VAT + Slippage)
-------------------------------------------------------------------------
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

plt.style.use('default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 1.0


FEATURE_NAME_MAP = {
    'ROC_1D': '1-Day Return % (ROC 1D)',
    'ROC_3D': '3-Day Return % (ROC 3D)',
    'ROC_5D': '5-Day Return % (ROC 5D)',
    'ROC_10D': '10-Day Return % (ROC 10D)',
    'Intraday_Return': 'Intraday Close vs Open %',
    'Overnight_Gap': 'Overnight Gap % (Open vs Prev Close)',
    'Lag1_Return': 'Lag-1 Day Return %',
    'Lag2_Return': 'Lag-2 Day Return %',
    'Lag3_Return': 'Lag-3 Day Return %',
    'Price_Velocity': 'Return Acceleration (ROC_1D - ROC_3D/3)',
    'Dist_EMA5': 'Distance to 5-Day EMA %',
    'Dist_EMA10': 'Distance to 10-Day EMA %',
    'Dist_EMA20': 'Distance to 20-Day EMA %',
    'EMA_Cross_5_20': 'EMA 5/20 Golden Cross Spread %',
    'Price_vs_SMA5': 'Distance to 5-Day SMA %',
    'Price_vs_SMA20': 'Distance to 20-Day SMA %',
    'BB_PercentB': 'Bollinger Band %B Position',
    'BB_Bandwidth': 'Bollinger Band Bandwidth %',
    'Volat_5D': '5-Day Historical Volatility %',
    'Volat_20D': '20-Day Historical Volatility %',
    'Vol_Regime_Ratio': 'Volatility Regime Shift Ratio',
    'Norm_Intraday_Range': 'Normalized Range (TR / ATR14)',
    'Upper_Shadow': 'Upper Candle Shadow %',
    'Lower_Shadow': 'Lower Candle Shadow %',
    'RSI_14': 'RSI 14 Days (Momentum)',
    'MACD_Hist': 'MACD Histogram (Trend Shift)',
    'Vol_Ratio_5D': 'Volume Ratio vs 5D Average',
    'Market_Urgency': 'Auction/Market Urgency Index',
    'Is_Monday': 'Monday Sentiment Flag',
    'Is_Friday': 'Friday Risk-Off Flag',
    'Is_Dividend_Season': 'Dividend Season Flag',
    'Is_Month_End': 'Month-End Window Dressing'
}


def plot_actual_vs_pred_price_next_day(df_test: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray,
                                      ticker: str, output_path: str, fold_info: list = None):
    """กราฟเส้นเปรียบเทียบราคาปิดวันถัดไปจริง vs ราคาที่โมเดลทำนายได้ พร้อมเส้นแบ่ง Fold"""
    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=300)
    dates = pd.to_datetime(df_test['Date']) if 'Date' in df_test.columns else np.arange(len(y_true))

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    close_curr = df_test['Close_Current'] if 'Close_Current' in df_test.columns else df_test['Close']
    naive_pred = close_curr.values
    naive_rmse = np.sqrt(mean_squared_error(y_true, naive_pred))
    naive_mae = mean_absolute_error(y_true, naive_pred)

    actual_dir = (y_true.values > close_curr.values).astype(int)
    pred_dir = (y_pred > close_curr.values).astype(int)
    dir_acc = accuracy_score(actual_dir, pred_dir) * 100
    dir_f1 = f1_score(actual_dir, pred_dir, zero_division=0) * 100

    ax.plot(dates, y_true, label=f'Actual Next-Day Close ({ticker})', color='#1f77b4', linewidth=2.0, alpha=0.9)
    ax.plot(dates, y_pred, label=f'Predicted Next-Day Close (AI Model)', color='#d62728', linewidth=1.8, linestyle='--', alpha=0.9)
    ax.plot(dates, naive_pred, label=f'Naive Benchmark (No-Change: Close_t)', color='#7f7f7f', linewidth=1.2, linestyle=':', alpha=0.6)

    # วาดเส้นแบ่ง Fold ถ้ามี
    if fold_info:
        for idx, finfo in enumerate(fold_info):
            f_start = pd.to_datetime(finfo['test_start'])
            if f_start > dates.min():
                ax.axvline(f_start, color='#666666', linestyle=':', linewidth=1.5, alpha=0.8)
                ax.text(f_start, ax.get_ylim()[1] * 0.98 if ax.get_ylim()[1] > 0 else 0,
                        f" {finfo.get('label', f'Fold {idx+1}')}",
                        fontsize=9, fontweight='bold', color='#444444', va='top')

    ax.set_title(f'Next-Day Closing Price Prediction (T+1 Ahead) - [{ticker}]\nEnd-of-Day Forecasting with 3-Fold Walk-Forward & Zero Leakage',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Trading Date', fontsize=11, labelpad=8)
    ax.set_ylabel('Stock Price (Thai Baht)', fontsize=11, labelpad=8)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper left', framealpha=0.9, fontsize=10)

    stats_text = (
        f"Forecasting Horizon: 1 Day Ahead (T+1 Close)\n"
        f"Test Period: {dates.iloc[0].strftime('%b %Y')} - {dates.iloc[-1].strftime('%b %Y')} ({len(y_true)} Days)\n"
        f"----------------------------------------\n"
        f"Model RMSE (Square Error) : {rmse:.3f} THB\n"
        f"Model MAE (Mean Abs Error): {mae:.3f} THB ({mape:.2f}%)\n"
        f"Naive Baseline RMSE       : {naive_rmse:.3f} THB\n"
        f"Naive Baseline MAE        : {naive_mae:.3f} THB\n"
        f"Directional Match Acc     : {dir_acc:.2f}%\n"
        f"Directional F1 Score      : {dir_f1:.2f}%"
    )
    ax.text(0.98, 0.05, stats_text, transform=ax.transAxes, fontsize=9.5,
            verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.6', facecolor='#f8f9fa', edgecolor='#ced4da', alpha=0.95))

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f" 🖼️ Saved Next-Day Actual vs Predicted Chart: {output_path}")


def plot_all_feature_importance(tree_model, feature_names: list, X_test, y_test, ticker: str, output_path: str):
    """กราฟแท่งแสดงความสำคัญของตัวแปรทั้งหมดในการทายราคาปิดวันถัดไป"""
    fig, ax = plt.subplots(figsize=(12, 9.5), dpi=300)

    importances = None
    if hasattr(tree_model, 'feature_importances_'):
        importances = tree_model.feature_importances_
    elif hasattr(tree_model, 'coef_'):
        importances = np.abs(tree_model.coef_)

    if importances is None:
        return

    readable_names = [FEATURE_NAME_MAP.get(f, f) for f in feature_names]
    indices = np.argsort(importances)[::-1]

    sorted_names = [readable_names[i] for i in indices]
    sorted_importances = importances[indices]

    norm_importances = (sorted_importances / sorted_importances.sum()) * 100
    y_pos = np.arange(len(sorted_names))

    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(sorted_names)))[::-1]
    bars = ax.barh(y_pos, norm_importances, align='center', color=colors, edgecolor='none', height=0.7)

    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.15, bar.get_y() + bar.get_height() / 2,
                f"{width:.2f}%", va='center', ha='left', fontsize=8.5, color='#333333')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Relative Importance (%)', fontsize=11, labelpad=8)
    ax.set_title(f'Next-Day Closing Price: Feature Importance Ranking - [{ticker}]\nRelative Contribution of {len(feature_names)} Quantitative Features',
                 fontsize=13, fontweight='bold', pad=15)
    ax.grid(True, linestyle=':', alpha=0.5, axis='x')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f" 🖼️ Saved Feature Importance Chart: {output_path}")


def plot_model_comparison(comparison_df: pd.DataFrame, ticker: str, winner_name: str, output_path: str):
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

    colors_rmse = ['#ff8800' if m == winner_name else '#0055ff' for m in models]
    colors_mae = ['#ffaa44' if m == winner_name else '#55aaff' for m in models]

    r1 = ax.bar(x - width / 2, rmse_vals, width, label='Avg Test RMSE (THB)', color=colors_rmse, alpha=0.85, edgecolor='#333333')
    r2 = ax.bar(x + width / 2, mae_vals, width, label='Avg Test MAE (THB)', color=colors_mae, alpha=0.85, edgecolor='#333333')

    ax.set_title(f'[{ticker}] Task 1 Next-Day: Walk-Forward Model Benchmark (2024–2026 OOS)', fontsize=13, fontweight='bold', pad=12)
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

    max_err = max(max(rmse_vals), max(mae_vals)) if rmse_vals and mae_vals else 5
    ax.set_ylim(0, max_err * 1.25)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f" 🖼️ Saved Model Comparison Chart: {output_path}")


def plot_cumulative_pnl_break_even(report_df: pd.DataFrame, ticker: str, output_path: str):
    """
    กราฟ Cumulative PnL จำลองการเทรดจริง หักค่าคอมมิชชั่น 0.157% + VAT 7% (0.336% Round-trip) + Slippage
    พิสูจน์จุดคุ้มทุน (Break-Even Point) ตอบคำถามอาจารย์ในเทป
    """
    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=300)
    dates = pd.to_datetime(report_df['Date'])

    # ค่าธรรมเนียมจริงในตลาด SET
    comm_pct = 0.157 * 1.07 * 2  # 0.336% ไป-กลับ
    tick_cost = 0.50 if 'KBANK' in ticker else 1.00

    hurdles = [0.0, 0.4, 0.8]
    colors = ['#e0533c', '#2b5c8f', '#2ca02c']
    styles = ['--', '-', '-']

    # คำนวณผลตอบแทนจริงรายวัน (Actual Next-Day Return %)
    close_curr = report_df['Close_Current'].values
    close_next = report_df['Y_Close_Next'].values
    actual_ret_pct = (close_next - close_curr) / close_curr * 100
    pred_ret_pct = report_df['Pred_Return_%'].values

    # Base capital = 1,000,000 THB
    initial_cap = 1_000_000

    for hurdle, color, style in zip(hurdles, colors, styles):
        mask = (np.abs(pred_ret_pct) >= hurdle)
        trade_dir = np.sign(pred_ret_pct)  # +1 Long, -1 Short

        # Gross return
        daily_gross = trade_dir * actual_ret_pct * mask

        # Net return (หักคอมมิชชั่น + สเปรดเฉพาะวันที่เทรด)
        slippage_pct = (tick_cost / close_curr) * 100
        cost_per_trade = comm_pct + slippage_pct
        daily_net = daily_gross - (cost_per_trade * mask)

        cum_net_pnl = initial_cap * np.cumprod(1 + daily_net / 100) - initial_cap

        trades = int(mask.sum())
        total_pnl = cum_net_pnl[-1]
        label = f"Hurdle |ΔP| >= {hurdle:.1f}% ({trades} Trades, Net PnL: {total_pnl:+,.0f} ฿)"
        if hurdle == 0.0:
            label = f"All Days (No Filter, {trades} Trades, Net PnL: {total_pnl:+,.0f} ฿) [High Fees!]"

        ax.plot(dates, cum_net_pnl, label=label, color=color, linestyle=style, linewidth=2.0)

    # Break-even baseline ($0)
    ax.axhline(0, color='black', linestyle='-', linewidth=1.2, alpha=0.7, label='Break-Even Point (0 THB)')

    ax.set_title(f'Financial Break-Even & Net PnL Analysis (1M THB Portfolio) - [{ticker}]\nImpact of Commission (0.336% Round-Trip) & Selective Trading',
                 fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel('Trading Date', fontsize=11, labelpad=8)
    ax.set_ylabel('Cumulative Net Profit / Loss (Thai Baht)', fontsize=11, labelpad=8)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper left', framealpha=0.9, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f" 🖼️ Saved Break-Even Cumulative PnL Chart: {output_path}")


def plot_rfe_importance_efficiency(df_train: pd.DataFrame, df_val: pd.DataFrame, feature_cols: list, ticker: str, output_path: str) -> pd.DataFrame:
    """Feature Importance & Step-by-Step Pruning Trajectory (RFE Efficiency) สำหรับ Next-Day Price Regression"""
    n_features = len(feature_cols)

    # 1. Correlation Matrix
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
    y_train_ret = df_train['Y_Return_Next'].values

    X_val = df_val[feature_cols].values
    y_val_price = df_val['Y_Close_Next'].values
    close_curr_val = df_val['Close_Current'].values

    # 2. Train Set Feature Importance ด้วย RandomForestRegressor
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

    # 3. Pruning Trajectory บน Val Set
    pruning_order = df_importance['feature'].tolist()
    steps_records = []
    current_features = feature_cols.copy()

    pred_val_ret = rf_full.predict(X_val_scaled)
    pred_val_price = close_curr_val * (1.0 + pred_val_ret)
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
        pred_v_price = close_curr_val * (1.0 + pred_v_ret)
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
                         xy=(k_val, rmse_val), xytext=(k_val, rmse_val + 0.08),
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
    fig.savefig(output_path, dpi=300)
    plt.close()
    print(f" 🖼️ Saved Feature Selection & RFE Efficiency Chart: {output_path}")

    return df_results

