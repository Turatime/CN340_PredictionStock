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
from sklearn.metrics import f1_score, accuracy_score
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



def plot_actual_vs_pred_price(df_test: pd.DataFrame, y_actual: pd.Series, y_pred: pd.Series, ticker: str, output_path: str):
    """1. กราฟเปรียบเทียบราคาจริง vs ราคาทำนาย พร้อมกล่องสรุป Error Metrics"""
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=300)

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

    ax.set_title(f'[{ticker}] Actual vs Predicted Stock Price on Test Set (2025 Nov - 2026 Aug)', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Date', fontsize=11, fontweight='bold')
    ax.set_ylabel('Stock Price (THB)', fontsize=11, fontweight='bold')
    ax.legend(loc='upper left', frameon=True, facecolor='#ffffff', edgecolor='#cccccc', fontsize=11)
    ax.grid(True, linestyle=':', alpha=0.6)
    plt.xticks(rotation=25)

    # คำนวณ Directional Trading Metrics (ทายทิศทางขึ้น/ลงจากการทำนายราคา)
    close_prev = df_test['Close_prev'] if 'Close_prev' in df_test.columns else df_test['Close'].shift(1)
    actual_dir = (actual > close_prev).astype(int)
    pred_dir = (pred > close_prev).astype(int)
    dir_f1 = f1_score(actual_dir, pred_dir, zero_division=0) * 100
    dir_acc = accuracy_score(actual_dir, pred_dir) * 100

    metrics_text = (
        f"--- PRICE MODEL PERFORMANCE ---\n"
        f"• Total Test Days: {len(df_test)} Days\n"
        f"• RMSE: {rmse:.2f} THB\n"
        f"• MAE (Avg Error): {mae:.2f} THB\n"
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


def plot_all_feature_importance(model: any, feature_names: list, X_test: any, y_test: any, ticker: str, output_path: str):
    """2. กราฟแสดง Feature Importance โชว์ตัวแปรทั้งหมด เรียงลำดับจากมากไปน้อย"""
    importances = None
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        coef = model.coef_
        importances = np.abs(coef[0] if coef.ndim > 1 else coef)
    else:
        # Permutation importance สำหรับโมเดลที่ไม่มี feature_importances_ ตรงๆ (เช่น ANN, SVM)
        res = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42)
        importances = np.maximum(0, res.importances_mean)

    if importances is None or len(importances) == 0:
        return

    # ปรับสเกลให้อยู่ในรูปเปอร์เซ็นต์ หรือ Normalization
    importances = importances / (np.sum(importances) + 1e-9)

    readable_names = [FEATURE_NAME_MAP.get(f, f) for f in feature_names]
    feat_df = pd.DataFrame({'Feature': readable_names, 'Importance': importances})
    feat_df = feat_df.sort_values(by='Importance', ascending=True)  # เรียงขึ้น เพื่อให้ตัวท็อปอยู่บนสุดเมื่อ plot horizontal

    fig_height = max(6.5, len(feature_names) * 0.38)
    fig, ax = plt.subplots(figsize=(12, fig_height), dpi=300)
    colors = sns.color_palette("Blues_r", n_colors=len(feat_df))[::-1]

    bars = ax.barh(feat_df['Feature'], feat_df['Importance'], color=colors, edgecolor='#333333', linewidth=0.5)
    ax.set_title(f'[{ticker}] All Influential Features Ranked (Task 1: Y_Price Regression)', fontsize=13, fontweight='bold', pad=15)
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
    """3. กราฟเปรียบเทียบโมเดลทั้งหมด (Test RMSE & Test MAE)"""
    df_plot = comparison_df.copy()
    # ดึงเฉพาะแถวที่มีตัวเลข
    models = [idx for idx in df_plot.index if 'Naive' not in idx]
    # ใส่ Naive ไว้หลังสุด
    if 'Naive (No-Change)' in df_plot.index:
        models.append('Naive (No-Change)')

    rmse_vals = [float(df_plot.loc[m, 'Test RMSE']) for m in models]
    mae_vals = [float(df_plot.loc[m, 'Test MAE (บาท)']) for m in models]

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
    x = np.arange(len(models))
    width = 0.35

    colors_rmse = ['#ff8800' if m == best_model else '#0055ff' for m in models]
    colors_mae = ['#ffaa44' if m == best_model else '#55aaff' for m in models]

    r1 = ax.bar(x - width / 2, rmse_vals, width, label='Test RMSE (THB)', color=colors_rmse, alpha=0.85, edgecolor='#333333')
    r2 = ax.bar(x + width / 2, mae_vals, width, label='Test MAE (THB)', color=colors_mae, alpha=0.85, edgecolor='#333333')

    ax.set_title(f'[{ticker}] Task 1: Model Benchmark Comparison on Test Set (Lowest Error Wins)', fontsize=13, fontweight='bold', pad=12)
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
    plots_dir = os.path.join(task_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    from features.task_features import build_features

    configs = {
        'ADVANC': {'test_csv': os.path.join(data_dir, 'ADVANC_test_2025_Nov_2026_Aug.csv'), 'tick': 0.50, 'winner': 'RandomForest'},
        'KBANK': {'test_csv': os.path.join(data_dir, 'KBANK_test_2025_Nov_2026_Aug.csv'), 'tick': 1.00, 'winner': 'CatBoost'}
    }

    for ticker, cfg in configs.items():
        print(f"\n📈 Generating Task 1 Visualizations for [{ticker}]...")
        model_file = os.path.join(models_dir, f"{ticker}_task1_price_model.pkl")
        if not os.path.exists(model_file):
            print(f" ⚠️ Model artifact not found at {model_file}. Please run `python run.py` first.")
            continue

        artifact = joblib.load(model_file)
        model = artifact['model']
        feature_cols = artifact['feature_columns']
        best_model_name = artifact.get('model_name', cfg['winner'])
        scaler = artifact.get('scaler', None)

        df_raw = pd.read_csv(cfg['test_csv'])
        df_test = build_features(df_raw, tick_size=cfg['tick'])

        X_test = df_test[feature_cols]
        y_test_price = df_test['Y_Price']
        cp_test = df_test['Close_prev']

        X_eval = scaler.transform(X_test.values) if (scaler is not None and best_model_name in ['ANN', 'SVM', 'Ridge']) else X_test
        pred_ret = model.predict(X_eval)
        pred_price = cp_test * (1 + pred_ret)

        # 1. Actual vs Pred
        p1 = os.path.join(plots_dir, f"{ticker}_actual_vs_pred_price.png")
        plot_actual_vs_pred_price(df_test, y_test_price, pred_price, ticker, p1)

        # 2. Feature Importance
        p2 = os.path.join(plots_dir, f"{ticker}_feature_importance_price.png")
        plot_all_feature_importance(model, feature_cols, X_test, y_test_price, ticker, p2)

        print(f" 🟢 Successfully generated Task 1 plots for {ticker} in: {plots_dir}")


if __name__ == "__main__":
    main()

