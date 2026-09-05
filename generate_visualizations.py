"""
generate_visualizations.py
-------------------------------------------------------------------------
สคริปต์สำหรับสร้างภาพกราฟวิเคราะห์ความแม่นยำและแดชบอร์ดสรุปผล (Visualization Dashboard):
1. Actual vs Predicted Price Line Chart + Metric Annotations
2. Feature Importance Bar Chart (ชื่อตัวแปรแปลอ่านง่าย + คะแนนความสำคัญ)
3. Confusion Matrix & Win Rate Heatmaps (แสดง Win Rate %, Trades, Correct vs Wrong)

บันทึกภาพกราฟทั้งหมดเก็บไว้ที่โฟลเดอร์ backtest/plots/
-------------------------------------------------------------------------
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score

from src.features import build_feature_pipeline, FEATURE_COLUMNS

# ตั้งค่าสไตล์ Matplotlib ให้สะอาด คมชัด อ่านง่าย ป้องกัน Font Warnings
plt.style.use('default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 1.0

# พจนานุกรมแปลชื่อตัวแปรให้เป็นคำอธิบายภาษาอังกฤษ/ไทยที่เข้าใจง่าย
FEATURE_NAME_MAP = {
    'ROC_1D': '1-Day Price Return % (ROC 1D)',
    'Intraday_Return': 'Intraday Return % (16:00 vs Open)',
    'Overnight_Gap': 'Overnight Price Gap % (Open vs Prev Close)',
    'RSI_14': 'RSI 14 Days (Relative Strength)',
    'MACD_Hist': 'MACD Histogram (Momentum Shift)',
    'MACD_Line': 'MACD Line (Trend Direction)',
    'MACD_Signal': 'MACD Signal Line',
    'Dist_EMA5': 'Distance to 5-Day EMA %',
    'Dist_EMA10': 'Distance to 10-Day EMA %',
    'Dist_EMA20': 'Distance to 20-Day EMA %',
    'EMA_Cross_5_20': 'EMA 5/20 Golden Cross Spread %',
    'BB_PercentB': 'Bollinger Band %B Position',
    'BB_Bandwidth': 'Bollinger Band Bandwidth %',
    'Volat_5D': '5-Day Volatility % (Historical)',
    'Volat_20D': '20-Day Volatility % (Historical)',
    'ATR_14': 'ATR 14 Days (Average True Range)',
    'Norm_Intraday_Range': 'Normalized Intraday Range (Range / ATR)',
    'Spread_VWAP': 'VWAP Spread % (16:00 vs VWAP)',
    'Vol_Ratio_5D': 'Volume Ratio vs 5-Day Average',
    'Intraday_Range': 'Intraday Trading Range % (High vs Low)',
    'Upper_Shadow': 'Upper Candle Shadow %',
    'Lower_Shadow': 'Lower Candle Shadow %',
    'Lag1_Return': 'Lag-1 Day Return %',
    'Lag2_Return': 'Lag-2 Day Return %',
    'Lag3_Return': 'Lag-3 Day Return %'
}


def plot_actual_vs_pred_price(df_report: pd.DataFrame, ticker: str, output_path: str):
    """1. กราฟเปรียบเทียบราคาจริง vs ราคาทำนาย พร้อมกล่องสรุป Win/Error Metrics"""
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=300)
    
    dates = pd.to_datetime(df_report['Date'])
    actual = df_report['Actual_Price']
    pred = df_report['Pred_Price']
    abs_err = df_report['Abs_Price_Error']
    
    rmse = np.sqrt(np.mean((actual - pred)**2))
    mae = np.mean(abs_err)
    mape = np.mean(df_report['Price_Error_Pct'])

    ax.plot(dates, actual, label='Actual Closing Price (THB)', color='#0055ff', linewidth=2.2, alpha=0.9)
    ax.plot(dates, pred, label='Model Predicted Price (THB)', color='#ff5500', linestyle='--', linewidth=2.0, alpha=0.9)

    ax.set_title(f'[{ticker}] Actual vs Predicted Stock Price on Test Set (2025 Nov - 2026 Aug)', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Date', fontsize=11, fontweight='bold')
    ax.set_ylabel('Stock Price (THB)', fontsize=11, fontweight='bold')
    ax.legend(loc='upper left', frameon=True, facecolor='#ffffff', edgecolor='#cccccc', fontsize=11)
    ax.grid(True, linestyle=':', alpha=0.6)
    plt.xticks(rotation=25)

    # เพิ่มกล่องสรุปผลการเทรดและค่า Error ทางขวา
    metrics_text = (
        f"--- PRICE MODEL PERFORMANCE ---\n"
        f"• Total Test Days: {len(df_report)} Days\n"
        f"• RMSE: {rmse:.2f} THB\n"
        f"• MAE (Avg Error): {mae:.2f} THB\n"
        f"• MAPE (% Error): {mape:.2f}%\n"
        f"• Max Price Deviation: {abs_err.max():.2f} THB"
    )
    ax.text(0.98, 0.05, metrics_text, transform=ax.transAxes, fontsize=10.5,
            verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.6', facecolor='#f8f9fa', edgecolor='#28a745', linewidth=1.5))

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f" 🖼️ Saved Actual vs Predicted chart with metrics to: {output_path}")


def plot_feature_importance(model: any, feature_names: list, ticker: str, task_name: str, output_path: str):
    """2. กราฟแสดง Feature Importance 10 อันดับแรกพร้อมชื่อตัวแปรที่แปลให้อ่านง่าย"""
    if not hasattr(model, 'feature_importances_'):
        return

    importances = model.feature_importances_
    readable_names = [FEATURE_NAME_MAP.get(f, f) for f in feature_names]
    
    feat_df = pd.DataFrame({'Feature': readable_names, 'Importance': importances})
    top10 = feat_df.sort_values(by='Importance', ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    colors = sns.color_palette("Blues_r", n_colors=10)
    
    bars = ax.barh(top10['Feature'], top10['Importance'], color=colors, edgecolor='#333333', linewidth=0.5)
    ax.invert_yaxis()  # เอาตัวสำคัญสุดขึ้นท็อป
    
    ax.set_title(f'[{ticker}] Top 10 Most Influential Features ({task_name})', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Relative Importance Weight Score', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6, axis='x')

    # ใส่ตัวเลขคะแนนบนแท่งบาร์
    max_val = top10['Importance'].max()
    for bar in bars:
        width = bar.get_width()
        ax.text(width + (max_val * 0.01), bar.get_y() + bar.get_height()/2, f'{width:.3f}', ha='left', va='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f" 🖼️ Saved Feature Importance chart to: {output_path}")


def plot_confusion_matrix_with_winrate(y_true: pd.Series, y_pred: np.ndarray, labels: list, ticker: str, task_name: str, output_path: str):
    """3. กราฟ Heatmap แสดง Confusion Matrix พร้อมสรุป Win Rate %, Trades, Correct/Wrong"""
    cm = confusion_matrix(y_true, y_pred)
    total_trades = len(y_true)
    correct_trades = np.sum(np.diag(cm))
    wrong_trades = total_trades - correct_trades
    win_rate = (correct_trades / total_trades) * 100

    fig, (ax_cm, ax_summary) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={'width_ratios': [1.3, 1]}, dpi=300)
    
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
        f" TRADING WIN RATE & ACCURACY REPORT\n"
        f"===================================\n\n"
        f" • Target Task        : {task_name}\n"
        f" • Total Test Sample  : {total_trades} Days\n"
        f" • Correct Predictions : {correct_trades} Days (WIN)\n"
        f" • Wrong Predictions   : {wrong_trades} Days (LOSS)\n\n"
        f" [!] WIN RATE ACCURACY : {win_rate:.2f}%\n"
        f" [*] PASS STATUS       : {'PASS (>50% Benchmark)' if win_rate >= 50 else 'NEEDS TUNING'}\n\n"
        f" Breakdown:\n"
        f"  - True Positive  (Up/Even): {cm[1,1] if cm.shape==(2,2) else 'N/A'}\n"
        f"  - True Negative  (Down/Odd): {cm[0,0] if cm.shape==(2,2) else 'N/A'}\n"
        f"  - False Positive (False Alarm): {cm[0,1] if cm.shape==(2,2) else 'N/A'}\n"
        f"  - False Negative (Missed): {cm[1,0] if cm.shape==(2,2) else 'N/A'}\n"
    )
    
    ax_summary.text(0.05, 0.5, summary_box_text, transform=ax_summary.transAxes, fontsize=10.5,
                    verticalalignment='center', fontfamily='monospace',
                    bbox=dict(boxstyle='round,pad=0.8', facecolor='#eef7ff', edgecolor='#0055ff', linewidth=1.5))

    plt.tight_layout()
    fig.savefig(output_path)
    plt.close()
    print(f" 🖼️ Saved Confusion Matrix & Win Rate chart to: {output_path}")


def generate_all_plots(ticker: str, test_csv: str, artifact_path: str, report_csv: str, output_dir: str = "backtest/plots"):
    print(f"\n=========================================================")
    print(f"🎨 GENERATING ENHANCED VISUALIZATION CHARTS FOR: {ticker}")
    print(f"=========================================================")

    os.makedirs(output_dir, exist_ok=True)
    df_report = pd.read_csv(report_csv)
    artifacts = joblib.load(artifact_path)

    # 1. กราฟ Actual vs Predicted Price พร้อมกล่องสรุป Error Metrics
    plot_actual_vs_pred_price(df_report, ticker, os.path.join(output_dir, f"{ticker}_actual_vs_pred_price.png"))

    # 2. กราฟ Feature Importance 10 อันดับแรก (แปลชื่อตัวแปรให้อ่านง่าย)
    best_p_algo, best_p_model = artifacts['model_price']
    feat_cols = artifacts.get('feature_columns', FEATURE_COLUMNS)
    plot_feature_importance(best_p_model, feat_cols, ticker, "Y_Price Regression", os.path.join(output_dir, f"{ticker}_feature_importance_price.png"))

    # 3. กราฟ Heatmap Confusion Matrix & Win Rate % สรุปละเอียด
    plot_confusion_matrix_with_winrate(df_report['Actual_Direction'], df_report['Pred_Direction'], ['Down (0)', 'Up (1)'], ticker, "Y_Direction (Up/Down)", os.path.join(output_dir, f"{ticker}_cm_direction.png"))
    plot_confusion_matrix_with_winrate(df_report['Actual_EvenOdd'], df_report['Pred_EvenOdd'], ['Odd (0)', 'Even (1)'], ticker, "Y_EvenOdd (Even/Odd)", os.path.join(output_dir, f"{ticker}_cm_evenodd.png"))


def main():
    tickers = {
        'ADVANC': {
            'test_csv': 'data/ADVANC_test_2025_Nov_2026_Aug.csv',
            'artifact': 'models/ADVANC_combined_train_val_artifacts.pkl',
            'report_csv': 'backtest/error_analysis_ADVANC.csv'
        },
        'KBANK': {
            'test_csv': 'data/KBANK_test_2025_Nov_2026_Aug.csv',
            'artifact': 'models/KBANK_combined_train_val_artifacts.pkl',
            'report_csv': 'backtest/error_analysis_KBANK.csv'
        }
    }

    for ticker, cfg in tickers.items():
        generate_all_plots(
            ticker=ticker,
            test_csv=cfg['test_csv'],
            artifact_path=cfg['artifact'],
            report_csv=cfg['report_csv']
        )


if __name__ == "__main__":
    main()
