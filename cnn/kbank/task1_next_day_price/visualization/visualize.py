"""
task1_next_day_price/visualization/visualize.py (CNN)
  plot_actual_vs_pred_price_next_day : ราคาปิดจริง vs CNN ทำนาย ตลอด Test ทั้ง 3 fold + return ที่ทำนายเทียบของจริง
  กราฟอื่น (loss curve, filter, feature map, เทียบแบบรูป) มาจาก cnn/common/cnn_plots.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FOLD_COLORS = ["#f2f2f2", "#e6f0fa", "#f2f2f2"]


def plot_actual_vs_pred_price_next_day(oos, ticker, path):
    d = pd.to_datetime(oos["Date"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    for i, (f, g) in enumerate(oos.groupby("Fold")):
        gd = pd.to_datetime(g["Date"])
        for ax in (ax1, ax2):
            ax.axvspan(gd.min(), gd.max(), color=FOLD_COLORS[i % 3], zorder=0)
        ax1.text(gd.min(), oos["Y_Close_Next"].max(), f" Fold {f}\n {g['Winner_Model'].iloc[0]}", va="top", fontsize=8)
    ax1.plot(d, oos["Y_Close_Next"], color="black", lw=1.1, label="Actual Close(t+1)")
    ax1.plot(d, oos["Pred_Close_Next"], color="#d62728", lw=0.9, alpha=0.85, label="CNN predicted Close(t+1)")
    ax1.set_ylabel("THB")
    ax1.legend(loc="lower right", fontsize=8)
    ax1.set_title(f"{ticker} Task 1 (Next-Day) CNN: actual vs predicted close, out-of-sample 2024-2026")
    ax2.bar(d, oos["Actual_Return_%"], color="#bdbdbd", width=1.0, label="Actual return %")
    ax2.plot(d, oos["Pred_Return_%"], color="#d62728", lw=1.0, label="CNN predicted return %")
    ax2.axhline(0, color="black", lw=0.6)
    ax2.set_ylabel("Return %")
    ax2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
