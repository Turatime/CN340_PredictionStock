"""
task2_next_day_direction/visualization/visualize.py (CNN)
  plot_prob_up_timeline : P(Up) ที่ CNN ทำนายตลอด Test 3 fold เทียบวันที่ขึ้นจริง
  กราฟอื่น (confusion matrix, loss curve, filter, feature map, เทียบแบบรูป) มาจาก cnn/common/cnn_plots.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_prob_up_timeline(oos, ticker, path):
    d = pd.to_datetime(oos["Date"])
    fig, ax = plt.subplots(figsize=(13, 4.2))
    up = oos["Actual_Direction"] == 1
    ax.scatter(d[up], oos.loc[up, "Prob_Up"], s=9, color="#2ca02c", label="actual Up next day")
    ax.scatter(d[~up], oos.loc[~up, "Prob_Up"], s=9, color="#d62728", alpha=0.6, label="actual Down/Flat next day")
    ax.axhline(0.5, color="black", lw=0.8, ls="--", label="threshold 0.5")
    for f, g in oos.groupby("Fold"):
        ax.axvline(pd.to_datetime(g["Date"]).min(), color="gray", lw=0.6)
        ax.text(pd.to_datetime(g["Date"]).min(), oos["Prob_Up"].max(), f" Fold {f}: {g['Winner_Model'].iloc[0]}",
                va="top", fontsize=8)
    ax.set_ylabel("CNN P(Up)")
    ax.set_title(f"{ticker} Task 2 (Next-Day) CNN: predicted probability of Up, out-of-sample 2024-2026")
    ax.legend(fontsize=8, loc="lower right", ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
