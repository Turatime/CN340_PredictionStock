"""
task3_next_day_evenodd/visualization/visualize.py (CNN)
  plot_yearly_evenodd : ต่อปี -> สัดส่วนเลขคู่จริง, สัดส่วนที่ CNN ทาย "คู่", accuracy และสัดส่วนราคาที่ตรงช่องราคา SET
  กราฟอื่น (confusion matrix, loss curve, filter, feature map, เทียบแบบรูป) มาจาก cnn/common/cnn_plots.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_yearly_evenodd(yearly, ticker, path):
    x = np.arange(len(yearly))
    cols = [("Actual Even (%)", "#4c78a8"), ("Pred Even (%)", "#f58518"), ("Test Acc (%)", "#54a24b"),
            ("Balanced Acc (%)", "#7f7f7f")]
    fig, ax = plt.subplots(figsize=(9, 4.3))
    for i, (c, col) in enumerate(cols):
        ax.bar(x + (i - 1.5) * 0.2, yearly[c], width=0.2, color=col, label=c)
    ax.axhline(50, color="black", lw=0.7, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(yearly["Year"].astype(str))
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.set_title(f"{ticker} Task 3 (Next-Day) CNN by year: even/odd rate and accuracy (raw prices)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
