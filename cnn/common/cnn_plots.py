"""
cnn/common/cnn_plots.py
-------------------------------------------------------------------------
กราฟที่ทุก task ใช้ร่วมกัน (โยงกับหัวข้อใน Sheet Final):
  plot_training_curves   Train vs Validation loss + จุด early stopping   (Image.pdf "Loss Decreases Over Time")
  plot_conv_filters      น้ำหนัก filter 3x3 ของ conv ชั้นแรก            (Image.pdf "Kernels & Filters", lecture หน้า 67)
  plot_feature_maps      รูป input -> feature map หลัง ReLU ของแต่ละชั้น  (Image.pdf "Channels & Feature Maps")
  plot_method_comparison เทียบ CNN บนรูป 4 แบบกับ Naive baseline         (เหมือน model_comparison ของ task เดิม)
  plot_split_timeline    ช่วง Inner-Train / Inner-Val / Test ของ 3 fold
  plot_image_examples    ตัวอย่างรูปแต่ละแบบ
  plot_confusion_matrix  confusion matrix + Precision/Recall/F1      (Image.pdf "High Accuracy Can Be Misleading")
-------------------------------------------------------------------------
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .imaging import ORIGIN
from .splits import wfv_splits

DPI = 150
COLORS = {"train": "#4c78a8", "val": "#f58518", "test": "#54a24b", "base": "#7f7f7f"}


def plot_training_curves(results, ticker, title, path):
    fig, axes = plt.subplots(1, len(results), figsize=(4.8 * len(results), 3.8))
    for ax, r in zip(np.atleast_1d(axes), results):
        w = r["winner"]
        h = r["inner"][w]["history"]
        be = r["inner"][w]["best_epoch_seed0"]
        ep = np.arange(1, len(h["train_loss"]) + 1)
        ax.plot(ep, h["train_loss"], color=COLORS["train"], label="Train loss (Inner-Train)")
        ax.plot(ep, h["val_loss"], color=COLORS["val"], label="Validation loss (Inner-Val)")
        ax.axvline(be, ls="--", lw=1, color=COLORS["base"], label=f"best epoch = {be}")
        ax.set_title(f"{r['split']['label']} | winner: CNN-{w}", fontsize=10)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    np.atleast_1d(axes)[0].set_ylabel("Loss")
    fig.suptitle(f"{ticker} {title}: training vs validation loss (early stopping, seed 0)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_conv_filters(model, path, title):
    w = model.features[0].weight.detach().numpy()[:, 0]
    vmax = float(np.abs(w).max())
    fig, axes = plt.subplots(1, len(w), figsize=(1.55 * len(w), 2.3))
    for i, ax in enumerate(axes):
        ax.imshow(w[i], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for (r, c), v in np.ndenumerate(w[i]):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6.5)
        ax.set_title(f"filter {i + 1}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_feature_maps(model, x, method, path, title, n_show=8):
    """x: รูปที่ normalize แล้ว (1, H, W)"""
    acts, h = [], torch.as_tensor(x[None], dtype=torch.float32)
    with torch.no_grad():
        for layer in model.features:
            h = layer(h)
            if isinstance(layer, nn.ReLU):
                acts.append(h[0].numpy())
    fig, axes = plt.subplots(1 + len(acts), n_show, figsize=(1.55 * n_show, 1.75 * (1 + len(acts))))
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].imshow(x[0], cmap="viridis", aspect="auto", origin=ORIGIN[method])
    axes[0, 0].set_title(f"input ({method})\n{x.shape[1]}x{x.shape[2]}", fontsize=7)
    for r, a in enumerate(acts, 1):
        for c in range(min(n_show, a.shape[0])):
            axes[r, c].imshow(a[c], cmap="magma", aspect="auto", origin=ORIGIN[method])
            axes[r, c].set_title(f"conv{r}+ReLU #{c + 1}\n{a.shape[1]}x{a.shape[2]}", fontsize=6.5)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_method_comparison(table, metric, path, title, baseline=None, baseline_label="Naive", lower_is_better=False):
    """table: index = แบบรูป, คอลัมน์ 'Fold 1'..'Fold 3', 'Avg', 'Chosen (folds)'"""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(len(table))
    ax.bar(x, table["Avg"], color="#9ecae1", edgecolor="#3182bd", label=f"avg {metric} (3 folds)")
    for i, (_, row) in enumerate(table.iterrows()):
        vals = [row[f"Fold {k}"] for k in (1, 2, 3)]
        ax.scatter([i] * 3, vals, color="#08519c", zorder=3, s=18, label="each fold" if i == 0 else None)
        ax.text(i, row["Avg"], f"{row['Avg']:.3f}\nchosen: {row['Chosen (folds)'] or '-'}",
                ha="center", va="bottom", fontsize=8)
    if baseline is not None:
        ax.axhline(baseline, ls="--", color="#d62728", label=f"{baseline_label} = {baseline:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"CNN-{m}" for m in table.index])
    ax.set_ylabel(metric + (" (lower = better)" if lower_is_better else " (higher = better)"))
    lo = min(table[["Fold 1", "Fold 2", "Fold 3"]].min().min(), baseline if baseline is not None else np.inf)
    hi = max(table[["Fold 1", "Fold 2", "Fold 3"]].max().max(), baseline if baseline is not None else -np.inf)
    pad = (hi - lo) * 0.25 + 1e-9
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_split_timeline(dates, path, ticker):
    d = pd.to_datetime(np.asarray(dates))
    fig, ax = plt.subplots(figsize=(11, 3.2))
    for i, s in enumerate(wfv_splits(dates)):
        for key, col, name in (("inner_train", COLORS["train"], "Inner-Train"), ("inner_val", COLORS["val"], "Inner-Val"),
                               ("test", COLORS["test"], "Test")):
            ax.scatter(d[s[key]], np.full(len(s[key]), 3 - i), s=3, color=col, label=name if i == 0 else None)
    ax.set_yticks([3, 2, 1])
    ax.set_yticklabels([f"Fold {k}" for k in (1, 2, 3)])
    ax.legend(markerscale=4, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.45))
    ax.set_title(f"{ticker}: walk-forward split (gaps = 5-day embargo)")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_image_examples(images, dates, path, ticker, picks=(100, 450, 800, 1200)):
    """images: {method: (N,H,W)}"""
    fig, axes = plt.subplots(len(images), len(picks), figsize=(3.0 * len(picks), 2.6 * len(images)))
    for r, (m, imgs) in enumerate(images.items()):
        for c, i in enumerate(picks):
            ax = axes[r, c]
            ax.imshow(imgs[i], cmap="gray" if m == "candle" else "viridis", aspect="auto", origin=ORIGIN[m])
            ax.set_title(f"{m} | {str(dates[i])[:10]} | {imgs.shape[1]}x{imgs.shape[2]}", fontsize=8)
            ax.axis("off")
    fig.suptitle(f"{ticker}: one image per trading day (window ends on that day)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_confusion_matrix(cm, labels, metrics, path, title):
    """cm 2x2 (แถว = จริง, คอลัมน์ = ทำนาย) + ตัวเลข metric (Image.pdf: ดู Precision/Recall/F1 ไม่ใช่แค่ Accuracy)"""
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}\n({pct[i, j]:.1f}% of row)", ha="center", va="center",
                color="white" if pct[i, j] > 60 else "black", fontsize=11)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels([f"pred {l}" for l in labels])
    ax.set_yticklabels([f"actual {l}" for l in labels])
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(" | ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items()), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
