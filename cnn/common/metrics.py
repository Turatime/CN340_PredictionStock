"""
cnn/common/metrics.py: metric ชุดเดียวกับ task เดิม + ตัวที่ Image.pdf แนะนำ (Precision/Recall/F1 ไม่ดูแค่ Accuracy)
"""

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)


def price_metrics(close, y_price, pred_ret):
    """Task 1: แปลง return -> ราคา แล้ววัดเป็นบาท เทียบ Naive (No-Change: Close_{t+1} = Close_t)"""
    pred_price = close * (1.0 + pred_ret)
    actual_dir = (y_price > close).astype(int)
    pred_dir = (pred_price > close).astype(int)
    rmse = float(np.sqrt(mean_squared_error(y_price, pred_price)))
    naive_rmse = float(np.sqrt(mean_squared_error(y_price, close)))
    return {
        "Test RMSE": rmse,
        "Test MAE": float(mean_absolute_error(y_price, pred_price)),
        "Test R²": float(r2_score(y_price, pred_price)),
        "Dir Acc (%)": accuracy_score(actual_dir, pred_dir) * 100,
        "Dir F1 (%)": f1_score(actual_dir, pred_dir, zero_division=0) * 100,
        "Naive RMSE": naive_rmse,
        "Naive MAE": float(mean_absolute_error(y_price, close)),
        "Beat Naive (฿)": naive_rmse - rmse,
    }, pred_price, actual_dir, pred_dir


def class_metrics(y_true, prob, y_train, threshold=0.5):
    """Task 2/3: metric ที่ threshold 0.5 + AUC + Naive Majority (ทายคลาสที่เจอบ่อยสุดใน train ทุกวัน)"""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(prob) >= threshold).astype(int)
    majority = int(np.mean(y_train) >= 0.5)
    naive_acc = accuracy_score(y_true, np.full_like(y_true, majority))
    hits = int((pred == y_true).sum())
    return {
        "Test Acc (%)": accuracy_score(y_true, pred) * 100,
        "Balanced Acc (%)": balanced_accuracy_score(y_true, pred) * 100,
        "F1-Score (%)": f1_score(y_true, pred, zero_division=0) * 100,
        "Precision (%)": precision_score(y_true, pred, zero_division=0) * 100,
        "Recall (%)": recall_score(y_true, pred, zero_division=0) * 100,
        "AUC": float(roc_auc_score(y_true, prob)) if len(set(y_true)) > 1 else float("nan"),
        "Naive Majority (%)": naive_acc * 100,
        # binomial test: Accuracy สูงกว่า max(Naive, 50%) อย่างมีนัยสำคัญไหม (< 0.05 = มีนัย)
        "p-value": float(binomtest(hits, len(y_true), p=min(max(naive_acc, 0.5), 1 - 1e-9), alternative="greater").pvalue),
    }, pred


def confusion(y_true, pred):
    return confusion_matrix(np.asarray(y_true).astype(int), np.asarray(pred).astype(int), labels=[0, 1])
