"""
task3_evenodd/run_feature_selection.py
-------------------------------------------------------------------------
Task 3: Y_EvenOdd (Binary Classification Even/Odd Price Decimal)
Feature Selection Analysis: Forward Selection vs Backward Elimination
Metric: Accuracy (%) - Higher is Better
-------------------------------------------------------------------------
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SequentialFeatureSelector

sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PLOTS_DIR = os.path.join(CURRENT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from features.task_features import build_features, get_feature_columns


def run_feature_selection_task3(ticker: str = "KBANK"):
    print(f"\n=======================================================")
    print(f"🔍 [TASK 3: EVEN/ODD] FEATURE SELECTION: [{ticker}]")
    print(f"=======================================================")

    train_csv = os.path.join(DATA_DIR, f"{ticker}_train_2021_2024.csv")
    val_csv = os.path.join(DATA_DIR, f"{ticker}_val_2025_jan_oct.csv")

    df_train_raw = pd.read_csv(train_csv)
    df_val_raw = pd.read_csv(val_csv)

    tick_size = 0.50 if ticker == "ADVANC" else 1.00
    df_train = build_features(df_train_raw, tick_size=tick_size)
    df_val = build_features(df_val_raw, tick_size=tick_size)

    feature_cols = get_feature_columns(ticker)
    n_features = len(feature_cols)

    X_train = df_train[feature_cols].values
    y_train = df_train['Y_EvenOdd'].values
    X_val = df_val[feature_cols].values
    y_val = df_val['Y_EvenOdd'].values

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    base_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)

    # 1. Forward Selection
    print("\n--- 1. SEQUENTIAL FORWARD SELECTION (SFS) ---")
    forward_results = []
    forward_feature_sets = {}

    for k in range(1, n_features):
        sfs = SequentialFeatureSelector(
            base_model,
            n_features_to_select=k,
            direction='forward',
            cv=3,
            scoring='accuracy',
            n_jobs=-1
        )
        sfs.fit(X_train_scaled, y_train)
        selected_mask = sfs.get_support()
        selected_names = [col for col, sel in zip(feature_cols, selected_mask) if sel]

        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf.fit(X_train_scaled[:, selected_mask], y_train)
        val_acc = clf.score(X_val_scaled[:, selected_mask], y_val) * 100.0
        train_acc = clf.score(X_train_scaled[:, selected_mask], y_train) * 100.0

        forward_results.append({
            'k': k,
            'train_acc': train_acc,
            'val_acc': val_acc,
            'features': selected_names
        })
        forward_feature_sets[k] = selected_names
        new_feat = selected_names[-1] if k == 1 else [f for f in selected_names if f not in forward_feature_sets[k-1]]
        print(f"Step {k:2d}: Added -> {str(new_feat):<30} | Val Acc = {val_acc:.2f}% | Train Acc = {train_acc:.2f}%")

    # k = n_features
    clf_all = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    clf_all.fit(X_train_scaled, y_train)
    val_acc_all = clf_all.score(X_val_scaled, y_val) * 100.0
    train_acc_all = clf_all.score(X_train_scaled, y_train) * 100.0
    forward_results.append({
        'k': n_features,
        'train_acc': train_acc_all,
        'val_acc': val_acc_all,
        'features': feature_cols
    })
    print(f"Step {n_features:2d}: All Features Included           | Val Acc = {val_acc_all:.2f}% | Train Acc = {train_acc_all:.2f}%")

    # 2. Backward Elimination
    print("\n--- 2. SEQUENTIAL BACKWARD ELIMINATION (SBE) ---")
    backward_results = [{
        'k': n_features,
        'train_acc': train_acc_all,
        'val_acc': val_acc_all,
        'features': feature_cols
    }]
    for k in range(n_features - 1, 0, -1):
        sbe = SequentialFeatureSelector(
            base_model,
            n_features_to_select=k,
            direction='backward',
            cv=3,
            scoring='accuracy',
            n_jobs=-1
        )
        sbe.fit(X_train_scaled, y_train)
        selected_mask = sbe.get_support()
        selected_names = [col for col, sel in zip(feature_cols, selected_mask) if sel]

        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf.fit(X_train_scaled[:, selected_mask], y_train)
        val_acc = clf.score(X_val_scaled[:, selected_mask], y_val) * 100.0
        train_acc = clf.score(X_train_scaled[:, selected_mask], y_train) * 100.0

        backward_results.append({
            'k': k,
            'train_acc': train_acc,
            'val_acc': val_acc,
            'features': selected_names
        })
        print(f"Remaining {k:2d} features: Val Acc = {val_acc:.2f}% | Train Acc = {train_acc:.2f}%")

    df_fwd = pd.DataFrame(forward_results)
    df_bwd = pd.DataFrame(backward_results).sort_values('k')

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)

    # Subplot 1: Forward Selection Efficiency
    best_k_fwd = df_fwd.loc[df_fwd['val_acc'].idxmax()]
    axes[0].plot(df_fwd['k'], df_fwd['val_acc'], marker='o', linewidth=2.5, color='#8E24AA', label='Validation Accuracy (%)')
    axes[0].plot(df_fwd['k'], df_fwd['train_acc'], marker='s', linewidth=1.8, linestyle='--', color='#CE93D8', label='Train Accuracy (%)')
    axes[0].axhline(50.0, color='crimson', linestyle=':', label='Random 50/50 Baseline')
    axes[0].axvline(best_k_fwd['k'], color='#FF8C00', linestyle='--', label=f'Plateau Peak (k={int(best_k_fwd["k"])}, Acc={best_k_fwd["val_acc"]:.1f}%)')
    axes[0].scatter([best_k_fwd['k']], [best_k_fwd['val_acc']], color='#FF8C00', s=120, zorder=5)

    axes[0].set_title(f"[{ticker}] Task 3 Forward Feature Selection: Efficiency Curve", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Number of Selected Features (k)", fontsize=12)
    axes[0].set_ylabel("Accuracy (%)", fontsize=12)
    axes[0].set_xticks(range(1, n_features + 1))
    axes[0].set_ylim(40, 70)
    axes[0].legend(loc='lower right', framealpha=0.9)
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Subplot 2: SFS vs SBE
    axes[1].plot(df_fwd['k'], df_fwd['val_acc'], marker='o', linewidth=2.2, color='#8E24AA', label='Forward Selection (SFS)')
    axes[1].plot(df_bwd['k'], df_bwd['val_acc'], marker='^', linewidth=2.2, color='#43A047', label='Backward Elimination (SBE)')
    axes[1].axhline(50.0, color='crimson', linestyle=':', label='Random 50/50 Baseline')
    axes[1].set_title(f"[{ticker}] Task 3 SFS vs SBE Feature Trajectory", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Number of Features (k)", fontsize=12)
    axes[1].set_ylabel("Validation Accuracy (%)", fontsize=12)
    axes[1].set_xticks(range(1, n_features + 1))
    axes[1].set_ylim(40, 70)
    axes[1].legend(loc='lower right', framealpha=0.9)
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, f"{ticker}_feature_selection_efficiency.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f" 💾 Saved plot to: {out_path}")
    return df_fwd, df_bwd


if __name__ == "__main__":
    for ticker in ["KBANK", "ADVANC"]:
        run_feature_selection_task3(ticker)
