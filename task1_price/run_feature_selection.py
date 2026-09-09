"""
task1_price/run_feature_selection.py
-------------------------------------------------------------------------
Task 1: Y_Price (Price Prediction / Regression)
Feature Selection Analysis: Forward Selection vs Backward Elimination
Metric: Root Mean Squared Error (RMSE in Baht - Lower is Better)
-------------------------------------------------------------------------
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import mean_squared_error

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


def run_feature_selection_task1(ticker: str = "KBANK"):
    print(f"\n=======================================================")
    print(f"🔍 [TASK 1: PRICE] FEATURE SELECTION: [{ticker}]")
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
    y_train_ret = df_train['Y_Price_Return'].values
    y_train_price = df_train['Y_Price'].values
    close_prev_train = df_train['Close_prev'].values

    X_val = df_val[feature_cols].values
    y_val_ret = df_val['Y_Price_Return'].values
    y_val_price = df_val['Y_Price'].values
    close_prev_val = df_val['Close_prev'].values

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Base estimator: Ridge Regression
    base_model = Ridge(alpha=1.0, random_state=42)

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
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        sfs.fit(X_train_scaled, y_train_ret)
        selected_mask = sfs.get_support()
        selected_names = [col for col, sel in zip(feature_cols, selected_mask) if sel]

        reg = Ridge(alpha=1.0, random_state=42)
        reg.fit(X_train_scaled[:, selected_mask], y_train_ret)
        
        pred_ret_val = reg.predict(X_val_scaled[:, selected_mask])
        pred_price_val = close_prev_val * (1.0 + pred_ret_val)
        val_rmse = np.sqrt(mean_squared_error(y_val_price, pred_price_val))

        pred_ret_train = reg.predict(X_train_scaled[:, selected_mask])
        pred_price_train = close_prev_train * (1.0 + pred_ret_train)
        train_rmse = np.sqrt(mean_squared_error(y_train_price, pred_price_train))

        forward_results.append({
            'k': k,
            'train_rmse': train_rmse,
            'val_rmse': val_rmse,
            'features': selected_names
        })
        forward_feature_sets[k] = selected_names
        new_feat = selected_names[-1] if k == 1 else [f for f in selected_names if f not in forward_feature_sets[k-1]]
        print(f"Step {k:2d}: Added -> {str(new_feat):<30} | Val RMSE = {val_rmse:.3f} THB | Train RMSE = {train_rmse:.3f} THB")

    # k = n_features (All features)
    reg_all = Ridge(alpha=1.0, random_state=42)
    reg_all.fit(X_train_scaled, y_train_ret)
    pred_price_val_all = close_prev_val * (1.0 + reg_all.predict(X_val_scaled))
    val_rmse_all = np.sqrt(mean_squared_error(y_val_price, pred_price_val_all))
    pred_price_tr_all = close_prev_train * (1.0 + reg_all.predict(X_train_scaled))
    train_rmse_all = np.sqrt(mean_squared_error(y_train_price, pred_price_tr_all))

    forward_results.append({
        'k': n_features,
        'train_rmse': train_rmse_all,
        'val_rmse': val_rmse_all,
        'features': feature_cols
    })
    print(f"Step {n_features:2d}: All Features Included           | Val RMSE = {val_rmse_all:.3f} THB | Train RMSE = {train_rmse_all:.3f} THB")

    # 2. Backward Elimination
    print("\n--- 2. SEQUENTIAL BACKWARD ELIMINATION (SBE) ---")
    backward_results = [{
        'k': n_features,
        'train_rmse': train_rmse_all,
        'val_rmse': val_rmse_all,
        'features': feature_cols
    }]
    for k in range(n_features - 1, 0, -1):
        sbe = SequentialFeatureSelector(
            base_model,
            n_features_to_select=k,
            direction='backward',
            cv=3,
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        sbe.fit(X_train_scaled, y_train_ret)
        selected_mask = sbe.get_support()
        selected_names = [col for col, sel in zip(feature_cols, selected_mask) if sel]

        reg = Ridge(alpha=1.0, random_state=42)
        reg.fit(X_train_scaled[:, selected_mask], y_train_ret)
        pred_price_val = close_prev_val * (1.0 + reg.predict(X_val_scaled[:, selected_mask]))
        val_rmse = np.sqrt(mean_squared_error(y_val_price, pred_price_val))
        pred_price_tr = close_prev_train * (1.0 + reg.predict(X_train_scaled[:, selected_mask]))
        train_rmse = np.sqrt(mean_squared_error(y_train_price, pred_price_tr))

        backward_results.append({
            'k': k,
            'train_rmse': train_rmse,
            'val_rmse': val_rmse,
            'features': selected_names
        })
        print(f"Remaining {k:2d} features: Val RMSE = {val_rmse:.3f} THB | Train RMSE = {train_rmse:.3f} THB")

    # Naive Baseline RMSE
    naive_val_rmse = np.sqrt(mean_squared_error(y_val_price, close_prev_val))

    df_fwd = pd.DataFrame(forward_results)
    df_bwd = pd.DataFrame(backward_results).sort_values('k')

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300)

    # Subplot 1: Forward Selection Efficiency
    best_k_fwd = df_fwd.loc[df_fwd['val_rmse'].idxmin()]
    axes[0].plot(df_fwd['k'], df_fwd['val_rmse'], marker='o', linewidth=2.5, color='#1E88E5', label='Validation RMSE (THB)')
    axes[0].plot(df_fwd['k'], df_fwd['train_rmse'], marker='s', linewidth=1.8, linestyle='--', color='#90CAF9', label='Train RMSE (THB)')
    axes[0].axhline(naive_val_rmse, color='crimson', linestyle=':', label=f'Naive Baseline ({naive_val_rmse:.2f} THB)')
    axes[0].axvline(best_k_fwd['k'], color='#FF8C00', linestyle='--', label=f'Plateau Optimum (k={int(best_k_fwd["k"])}, RMSE={best_k_fwd["val_rmse"]:.2f})')
    axes[0].scatter([best_k_fwd['k']], [best_k_fwd['val_rmse']], color='#FF8C00', s=120, zorder=5)

    axes[0].set_title(f"[{ticker}] Task 1 Forward Feature Selection: Efficiency (Lower Error Wins)", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Number of Selected Features (k)", fontsize=12)
    axes[0].set_ylabel("RMSE (Thai Baht)", fontsize=12)
    axes[0].set_xticks(range(1, n_features + 1))
    axes[0].legend(loc='upper right', framealpha=0.9)
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Subplot 2: Forward vs Backward Comparison
    axes[1].plot(df_fwd['k'], df_fwd['val_rmse'], marker='o', linewidth=2.2, color='#1E88E5', label='Forward Selection (SFS)')
    axes[1].plot(df_bwd['k'], df_bwd['val_rmse'], marker='^', linewidth=2.2, color='#43A047', label='Backward Elimination (SBE)')
    axes[1].axhline(naive_val_rmse, color='crimson', linestyle=':', label=f'Naive Baseline ({naive_val_rmse:.2f} THB)')
    axes[1].set_title(f"[{ticker}] Task 1 SFS vs SBE Trajectory Comparison", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Number of Features (k)", fontsize=12)
    axes[1].set_ylabel("Validation RMSE (Thai Baht)", fontsize=12)
    axes[1].set_xticks(range(1, n_features + 1))
    axes[1].legend(loc='upper right', framealpha=0.9)
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, f"{ticker}_feature_selection_efficiency.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f" 💾 Saved plot to: {out_path}")
    return df_fwd, df_bwd


if __name__ == "__main__":
    for ticker in ["KBANK", "ADVANC"]:
        run_feature_selection_task1(ticker)
