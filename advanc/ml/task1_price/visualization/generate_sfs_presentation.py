"""Generate publication-grade Forward & Backward Feature Selection presentation figure."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
import numpy as np

cache_dir = os.path.join(os.path.dirname(__file__), ".mpl_cache")
os.makedirs(cache_dir, exist_ok=True)
os.environ["MPLCONFIGDIR"] = cache_dir

def generate_figure():
    # Load selection results from advanc/ml/task1_price/results/5m
    base_dir = r"c:\working\cn340\p1_2\advanc\ml\task1_price\results\5m"
    fwd_path = os.path.join(base_dir, "selection_forward.csv")
    bwd_path = os.path.join(base_dir, "selection_backward.csv")

    fwd = pd.read_csv(fwd_path)
    bwd = pd.read_csv(bwd_path)
    naive_cv = 0.800874

    fig = plt.figure(figsize=(20, 13.5), dpi=220)
    fig.patch.set_facecolor("#0B1120")  # Deep slate navy background

    # Title & Subtitle (fig.text to prevent ghost axes)
    fig.text(
        0.035, 0.965,
        "Sequential Feature Selection (SFS) — Forward vs Backward Elimination",
        fontsize=22, fontweight="bold", color="#F8FAFC", ha="left", va="top"
    )
    fig.text(
        0.035, 0.938,
        "Task 1: 5-Minute Intraday Price Prediction | Walk-Forward Train-Fold Cross Validation (CV RMSE on 5-Minute Bars)",
        fontsize=12.5, color="#94A3B8", ha="left", va="top"
    )

    # ----------------------------------------------------
    # Top Plot 1: Forward Selection Curve
    # ----------------------------------------------------
    ax1 = fig.add_axes([0.05, 0.48, 0.42, 0.42])
    ax1.set_facecolor("#162032")
    for spine in ax1.spines.values():
        spine.set_color("#334155")

    # Plot Forward Curve
    best_fwd_idx = fwd["cv_rmse"].idxmin()
    best_fwd_n = fwd.loc[best_fwd_idx, "n_features"]
    best_fwd_rmse = fwd.loc[best_fwd_idx, "cv_rmse"]

    # Trajectory down to best
    ax1.plot(
        fwd.loc[:best_fwd_idx, "n_features"], fwd.loc[:best_fwd_idx, "cv_rmse"],
        color="#38BDF8", linewidth=2.4, marker="o", markersize=6.5, label="Forward Trajectory (Improving)"
    )
    # Trajectory after best (overfitting)
    ax1.plot(
        fwd.loc[best_fwd_idx:, "n_features"], fwd.loc[best_fwd_idx:, "cv_rmse"],
        color="#F87171", linewidth=2.0, linestyle="--", marker="o", markersize=5.5, label="Overfitting Zone (Degrading)"
    )

    # Naive baseline horizontal line
    ax1.axhline(naive_cv, color="#94A3B8", linestyle=":", linewidth=1.8, label=f"Naive (No Features): {naive_cv:.4f} THB")

    # Best point highlight
    ax1.scatter([best_fwd_n], [best_fwd_rmse], s=260, facecolors="none", edgecolors="#F43F5E", linewidths=3.0, zorder=5)
    ax1.scatter([best_fwd_n], [best_fwd_rmse], s=70, color="#F43F5E", zorder=6)
    ax1.text(
        best_fwd_n, best_fwd_rmse - 0.0045,
        f"★ Optimal: {int(best_fwd_n)} Features\nCV RMSE = {best_fwd_rmse:.4f} THB\n(-8.45% vs Naive)",
        color="#34D399", fontsize=9.5, fontweight="bold", ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#064E3B", edgecolor="#10B981", alpha=0.9, linewidth=1.0)
    )

    # Annotate key features added
    for i in range(1, 9):
        feat = fwd.loc[i, "feature"]
        x = fwd.loc[i, "n_features"]
        y = fwd.loc[i, "cv_rmse"]
        ax1.annotate(
            f"+{feat}", (x, y),
            fontsize=7.8, rotation=45, color="#E2E8F0",
            xytext=(-4, 8), textcoords="offset points", ha="left"
        )

    ax1.set_title("Forward Feature Selection (Starts Empty → Adds Best Feature)", color="#F8FAFC", fontsize=13, fontweight="bold", loc="left", pad=10)
    ax1.set_xlabel("Number of Selected Features (k)", color="#94A3B8", fontsize=10.5, labelpad=6)
    ax1.set_ylabel("Train Fold CV RMSE (THB) — Lower is Better", color="#94A3B8", fontsize=10.5, labelpad=8)
    ax1.set_ylim(0.725, 0.812)
    ax1.set_xlim(-0.8, 22.2)
    ax1.grid(color="#334155", linestyle="--", alpha=0.5)
    ax1.tick_params(colors="#94A3B8", labelsize=9.5)
    ax1.legend(loc="upper right", facecolor="#0B1120", edgecolor="#334155", fontsize=9, labelcolor="#E2E8F0")

    # ----------------------------------------------------
    # Top Plot 2: Backward Elimination Curve
    # ----------------------------------------------------
    ax2 = fig.add_axes([0.53, 0.48, 0.42, 0.42])
    ax2.set_facecolor("#162032")
    for spine in ax2.spines.values():
        spine.set_color("#334155")

    best_bwd_idx = bwd["cv_rmse"].idxmin()
    best_bwd_n = bwd.loc[best_bwd_idx, "n_features"]
    best_bwd_rmse = bwd.loc[best_bwd_idx, "cv_rmse"]

    # Trajectory down to best (removing noisy features)
    bwd_sorted = bwd.sort_values("n_features")
    ax2.plot(
        bwd_sorted[bwd_sorted["n_features"] >= best_bwd_n]["n_features"],
        bwd_sorted[bwd_sorted["n_features"] >= best_bwd_n]["cv_rmse"],
        color="#F59E0B", linewidth=2.4, marker="o", markersize=6.5, label="Pruning Noise (Improving)"
    )
    # Trajectory below best (underfitting)
    ax2.plot(
        bwd_sorted[bwd_sorted["n_features"] <= best_bwd_n]["n_features"],
        bwd_sorted[bwd_sorted["n_features"] <= best_bwd_n]["cv_rmse"],
        color="#F87171", linewidth=2.0, linestyle="--", marker="o", markersize=5.5, label="Underfitting Zone (Losing Signal)"
    )

    ax2.axhline(naive_cv, color="#94A3B8", linestyle=":", linewidth=1.8, label=f"Naive (No Features): {naive_cv:.4f} THB")

    # Best point highlight
    ax2.scatter([best_bwd_n], [best_bwd_rmse], s=260, facecolors="none", edgecolors="#F43F5E", linewidths=3.0, zorder=5)
    ax2.scatter([best_bwd_n], [best_bwd_rmse], s=70, color="#F43F5E", zorder=6)
    ax2.text(
        best_bwd_n, best_bwd_rmse - 0.0045,
        f"★ Optimal: {int(best_bwd_n)} Features\nCV RMSE = {best_bwd_rmse:.4f} THB\n(-8.38% vs Naive)",
        color="#34D399", fontsize=9.5, fontweight="bold", ha="center", va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#064E3B", edgecolor="#10B981", alpha=0.9, linewidth=1.0)
    )

    # Annotate dropped features at key steps
    for _, r in bwd.iterrows():
        if r["step"] in [1, 3, 6, 9, 12, 14, 17, 20]:
            feat = r["feature"]
            x = r["n_features"]
            y = r["cv_rmse"]
            ax2.annotate(
                f"-{feat}", (x, y),
                fontsize=7.8, rotation=45, color="#CBD5E1",
                xytext=(-4, 8), textcoords="offset points", ha="left"
            )

    ax2.set_title("Backward Feature Elimination (Starts All 21 → Removes Weakest)", color="#F8FAFC", fontsize=13, fontweight="bold", loc="left", pad=10)
    ax2.set_xlabel("Number of Remaining Features (k)", color="#94A3B8", fontsize=10.5, labelpad=6)
    ax2.set_ylabel("Train Fold CV RMSE (THB) — Lower is Better", color="#94A3B8", fontsize=10.5, labelpad=8)
    ax2.set_ylim(0.725, 0.812)
    ax2.set_xlim(-0.8, 22.2)
    ax2.grid(color="#334155", linestyle="--", alpha=0.5)
    ax2.tick_params(colors="#94A3B8", labelsize=9.5)
    ax2.legend(loc="upper right", facecolor="#0B1120", edgecolor="#334155", fontsize=9, labelcolor="#E2E8F0")

    # ----------------------------------------------------
    # Bottom Left: Chosen Features Ranking Table
    # ----------------------------------------------------
    ax_table = fig.add_axes([0.05, 0.05, 0.50, 0.38])
    ax_table.axis("off")
    ax_table.set_xlim(0, 1.0)
    ax_table.set_ylim(0, 1.0)

    # Box background for features table
    tbox = patches.FancyBboxPatch(
        (0.00, 0.00), 1.00, 1.00,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor="#162032", edgecolor="#334155", linewidth=1.2
    )
    ax_table.add_patch(tbox)

    ax_table.text(
        0.03, 0.93, "Selected Optimal Feature Subset (Top 8 from Forward SFS)",
        color="#F8FAFC", fontsize=12.5, fontweight="bold", va="center"
    )
    ax_table.text(
        0.03, 0.86, "Ranked by incremental predictive contribution to 5m price prediction",
        color="#94A3B8", fontsize=9.2, va="center"
    )

    feature_info = [
        ("1", "close_loc_15m", "Price Location", "0.7407", "Close position relative to 15-min High-Low range (0 to 1)"),
        ("2", "signed_vol_15m", "Order Flow", "0.7383", "Directional trading volume (+ on green candle, - on red)"),
        ("3", "day_ret", "Session Trend", "0.7373", "Cumulative return from session opening to current bar"),
        ("4", "vol_rel_15m", "Relative Vol.", "0.7358", "Volume ratio relative to historical average (Volume Surge)"),
        ("5", "ret_15m", "Short Mom.", "0.7348", "Percentage return over trailing 15 minutes (last 3 bars)"),
        ("6", "rsi_14", "Technical Osc.", "0.7343", "Relative Strength Index (RSI 14) indicating overbought/sold"),
        ("7", "is_afternoon", "Session Flag", "0.7339", "Binary regime switch flag (Afternoon vs Morning session)"),
        ("8", "ret_60m", "Med. Momentum", "0.7332", "Momentum return over trailing 1 hour (last 12 bars)"),
    ]

    # Header
    ax_table.text(0.03, 0.77, "Rank", color="#94A3B8", fontsize=9, fontweight="bold", va="center")
    ax_table.text(0.11, 0.77, "Feature Name", color="#94A3B8", fontsize=9, fontweight="bold", va="center")
    ax_table.text(0.38, 0.77, "Category", color="#94A3B8", fontsize=9, fontweight="bold", va="center")
    ax_table.text(0.57, 0.77, "CV RMSE", color="#94A3B8", fontsize=9, fontweight="bold", va="center")
    ax_table.text(0.70, 0.77, "Description / Intuition", color="#94A3B8", fontsize=9, fontweight="bold", va="center")

    line = patches.Rectangle((0.02, 0.73), 0.96, 0.002, facecolor="#334155")
    ax_table.add_patch(line)

    y_row = 0.67
    for rank, name, cat, score, desc in feature_info:
        cat_c = "#38BDF8" if "Momentum" in cat else ("#34D399" if "Order" in cat else ("#F59E0B" if "Price" in cat else "#CBD5E1"))
        ax_table.text(0.04, y_row, rank, color="#F8FAFC", fontsize=9.5, fontweight="bold", va="center")
        ax_table.text(0.11, y_row, name, color="#38BDF8", fontsize=9.5, fontfamily="monospace", fontweight="bold", va="center")
        ax_table.text(0.38, y_row, cat, color=cat_c, fontsize=8.8, fontweight="semibold", va="center")
        ax_table.text(0.57, y_row, score, color="#F1F5F9", fontsize=9.0, fontfamily="monospace", va="center")
        ax_table.text(0.70, y_row, desc, color="#CBD5E1", fontsize=8.2, va="center")
        y_row -= 0.075

    # ----------------------------------------------------
    # Bottom Right: Methodological Insights / Presentation Talking Points
    # ----------------------------------------------------
    ax_notes = fig.add_axes([0.58, 0.05, 0.37, 0.38])
    ax_notes.axis("off")
    ax_notes.set_xlim(0, 1.0)
    ax_notes.set_ylim(0, 1.0)

    nbox = patches.FancyBboxPatch(
        (0.00, 0.00), 1.00, 1.00,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor="#162032", edgecolor="#3B82F6", linewidth=1.2
    )
    ax_notes.add_patch(nbox)

    ax_notes.text(
        0.04, 0.93, "Key Methodological Insights (Core Presentation Takeaways)",
        color="#F8FAFC", fontsize=12.0, fontweight="bold", va="center"
    )

    points = [
        ("1. Methodological Convergence (Forward & Backward)",
         "Both Forward SFS (starts at 0) and Backward Elimination (starts at 21) converge\n"
         "on the same core subset (8 vs 7 features) with near-identical CV RMSE (0.7332 vs 0.7337 THB),\n"
         "demonstrating high feature stability."),

        ("2. U-Shaped Parabola (Bias-Variance Tradeoff)",
         "* Underfitting (1-7 features): High bias, insufficient market context.\n"
         "* Sweet Spot (8 features): Optimal balance, cuts RMSE by -8.45% vs Naive baseline.\n"
         "* Overfitting / Noise (>8 features): Redundant noise degrades out-of-fold generalization,\n"
         "  causing CV RMSE to climb back up to 0.7510 THB."),

        ("3. Strict Leakage-Free Protocol (Walk-Forward CV)",
         "Feature selection runs exclusively on training folds using day-blocked CV.\n"
         "Validation and test partitions were never exposed during the selection process."),

        ("4. Domain Market Insight (Microstructure Synergy)",
         "Predictive power comes from combining Intraday Price Location + Directional Volume\n"
         "+ Multi-horizon Returns (15m, 60m), capturing momentum and institutional orderflow.")
    ]

    y_p = 0.82
    for title_p, body_p in points:
        ax_notes.text(0.04, y_p, title_p, color="#38BDF8", fontsize=9.2, fontweight="bold", va="top")
        ax_notes.text(0.04, y_p - 0.045, body_p, color="#CBD5E1", fontsize=8.0, va="top")
        y_p -= 0.20

    # Save outputs
    out_dir1 = r"c:\working\cn340\p1_2\advanc\ml\task1_price\results\5m\figures"
    out_file1 = os.path.join(out_dir1, "feature_selection_presentation.png")
    out_file2 = r"c:\working\cn340\p1_2\kbank\task1_session\feature_selection_presentation.png"
    artifact_dir = r"C:\Users\LENOVO\.gemini\antigravity\brain\df4e5e2f-aac6-4a85-8cca-77afd13245a7"
    out_file3 = os.path.join(artifact_dir, "feature_selection_presentation.png")

    plt.savefig(out_file1, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=220)
    plt.savefig(out_file2, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=220)
    plt.savefig(out_file3, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=220)
    plt.close()
    print("Feature selection presentation graphic generated successfully!")

if __name__ == "__main__":
    generate_figure()
