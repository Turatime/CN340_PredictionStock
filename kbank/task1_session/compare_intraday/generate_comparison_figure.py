"""Generate publication-quality comparison table and chart figure for KBANK Task 1."""
import os

cache_dir = os.path.join(os.path.dirname(__file__), ".mpl_cache")
os.makedirs(cache_dir, exist_ok=True)
os.environ["MPLCONFIGDIR"] = cache_dir

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def generate_figure():
    # Create figure without auto-creating default axes
    fig = plt.figure(figsize=(20, 14.5), dpi=220)
    fig.patch.set_facecolor("#0B1120")  # Dark elegant background

    # ----------------------------------------------------
    # Header Area (using fig.text to prevent default axes creation)
    # ----------------------------------------------------
    fig.text(
        0.03, 0.965,
        "KBANK Intraday (5-Min) Price Prediction — Model Evaluation vs Baselines",
        fontsize=22, fontweight="bold", color="#F8FAFC", ha="left", va="top"
    )
    fig.text(
        0.03, 0.940,
        "Task 1 Primary Track (W = 12 bars / 60m lookback, h = 1 bar / +5m horizon, OHLC) | 5-Fold Nested Cross-Validation (N = 3,757 Out-of-Fold Samples)",
        fontsize=12.5, color="#94A3B8", ha="left", va="top"
    )

    # ----------------------------------------------------
    # Table Data Definition
    # ----------------------------------------------------
    models = [
        # Baselines
        {
            "cat": "Baseline", "cat_color": "#94A3B8",
            "name": "Naive Close (Persistence)", "sub": "Last observed bar close",
            "mae": "0.4044", "rmse": "0.6599",
            "rmse_vs_naive": "1.0000 (Ref)", "mae_vs_naive": "1.0000",
            "dir_acc": "49.50%", "delta_opp": "-23.11 pp",
            "ci": "[ Reference ]",
            "gate": "BENCHMARK", "gate_color": "#94A3B8", "gate_bg": "#1E293B"
        },
        {
            "cat": "Baseline", "cat_color": "#94A3B8",
            "name": "Drift Baseline", "sub": "Historic mean step",
            "mae": "0.4050", "rmse": "0.6599",
            "rmse_vs_naive": "1.0000 (+0.0%)", "mae_vs_naive": "1.0014",
            "dir_acc": "49.63%", "delta_opp": "-22.98 pp",
            "ci": "[-0.0000, +0.0000]",
            "gate": "NOT ESTABLISHED", "gate_color": "#F87171", "gate_bg": "#450A0A"
        },
        {
            "cat": "Baseline", "cat_color": "#94A3B8",
            "name": "Moving Average (MA-3)", "sub": "3-bar moving average",
            "mae": "0.4229", "rmse": "0.5812",
            "rmse_vs_naive": "0.8806 (-11.9%)", "mae_vs_naive": "1.0456",
            "dir_acc": "80.03%", "delta_opp": "+7.41 pp",
            "ci": "[-0.0923, -0.0681]",
            "gate": "PASS (5/5)", "gate_color": "#34D399", "gate_bg": "#064E3B"
        },

        # Classical Machine Learning
        {
            "cat": "Classical ML", "cat_color": "#F59E0B",
            "name": "Ridge Regression", "sub": "L2 regularization",
            "mae": "0.4543", "rmse": "0.5443",
            "rmse_vs_naive": "0.8248 (-17.5%)", "mae_vs_naive": "1.1233",
            "dir_acc": "90.38%", "delta_opp": "+17.77 pp",
            "ci": "[-0.1286, -0.1057]",
            "gate": "PASS (5/5)", "gate_color": "#34D399", "gate_bg": "#064E3B",
            "best_rmse": True
        },
        {
            "cat": "Classical ML", "cat_color": "#F59E0B",
            "name": "Lasso Regression", "sub": "L1 sparse selection",
            "mae": "0.4534", "rmse": "0.5474",
            "rmse_vs_naive": "0.8295 (-17.1%)", "mae_vs_naive": "1.1212",
            "dir_acc": "90.78%", "delta_opp": "+18.17 pp",
            "ci": "[-0.1241, -0.1040]",
            "gate": "PASS (5/5)", "gate_color": "#34D399", "gate_bg": "#064E3B"
        },
        {
            "cat": "Classical ML", "cat_color": "#F59E0B",
            "name": "Random Forest", "sub": "Ensemble trees (500 trees)",
            "mae": "0.4582", "rmse": "0.5460",
            "rmse_vs_naive": "0.8273 (-17.3%)", "mae_vs_naive": "1.1328",
            "dir_acc": "91.58%", "delta_opp": "+18.97 pp",
            "ci": "[-0.1259, -0.1054]",
            "gate": "PASS (5/5)", "gate_color": "#34D399", "gate_bg": "#064E3B",
            "best_acc": True
        },
        {
            "cat": "Classical ML", "cat_color": "#F59E0B",
            "name": "XGBoost", "sub": "Gradient boosted decision trees",
            "mae": "0.4573", "rmse": "0.5497",
            "rmse_vs_naive": "0.8329 (-16.7%)", "mae_vs_naive": "1.1308",
            "dir_acc": "91.05%", "delta_opp": "+18.44 pp",
            "ci": "[-0.1231, -0.1008]",
            "gate": "PASS (5/5)", "gate_color": "#34D399", "gate_bg": "#064E3B"
        },
        {
            "cat": "Classical ML", "cat_color": "#F59E0B",
            "name": "RBF-SVR", "sub": "Support Vector Regression",
            "mae": "0.4957", "rmse": "0.6037",
            "rmse_vs_naive": "0.9149 (-8.5%)", "mae_vs_naive": "1.2256",
            "dir_acc": "86.37%", "delta_opp": "+13.76 pp",
            "ci": "[-0.0660, -0.0473]",
            "gate": "PASS (5/5)", "gate_color": "#34D399", "gate_bg": "#064E3B"
        },
        {
            "cat": "Classical ML", "cat_color": "#F59E0B",
            "name": "Classic Best (Inner CV)", "sub": "Fold-selected representative",
            "mae": "0.4538", "rmse": "0.5451",
            "rmse_vs_naive": "0.8259 (-17.4%)", "mae_vs_naive": "1.1221",
            "dir_acc": "90.45%", "delta_opp": "+17.84 pp",
            "ci": "[-0.1277, -0.1052]",
            "gate": "PASS (5/5)", "gate_color": "#34D399", "gate_bg": "#064E3B"
        },

        # Neural Networks
        {
            "cat": "Neural Net", "cat_color": "#38BDF8",
            "name": "ANN (MLP, 5-seed mean)", "sub": "Multi-layer perceptron",
            "mae": "0.4548", "rmse": "0.5455",
            "rmse_vs_naive": "0.8266 (-17.3%)", "mae_vs_naive": "1.1245",
            "dir_acc": "90.45%", "delta_opp": "+17.84 pp",
            "ci": "[-0.1267, -0.1054]",
            "gate": "PASS (5/5)", "gate_color": "#34D399", "gate_bg": "#064E3B"
        },
        {
            "cat": "Neural Net", "cat_color": "#38BDF8",
            "name": "CNN (1D-CNN, 5-seed mean)", "sub": "Temporal convolutional network",
            "mae": "0.4577", "rmse": "0.5524",
            "rmse_vs_naive": "0.8370 (-16.3%)", "mae_vs_naive": "1.1317",
            "dir_acc": "90.18%", "delta_opp": "+17.57 pp",
            "ci": "[-0.1196, -0.0977]",
            "gate": "PASS (5/5)", "gate_color": "#34D399", "gate_bg": "#064E3B"
        },
    ]

    # Create Axes for Table
    # Bounds: [left, bottom, width, height]
    ax_table = fig.add_axes([0.02, 0.44, 0.96, 0.48])
    ax_table.axis("off")
    ax_table.set_xlim(0, 1.0)
    ax_table.set_ylim(0, 1.0)

    # Column layout with precise x coordinates and clean spacing
    col_defs = [
        {"id": "cat", "title": "Category", "x": 0.015, "align": "left"},
        {"id": "model", "title": "Model Architecture", "x": 0.105, "align": "left"},
        {"id": "mae", "title": "MAE (THB)", "x": 0.315, "align": "right"},
        {"id": "rmse", "title": "RMSE (THB)", "x": 0.395, "align": "right"},
        {"id": "rmse_r", "title": "RMSE vs Naive", "x": 0.505, "align": "right"},
        {"id": "mae_r", "title": "MAE vs Naive", "x": 0.585, "align": "right"},
        {"id": "dir_acc", "title": "Dir. Acc. (Changed)", "x": 0.690, "align": "right"},
        {"id": "delta_opp", "title": "Δ vs Oppose", "x": 0.770, "align": "right"},
        {"id": "ci", "title": "95% CI vs Naive", "x": 0.840, "align": "center"},
        {"id": "gate", "title": "Superiority Gate", "x": 0.940, "align": "center"},
    ]

    # Header bar
    header_box = patches.FancyBboxPatch(
        (0.008, 0.925), 0.984, 0.065,
        boxstyle="round,pad=0.005,rounding_size=0.012",
        facecolor="#1E293B", edgecolor="#334155", linewidth=1.2
    )
    ax_table.add_patch(header_box)

    for c in col_defs:
        ax_table.text(
            c["x"], 0.957, c["title"],
            color="#F1F5F9", fontsize=11, fontweight="bold",
            ha=c["align"], va="center"
        )

    # Render rows
    y_top = 0.865
    row_gap = 0.076

    for idx, m in enumerate(models):
        y_center = y_top - (idx * row_gap)
        
        # Determine background
        row_bg = "#162032" if (idx % 2 == 1) else "#0F172A"
        edge_c = "#334155" if (idx % 2 == 1) else "#1E293B"
        if m.get("best_rmse"):
            row_bg = "#0D333E"  # Cyan highlight for lowest RMSE
            edge_c = "#0284C7"
        elif m.get("best_acc"):
            row_bg = "#0B382A"  # Emerald highlight for top Acc
            edge_c = "#059669"

        row_box = patches.FancyBboxPatch(
            (0.008, y_center - 0.030), 0.984, 0.062,
            boxstyle="round,pad=0.004,rounding_size=0.009",
            facecolor=row_bg, edgecolor=edge_c, linewidth=1.0
        )
        ax_table.add_patch(row_box)

        # 1. Category
        ax_table.text(
            col_defs[0]["x"], y_center, m["cat"],
            color=m["cat_color"], fontsize=10, fontweight="bold",
            ha="left", va="center"
        )

        # 2. Model Name & Subtitle
        badge = "  ★ [Lowest RMSE]" if m.get("best_rmse") else ("  ★ [Top Acc]" if m.get("best_acc") else "")
        name_color = "#38BDF8" if m.get("best_rmse") else ("#34D399" if m.get("best_acc") else "#F8FAFC")
        
        ax_table.text(
            col_defs[1]["x"], y_center + 0.010, m["name"] + badge,
            color=name_color, fontsize=10.5, fontweight="bold" if badge else "semibold",
            ha="left", va="center"
        )
        ax_table.text(
            col_defs[1]["x"], y_center - 0.012, m["sub"],
            color="#64748B", fontsize=8.5,
            ha="left", va="center"
        )

        # 3. MAE
        ax_table.text(
            col_defs[2]["x"], y_center, m["mae"],
            color="#E2E8F0", fontsize=10.5, fontfamily="monospace",
            ha="right", va="center"
        )

        # 4. RMSE
        rmse_c = "#38BDF8" if m.get("best_rmse") else "#F8FAFC"
        ax_table.text(
            col_defs[3]["x"], y_center, m["rmse"],
            color=rmse_c, fontsize=10.5, fontweight="bold" if m.get("best_rmse") else "normal",
            fontfamily="monospace", ha="right", va="center"
        )

        # 5. RMSE vs Naive
        rmse_r_color = "#34D399" if ("-" in m["rmse_vs_naive"]) else ("#94A3B8" if "Ref" in m["rmse_vs_naive"] else "#F87171")
        ax_table.text(
            col_defs[4]["x"], y_center, m["rmse_vs_naive"],
            color=rmse_r_color, fontsize=10, fontweight="bold",
            ha="right", va="center"
        )

        # 6. MAE vs Naive
        ax_table.text(
            col_defs[5]["x"], y_center, m["mae_vs_naive"],
            color="#CBD5E1", fontsize=10,
            ha="right", va="center"
        )

        # 7. Directional Accuracy
        acc_val = float(m["dir_acc"].replace("%", ""))
        acc_c = "#34D399" if acc_val > 90 else ("#FBBF24" if acc_val > 75 else "#94A3B8")
        ax_table.text(
            col_defs[6]["x"], y_center, m["dir_acc"],
            color=acc_c, fontsize=10.5, fontweight="bold",
            ha="right", va="center"
        )

        # 8. Delta Oppose
        opp_color = "#34D399" if m["delta_opp"].startswith("+") else "#F87171"
        ax_table.text(
            col_defs[7]["x"], y_center, m["delta_opp"],
            color=opp_color, fontsize=10,
            ha="right", va="center"
        )

        # 9. 95% CI
        ax_table.text(
            col_defs[8]["x"], y_center, m["ci"],
            color="#94A3B8", fontsize=9.2, fontfamily="monospace",
            ha="center", va="center"
        )

        # 10. Gate pill badge
        gate_x = col_defs[9]["x"]
        gate_rect = patches.FancyBboxPatch(
            (gate_x - 0.046, y_center - 0.016), 0.092, 0.032,
            boxstyle="round,pad=0.003,rounding_size=0.008",
            facecolor=m["gate_bg"], edgecolor=m["gate_color"], linewidth=1.1
        )
        ax_table.add_patch(gate_rect)
        ax_table.text(
            gate_x, y_center, m["gate"],
            color=m["gate_color"], fontsize=8.5, fontweight="bold",
            ha="center", va="center"
        )

    # ----------------------------------------------------
    # Bottom Subplots: Charts
    # Position: bottom=0.15, height=0.25 to leave room for bottom note
    # ----------------------------------------------------
    # Chart 1: RMSE Comparison & Percentage Drop vs Naive
    ax1 = fig.add_axes([0.045, 0.155, 0.43, 0.255])
    ax1.set_facecolor("#162032")
    for spine in ax1.spines.values():
        spine.set_color("#334155")

    chart_models = ["Naive Close", "MA-3", "RBF-SVR", "CNN", "XGBoost", "Lasso", "Random Forest", "ANN (MLP)", "Ridge"]
    rmse_vals = [0.6599, 0.5812, 0.6037, 0.5524, 0.5497, 0.5474, 0.5460, 0.5455, 0.5443]
    bar_colors = ["#64748B", "#F59E0B", "#F59E0B", "#38BDF8", "#F59E0B", "#F59E0B", "#F59E0B", "#38BDF8", "#34D399"]

    y_pos1 = np.arange(len(chart_models))
    bars1 = ax1.barh(y_pos1, rmse_vals, color=bar_colors, height=0.62, edgecolor="#0F172A", linewidth=1.2)
    ax1.set_yticks(y_pos1)
    ax1.set_yticklabels(chart_models, color="#E2E8F0", fontsize=10, fontweight="medium")
    ax1.set_xlabel("Out-of-Fold RMSE (THB) — Lower is Better", color="#94A3B8", fontsize=10.5, labelpad=8)
    ax1.set_xlim(0, 0.78)
    ax1.grid(axis="x", color="#334155", linestyle="--", alpha=0.5)
    ax1.tick_params(colors="#94A3B8", labelsize=9.5)
    ax1.set_title("Pooled RMSE Across Models (THB)", color="#F8FAFC", fontsize=12.5, fontweight="bold", loc="left", pad=12)

    for bar, val in zip(bars1, rmse_vals):
        pct = (val - 0.6599) / 0.6599 * 100
        lbl = f"{val:.4f}" if val == 0.6599 else f"{val:.4f}  ({pct:+.1f}%)"
        ax1.text(
            val + 0.012, bar.get_y() + bar.get_height() / 2, lbl,
            color="#F1F5F9", fontsize=9.2, va="center",
            fontweight="bold" if val < 0.55 else "normal"
        )

    # Chart 2: Directional Accuracy on Price Changes (%)
    ax2 = fig.add_axes([0.525, 0.155, 0.435, 0.255])
    ax2.set_facecolor("#162032")
    for spine in ax2.spines.values():
        spine.set_color("#334155")

    acc_models = ["Naive Close", "Drift", "MA-3", "RBF-SVR", "CNN", "Ridge", "ANN (MLP)", "Lasso", "XGBoost", "Random Forest"]
    acc_vals = [49.50, 49.63, 80.03, 86.37, 90.18, 90.38, 90.45, 90.78, 91.05, 91.58]
    acc_colors = ["#64748B", "#64748B", "#F59E0B", "#F59E0B", "#38BDF8", "#F59E0B", "#38BDF8", "#F59E0B", "#F59E0B", "#34D399"]

    y_pos2 = np.arange(len(acc_models))
    bars2 = ax2.barh(y_pos2, acc_vals, color=acc_colors, height=0.62, edgecolor="#0F172A", linewidth=1.2)
    ax2.set_yticks(y_pos2)
    ax2.set_yticklabels(acc_models, color="#E2E8F0", fontsize=10, fontweight="medium")
    ax2.set_xlabel("Changed-Bar Directional Accuracy (%) — Higher is Better", color="#94A3B8", fontsize=10.5, labelpad=8)
    ax2.set_xlim(0, 108)
    ax2.axvline(50, color="#EF4444", linestyle=":", linewidth=1.6, alpha=0.9, label="50% Coin Flip")
    ax2.axvline(72.61, color="#F59E0B", linestyle="--", linewidth=1.6, alpha=0.9, label="Oppose-Last Baseline (72.6%)")
    ax2.grid(axis="x", color="#334155", linestyle="--", alpha=0.5)
    ax2.tick_params(colors="#94A3B8", labelsize=9.5)
    ax2.set_title("Directional Accuracy on Price Changed Bars (%)", color="#F8FAFC", fontsize=12.5, fontweight="bold", loc="left", pad=12)
    ax2.legend(loc="lower right", facecolor="#0B1120", edgecolor="#334155", fontsize=9, labelcolor="#E2E8F0")

    for bar, val in zip(bars2, acc_vals):
        ax2.text(
            val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%",
            color="#F1F5F9", fontsize=9.2, va="center",
            fontweight="bold" if val > 90 else "normal"
        )

    # ----------------------------------------------------
    # Bottom Callout / Annotation
    # ----------------------------------------------------
    insight_text = (
        " KEY EMPIRICAL FINDINGS & PROTOCOL DECISION:\n"
        " 1. Superiority Gate: All Classical ML (Ridge, Lasso, RF, XGBoost, SVR) and Neural (ANN, CNN) models strictly PASS the Predeclared RMSE Gate\n"
        "    against Naive Close (Holm-adjusted p = 0.0019, 5/5 folds won). Drift baseline fails to establish superiority (p = 0.0791, 1/5 folds).\n"
        " 2. RMSE Reduction: Models cut RMSE by 16.3% - 17.5% vs Naive. Ridge achieves lowest RMSE (0.5443 THB), followed closely by ANN (0.5455 THB).\n"
        " 3. Trade-off (MAE vs RMSE): 60.1% of 5m bars have 0 price change. Naive gets 0 error on flat bars (lower MAE), but fails on price swings.\n"
        "    On changed bars, ML & Neural models achieve 90.2% - 91.6% directional accuracy and heavily penalize breakout errors."
    )
    fig.text(
        0.03, 0.02,
        insight_text,
        fontsize=9.8, color="#CBD5E1", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.7", facecolor="#162032", edgecolor="#3B82F6", alpha=0.85, linewidth=1.2)
    )

    # Save outputs
    out_dir = r"c:\working\cn340\p1_2\kbank\task1_session\runs\compare_20261101_v1\final_comparison_v1"
    out_file1 = os.path.join(out_dir, "model_comparison_table.png")
    out_file2 = r"c:\working\cn340\p1_2\kbank\task1_session\model_comparison_table.png"
    artifact_dir = r"C:\Users\LENOVO\.gemini\antigravity\brain\df4e5e2f-aac6-4a85-8cca-77afd13245a7"
    out_file3 = os.path.join(artifact_dir, "kbank_task1_model_comparison_table.png")

    plt.savefig(out_file1, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=220)
    plt.savefig(out_file2, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=220)
    plt.savefig(out_file3, bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=220)
    plt.close()
    print("Regenerated cleanly without ghost axes!")

if __name__ == "__main__":
    generate_figure()
