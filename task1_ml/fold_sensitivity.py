"""Fold sensitivity analysis for Task 1 ML predictions.

Assesses whether evaluation conclusions (RMSE/naive RMSE ratio, per-fold ratio,
SE via core.one_se, and the ratio < 1 - SE criterion) are sensitive to the number
of folds (3, 4, 5, 6, 8) over the 184 evaluation days (task1_ml.core.eval_days).

If the input is from a window study (multiple windows present), also evaluates
whether the optimal window (lowest ratio) changes across fold counts.

Usage:
    python -m task1_ml.fold_sensitivity [input_csv] [--by COL ...] [--folds 3 4 5 6 8]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from task1_ml import core as C

DEFAULT_FOLDS = [3, 4, 5, 6, 8]
STANDARD_NON_GROUP_COLS = {
    "ticker",
    "round",
    "date",
    "y_price",
    "pred",
    "close",
    "base",
    "period",
    "y_ret_bps",
}


def resolve_base_col(df: pd.DataFrame) -> str:
    """Identify base price column: prefer 'base' if present, else 'close'."""
    if "base" in df.columns:
        return "base"
    if "close" in df.columns:
        return "close"
    raise ValueError("Input CSV must contain either 'close' or 'base' column for base price.")


def get_eval_days(
    df: pd.DataFrame,
    days: Sequence[pd.Timestamp | str] | None = None,
    end: pd.Timestamp | str = C.END_DEV,
) -> list[pd.Timestamp]:
    """Retrieve evaluation days, defaulting to the 184 common eval days <= end."""
    if days is not None:
        return sorted(pd.to_datetime(list(days)))

    end_ts = pd.Timestamp(end)
    df_dates = pd.to_datetime(df["date"])

    # If df has ticker and round, use core.eval_days with min_history=0
    if "ticker" in df.columns and "round" in df.columns:
        frames = []
        for (_, _), g in df.groupby(["ticker", "round"]):
            f = g.copy()
            f["date"] = pd.to_datetime(f["date"])
            frames.append(f)
        ed = C.eval_days(frames, min_history=0, end=end_ts)
        if len(ed) > 0:
            return sorted(ed)

    # Fallback to unique dates in df <= end
    valid = df_dates[df_dates <= end_ts]
    if len(valid) > 0:
        return sorted(valid.unique())
    return sorted(df_dates.unique())


def compute_fold_metrics(
    dates: Sequence[pd.Timestamp | str],
    y: Sequence[float],
    pred: Sequence[float],
    base: Sequence[float],
    folds: list[list[pd.Timestamp | str]],
) -> dict:
    """Compute overall ratio, per-fold ratios, SE (core.one_se), and pass_criterion."""
    t_tab = C.fold_table(dates, y, pred, base, folds)
    all_row = t_tab[t_tab["fold"].astype(str) == "all"].iloc[0]
    fold_rows = t_tab[t_tab["fold"].astype(str) != "all"]

    pooled_ratio = float(all_row["ratio"])
    fold_ratios = [float(r) for r in fold_rows["ratio"].values]
    se = float(C.one_se(fold_ratios)) if len(fold_ratios) > 1 else 0.0
    pass_1se = bool(pooled_ratio < 1.0 - se)

    return {
        "ratio": pooled_ratio,
        "rmse": float(all_row["rmse"]),
        "naive_rmse": float(all_row["naive_rmse"]),
        "se": se,
        "pass_1se": pass_1se,
        "fold_ratios": fold_ratios,
        "n_folds": len(folds),
    }


def detect_by_cols(df: pd.DataFrame, requested_by: list[str] | None = None) -> list[str]:
    """Determine grouping columns: use requested if given, else auto-detect."""
    if requested_by:
        # Filter out ticker/round if passed, since they are handled as base keys
        cols = [c for c in requested_by if c not in ("ticker", "round")]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Requested grouping column(s) not in CSV: {missing}")
        return cols

    # Auto-detect any column that is not part of standard non-group columns
    candidates = [c for c in df.columns if c not in STANDARD_NON_GROUP_COLS]
    return candidates


def run_fold_sensitivity(
    df: pd.DataFrame,
    by_cols: list[str] | None = None,
    fold_counts: Sequence[int] = DEFAULT_FOLDS,
    days: Sequence[pd.Timestamp | str] | None = None,
    end: pd.Timestamp | str = C.END_DEV,
) -> tuple[pd.DataFrame, dict]:
    """Run fold sensitivity analysis across the specified fold counts."""
    base_col = resolve_base_col(df)
    eval_days = get_eval_days(df, days=days, end=end)
    by = detect_by_cols(df, by_cols)

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work[work["date"].isin(eval_days)].copy()

    # Base grouping: ticker and round if present
    base_group_cols = [c for c in ["ticker", "round"] if c in work.columns]
    full_group_cols = base_group_cols + by

    records = []
    max_k = max(fold_counts)

    # If no grouping columns at all, treat as single group
    group_iter = work.groupby(full_group_cols) if full_group_cols else [(("all",), work)]

    for group_key, grp in group_iter:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        group_meta = dict(zip(full_group_cols, group_key)) if full_group_cols else {}

        for k in fold_counts:
            folds = C.make_folds(eval_days, n_folds=k)
            metrics = compute_fold_metrics(
                grp["date"].values,
                grp["y_price"].values,
                grp["pred"].values,
                grp[base_col].values,
                folds,
            )

            rec = {
                **group_meta,
                "n_folds": k,
                "ratio": metrics["ratio"],
                "rmse": metrics["rmse"],
                "naive_rmse": metrics["naive_rmse"],
                "se": metrics["se"],
                "pass_1se": metrics["pass_1se"],
                "mean_fold_ratio": float(np.mean(metrics["fold_ratios"])),
            }
            # Individual fold columns
            for i, fr in enumerate(metrics["fold_ratios"], 1):
                rec[f"fold_{i}"] = fr
            for i in range(len(metrics["fold_ratios"]) + 1, max_k + 1):
                rec[f"fold_{i}"] = np.nan
            rec["fold_ratios"] = ",".join(f"{r:.4f}" for r in metrics["fold_ratios"])
            records.append(rec)

    details_df = pd.DataFrame(records)

    # Synthesize conclusions per ticker and round
    summary = summarize_sensitivity(details_df, base_group_cols, by, fold_counts)

    return details_df, summary


def summarize_sensitivity(
    details_df: pd.DataFrame,
    base_group_cols: list[str],
    by_cols: list[str],
    fold_counts: Sequence[int],
) -> dict:
    """Analyze whether the conclusions change across fold counts."""
    summary = {
        "fold_counts": list(fold_counts),
        "by_cols": by_cols,
        "has_window": "window" in by_cols,
        "per_series": {},
    }

    group_keys = base_group_cols if base_group_cols else ["series"]
    if base_group_cols:
        grouped = details_df.groupby(base_group_cols)
    else:
        grouped = [("all", details_df)]

    for key, g in grouped:
        key_str = " ".join(str(k) for k in key) if isinstance(key, tuple) else str(key)
        series_info: dict = {
            "key": key_str,
            "models_tested": g[by_cols].drop_duplicates().to_dict(orient="records") if by_cols else [],
            "conclusion_changes": False,
            "pass_stability": {},
            "window_sensitivity": None,
            "details": [],
        }

        # Check stability of pass_1se for each model/arm
        if by_cols:
            arm_group_cols = [c for c in by_cols if c != "window"] or by_cols
            for arm_key, arm_g in g.groupby(arm_group_cols):
                arm_str = " ".join(str(k) for k in arm_key) if isinstance(arm_key, tuple) else str(arm_key)
                passes = dict(zip(arm_g["n_folds"], arm_g["pass_1se"]))
                unique_passes = set(passes.values())
                changes = len(unique_passes) > 1
                if changes:
                    series_info["conclusion_changes"] = True
                series_info["pass_stability"][arm_str] = {
                    "passes_by_k": passes,
                    "changes": changes,
                    "all_pass": all(passes.values()),
                    "none_pass": not any(passes.values()),
                }

        # Window study sensitivity if 'window' in by_cols
        if "window" in by_cols:
            win_sens = analyze_window_sensitivity(g, by_cols, fold_counts)
            series_info["window_sensitivity"] = win_sens
            if win_sens["best_window_changes"] or win_sens["best_window_1se_changes"]:
                series_info["conclusion_changes"] = True

        summary["per_series"][key_str] = series_info

    return summary


WINDOW_ORDER = ["20", "40", "60", "80", "125", "all"]


def analyze_window_sensitivity(
    g: pd.DataFrame,
    by_cols: list[str],
    fold_counts: Sequence[int],
) -> dict:
    """Analyze if optimal window changes across fold counts."""
    best_by_k = {}
    best_mean_fold_by_k = {}
    best_1se_by_k = {}

    def win_order_key(w):
        sw = str(w)
        if sw in WINDOW_ORDER:
            return (0, WINDOW_ORDER.index(sw))
        return (1, int(sw)) if sw.isdigit() else (2, sw)

    for k in fold_counts:
        sub = g[g["n_folds"] == k]
        # Best by pooled ratio
        win_scores = sub.groupby("window")["ratio"].min()
        best_win = win_scores.idxmin()
        best_ratio = win_scores.min()

        # Best by mean fold ratio
        win_mean_scores = sub.groupby("window")["mean_fold_ratio"].min()
        best_mean_win = win_mean_scores.idxmin()
        best_mean_ratio = win_mean_scores.min()

        # 1-SE limit calculation at the best window & model
        best_win_match = sub[(sub["window"] == best_win) & (sub["ratio"] == best_ratio)]
        best_win_row = best_win_match.iloc[0] if not best_win_match.empty else sub[sub["window"] == best_win].iloc[0]
        se = best_win_row["se"]
        limit = best_ratio + se

        ordered_windows = sorted(win_scores.index, key=win_order_key)
        best_1se = next(w for w in ordered_windows if win_scores[w] <= limit)

        best_by_k[k] = {"window": str(best_win), "ratio": float(best_ratio)}
        best_mean_fold_by_k[k] = {"window": str(best_mean_win), "ratio": float(best_mean_ratio)}
        best_1se_by_k[k] = {"window": str(best_1se), "limit": float(limit), "ratio": float(win_scores[best_1se])}

    unique_best = {v["window"] for v in best_by_k.values()}
    unique_mean_best = {v["window"] for v in best_mean_fold_by_k.values()}
    unique_best_1se = {v["window"] for v in best_1se_by_k.values()}

    best_window_changes = len(unique_best) > 1 or len(unique_mean_best) > 1

    return {
        "best_by_k": best_by_k,
        "best_mean_fold_by_k": best_mean_fold_by_k,
        "best_1se_by_k": best_1se_by_k,
        "best_window_changes": best_window_changes,
        "best_window_1se_changes": len(unique_best_1se) > 1,
        "unique_best_windows": list(unique_best),
        "unique_mean_best_windows": list(unique_mean_best),
        "unique_best_1se_windows": list(unique_best_1se),
    }


def generate_markdown_report(summary: dict, details_df: pd.DataFrame, by_cols: list[str]) -> str:
    """Generate comprehensive Markdown report in Thai as requested."""
    lines = [
        "# การวิเคราะห์ความไวต่อจำนวน Fold (Fold Sensitivity Analysis)",
        "",
        f"- **จำนวน Fold ที่ทดสอบ**: {', '.join(map(str, summary['fold_counts']))}",
        f"- **คอลัมน์จำแนกชุดข้อมูล (`--by`)**: {', '.join(by_cols) if by_cols else 'ไม่มี'}",
        "- **เกณฑ์ตัดสินความมีนัยสำคัญ**: $\\text{ratio} < 1 - \\text{SE}$ (โดย SE คำนวณจาก `core.one_se` ของ ratio แต่ละ fold)",
        "",
        "## สรุปภาพรวม: ข้อสรุปเปลี่ยนตามจำนวน Fold หรือไม่?",
        "",
        "| หุ้นและรอบ | ข้อสรุปเปลี่ยนตามจำนวน Fold ไหม? | รายละเอียดโมเดลที่ผ่านเกณฑ์ |",
        "|---|---|---|",
    ]

    for key_str, s in summary["per_series"].items():
        kbank_note = " *(KBANK รอบเช้ามีบั๊กปันผลที่กำลังรันใหม่)*" if "KBANK morning" in key_str else ""
        changed_badge = "**เปลี่ยน** ⚠️" if s["conclusion_changes"] else "ไม่เปลี่ยน ✅"

        # Summarize pass stability
        passing_desc = []
        for arm, st in s["pass_stability"].items():
            if st["all_pass"]:
                passing_desc.append(f"`{arm}` (ผ่านทุก fold)")
            elif st["changes"]:
                passing_k = [str(k) for k, p in st["passes_by_k"].items() if p]
                passing_desc.append(f"`{arm}` (ผ่านเฉพาะ fold: {', '.join(passing_k)})")

        pass_text = "; ".join(passing_desc) if passing_desc else "ไม่มีโมเดลใดผ่านเกณฑ์ $\\text{ratio} < 1 - \\text{SE}$"
        lines.append(f"| **{key_str}**{kbank_note} | {changed_badge} | {pass_text} |")

    lines.append("")

    # Warning for KBANK morning
    if any("KBANK morning" in k for k in summary["per_series"]):
        lines.extend([
            "> [!NOTE]",
            "> **หมายเหตุเรื่อง KBANK รอบเช้า (KBANK morning)**:",
            "> ชุดข้อมูล KBANK รอบเช้าใน walkforward v3 มีบั๊กเงินปันผลที่อยู่ระหว่างการรันคำนวณใหม่",
            "> การวิเคราะห์ด้านล่างใช้ผลลัพธ์ชุดเดิม และได้แยกรายงานไว้เพื่อรอเปรียบเทียบกับชุดรันใหม่",
            "",
        ])

    # Section for Window Study if applicable
    if summary["has_window"]:
        lines.extend([
            "## ผลการวิเคราะห์สำหรับ Window Study",
            "",
        ])
        for key_str, s in summary["per_series"].items():
            ws = s.get("window_sensitivity")
            if not ws:
                continue
            lines.append(f"### {key_str}")
            win_changed = "**เปลี่ยนตาม fold** ⚠️" if ws["best_window_changes"] else "**ไม่เปลี่ยนตาม fold** ✅"
            win_1se_changed = "**เปลี่ยนตาม fold** ⚠️" if ws["best_window_1se_changes"] else "**ไม่เปลี่ยนตาม fold** ✅"
            lines.append(f"- **Window ที่ ratio ต่ำสุด**: {win_changed} (ค่าที่ได้: {ws['unique_best_windows']})")
            lines.append(f"- **Window ตามกฎ 1-SE**: {win_1se_changed} (ค่าที่ได้: {ws['unique_best_1se_windows']})")
            lines.append("")
            lines.append("| n_folds | Best Window (Min Ratio) | Ratio | Best Window (1-SE Rule) | Limit (Min + SE) |")
            lines.append("|---|---|---|---|---|")
            for k in summary["fold_counts"]:
                b = ws["best_by_k"][k]
                b1 = ws["best_1se_by_k"][k]
                lines.append(f"| {k} | {b['window']} | {b['ratio']:.4f} | {b1['window']} | {b1['limit']:.4f} |")
            lines.append("")

    # Detailed tables per series
    lines.extend([
        "## ตารางผลลัพธ์แยกตามหุ้นและรอบ (Fold Metrics Table)",
        "",
    ])

    for key_str, s in summary["per_series"].items():
        lines.append(f"### {key_str}")
        sub = details_df.copy()
        if "ticker" in sub.columns and "round" in sub.columns:
            parts = key_str.split()
            if len(parts) >= 2:
                sub = sub[(sub["ticker"] == parts[0]) & (sub["round"] == parts[1])]

        # Pivot table for ratio and pass_1se
        cols_show = [c for c in by_cols if c in sub.columns]
        header = ["โมเดล / ชุด"] + [f"k={k} (ratio ± SE)" for k in summary["fold_counts"]]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))

        if cols_show:
            for arm_key, arm_g in sub.groupby(cols_show):
                arm_label = " ".join(str(x) for x in arm_key) if isinstance(arm_key, tuple) else str(arm_key)
                row_cells = [arm_label]
                for k in summary["fold_counts"]:
                    k_row = arm_g[arm_g["n_folds"] == k]
                    if not k_row.empty:
                        r = k_row["ratio"].iloc[0]
                        se = k_row["se"].iloc[0]
                        passed = k_row["pass_1se"].iloc[0]
                        mark = "✅" if passed else "❌"
                        row_cells.append(f"{r:.4f} ± {se:.4f} {mark}")
                    else:
                        row_cells.append("-")
                lines.append("| " + " | ".join(row_cells) + " |")
        lines.append("")

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Fold sensitivity analysis for Task 1 ML predictions")
    ap.add_argument(
        "input",
        nargs="?",
        default="task1_ml/results/walkforward/v3/predictions.csv",
        help="Path to prediction CSV (default: task1_ml/results/walkforward/v3/predictions.csv)",
    )
    ap.add_argument(
        "--by",
        nargs="+",
        default=None,
        help="Columns splitting series (e.g. approach model, or model window). Default: auto-detected",
    )
    ap.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=DEFAULT_FOLDS,
        help="Fold counts to evaluate (default: 3 4 5 6 8)",
    )
    ap.add_argument(
        "--output-csv",
        default=None,
        help="Path to output CSV (default: <input_dir>/fold_sensitivity.csv)",
    )
    ap.add_argument(
        "--output-md",
        default=None,
        help="Path to output Markdown report (default: <input_dir>/fold_sensitivity.md)",
    )
    ap.add_argument(
        "--end",
        default=str(C.END_DEV),
        help=f"End date cutoff for evaluation days (default: {C.END_DEV})",
    )
    args = ap.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"Error: input file {input_path} does not exist.")

    df = pd.read_csv(input_path)
    details_df, summary = run_fold_sensitivity(
        df=df,
        by_cols=args.by,
        fold_counts=args.folds,
        end=args.end,
    )

    out_csv = Path(args.output_csv) if args.output_csv else input_path.parent / "fold_sensitivity.csv"
    out_md = Path(args.output_md) if args.output_md else input_path.parent / "fold_sensitivity.md"

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    details_df.to_csv(out_csv, index=False)
    report_text = generate_markdown_report(summary, details_df, summary["by_cols"])
    out_md.write_text(report_text, encoding="utf-8")

    print(f"Saved CSV results to: {out_csv}")
    print(f"Saved Markdown report to: {out_md}")
    print("\n" + "=" * 60)
    print(report_text)
    print("=" * 60)


if __name__ == "__main__":
    main()
