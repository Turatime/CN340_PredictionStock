"""Analyze sensitivity of walk-forward results to refit step size (1, 5, 20 days).

Reads summary.csv across walkforward tags (default: v3-step1, v3, v3-step20),
extracts pooled dev_ratio +/- SE for the models chosen by v3 (from v3/choice.json),
builds a comparison table, plots errorbar comparisons, and evaluates whether
performance difference exceeds 1 SE.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from task1_ml import core as C


def parse_model_approach(s: str) -> tuple[str, str]:
    """Parse 'Model (approach)' e.g. 'HistGB (unified)' into ('HistGB', 'unified')."""
    m = re.match(r"^([A-Za-z0-9_]+)\s*\(([^)]+)\)$", str(s).strip())
    if m:
        return m.group(1), m.group(2)
    return str(s).strip(), "-"


def load_v3_targets(choice_path: Path | str) -> list[dict]:
    """Load target model and approach per (ticker, round) from choice.json."""
    data = json.loads(Path(choice_path).read_text())
    choices = data.get("choice", data)
    targets = []
    for ticker, rounds in sorted(choices.items()):
        for r, info in sorted(rounds.items()):
            v3_use = info.get("use", "naive")
            if v3_use != "naive":
                model = info.get("use")
                approach = info.get("approach", "unified")
                best_tried = None
            else:
                best_tried = info.get("best_tried", "")
                model, approach = parse_model_approach(best_tried)

            targets.append({
                "ticker": ticker,
                "round": r,
                "model": model,
                "approach": approach,
                "v3_use": v3_use,
                "best_tried": best_tried,
                "v3_dev_ratio": info.get("dev_ratio", info.get("best_dev_ratio")),
                "v3_se": info.get("se", info.get("best_se")),
            })
    return targets


def build_comparison_table(targets: list[dict], tag_summaries: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Combine summaries across step sizes for the target models."""
    rows = []
    steps = sorted(tag_summaries.keys())

    for t in targets:
        ticker = t["ticker"]
        r = t["round"]
        m = t["model"]
        app = t["approach"]
        v3_use = t["v3_use"]

        row = {
            "ticker": ticker,
            "round": r,
            "model": m,
            "approach": app,
            "v3_use": v3_use,
        }

        ratios = []
        ses = []
        for step in steps:
            df = tag_summaries.get(step)
            ratio, se = np.nan, np.nan
            if df is not None and not df.empty:
                sub = df[(df["ticker"] == ticker) & (df["round"] == r) &
                         (df["approach"] == app) & (df["model"] == m)]
                if not sub.empty:
                    ratio = float(sub.iloc[0]["dev_ratio"])
                    se = float(sub.iloc[0]["se"])
            row[f"ratio_step{step}"] = ratio
            row[f"se_step{step}"] = se
            ratios.append(ratio)
            ses.append(se)

        valid_ratios = [x for x in ratios if not np.isnan(x)]
        valid_ses = [x for x in ses if not np.isnan(x)]

        # Reference SE from step 5 (v3 baseline) or fallback
        ref_se = row.get("se_step5")
        if np.isnan(ref_se) if ref_se is not None else True:
            ref_se = valid_ses[0] if valid_ses else np.nan
        row["ref_se"] = ref_se

        if len(valid_ratios) >= 2:
            max_diff = float(np.max(valid_ratios) - np.min(valid_ratios))
            row["max_diff"] = max_diff
            v5 = row.get("ratio_step5")
            if v5 is not None and not np.isnan(v5):
                diff_vs_v3 = float(max(abs(x - v5) for x in valid_ratios))
            else:
                diff_vs_v3 = max_diff
            row["diff_vs_v3"] = diff_vs_v3

            if not np.isnan(ref_se) and ref_se > 0:
                exceeds = bool(max_diff > ref_se)
                row["exceeds_1se"] = exceeds
                row["conclusion"] = "ต่างกันเกิน 1 SE" if exceeds else "ไม่เกิน 1 SE"
            else:
                row["exceeds_1se"] = False
                row["conclusion"] = "ข้อมูล SE ไม่เพียงพอ"
        else:
            row["max_diff"] = np.nan
            row["diff_vs_v3"] = np.nan
            row["exceeds_1se"] = False
            row["conclusion"] = "ข้อมูลผลลัพธ์ยังไม่ครบทุก step"

        rows.append(row)

    return pd.DataFrame(rows)


def format_markdown(df: pd.DataFrame, tags_map: dict[int, str]) -> str:
    """Generate markdown report summarizing refit step sensitivity."""
    lines = [
        "# การวิเคราะห์ความอ่อนไหวของความถี่การเทรนใหม่ (Refit Step Sensitivity: 1, 5, 20 วัน)",
        "",
        "รายงานนี้เปรียบเทียบผลลัพธ์ walk-forward ของ Task 1 ML เมื่อเปลี่ยนความถี่ในการเทรนใหม่ (Refit Step):",
        "- **Step 1 (1 วัน)**: เทรนใหม่ทุกวัน (`--step 1`)",
        "- **Step 5 (5 วัน)**: ค่ามาตรฐาน v3 (`--step 5`)",
        "- **Step 20 (20 วัน)**: เทรนใหม่ทุกเดือน/20 วันทำการ (`--step 20`)",
        "",
        "โมเดลที่นำมาประเมินอ้างอิงจากโมเดลที่ v3 เลือก (หรือตัวเลือก ML ที่ดีที่สุดกรณี fallback เป็น naive):",
        "",
        "| หุ้น | รอบ | โมเดล (Approach) | v3 Decision | Step 1 (1 วัน) | Step 5 (v3 เดิม) | Step 20 (20 วัน) | Max Diff | v3 SE | ต่างกันเกิน 1 SE? | สรุป |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for _, r in df.iterrows():
        def fmt(step):
            ratio = r.get(f"ratio_step{step}")
            se = r.get(f"se_step{step}")
            if pd.isna(ratio) or pd.isna(se):
                return "N/A"
            return f"{ratio:.4f} ± {se:.4f}"

        max_diff_str = f"{r['max_diff']:.4f}" if not pd.isna(r['max_diff']) else "N/A"
        ref_se_str = f"{r['ref_se']:.4f}" if not pd.isna(r['ref_se']) else "N/A"
        exceeds_str = " ใช่ (เกิน)" if r["exceeds_1se"] else " ไม่เกิน" if not pd.isna(r["max_diff"]) else "รอผล"

        lines.append(
            f"| {r['ticker']} | {r['round']} | {r['model']} ({r['approach']}) | `{r['v3_use']}` | "
            f"{fmt(1)} | {fmt(5)} | {fmt(20)} | {max_diff_str} | {ref_se_str} | {exceeds_str} | {r['conclusion']} |"
        )

    lines.extend([
        "",
        "## ข้อสังเกตและสรุปผล",
        "",
    ])

    all_done = not df["max_diff"].isna().any()
    if all_done:
        any_exceed = bool(df["exceeds_1se"].any())
        if any_exceed:
            exceeded_items = df[df["exceeds_1se"]]
            names = [f"{row['ticker']} {row['round']} ({row['model']})" for _, row in exceeded_items.iterrows()]
            lines.append(f"- **ผลลัพธ์**: มีบางกรณีที่ผลต่างของ ratio เกิน 1 SE ได้แก่: {', '.join(names)}")
            lines.append("- ความถี่ในการ refit ส่งผลต่อประสิทธิภาพโมเดลอย่างมีนัยสำคัญในชุดข้อมูลดังกล่าว")
        else:
            lines.append("- **ผลลัพธ์**: ค่า ratio รวมของทุกคู่หุ้นและรอบมีผลต่างระหว่าง step 1, 5, 20 **ไม่เกิน 1 SE**")
            lines.append("- แสดงว่าประสิทธิภาพของโมเดลมีความคงเส้นคงวา (Robust) ต่อความถี่ในการเทรนใหม่")
            lines.append("- การเลือกรอบ refit ทุก 5 วัน (Step 5) ใน v3 ให้ผลลัพธ์ใกล้เคียงกับการเทรนใหม่ทุกวัน (Step 1) โดยประหยัดเวลาและทรัพยากรการคำนวณได้มากกว่า 5 เท่า")
    else:
        lines.append("- *หมายเหตุ*: ขณะนี้ไฟล์ผลลัพธ์ของ step 1 (`v3-step1`) หรือ step 20 (`v3-step20`) ยังไม่ได้ถูกรันเต็ม")
        lines.append("- ตารางด้านบนจะได้รับการอัปเดตอัตโนมัติเมื่อรันคำสั่งครบทั้ง 3 ชุด")

    lines.extend([
        "",
        "## คำสั่งสำหรับรันการทดลอง (ห้ามรันในขณะเครื่องมีโหลดสูง):",
        "```bash",
        "python -m task1_ml.walkforward --tag v3-step1  --windows-tag v2 --max-feats 5 --corr-max 0.8 --grid strong --step 1",
        "python -m task1_ml.walkforward --tag v3-step20 --windows-tag v2 --max-feats 5 --corr-max 0.8 --grid strong --step 20",
        "# สำหรับ step 5 ใช้ผลจาก tag v3 เดิมได้ทันที",
        "```",
    ])
    return "\n".join(lines)


def plot_comparison(df: pd.DataFrame, out_path: Path | str, steps: list[int] = (1, 5, 20)):
    """Generate 2x2 error bar comparison plot for the 4 ticker x round combinations."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)

    target_order = [
        ("ADVANC", "morning"),
        ("ADVANC", "afternoon"),
        ("KBANK", "morning"),
        ("KBANK", "afternoon"),
    ]

    for ax, (ticker, r) in zip(axes.ravel(), target_order):
        sub = df[(df["ticker"] == ticker) & (df["round"] == r)]
        if sub.empty:
            ax.set_title(f"{ticker} {r}")
            continue

        row = sub.iloc[0]
        x_vals = []
        y_vals = []
        y_errs = []

        for step in steps:
            ratio = row.get(f"ratio_step{step}")
            se = row.get(f"se_step{step}")
            if not pd.isna(ratio) and not pd.isna(se):
                x_vals.append(step)
                y_vals.append(ratio)
                y_errs.append(se)

        if x_vals:
            ax.errorbar(
                x_vals, y_vals, yerr=y_errs,
                fmt="-o", color="tab:blue", ecolor="tab:blue",
                elinewidth=1.8, capsize=5, capthick=1.5,
                label=f"{row['model']} ({row['approach']})"
            )

            # Draw +/- 1 SE band around Step 5 (v3 baseline) if available
            v5_ratio = row.get("ratio_step5")
            v5_se = row.get("se_step5")
            if not pd.isna(v5_ratio) and not pd.isna(v5_se):
                ax.axhspan(v5_ratio - v5_se, v5_ratio + v5_se, color="tab:blue", alpha=0.15,
                           label="v3 (step 5) ±1 SE band")

        # Reference Naive line at 1.0
        ax.axhline(1.0, color="firebrick", linestyle="--", linewidth=1.2, label="Naive baseline (1.0)")

        ax.set_title(f"{ticker} {r}: {row['model']} ({row['approach']})\nv3 use: {row['v3_use']}", fontsize=10)
        ax.set_xticks(list(steps))
        ax.set_xticklabels([f"{s}d" for s in steps])
        ax.set_xlabel("Refit Step (days)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8, loc="upper right")

    axes[0, 0].set_ylabel("RMSE / Naive (dev_ratio ± 1 SE)")
    axes[1, 0].set_ylabel("RMSE / Naive (dev_ratio ± 1 SE)")
    fig.suptitle("Task 1 ML: Refit Step Sensitivity Analysis (1, 5, 20 days)", fontsize=13, weight="bold")
    fig.tight_layout()

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Analyze walkforward refit step sensitivity (1, 5, 20 days).")
    ap.add_argument("--tags", nargs="+", default=["v3-step1", "v3", "v3-step20"],
                    help="walkforward tags corresponding to steps (default: v3-step1 v3 v3-step20)")
    ap.add_argument("--steps", nargs="+", type=int, default=[1, 5, 20],
                    help="step size in days for each tag (default: 1 5 20)")
    ap.add_argument("--choice", default=str(C.RESULTS / "walkforward" / "v3" / "choice.json"),
                    help="path to reference choice.json (default: v3/choice.json)")
    ap.add_argument("--out-dir", default=str(C.RESULTS / "walkforward"),
                    help="output directory (default: task1_ml/results/walkforward)")
    a = ap.parse_args()

    if len(a.tags) != len(a.steps):
        raise ValueError(f"Number of tags ({len(a.tags)}) must match number of steps ({len(a.steps)})")

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    choice_path = Path(a.choice)
    if not choice_path.exists():
        raise FileNotFoundError(f"Reference choice file not found: {choice_path}")

    targets = load_v3_targets(choice_path)
    tags_map = {step: tag for step, tag in zip(a.steps, a.tags)}

    tag_summaries = {}
    missing_tags = []
    for step, tag in tags_map.items():
        summary_file = C.RESULTS / "walkforward" / tag / "summary.csv"
        if summary_file.exists():
            tag_summaries[step] = pd.read_csv(summary_file)
        else:
            tag_summaries[step] = None
            missing_tags.append((step, tag, summary_file))

    table = build_comparison_table(targets, tag_summaries)

    csv_path = out_dir / "refit_step.csv"
    md_path = out_dir / "refit_step.md"
    png_path = out_dir / "refit_step.png"

    table.to_csv(csv_path, index=False)
    md_content = format_markdown(table, tags_map)
    md_path.write_text(md_content)

    plot_comparison(table, png_path, a.steps)

    print("=== Refit Step Sensitivity Comparison ===")
    print(table[["ticker", "round", "model", "approach", "v3_use"] +
                [f"ratio_step{s}" for s in a.steps if f"ratio_step{s}" in table.columns] +
                ["max_diff", "ref_se", "exceeds_1se", "conclusion"]].to_string(index=False))

    if missing_tags:
        print("\nNote: Some tags are not yet run:")
        for step, tag, path in missing_tags:
            print(f"  - Step {step} (tag: {tag}) -> missing {path}")
        print("\nTo generate the missing tags, run:")
        for step, tag, _ in missing_tags:
            print(f"  python -m task1_ml.walkforward --tag {tag} --windows-tag v2 --max-feats 5 --corr-max 0.8 --grid strong --step {step}")

    print(f"\nOutputs written to:\n  - {csv_path}\n  - {md_path}\n  - {png_path}")


if __name__ == "__main__":
    main()
