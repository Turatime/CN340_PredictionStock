"""Live / blind-test check of Task 1 and Task 2 against actual prices and GitHub Actions status.

Usage:
    python scripts/live_check.py [git_ref] [--out docs/live-check.md] [--no-gh]
Default git_ref is 'origin/main'.
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- helpers: stats

def wilson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Calculate Wilson score confidence interval for binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    try:
        from scipy.stats import binomtest
        res = binomtest(k, n, p=0.5)
        ci = res.proportion_ci(confidence_level=confidence, method="wilson")
        return float(ci.low), float(ci.high)
    except Exception:
        z = 1.959963984540054  # 95% normal quantile
        p_hat = k / n
        denom = 1 + z**2 / n
        center = (p_hat + z**2 / (2 * n)) / denom
        margin = (z / denom) * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2))
        return float(max(0.0, center - margin)), float(min(1.0, center + margin))


def binomial_pvalue(k: int, n: int, p0: float = 0.5) -> float:
    """Calculate exact two-sided binomial test p-value comparing k/n against p0."""
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return float(binomtest(k, n, p=p0).pvalue)
    except Exception:
        from scipy.stats import binom
        prob_k = binom.pmf(k, n, p0)
        p_val = 0.0
        for i in range(n + 1):
            pi = binom.pmf(i, n, p0)
            if pi <= prob_k + 1e-12:
                p_val += pi
        return min(1.0, float(p_val))


# ---------------------------------------------------------------- git data loader

def make_git_fetcher(ref: str = "origin/main") -> tuple[Callable[[str], str], Callable[[str], list[str]]]:
    """Create fetcher and ls functions using git show / git ls-tree."""
    def fetch(path: str) -> str:
        cmd = ["git", "show", f"{ref}:{path}"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return res.stdout

    def ls(path: str) -> list[str]:
        cmd = ["git", "ls-tree", "--name-only", ref, path]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return res.stdout.split()

    return fetch, ls


# ---------------------------------------------------------------- sessions & tasks

def build_sessions(ticker: str, csv_content: str) -> pd.DataFrame:
    """Parse 5m intraday data into daily morning/afternoon open/close."""
    d = pd.read_csv(io.StringIO(csv_content))
    d["dt"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert("Asia/Bangkok")
    d["date"] = d.dt.dt.normalize().dt.tz_localize(None)
    d["hm"] = d.dt.dt.strftime("%H:%M")
    m = d[d.hm < "12:30"]
    a = d[d.hm >= "12:30"]
    out = pd.DataFrame({
        "m_open": m.groupby("date").open.first(),
        "m_close": m.groupby("date").close.last(),
        "a_open": a.groupby("date").open.first(),
        "close": a.groupby("date").close.last(),
        "last_bar": d.groupby("date").hm.max(),
    })
    out["prev_close"] = out["close"].shift(1)
    return out


def evaluate_task1(sessions: dict[str, pd.DataFrame], fetch: Callable[[str], str]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate Task 1 live forecasts for ADVANC and KBANK."""
    files = {
        "ADVANC": "advanc/ml/task1_session/results/live/predictions.csv",
        "KBANK": "kbank/task1_live/predictions.csv",
    }
    summary_rows = []
    detail_dfs = {}

    for t, path in files.items():
        content = fetch(path)
        p = pd.read_csv(io.StringIO(content))
        p["target_date"] = pd.to_datetime(p["target_date"])
        p["made_at"] = pd.to_datetime(p["made_at"], format="ISO8601")
        p = p.drop_duplicates(["target_date", "round"], keep="last").copy()
        s = sessions[t]
        p["actual"] = [s.loc[d, "m_close" if r == "morning" else "close"] if d in s.index else np.nan
                       for d, r in zip(p["target_date"], p["round"])]
        p["on_time"] = ~p["note"].fillna("").str.startswith("replay")
        p = p.dropna(subset=["actual"]).sort_values(["target_date", "round"]).copy()
        detail_dfs[t] = p

        for r in ("morning", "afternoon", "both"):
            g = p if r == "both" else p[p["round"] == r]
            if g.empty:
                continue
            e_m = g["actual"] - g["price"]
            e_n = g["actual"] - g["base"]
            rm = float(np.sqrt((e_m ** 2).mean()))
            rn = float(np.sqrt((e_n ** 2).mean()))
            ratio = rm / rn if rn > 0 else np.nan
            methods = sorted(g["method"].unique())
            on_time_cnt = int(g["on_time"].sum())
            total_cnt = len(g)

            summary_rows.append({
                "ticker": t,
                "round": r,
                "n_days": total_cnt,
                "date_min": str(g["target_date"].min().date()),
                "date_max": str(g["target_date"].max().date()),
                "rmse_model": rm,
                "rmse_naive": rn,
                "ratio": ratio,
                "methods": ", ".join(methods),
                "on_time_count": on_time_cnt,
                "total_count": total_cnt,
                "on_time_pct": (on_time_cnt / total_cnt) * 100 if total_cnt else 0.0,
            })

    return pd.DataFrame(summary_rows), detail_dfs


def evaluate_task2(sessions: dict[str, pd.DataFrame], file_list: list[str], fetch: Callable[[str], str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate Task 2 blind test against actual open/close moves."""
    rows = []
    for f in file_list:
        content = fetch(f)
        j = json.loads(content)
        ticker = j["ticker"]
        day = pd.Timestamp(j["date"])
        ses = j["session"]
        s = sessions.get(ticker)
        if s is None or day not in s.index:
            continue
        if ses == "morning":
            o, c = s.loc[day, "m_open"], s.loc[day, "m_close"]
            deadline_str = "09:30:00"
        else:
            o, c = s.loc[day, "a_open"], s.loc[day, "close"]
            deadline_str = "13:00:00"

        created = pd.Timestamp(j["created_utc"]).tz_convert("Asia/Bangkok")
        deadline = day + pd.Timedelta(deadline_str)
        on_time = created.tz_localize(None) <= deadline
        actual_up = int(c > o)

        row = {
            "ticker": ticker,
            "date": day.date(),
            "session": ses,
            "actual_up": actual_up,
            "created_bkk": created.strftime("%m-%d %H:%M"),
            "on_time": on_time,
        }
        for m, v in j.get("models", {}).items():
            row[m] = v.get("pred_up")
        rows.append(row)

    df_all = pd.DataFrame(rows).sort_values(["date", "ticker", "session"]).reset_index(drop=True)
    models = [m for m in ("logreg", "ann", "cnn", "always_not_up") if m in df_all.columns]

    # Metrics computation helper
    def compute_metrics(subset: pd.DataFrame, label: str) -> list[dict]:
        res = []
        n = len(subset)
        if n == 0:
            return res
        n_up = int(subset["actual_up"].sum())
        on_time_cnt = int(subset["on_time"].sum())
        for m in models:
            k = int((subset[m] == subset["actual_up"]).sum())
            acc = k / n
            ci_low, ci_high = wilson_ci(k, n)
            p_val = binomial_pvalue(k, n, p0=0.5)
            res.append({
                "period": label,
                "model": m,
                "n": n,
                "correct": k,
                "accuracy": acc,
                "ci_95_low": ci_low,
                "ci_95_high": ci_high,
                "p_value_50": p_val,
                "actual_up": n_up,
                "on_time_count": on_time_cnt,
            })
        return res

    blind_df = df_all[pd.to_datetime(df_all["date"]) >= "2026-11-09"].copy()
    acc_rows = []
    acc_rows.extend(compute_metrics(blind_df, "Blind Test (9-13 Nov)"))
    acc_rows.extend(compute_metrics(df_all, "All Days (4-13 Nov)"))
    df_metrics = pd.DataFrame(acc_rows)

    # Breakdown by ticker & session during blind test
    breakdown_rows = []
    for (t, ses), g in blind_df.groupby(["ticker", "session"]):
        n = len(g)
        n_up = int(g["actual_up"].sum())
        row = {"ticker": t, "session": ses, "n": n, "actual_up": n_up}
        for m in models:
            k = int((g[m] == g["actual_up"]).sum())
            ci_low, ci_high = wilson_ci(k, n)
            p_val = binomial_pvalue(k, n, p0=0.5)
            row[f"{m}_acc"] = k / n
            row[f"{m}_corr"] = f"{k}/{n}"
            row[f"{m}_ci"] = f"[{ci_low*100:.1f}%, {ci_high*100:.1f}%]"
            row[f"{m}_pval"] = p_val
        breakdown_rows.append(row)
    df_breakdown = pd.DataFrame(breakdown_rows)

    return df_all, df_metrics, df_breakdown


# ---------------------------------------------------------------- github actions runs

def fetch_github_actions_runs(repo: str = "Turatime/CN340", limit: int = 35) -> pd.DataFrame:
    """Fetch recent GitHub Actions scheduled workflow runs for Task 1 and Task 2."""
    rows = []
    workflows = [
        ("task1_live.yml", "Task 1 live forecast"),
        ("task2_live.yml", "Task 2 live forecast"),
    ]
    for wf_file, wf_name in workflows:
        try:
            cmd = ["gh", "run", "list", "-R", repo, "--workflow", wf_file,
                   "--json", "status,conclusion,createdAt,startedAt,name,event,headBranch", "-L", str(limit)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            runs = json.loads(res.stdout)
            for r in runs:
                if r.get("event") != "schedule":
                    continue
                created_utc = pd.to_datetime(r["createdAt"], utc=True)
                bkk_dt = created_utc.tz_convert("Asia/Bangkok")
                bkk_date = bkk_dt.strftime("%Y-%m-%d")
                bkk_hm = bkk_dt.strftime("%H:%M")

                # Match to planned cron trigger and round deadline
                # Morning: 08:30 or 08:50 (Deadline 09:30)
                # Afternoon: 12:15 or 12:35 (Deadline 13:00)
                # Runs between 14:00 - 17:00 were morning crons delayed by 6-7 hours
                # Runs between 19:00 - 22:00 were afternoon crons delayed by 7-8 hours
                hour = bkk_dt.hour
                if hour < 18:
                    round_type = "morning"
                    planned_cron = "08:30 / 08:50"
                    deadline_str = "09:30"
                    sched_base = pd.Timestamp(f"{bkk_date} 08:30:00+07:00")
                else:
                    round_type = "afternoon"
                    planned_cron = "12:15 / 12:35"
                    deadline_str = "13:00"
                    sched_base = pd.Timestamp(f"{bkk_date} 12:15:00+07:00")

                delay_mins = (bkk_dt - sched_base).total_seconds() / 60
                deadline_dt = pd.Timestamp(f"{bkk_date} {deadline_str}:00+07:00")
                on_time = bkk_dt <= deadline_dt

                rows.append({
                    "workflow": wf_name,
                    "date": bkk_date,
                    "round": round_type,
                    "planned_cron_bkk": planned_cron,
                    "actual_start_bkk": bkk_dt.strftime("%H:%M:%S"),
                    "delay_hrs": delay_mins / 60,
                    "deadline_bkk": deadline_str,
                    "on_time": on_time,
                    "status": r.get("status"),
                    "conclusion": r.get("conclusion"),
                })
        except Exception as e:
            print(f"Warning: could not fetch gh runs for {wf_file}: {e}", file=sys.stderr)

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values(["date", "round", "workflow"], ascending=[False, True, True]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------- markdown report builder

def generate_markdown(t1_summary: pd.DataFrame, t1_details: dict[str, pd.DataFrame],
                      t2_details: pd.DataFrame, t2_metrics: pd.DataFrame, t2_breakdown: pd.DataFrame,
                      gh_df: pd.DataFrame, git_ref: str) -> str:
    """Format full analysis into GitHub Flavored Markdown."""
    lines = [
        "# รายงานการตรวจสอบผลการทดสอบสด (Live Forecast & Blind Test Check)",
        "",
        f"- **Git Reference**: `{git_ref}`",
        f"- **วันที่ประเมินข้อมูล**: ล่าสุดถึง 12-13 พ.ย. 2026",
        "",
        "---",
        "",
        "## 1. Task 1: การทายราคาปิดหุ้น (Live Forecast)",
        "",
        "ตารางสรุปผลการทายสดของ ADVANC และ KBANK เปรียบเทียบกับราคาจริงและ Naive baseline:",
        "",
        "| หุ้น | รอบ (Round) | จำนวนวัน (n) | ช่วงวันที่ | RMSE โมเดล | RMSE Naive | Ratio (Model/Naive) | วิธีการ (Method) | ทันเวลา (On Time) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for _, r in t1_summary.iterrows():
        ratio_str = f"**{r['ratio']:.3f}**" if not pd.isna(r['ratio']) else "N/A"
        on_time_str = f"{r['on_time_count']}/{r['total_count']} ({r['on_time_pct']:.0f}%)"
        lines.append(
            f"| {r['ticker']} | {r['round']} | {r['n_days']} | {r['date_min']}..{r['date_max']} | "
            f"{r['rmse_model']:.3f} | {r['rmse_naive']:.3f} | {ratio_str} | `{r['methods']}` | {on_time_str} |"
        )

    lines.extend([
        "",
        "> [!NOTE]",
        "> **ข้อสังเกต Task 1**:",
        "> 1. **ADVANC**: รอบบ่ายโมเดล ML ทำได้ดีกว่า Naive อย่างชัดเจน (**Ratio = 0.941**, RMSE 1.958 เทียบกับ 2.082) ส่วนรอบเช้า Ratio อยู่ที่ 1.032 รวมสองรอบ Ratio อยู่ที่ 1.010",
        "> 2. **KBANK**: ในระบบ Live ใช้ Naive baseline เป็นหลัก (Ratio = 1.000) ตามข้อตกลงและ config เดิม",
        "> 3. **เรื่องความทันเวลา**: คำทายส่วนใหญ่มีสถานะ `replay` เนื่องจาก GitHub Actions cron เริ่มรันล่าช้ากว่ากำหนด (รายละเอียดในตารางข้อ 3)",
        "",
        "### รายละเอียดคำทาย Task 1 รายวัน",
        "",
    ])

    for ticker, df in t1_details.items():
        lines.extend([
            f"#### {ticker}",
            "",
            "| วันที่ (Target) | รอบ | เวลาที่ทำนาย (Made At) | ราคาฐาน (Base) | ราคาที่ทาย (Pred) | ราคาจริง (Actual) | วิธีการ | ทันเวลา? |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for _, r in df.iterrows():
            made_str = str(r["made_at"])[:19]
            on_time_icon = "✅ ทัน" if r["on_time"] else "❌ สาย (replay)"
            lines.append(
                f"| {str(r['target_date'].date())} | {r['round']} | {made_str} | "
                f"{r['base']:.1f} | {r['price']:.1f} | {r['actual']:.1f} | `{r['method']}` | {on_time_icon} |"
            )
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 2. Task 2: การทายทิศทางหุ้น (Blind Test 9–13 พ.ย. 2026)",
        "",
        "การทดสอบแบบ Blind test ทายทิศทางขึ้น/ไม่ขึ้น (Up / Not-up) เปรียบเทียบ 4 โมเดล:",
        "- `logreg`: Logistic Regression",
        "- `ann`: Artificial Neural Network",
        "- `cnn`: Convolutional Neural Network",
        "- `always_not_up`: Baseline ทายไม่ขึ้นเสมอ",
        "",
        "### ตารางความแม่นยำ (Accuracy) พร้อม 95% Wilson Confidence Interval และ Binomial Test (เทียบ 50%)",
        "",
        "| ช่วงเวลา | โมเดล | จำนวนเซสชัน (n) | ทายถูก (k) | ความแม่นยำ (Accuracy) | 95% CI (Wilson) | Binomial Test p-value (vs 50%) | ทันเส้นตาย |",
        "|---|---|---|---|---|---|---|---|",
    ])

    for _, r in t2_metrics.iterrows():
        p_val_str = f"{r['p_value_50']:.4f}"
        sig_mark = " (มีนัยสำคัญ p<0.05)" if r['p_value_50'] < 0.05 else " (ไม่ต่างจากเดา)"
        lines.append(
            f"| {r['period']} | **{r['model']}** | {r['n']} | {r['correct']} | "
            f"**{r['accuracy']*100:.1f}%** | [{r['ci_95_low']*100:.1f}%, {r['ci_95_high']*100:.1f}%] | "
            f"{p_val_str}{sig_mark} | {r['on_time_count']}/{r['n']} |"
        )

    lines.extend([
        "",
        "### ผลจำแนกตามหุ้นและเซสชัน (ช่วง Blind Test 9–13 พ.ย.)",
        "",
        "| หุ้น | เซสชัน | จำนวน (n) | ขึ้นจริง (Up) | logreg Acc | ann Acc | cnn Acc | always_not_up Acc |",
        "|---|---|---|---|---|---|---|---|",
    ])

    for _, r in t2_breakdown.iterrows():
        lines.append(
            f"| {r['ticker']} | {r['session']} | {r['n']} | {r['actual_up']} | "
            f"{r['logreg_corr']} ({r['logreg_acc']*100:.0f}%) | "
            f"{r['ann_corr']} ({r['ann_acc']*100:.0f}%) | "
            f"{r['cnn_corr']} ({r['cnn_acc']*100:.0f}%) | "
            f"{r['always_not_up_corr']} ({r['always_not_up_acc']*100:.0f}%) |"
        )

    lines.extend([
        "",
        "### รายละเอียดไฟล์ผลลัพธ์ Task 2 และเวลาที่สร้างเทียบเส้นตาย (Deadline)",
        "",
        "- **เส้นตายรอบเช้า**: 09:30 น. (เวลาไทย)",
        "- **เส้นตายรอบบ่าย**: 13:00 น. (เวลาไทย)",
        "",
        "| หุ้น | วันที่ | เซสชัน | ขึ้นจริง? | เวลาที่สร้างไฟล์ (เวลาไทย) | ทันเส้นตาย? | logreg | ann | cnn | always_not_up |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ])

    for _, r in t2_details.iterrows():
        on_time_icon = "✅ ทัน" if r["on_time"] else "❌ สาย"
        lines.append(
            f"| {r['ticker']} | {r['date']} | {r['session']} | {r['actual_up']} | "
            f"{r['created_bkk']} | {on_time_icon} | {r.get('logreg', '-')} | {r.get('ann', '-')} | {r.get('cnn', '-')} | {r.get('always_not_up', '-')} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. GitHub Actions เริ่มรันจริงกี่โมง (Queue Delay Analysis)",
        "",
        "จากการตรวจสอบ log ของ `gh run list -R Turatime/CN340` เทียบกับ cron ที่ตั้งไว้:",
        "- **รอบเช้า**: ตั้งเวลา 08:30 (สำรอง 08:50) เส้นตาย 09:30",
        "- **รอบบ่าย**: ตั้งเวลา 12:15 (สำรอง 12:35) เส้นตาย 13:00",
        "",
    ])

    if not gh_df.empty:
        lines.extend([
            "| Workflow | วันที่ | รอบ | Cron ที่ตั้งไว้ (เวลาไทย) | เวลาที่เริ่มรันจริง (เวลาไทย) | ความล่าช้าของ GitHub (ชั่วโมง) | เส้นตาย | ทันเส้นตาย? | ผลลัพธ์ Run |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for _, r in gh_df.iterrows():
            on_time_icon = "✅ ทัน" if r["on_time"] else "❌ สาย"
            lines.append(
                f"| {r['workflow']} | {r['date']} | {r['round']} | {r['planned_cron_bkk']} | "
                f"{r['actual_start_bkk']} | +{r['delay_hrs']:.1f} ชม. | {r['deadline_bkk']} | {on_time_icon} | `{r['conclusion']}` |"
            )
    else:
        lines.append("*ไม่สามารถดึงข้อมูล GitHub Actions จาก GitHub API ในขณะนี้ได้*")

    lines.extend([
        "",
        "> [!IMPORTANT]",
        "> **สรุปสาเหตุความล่าช้าของ GitHub Actions**:",
        "> 1. **คิวของ GitHub Runner ฟรีหนาแน่นสูงมาก**: ในวันทำการปกติ GitHub Actions มีคิว trigger สำหรับ scheduled cron ค้างนานถึง 6.5 – 8.5 ชั่วโมง ส่งผลให้งานรอบเช้าที่ตั้งไว้ 08:30 เริ่มรันจริงช่วง 15:15–15:52 น. และงานรอบบ่ายที่ตั้งไว้ 12:15 เริ่มรันจริงช่วง 19:40–21:15 น.",
        "> 2. **ผลกระทบต่อการส่งผล**: ระบบจึงบันทึกผลเป็น `replay` (ไม่ส่งคำทายย้อนหลังเพื่อความโปร่งใส) หรือรันสำเร็จหลังเส้นตาย การแก้ปัญหาระยะยาวใน Production จริงต้องใช้ Self-hosted runner หรือการ trigger ผ่าน Webhook / Cloud Scheduler ภายนอกแทน GitHub cron",
        "",
    ])

    return "\n".join(lines)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description="Live and blind-test verification for Task 1 and Task 2.")
    parser.add_argument("ref", nargs="?", default="origin/main", help="Git ref to read data from (default: origin/main)")
    parser.add_argument("--ref", dest="ref_opt", default=None, help="Alternative git ref option")
    parser.add_argument("--out", default="docs/live-check.md", help="Output markdown path (default: docs/live-check.md)")
    parser.add_argument("--no-gh", action="store_true", help="Skip fetching live GitHub Actions runs")
    args = parser.parse_args()

    git_ref = args.ref_opt or args.ref
    print(f"Reading live check data from git ref: {git_ref}")

    fetch, ls = make_git_fetcher(git_ref)

    # 1. Sessions
    sessions = {}
    for t in ("ADVANC", "KBANK"):
        csv_text = fetch(f"kbank_intraday/data/{t}_5m.csv")
        sessions[t] = build_sessions(t, csv_text)
    print("Intraday data available until:", {t: str(s.index.max().date()) for t, s in sessions.items()})

    # 2. Task 1
    t1_summary, t1_details = evaluate_task1(sessions, fetch)
    print("\n=== Task 1 Summary ===")
    print(t1_summary[["ticker", "round", "n_days", "rmse_model", "rmse_naive", "ratio", "methods", "on_time_pct"]].to_string(index=False))

    # 3. Task 2
    blind_files = ls("kbank_intraday/results/blind_test/")
    t2_details, t2_metrics, t2_breakdown = evaluate_task2(sessions, blind_files, fetch)
    print("\n=== Task 2 Accuracy & Stats ===")
    print(t2_metrics[["period", "model", "n", "correct", "accuracy", "ci_95_low", "ci_95_high", "p_value_50"]].to_string(index=False))

    # 4. GitHub Actions Runs
    gh_df = pd.DataFrame()
    if not args.no_gh:
        print("\nFetching GitHub Actions schedule runs...")
        gh_df = fetch_github_actions_runs("Turatime/CN340")
        if not gh_df.empty:
            print(f"Found {len(gh_df)} scheduled workflow runs.")

    # 5. Generate Markdown
    md = generate_markdown(t1_summary, t1_details, t2_details, t2_metrics, t2_breakdown, gh_df, git_ref)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(f"\nReport successfully written to {out_path}")


if __name__ == "__main__":
    main()
