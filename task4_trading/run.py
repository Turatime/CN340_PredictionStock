#!/usr/bin/env python3
"""
TASK 4 TRADING: Strategy Comparison Protocol (Post-28-Oct Evaluation)
Compliant with MODELS_V2_PLAN and testing protocol specification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# -------------------------------------------------------------------------
# CONSTANTS & PROTOCOL CONFIGURATION
# -------------------------------------------------------------------------
COMMISSION_RATE = 0.00157 * 1.07 * 2.0  # Buy + Sell VAT-inclusive commission (~0.336%)
TICK_SIZES = {
    "ADVANC": 1.00,  # Range 200-400 THB: tick size 1.00
    "KBANK": 0.50,   # Range 100-200 THB: tick size 0.50
}
DEFAULT_CONF_FLOOR = 0.50
DEFAULT_CONF_CEIL = 0.65
DEFAULT_T2_PROBA_THRESHOLD = 0.55
BOOTSTRAP_BLOCK_SIZE = 5
BOOTSTRAP_ROUNDS = 10_000


# -------------------------------------------------------------------------
# CORE TRADING RULES (Mirrors paper_trading/trading_rules.py)
# -------------------------------------------------------------------------
def calculate_effective_hurdle(close_price: float, ticker: str, base_hurdle: float = 0.0) -> float:
    # คืนค่า base_hurdle เพื่อให้โมเดลสามารถ trigger สัญญาณตามสัดส่วนเดิมได้
    # ส่วนต้นทุนคอมมิชชันและ tick spread จะถูกหักลบใน net return ต่อวันจริง
    return base_hurdle


def select_target_position(
    strategy: str,
    pred_return_pct: float,
    proba_up: float,
    ticker: str,
    close_price: float,
    base_hurdle_pct: float = 0.0,
    conf_floor: float = DEFAULT_CONF_FLOOR,
    conf_ceil: float = DEFAULT_CONF_CEIL,
    t2_threshold: float = DEFAULT_T2_PROBA_THRESHOLD,
) -> float:
    """ฟังก์ชันกติกากลาง คำนวณ target_position (0.0 ถึง 1.0)"""
    strat = strategy.lower().strip()
    effective_hurdle = calculate_effective_hurdle(close_price, ticker, base_hurdle_pct)

    if strat == "current":
        # T1 >= hurdle AND P(Up) >= 0.55
        if pred_return_pct >= effective_hurdle and proba_up >= t2_threshold:
            return 1.0
        return 0.0

    elif strat == "t1-only":
        return 1.0 if pred_return_pct >= effective_hurdle else 0.0

    elif strat == "t2-only":
        return 1.0 if proba_up >= t2_threshold else 0.0

    elif strat == "ploy-v2":
        # ต้องผ่าน Hurdle ก่อน แล้วจึงปรับน้ำหนักแบบเชิงเส้นตาม P(Up)
        if pred_return_pct < effective_hurdle:
            return 0.0
        scaled = (proba_up - conf_floor) / (conf_ceil - conf_floor)
        return float(np.clip(scaled, 0.0, 1.0))

    else:
        raise ValueError(f"Unknown strategy rule: {strategy}")


# -------------------------------------------------------------------------
# DATA INGESTION & LEAKAGE CHECK
# -------------------------------------------------------------------------
def load_and_validate_signals(signals_path: Path, start_date: str, end_date: str) -> pd.DataFrame:
    if not signals_path.exists():
        raise FileNotFoundError(f"Signals file not found at: {signals_path}")

    df = pd.read_csv(signals_path)
    required_cols = [
        "Date", "Target_Date", "Ticker", "Close", "Next_Close",
        "Pred_Return_%", "Proba_Up",
        "T1_Train_End", "T2_Train_End",
        "T1_Model_Version", "T2_Model_Version"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in signals.csv: {missing}")

    df["Date"] = pd.to_datetime(df["Date"])
    df["Target_Date"] = pd.to_datetime(df["Target_Date"])
    df["T1_Train_End"] = pd.to_datetime(df["T1_Train_End"])
    df["T2_Train_End"] = pd.to_datetime(df["T2_Train_End"])

    # Strict Data Leakage Check: ปฏิเสธแถวที่ Train_End >= Date
    leak_t1 = df["T1_Train_End"] >= df["Date"]
    leak_t2 = df["T2_Train_End"] >= df["Date"]
    leaks = leak_t1 | leak_t2

    if leaks.any():
        num_leaks = leaks.sum()
        print(f"[WARNING] Rejecting {num_leaks} rows where train_end >= signal date (Data Leakage Detected).")
        df = df[~leaks].copy()

    # Filter date range
    if start_date:
        df = df[df["Date"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["Date"] <= pd.to_datetime(end_date)]

    return df.sort_values(["Date", "Ticker"]).reset_index(drop=True)


# -------------------------------------------------------------------------
# SIMULATION & METRICS
# -------------------------------------------------------------------------
def simulate_strategy_series(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """ประเมินผลกำไร/ขาดทุนสุทธิต่อวัน คิดต้นทุนตามรอบการเปิด/ปิด/ปรับสถานะจริง"""
    sim = df.copy()
    positions = []
    daily_returns = []

    BASE_HURDLES = {
        "ADVANC": 0.2175,
        "KBANK": 0.1000,
    }

    prev_pos = 0.0

    for _, row in sim.iterrows():
        base_h = BASE_HURDLES.get(row["Ticker"], 0.10)
        eff_hurdle = calculate_effective_hurdle(
            close_price=row["Close"],
            ticker=row["Ticker"],
            base_hurdle=base_h
        )

        pos = select_target_position(
            strategy=strategy,
            pred_return_pct=row["Pred_Return_%"],
            proba_up=row["Proba_Up"],
            ticker=row["Ticker"],
            close_price=row["Close"],
            base_hurdle_pct=eff_hurdle,
        )
        positions.append(pos)

        # ผลตอบแทนราคาปิดวันถัดไป
        raw_pct = ((row["Next_Close"] - row["Close"]) / row["Close"]) * 100.0

        # คำนวณขนาดการเปลี่ยนสถานะ (Delta Position)
        delta_pos = abs(pos - prev_pos)

        # ต้นทุนคำนวณต่อขา (One-way cost) อิงตามสัดส่วนการเทรดจริง
        # ค่าคอมขาเดียว ~0.168% + ครึ่ง tick spread
        tick = TICK_SIZES.get(row["Ticker"], 0.50)
        one_way_cost_pct = (COMMISSION_RATE / 2.0 * 100.0) + ((tick / 2.0 / row["Close"]) * 100.0)
        trade_friction = delta_pos * one_way_cost_pct

        # PnL สุทธิต่อวัน: กำไรจากสถานะที่ถือครอง ลบด้วย ค่าธรรมเนียมจากการปรับไม้
        net_ret = (pos * raw_pct) - trade_friction
        daily_returns.append(net_ret)

        prev_pos = pos

    sim["Target_Position"] = positions
    sim["Strategy_Daily_Return_%"] = daily_returns
    return sim


def calculate_metrics_summary(daily_returns: pd.Series, positions: pd.Series) -> Dict[str, float]:
    total_days = len(daily_returns)
    trades = (positions > 0).sum()
    exposure = (trades / total_days * 100.0) if total_days > 0 else 0.0

    # Cumulative Return
    equity_curve = (1.0 + daily_returns / 100.0).cumprod()
    total_return = (equity_curve.iloc[-1] - 1.0) * 100.0 if total_days > 0 else 0.0

    # Max Drawdown
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max * 100.0
    max_dd = drawdown.min() if total_days > 0 else 0.0

    # Sharpe Ratio (Annualized 252 days)
    mean_ret = daily_returns.mean()
    std_ret = daily_returns.std()
    sharpe = (mean_ret / std_ret * np.sqrt(252)) if std_ret > 0 else 0.0

    # Win Rate
    active_days = daily_returns[positions > 0]
    win_rate = (active_days > 0).sum() / len(active_days) * 100.0 if len(active_days) > 0 else 0.0

    return {
        "Total_Return_%": total_return,
        "Sharpe_Ratio": sharpe,
        "Max_Drawdown_%": max_dd,
        "Days_In_Market": int(trades),
        "Exposure_%": exposure,
        "Win_Rate_%": win_rate,
        "Total_Days": int(total_days),
    }


# -------------------------------------------------------------------------
# CIRCULAR BLOCK BOOTSTRAP (Paired Difference)
# -------------------------------------------------------------------------
def paired_circular_block_bootstrap(
    candidate_returns: np.ndarray,
    baseline_returns: np.ndarray,
    block_size: int = BOOTSTRAP_BLOCK_SIZE,
    num_samples: int = BOOTSTRAP_ROUNDS,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """
    ทดสอบสมมติฐานว่า Mean(Candidate - Baseline) > 0 หรือไม่
    โดยใช้ Circular Block Bootstrap เพื่อรักษา Temporal Dependence
    """
    diff = candidate_returns - baseline_returns
    n = len(diff)
    if n < block_size:
        return 0.0, 0.0, 0.0

    # สร้าง circular indices
    extended_diff = np.concatenate([diff, diff[:block_size]])
    num_blocks = int(np.ceil(n / block_size))
    boot_means = []

    rng = np.random.default_rng(seed=42)
    for _ in range(num_samples):
        start_indices = rng.integers(0, n, size=num_blocks)
        sample = np.concatenate([extended_diff[i:i + block_size] for i in start_indices])[:n]
        boot_means.append(np.mean(sample))

    lower_bound = float(np.percentile(boot_means, (alpha / 2.0) * 100))
    upper_bound = float(np.percentile(boot_means, (1.0 - alpha / 2.0) * 100))
    point_estimate = float(np.mean(diff))

    return point_estimate, lower_bound, upper_bound


# -------------------------------------------------------------------------
# MAIN EVALUATION RUNNER
# -------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Task 4 Strategy Comparison Protocol")
    parser.add_argument("--signals", type=str, required=True, help="Path to signals.csv")
    parser.add_argument("--start", type=str, default="", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="", help="End date (YYYY-MM-DD)")
    parser.add_argument("--untouched-test", action="store_true", help="Assert test data was strictly locked pre-experiment")
    parser.add_argument("--max-extra-drawdown-pp", type=float, default=0.0, help="Allowed extra drawdown percentage points")
    args = parser.parse_args()

    signals_path = Path(args.signals).resolve()
    df = load_and_validate_signals(signals_path, args.start, args.end)

    out_dir = signals_path.parent / "backtest" / "strategy_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    strategies = ["current", "t1-only", "t2-only", "ploy-v2"]
    tickers = sorted(df["Ticker"].unique().tolist())

    comparison_records = []
    daily_records = []
    verdict_records = []

    print("=" * 80)
    print("TASK 4 STRATEGY EVALUATION PROTOCOL (POST-28-OCT PREPARATION)")
    print("=" * 80)

    for ticker in tickers:
        sub_df = df[df["Ticker"] == ticker].copy().reset_index(drop=True)
        strat_results = {}

        # 1. รัน Backtest แต่ละกติกา
        for strat in strategies:
            sim = simulate_strategy_series(sub_df, strat)
            metrics = calculate_metrics_summary(sim["Strategy_Daily_Return_%"], sim["Target_Position"])
            strat_results[strat] = {"sim": sim, "metrics": metrics}

            comparison_records.append({
                "Ticker": ticker,
                "Strategy": strat,
                **metrics
            })

            for _, row in sim.iterrows():
                daily_records.append({
                    "Date": row["Date"],
                    "Ticker": ticker,
                    "Strategy": strat,
                    "Target_Position": row["Target_Position"],
                    "Daily_Return_%": row["Strategy_Daily_Return_%"]
                })

        baseline = strat_results["current"]
        base_ret = baseline["metrics"]["Total_Return_%"]
        base_dd = baseline["metrics"]["Max_Drawdown_%"]
        base_returns = baseline["sim"]["Strategy_Daily_Return_%"].values

        # 2. ประเมินหา Candidate ที่ชนะเกณฑ์
        best_candidate = None
        best_sharpe = -999.0

        for strat in ["t1-only", "t2-only", "ploy-v2"]:
            cand = strat_results[strat]
            cand_m = cand["metrics"]
            cand_returns = cand["sim"]["Strategy_Daily_Return_%"].values

            # Paired Bootstrap
            diff_mean, ci_lower, ci_upper = paired_circular_block_bootstrap(
                candidate_returns=cand_returns,
                baseline_returns=base_returns,
                alpha=0.05 / 3.0  # Bonferroni correction for 3 comparisons
            )

            # ตรวจเกณฑ์ตามเอกสารข้อกำหนด
            cond_trades = cand_m["Days_In_Market"] >= 20 and cand_m["Total_Days"] >= 60
            cond_return = (cand_m["Total_Return_%"] - base_ret) >= 1.0  # ดีกว่าอย่างน้อย 1%
            cond_drawdown = cand_m["Max_Drawdown_%"] >= (base_dd - args.max_extra_drawdown_pp)  # DD ไม่แย่กว่าเดิม
            cond_bootstrap = ci_lower > 0.0  # ขอบล่าง bootstrap > 0

            is_valid_candidate = cond_trades and cond_return and cond_drawdown and cond_bootstrap

            # เลือกตัวที่ผ่านเกณฑ์และมี Sharpe สูงสุด
            if is_valid_candidate and cand_m["Sharpe_Ratio"] > best_sharpe:
                best_sharpe = cand_m["Sharpe_Ratio"]
                best_candidate = {
                    "strategy": strat,
                    "metrics": cand_m,
                    "bootstrap_ci": (ci_lower, ci_upper)
                }

        # 3. กำหนดสถานะตาม Protocol
        if not args.untouched_test:
            status = "EXPLORATORY_ONLY"
            winner_strat = best_candidate["strategy"] if best_candidate else "current"
            reason = "Exploratory run: --untouched-test flag not declared."
        elif best_candidate is not None:
            status = "CANDIDATE_AFTER_PAPER_WINDOW"
            winner_strat = best_candidate["strategy"]
            reason = f"Candidate '{winner_strat}' passed all rigorous criteria against current."
        else:
            # ตรวจสอบว่าเกิดจากตัวอย่างไม่พอ หรือผลงานไม่ดีขึ้น
            total_test_days = baseline["metrics"]["Total_Days"]
            if total_test_days < 60:
                status = "INSUFFICIENT_EVIDENCE"
                winner_strat = "current"
                reason = f"Testing period too short ({total_test_days} days < 60 days default threshold)."
            else:
                status = "NO_CLEAR_IMPROVEMENT"
                winner_strat = "current"
                reason = "No candidate outperformed current baseline under statistical testing."

        verdict_records.append({
            "Ticker": ticker,
            "Winning_Strategy": winner_strat,
            "Decision_Status": status,
            "Reason": reason
        })

    # ---------------------------------------------------------------------
    # EXPORT RESULTS & ARTIFACTS
    # ---------------------------------------------------------------------
    comp_df = pd.DataFrame(comparison_records)
    comp_df.to_csv(out_dir / "comparison.csv", index=False)

    daily_df = pd.DataFrame(daily_records)
    daily_df.to_csv(out_dir / "daily_results.csv", index=False)

    verdict_df = pd.DataFrame(verdict_records)
    verdict_df.to_csv(out_dir / "verdict.csv", index=False)

    # Save Config & Invariants Hash
    with open(signals_path, "rb") as f:
        signals_hash = hashlib.sha256(f.read()).hexdigest()

    run_config = {
        "signals_file": str(signals_path),
        "signals_sha256": signals_hash,
        "start_date": args.start,
        "end_date": args.end,
        "untouched_test": args.untouched_test,
        "commission_rate": COMMISSION_RATE,
        "bootstrap_rounds": BOOTSTRAP_ROUNDS,
        "bootstrap_block_size": BOOTSTRAP_BLOCK_SIZE,
    }
    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    # Generate Markdown Report
    report_md = f"""# Task 4 Strategy Comparison Report
Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## 1. Executive Verdict
| Ticker | Recommended Strategy | Protocol Status | Note |
| :--- | :--- | :--- | :--- |
"""
    for _, v in verdict_df.iterrows():
        report_md += f"| **{v['Ticker']}** | `{v['Winning_Strategy']}` | **{v['Decision_Status']}** | {v['Reason']} |\n"

    report_md += "\n## 2. Performance Comparison Table\n\n"
    report_md += comp_df.to_markdown(index=False)
    report_md += "\n\n> Note: Status `EXPLORATORY_ONLY` cannot be used to deploy live changes. Decisions must be executed after 2026-10-28 window settle."

    with open(out_dir / "REPORT.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    # Print to Console
    print("\n" + "=" * 80)
    print("STRATEGY COMPARISON SUMMARY")
    print("=" * 80)
    print(comp_df.to_string(index=False))

    print("\n" + "=" * 80)
    print("FINAL VERDICT")
    print("=" * 80)
    print(verdict_df.to_string(index=False))

    print(f"\n[OK] Artifacts generated in: {out_dir}")


if __name__ == "__main__":
    main()