"""
cnn/kbank/task4_trading/run.py
-------------------------------------------------------------------------
Task 4 (Trading) จากสัญญาณของ CNN โดยใช้กติกา/ต้นทุน/metric ชุดเดียวกับ task4_trading/run.py เดิมทุกอย่าง
(import ฟังก์ชันจากไฟล์นั้นตรง ๆ ไม่ได้เขียนสูตรใหม่):
  - กลยุทธ์ (Long-only, สถานะ 0..1) จาก select_target_position เดิม, hurdle KBANK = 0.10%
      current : Pred_Return_% >= 0.10 และ P(Up) >= 0.55
      t1-only : Pred_Return_% >= 0.10
      t2-only : P(Up) >= 0.55
      ploy-v2 : ผ่าน hurdle แล้วถือ clip((P(Up) - 0.50) / (0.65 - 0.50), 0, 1)
  - ต้นทุน (simulate_strategy_series เดิม): ทุกครั้งที่เปลี่ยนสถานะ |Δposition| x (ค่าคอม 0.157% + VAT = 0.168%
    + ครึ่ง tick คงที่ของหุ้น KBANK 0.50 บาท / ราคา) · ถือข้ามคืน Close_t -> Close_{t+1}
  - Metric: calculate_metrics_summary เดิม · ทดสอบนัยสำคัญ: paired_circular_block_bootstrap เดิม (block 5, 10,000 รอบ)
  - Buy & Hold (ตัวเทียบ) ใช้สูตรต้นทุนเดียวกัน: ซื้อวันแรก 1 ครั้งแล้วถือตลอด
เทียบ 2 แหล่งสัญญาณบน "วันเดียวกัน" (วัน OOS ของ CNN ที่ตัดแท่งค้างแล้ว):
  CNN       : backtest/oos_predictions_KBANK.csv ของ cnn task1 + task2
  โมเดลเดิม : task4_trading/signals.csv (Ridge + XGB ของโปรเจกต์เดิม)
ต้องรัน cnn task1_next_day_price และ task2_next_day_direction ก่อน
ใช้: <python ของ venv CNN> cnn/kbank/task4_trading/run.py
-------------------------------------------------------------------------
"""

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
TICKER_DIR = os.path.dirname(TASK_DIR)
CNN_DIR = os.path.dirname(TICKER_DIR)
PROJECT_ROOT = os.path.dirname(CNN_DIR)
for p in (PROJECT_ROOT, CNN_DIR, TASK_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.report import md_table, update_readme              # noqa: E402
from visualization import plot_equity_curves                   # noqa: E402

_spec = importlib.util.spec_from_file_location("orig_task4", os.path.join(PROJECT_ROOT, "task4_trading", "run.py"))
orig = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(orig)

TICKER = "KBANK"
INITIAL_CAPITAL = 100_000
RULES = ["current", "t1-only", "t2-only", "ploy-v2"]


def load_cnn_signals():
    t1 = pd.read_csv(os.path.join(TICKER_DIR, "task1_next_day_price", "backtest", f"oos_predictions_{TICKER}.csv"))
    t2 = pd.read_csv(os.path.join(TICKER_DIR, "task2_next_day_direction", "backtest", f"oos_predictions_{TICKER}.csv"))
    df = t1[["Date", "Close_Current", "Y_Close_Next", "Pred_Return_%", "Fold"]].merge(
        t2[["Date", "Prob_Up", "Close_Current"]], on="Date", suffixes=("", "_t2"), validate="one_to_one")
    assert len(df) == len(t1) == len(t2), "วันที่ของ task1 กับ task2 ไม่ตรงกัน"
    assert np.allclose(df["Close_Current"], df["Close_Current_t2"]), "ราคาของ task1 กับ task2 ไม่ตรงกัน"
    return pd.DataFrame({"Date": pd.to_datetime(df["Date"]), "Ticker": TICKER, "Close": df["Close_Current"],
                         "Next_Close": df["Y_Close_Next"], "Pred_Return_%": df["Pred_Return_%"],
                         "Proba_Up": df["Prob_Up"], "Fold": df["Fold"]})


def load_orig_signals(dates):
    s = pd.read_csv(os.path.join(PROJECT_ROOT, "task4_trading", "signals.csv"), parse_dates=["Date"])
    s = s[s["Ticker"] == TICKER].set_index("Date")
    missing = pd.DatetimeIndex(dates).difference(s.index)
    assert len(missing) == 0, f"signals.csv เดิมไม่มีบางวัน: {list(missing[:5])}"
    return s.loc[dates].reset_index()


def buy_and_hold(sig):
    """สถานะ 1 ทุกวัน เสียต้นทุนขาเดียวแค่วันแรก (สูตรเดียวกับ simulate_strategy_series เดิม)"""
    sim = sig.copy()
    raw = (sim["Next_Close"] - sim["Close"]) / sim["Close"] * 100.0
    one_way = orig.COMMISSION_RATE / 2.0 * 100.0 + orig.TICK_SIZES[TICKER] / 2.0 / sim["Close"] * 100.0
    sim["Target_Position"] = 1.0
    sim["Strategy_Daily_Return_%"] = raw - np.where(np.arange(len(sim)) == 0, one_way, 0.0)
    return sim


def run_rules(sig):
    sims = {"Buy & Hold": buy_and_hold(sig)}
    for r in RULES:
        sims[r] = orig.simulate_strategy_series(sig, r)
    return sims


def summarize(sims, folds, source):
    rows = []
    for name, sim in sims.items():
        ret, pos = sim["Strategy_Daily_Return_%"], sim["Target_Position"]
        m = orig.calculate_metrics_summary(ret, pos)
        entries = int((np.diff(np.concatenate([[0.0], pos.values])) > 0).sum())
        row = {"Signals": source, "Strategy": name, "Total Return (%)": m["Total_Return_%"],
               "Final Equity (THB)": INITIAL_CAPITAL * (1 + m["Total_Return_%"] / 100), "Sharpe": m["Sharpe_Ratio"],
               "Max DD (%)": m["Max_Drawdown_%"], "Exposure (%)": m["Exposure_%"], "Entries": entries,
               "Win Rate (%)": m["Win_Rate_%"]}
        for f in sorted(folds.unique()):
            g = ret[folds.values == f]
            row[f"Fold {f} (%)"] = float((np.prod(1 + g / 100) - 1) * 100)
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_table(cnn, old):
    """CNN - X (ผลตอบแทนรายวัน): เทียบโมเดลเดิมกฎเดียวกัน และ Buy & Hold · Bonferroni 4 กฎ เหมือน run.py เดิม"""
    alpha = 0.05 / len(RULES)
    rows = []
    for r in RULES:
        c = cnn[r]["Strategy_Daily_Return_%"].values
        for label, base in (("โมเดลเดิม (กฎเดียวกัน)", old[r]), ("Buy & Hold", cnn["Buy & Hold"])):
            mean, lo, hi = orig.paired_circular_block_bootstrap(c, base["Strategy_Daily_Return_%"].values, alpha=alpha)
            verdict = "CNN ดีกว่า" if lo > 0 else ("CNN แย่กว่า" if hi < 0 else "ไม่ต่างอย่างมีนัย")
            rows.append({"CNN rule": r, "เทียบกับ": label, "Mean diff (%/วัน)": mean,
                         f"CI {100 * (1 - alpha):.1f}% low": lo, "high": hi, "สรุป": verdict})
    return pd.DataFrame(rows)


def main():
    print(f"\n{'=' * 75}\n💰 TASK 4 TRADING จากสัญญาณ CNN (กติกา task4_trading เดิม) - [{TICKER}]\n{'=' * 75}")
    cnn_sig = load_cnn_signals()
    old_sig = load_orig_signals(cnn_sig["Date"])
    old_sig["Fold"] = cnn_sig["Fold"].values
    print(f" 📂 OOS {len(cnn_sig)} วัน ({cnn_sig['Date'].iloc[0]:%Y-%m-%d} .. {cnn_sig['Date'].iloc[-1]:%Y-%m-%d})")
    print(f" ⚙️ ค่าคอมไป-กลับ {orig.COMMISSION_RATE * 100:.3f}% + ครึ่ง tick {orig.TICK_SIZES[TICKER]} บาทต่อขา")

    cnn, old = run_rules(cnn_sig), run_rules(old_sig)
    res = pd.concat([summarize(cnn, cnn_sig["Fold"], "CNN"),
                     summarize({r: old[r] for r in RULES}, old_sig["Fold"], "โมเดลเดิม")], ignore_index=True)
    boot = bootstrap_table(cnn, old)
    print(res.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print("\n📏 Paired circular block bootstrap (CNN - ตัวเทียบ):\n" + boot.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    out_bt, out_plots = os.path.join(TASK_DIR, "backtest"), os.path.join(TASK_DIR, "plots")
    os.makedirs(out_bt, exist_ok=True)
    os.makedirs(out_plots, exist_ok=True)
    res.to_csv(os.path.join(out_bt, f"strategy_results_{TICKER}.csv"), index=False)
    boot.to_csv(os.path.join(out_bt, f"bootstrap_{TICKER}.csv"), index=False)
    daily = cnn_sig[["Date", "Close", "Next_Close", "Pred_Return_%", "Proba_Up", "Fold"]].copy()
    for name, sim in cnn.items():
        daily[f"pos_{name}"], daily[f"net_{name}"] = sim["Target_Position"].values, sim["Strategy_Daily_Return_%"].values
    for r in RULES:
        daily[f"net_เดิม {r}"] = old[r]["Strategy_Daily_Return_%"].values
    daily.to_csv(os.path.join(out_bt, f"daily_positions_{TICKER}.csv"), index=False)
    plot_equity_curves(daily, list(cnn), TICKER, os.path.join(out_plots, f"{TICKER}_equity_curves.png"), INITIAL_CAPITAL)

    body = f"""_อัปเดตอัตโนมัติโดย run.py · {pd.Timestamp.now():%Y-%m-%d %H:%M} · OOS {len(daily)} วัน ({daily['Date'].iloc[0]:%Y-%m-%d} .. {daily['Date'].iloc[-1]:%Y-%m-%d}) · ต้นทุนตาม task4_trading เดิม_

### ผลตอบแทนหลังหักต้นทุน (เริ่ม {INITIAL_CAPITAL:,} บาท)
{md_table(res, fmt="{:,.2f}")}

### ทดสอบนัยสำคัญ (paired circular block bootstrap, block 5, 10,000 รอบ, Bonferroni)
{md_table(boot, fmt="{:.4f}")}

![equity curves](plots/{TICKER}_equity_curves.png)
"""
    update_readme(os.path.join(TASK_DIR, "README.md"), body)
    print(" ✅ บันทึก backtest/strategy_results, bootstrap, daily_positions, plots/equity_curves และอัปเดต README แล้ว")


if __name__ == "__main__":
    main()
