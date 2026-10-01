#!/usr/bin/env python3
"""
Phase 2: Build signals.csv from Task 1 and Task 2 OOS Predictions.
Strictly validates against data leakage and column invariants.
"""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent

TASK1_DIR = ROOT_DIR / "task1_next_day_price" / "backtest"
TASK2_DIR = ROOT_DIR / "task2_next_day_direction" / "backtest"

OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = OUTPUT_DIR / "signals.csv"

TICKERS = ["ADVANC", "KBANK"]

# ตั้งค่า Metadata เริ่มต้น (หากไฟล์เดิมยังไม่มีคอลัมน์ Train_End/Version)
DEFAULT_METADATA = {
    "ADVANC": {
        "T1_Train_End": "2023-12-31",
        "T2_Train_End": "2023-12-31",
        "T1_Version": "v1_advanc_ridge",
        "T2_Version": "v1_advanc_xgb",
    },
    "KBANK": {
        "T1_Train_End": "2023-12-31",
        "T2_Train_End": "2023-12-31",
        "T1_Version": "v1_kbank_ridge",
        "T2_Version": "v1_kbank_xgb",
    }
}


def build_signals_for_ticker(ticker: str) -> pd.DataFrame:
    t1_path = TASK1_DIR / f"oos_predictions_{ticker}.csv"
    t2_path = TASK2_DIR / f"oos_predictions_{ticker}.csv"

    if not t1_path.exists():
        raise FileNotFoundError(f"Missing Task 1 OOS file: {t1_path}")
    if not t2_path.exists():
        raise FileNotFoundError(f"Missing Task 2 OOS file: {t2_path}")

    # 1. โหลดข้อมูล Task 1
    t1 = pd.read_csv(t1_path)
    t1["Date"] = pd.to_datetime(t1["Date"])

    # ตรวจสอบคอลัมน์ราคาและผลทำนาย
    # รองรับทั้งชื่อ Close_Current หรือ Close
    close_col = "Close_Current" if "Close_Current" in t1.columns else "Close"
    next_close_col = "Y_Close_Next" if "Y_Close_Next" in t1.columns else "Next_Close"

    t1_clean = pd.DataFrame({
        "Date": t1["Date"],
        "Ticker": ticker,
        "Close": t1[close_col].astype(float),
        "Next_Close": t1[next_close_col].astype(float),
        "Pred_Return_%": t1["Pred_Return_%"].astype(float),
    })

    # ดึง Target_Date หากไม่มีให้เลื่อน Date ไป 1 แถวถัดไป
    if "Target_Date" in t1.columns:
        t1_clean["Target_Date"] = pd.to_datetime(t1["Target_Date"])
    else:
        t1_clean["Target_Date"] = t1_clean["Date"].shift(-1)
        # แถวสุดท้ายใช้วันถัดไปโดยประมาณ (หรือตัดออกถ้าไม่มีราคาจริง)
        t1_clean["Target_Date"] = t1_clean["Target_Date"].fillna(t1_clean["Date"] + pd.Timedelta(days=1))

    # ตรวจสอบ Metadata Task 1
    t1_clean["T1_Train_End"] = pd.to_datetime(t1.get("T1_Train_End", DEFAULT_METADATA[ticker]["T1_Train_End"]))
    t1_clean["T1_Model_Version"] = t1.get("T1_Model_Version", DEFAULT_METADATA[ticker]["T1_Version"])

    # 2. โหลดข้อมูล Task 2
    t2 = pd.read_csv(t2_path)
    t2["Date"] = pd.to_datetime(t2["Date"])

    proba_col = "Prob_Up" if "Prob_Up" in t2.columns else "Proba_Up"
    t2_clean = pd.DataFrame({
        "Date": t2["Date"],
        "Proba_Up": t2[proba_col].astype(float),
    })

    t2_clean["T2_Train_End"] = pd.to_datetime(t2.get("T2_Train_End", DEFAULT_METADATA[ticker]["T2_Train_End"]))
    t2_clean["T2_Model_Version"] = t2.get("T2_Model_Version", DEFAULT_METADATA[ticker]["T2_Version"])

    # 3. Inner Join ตาม Date
    merged = pd.merge(t1_clean, t2_clean, on="Date", how="inner", validate="one_to_one")
    merged = merged.sort_values("Date").reset_index(drop=True)

    # 4. Data Leakage & Sanity Assertions
    # ห้าม train_end >= date
    t1_leak = merged["T1_Train_End"] >= merged["Date"]
    t2_leak = merged["T2_Train_End"] >= merged["Date"]
    total_leaks = (t1_leak | t2_leak).sum()
    if total_leaks > 0:
        raise ValueError(f"[{ticker}] Data Leakage Detected: {total_leaks} rows have Train_End >= Date!")

    # ตรวจสอบขอบเขตค่า Proba_Up (0 ถึง 1)
    if (merged["Proba_Up"] < 0.0).any() or (merged["Proba_Up"] > 1.0).any():
        raise ValueError(f"[{ticker}] Proba_Up contains values outside [0, 1] range!")

    # กรองแถวที่ Next_Close เป็น NaN (วันล่าสุดที่ยังไม่เกิดผล)
    merged = merged.dropna(subset=["Next_Close"]).reset_index(drop=True)

    return merged


def main():
    print("=" * 70)
    print("PHASE 2: GENERATING SIGNALS.CSV")
    print("=" * 70)

    ticker_dfs = []
    for ticker in TICKERS:
        print(f"Processing {ticker}...")
        df = build_signals_for_ticker(ticker)
        print(f"  - Rows: {len(df)}")
        print(f"  - Date range: {df['Date'].min().date()} -> {df['Date'].max().date()}")
        print(f"  - Proba_Up mean: {df['Proba_Up'].mean():.4f} (min: {df['Proba_Up'].min():.4f}, max: {df['Proba_Up'].max():.4f})")
        print(f"  - Pred_Return_% mean: {df['Pred_Return_%'].mean():.4f}%")
        ticker_dfs.append(df)

    combined_df = pd.concat(ticker_dfs, ignore_index=True)

    # จัดเรียงคอลัมน์ตาม Schema ที่ระบุไว้ในข้อกำหนด
    final_cols = [
        "Date", "Target_Date", "Ticker", "Close", "Next_Close",
        "Pred_Return_%", "Proba_Up",
        "T1_Train_End", "T2_Train_End",
        "T1_Model_Version", "T2_Model_Version"
    ]
    combined_df = combined_df[final_cols].sort_values(["Date", "Ticker"]).reset_index(drop=True)

    # บันทึกไฟล์
    combined_df.to_csv(OUTPUT_FILE, index=False)
    print("=" * 70)
    print(f"SUCCESS: Saved {len(combined_df)} records to:")
    print(f"-> {OUTPUT_FILE.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()