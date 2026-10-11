"""
cnn/fetch_raw_prices.py
-------------------------------------------------------------------------
ดึงราคาปิด "ดิบ" (ไม่ปรับปันผล = ราคาที่ซื้อขายจริงบนกระดาน SET) + เงินปันผลต่อหุ้น จาก Yahoo Finance
  data/<TICKER>_raw_close_2021_2026.csv   คอลัมน์: Date, Close_Raw, Dividends
เหตุผล: Close ใน data/<TICKER>_full_2021_2026.csv เป็นราคาปรับปันผล (Close = Adj Close)
        เลขคู่/คี่ของ Task 3 ต้องคิดจากราคาจริง ไม่ใช่ราคาปรับปันผล
ต้องใช้ yfinance (Python ของระบบมีแล้ว ไม่ต้องลงใน venv CNN):
  python3 cnn/fetch_raw_prices.py --ticker KBANK
-------------------------------------------------------------------------
"""

import argparse
import os

import yfinance as yf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="KBANK")
    a = ap.parse_args()
    tk = a.ticker.upper()
    df = yf.download(f"{tk}.BK", start="2021-01-01", end="2026-12-31", auto_adjust=False,
                     actions=True, progress=False)
    df.columns = df.columns.get_level_values(0)
    out = df[["Close", "Dividends"]].rename(columns={"Close": "Close_Raw"}).dropna(subset=["Close_Raw"])
    out.index.name = "Date"
    path = os.path.join(PROJECT_ROOT, "data", f"{tk}_raw_close_2021_2026.csv")
    out.to_csv(path, float_format="%.4f")
    print(f"{len(out)} วัน ({out.index[0]:%Y-%m-%d} .. {out.index[-1]:%Y-%m-%d}) -> {os.path.relpath(path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
