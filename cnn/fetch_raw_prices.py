"""
cnn/fetch_raw_prices.py
-------------------------------------------------------------------------
ราคาปิด "ดิบ" (ไม่ปรับปันผล = ราคาที่ซื้อขายจริงบนกระดาน SET) + เงินปันผลต่อหุ้น
  data/<TICKER>_raw_close_2021_2026.csv   คอลัมน์: Date, Close_Raw, Dividends
เหตุผล: Close ใน data/<TICKER>_full_2021_2026.csv เป็นราคาปรับปันผล (Close = Adj Close)
        เลขคู่/คี่ของ Task 3 ต้องคิดจากราคาจริง ไม่ใช่ราคาปรับปันผล
- Close_Raw จาก TradingView (SET:<TICKER>) ไม่ใช้ Yahoo เพราะ Yahoo มีวันที่ไม่มีข้อมูลแล้วใส่ราคาปิดวันก่อนซ้ำ
- Dividends จาก Yahoo Finance (ใช้แค่ประกอบ ไม่ได้ใช้ทำ label)
ใช้ Python ของระบบ (ต้องมี yfinance + tvDatafeed: pip install git+https://github.com/rongardF/tvdatafeed.git):
  python3 cnn/fetch_raw_prices.py --ticker KBANK
-------------------------------------------------------------------------
"""

import argparse
import os

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import pandas as pd           # noqa: E402
import yfinance as yf         # noqa: E402
from tvDatafeed import Interval, TvDatafeed   # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="KBANK")
    a = ap.parse_args()
    tk = a.ticker.upper()
    tv = TvDatafeed().get_hist(tk, "SET", interval=Interval.in_daily, n_bars=2000)
    tv.index = pd.to_datetime(tv.index).normalize()
    out = tv.loc["2021-01-01":, ["close"]].rename(columns={"close": "Close_Raw"})
    div = yf.Ticker(f"{tk}.BK").dividends
    div.index = div.index.tz_localize(None).normalize()
    out["Dividends"] = div.reindex(out.index).fillna(0.0)
    out.index.name = "Date"
    path = os.path.join(PROJECT_ROOT, "data", f"{tk}_raw_close_2021_2026.csv")
    out.to_csv(path, float_format="%.4f")
    print(f"{len(out)} วัน ({out.index[0]:%Y-%m-%d} .. {out.index[-1]:%Y-%m-%d}) -> {os.path.relpath(path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
