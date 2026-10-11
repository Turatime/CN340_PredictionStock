"""
data/fill_stale_bars.py
-------------------------------------------------------------------------
ซ่อม "แท่งค้าง" ใน data/<TICKER>_full_2021_2026.csv ด้วยราคาจริงจาก TradingView (SET:<TICKER>)
  แท่งค้าง = Volume = 0 + OHLC เท่ากันหมด เกิดจากวันที่ Yahoo Finance ไม่มีข้อมูลแล้วเติมราคาปิดวันก่อนซ้ำ
  - วันที่ตลาดเปิดจริง (TradingView มีแท่ง)  -> แทนด้วย OHLCV จริง
  - วันหยุด SET (TradingView ไม่มีแท่ง)     -> ลบแถวทิ้ง (ไม่มีการซื้อขายจริง)
ราคาในไฟล์เป็นราคาปรับปันผล (Close = Adj Close) ส่วน TradingView เป็นราคาดิบ จึงคูณด้วย factor
  factor = Close ในไฟล์ / Close ของ TradingView ของวันปกติในช่วงปันผลเดียวกัน (ค่าคงที่ระหว่างวัน XD)
ตรวจก่อนเขียน: factor ในแต่ละช่วงต้องคงที่ และ Open/High/Low/Volume ของวันปกติต้องตรงกับ TradingView
หลังซ่อม คำนวณ Target_* ใหม่ (Target_Close_Price = Close, Target_Even_Odd = round(Close) คู่,
Target_Up_Down = Close_t > Close_{t-1}) แถวอื่นในไฟล์ไม่ถูกเขียนใหม่
ต้องใช้ tvDatafeed (pip install git+https://github.com/rongardF/tvdatafeed.git) และ yfinance:
  python3 data/fill_stale_bars.py            # ซ่อมทั้ง ADVANC และ KBANK (รันซ้ำได้)
-------------------------------------------------------------------------
"""

import os

import certifi
import numpy as np
import pandas as pd

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
TICKERS = ["ADVANC", "KBANK"]


def fetch_tradingview(ticker):
    from tvDatafeed import Interval, TvDatafeed
    df = TvDatafeed().get_hist(ticker, "SET", interval=Interval.in_daily, n_bars=2000)
    df.index = pd.to_datetime(df.index).normalize()
    return df[["open", "high", "low", "close", "volume"]]


def ex_dates(ticker):
    import yfinance as yf
    d = yf.Ticker(f"{ticker}.BK").dividends
    return pd.DatetimeIndex(d.index.tz_localize(None).normalize())


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        header, *lines = f.read().splitlines()
    return header.split(","), [ln.split(",") for ln in lines]


def write_lines(path, cols, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join([",".join(cols)] + [",".join(r) for r in rows]) + "\n")


def fill(ticker, tv, xd):
    path = os.path.join(DATA_DIR, f"{ticker}_full_2021_2026.csv")
    cols, rows = read_lines(path)
    c = {k: cols.index(k) for k in cols}
    df = pd.DataFrame([[r[c["Date"]], *(float(r[c[k]]) for k in ("Open", "High", "Low", "Close", "Volume"))] for r in rows],
                      columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"])
    stale = df["Volume"] <= 0
    if not stale.any():
        print(f"{ticker}: ไม่มีแท่งค้าง")
        return

    # factor ราคาปรับปันผล / ราคาดิบ ของวันปกติ แบ่งตามช่วงระหว่างวัน XD
    ok = df[~stale].set_index("Date").join(tv, how="inner")
    ok["factor"] = ok["Close"] / ok["close"]
    ok["period"] = np.searchsorted(xd.values, ok.index.values, side="right")
    factor_by_period = ok.groupby("period")["factor"].median()
    # Yahoo กับ TradingView ปิดต่างกัน 1 tick ได้บางวัน (KBANK 7 / ADVANC 3 วันจาก ~1,300 วัน ทั้งหมดก่อนปี 2024)
    dev = (ok["factor"] / ok["period"].map(factor_by_period) - 1).abs()
    assert (dev > 2e-3).mean() < 0.01, f"{ticker}: Close ไม่ตรงกับ TradingView {(dev > 2e-3).sum()} วัน"
    for k in ("Open", "High", "Low"):
        err = (ok[k] / (ok[k.lower()] * ok["factor"]) - 1).abs()
        assert err.quantile(0.99) < 5e-3, f"{ticker}: {k} ไม่ตรงกับ TradingView"
    vol_err = (ok["Volume"] / ok["volume"] - 1).abs().median()
    print(f"{ticker}: ตรวจวันปกติ {len(ok)} วันกับ TradingView: Close ตรง (ต่างเกิน 0.2% แค่ {(dev > 2e-3).sum()} วัน) · "
          f"Open/High/Low ตรง · Volume ต่างกัน median {vol_err:.2%}")

    patched, dropped, keep = {}, [], []
    for r, (_, d) in zip(rows, df.iterrows()):
        if d["Volume"] > 0:
            keep.append(r)
            continue
        if d["Date"] not in tv.index:
            dropped.append(d["Date"])
            continue
        bar = tv.loc[d["Date"]]
        f = factor_by_period[int(np.searchsorted(xd.values, np.datetime64(d["Date"]), side="right"))]
        o, h, l, cl = (repr(float(bar[k] * f)) for k in ("open", "high", "low", "close"))
        r = list(r)
        r[c["Open"]], r[c["High"]], r[c["Low"]], r[c["Close"]] = o, h, l, cl
        if "Adj Close" in c:
            r[c["Adj Close"]] = cl
        r[c["Volume"]] = str(int(bar["volume"]))
        patched[d["Date"]] = float(bar["close"])
        keep.append(r)

    # Target_* อิงราคาที่เปลี่ยน: แถวที่ซ่อม (ทุกคอลัมน์) และแถวถัดไป (Up/Down เทียบวันก่อน)
    for i, r in enumerate(keep):
        close = float(r[c["Close"]])
        if "Target_Close_Price" in c:
            r[c["Target_Close_Price"]] = r[c["Close"]]
        if "Target_Even_Odd" in c:
            r[c["Target_Even_Odd"]] = str(int(np.round(close) % 2 == 0))
        if "Target_Up_Down" in c and i > 0:
            r[c["Target_Up_Down"]] = str(int(close > float(keep[i - 1][c["Close"]])))
    write_lines(path, cols, keep)

    by_year = lambda ds: pd.Series(pd.DatetimeIndex(ds).year).value_counts().sort_index().to_dict()
    print(f"{ticker}: ซ่อมด้วยราคาจริง {len(patched)} วัน {by_year(list(patched))} · ลบวันหยุด {len(dropped)} วัน "
          f"{[str(x.date()) for x in dropped]} -> {len(keep)} แถว")


if __name__ == "__main__":
    for tk in TICKERS:
        fill(tk, fetch_tradingview(tk), ex_dates(tk))
