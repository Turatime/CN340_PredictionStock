"""
cnn/build_dataset.py
-------------------------------------------------------------------------
แปลงตาราง data/<TICKER>_full_2021_2026.csv -> รูป 2 มิติ 1 รูปต่อ 1 วันทำการ
  cnn/<ticker>/images/<TICKER>_<method>.npz   images float32 (N,H,W), dates (วัน t ของแต่ละรูป)
  cnn/plots/<TICKER>_image_examples.png       ตัวอย่างรูปทั้ง 4 แบบ
  cnn/plots/<TICKER>_split_timeline.png       ช่วง Train / Val / Test ของ 3 fold
- รูปวัน t ใช้ข้อมูลถึงวัน t เท่านั้น (--selfcheck: แก้ข้อมูลหลังวัน t แบบสุ่มแล้วรูปต้องไม่เปลี่ยน)
- ทุกแบบรูปใช้วัน t ชุดเดียวกัน (เริ่มแถวที่ 64 ให้มีข้อมูลย้อนหลังพอ และตัดวันสุดท้ายที่ยังไม่มี Close วันถัดไป)
- ไม่ normalize ที่นี่: ตอนฝึกจะใช้ mean/std ของชุดฝึกเท่านั้น
ใช้: python cnn/build_dataset.py --ticker KBANK --selfcheck
-------------------------------------------------------------------------
"""

import argparse
import os

import numpy as np

from common.cnn_plots import plot_image_examples, plot_split_timeline
from common.data import CNN_DIR, PROJECT_ROOT, images_path, load_clean_ohlcv
from common.imaging import METHODS, WINDOWS

START = 64


def load(ticker):
    df = load_clean_ohlcv(ticker)[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()   # ตัดแท่งค้าง Volume = 0
    df["Volume"] = df["Volume"].astype(float)
    df["ret"] = np.log(df["Close"]).diff()
    return df


def window(df, t, n):
    return df.iloc[t - n + 1: t + 1]


def selfcheck(df):
    rng = np.random.default_rng(0)
    for name, fn in METHODS.items():
        n = WINDOWS[name]
        for t in rng.choice(np.arange(START, len(df) - 1), 15, replace=False):
            a = fn(window(df, t, n))
            d2 = df.copy()
            for c in ("Open", "High", "Low", "Close", "Volume", "ret"):
                d2.loc[t + 1:, c] = d2.loc[t + 1:, c].values * rng.uniform(0.5, 1.5)
            # atol 1e-9: FFT ให้ค่าต่างระดับ 1e-16 ได้ตาม memory alignment ส่วนถ้ารั่วจริงค่าจะเปลี่ยนระดับ 0.1
            assert np.allclose(a, fn(window(d2, t, n)), rtol=0, atol=1e-9), f"LEAK {name} t={t}"
        print(f"  selfcheck {name}: OK (รูปวัน t ไม่ขึ้นกับข้อมูลหลังวัน t)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="KBANK")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    tk = a.ticker.upper()

    df = load(tk)
    if a.selfcheck:
        selfcheck(df)

    os.makedirs(os.path.join(CNN_DIR, tk.lower(), "images"), exist_ok=True)
    os.makedirs(os.path.join(CNN_DIR, "plots"), exist_ok=True)
    ts = np.arange(START, len(df) - 1)
    dates = df["Date"].values[ts].astype("datetime64[ns]")
    examples = {}
    for name, fn in METHODS.items():
        imgs = np.stack([fn(window(df, t, WINDOWS[name])) for t in ts]).astype(np.float32)
        np.savez_compressed(images_path(tk, name), images=imgs, dates=dates)
        examples[name] = imgs
        print(f"{name:7s} {imgs.shape} -> {os.path.relpath(images_path(tk, name), PROJECT_ROOT)}")

    plot_image_examples(examples, dates, os.path.join(CNN_DIR, "plots", f"{tk}_image_examples.png"), tk)
    plot_split_timeline(dates, os.path.join(CNN_DIR, "plots", f"{tk}_split_timeline.png"), tk)
    print(f"{len(ts)} รูปต่อแบบ ({str(dates[0])[:10]} .. {str(dates[-1])[:10]}) + ตัวอย่างรูปใน cnn/plots/")


if __name__ == "__main__":
    main()
