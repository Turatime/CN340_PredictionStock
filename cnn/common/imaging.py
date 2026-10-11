"""
cnn/common/imaging.py
-------------------------------------------------------------------------
ตัวแปลง "หน้าต่างราคา" -> รูป 2 มิติ (ทุกตัวใช้ข้อมูลภายในหน้าต่างที่จบวัน t เท่านั้น)
  candle : กราฟแท่งเทียน + volume (32 วัน)                 -> (64, 64)   แกน: ราคา x เวลา
  stft   : spectrogram ของ log-return (64 วัน)              -> (17, 25)   แกน: ความถี่ x เวลา
  cwt    : Morlet wavelet ของ log-return (64 วัน)           -> (32, 64)   แกน: scale x เวลา
  gaf    : Gramian Angular Field ของ log-return (64 วัน)    -> (64, 64)   แกน: วัน x วัน
ทุกตัวรับ DataFrame หน้าต่าง (คอลัมน์ Open High Low Close Volume ret)
-------------------------------------------------------------------------
"""

import numpy as np
from scipy.signal import spectrogram

WINDOWS = {"candle": 32, "stft": 64, "cwt": 64, "gaf": 64}
ORIGIN = {"candle": "upper", "stft": "lower", "cwt": "lower", "gaf": "upper"}   # ทิศแกน y ตอนวาดรูป


def candle(w):
    n = len(w)                                   # 32 วัน x 2 pixel = 64 คอลัมน์
    H_PRICE, H_VOL = 48, 16
    img = np.zeros((H_PRICE + H_VOL, 2 * n), dtype=np.float32)
    lo, hi = w["Low"].min(), w["High"].max()
    span = (hi - lo) or 1.0
    row = lambda p: int(round((p - lo) / span * (H_PRICE - 1)))   # 0 = ล่าง
    vmax = w["Volume"].max() or 1.0
    for i, (o, h, l, c, v) in enumerate(zip(w["Open"], w["High"], w["Low"], w["Close"], w["Volume"])):
        x = 2 * i
        img[row(l):row(h) + 1, x] = 0.4                                 # ไส้เทียน
        b0, b1 = sorted((row(o), row(c)))
        img[b0:b1 + 1, x:x + 2] = 1.0 if c >= o else 0.7               # ตัวเทียน: ขึ้น=1.0 ลง=0.7
        img[H_PRICE:H_PRICE + int(round(v / vmax * (H_VOL - 1))) + 1, x:x + 2] = 0.5   # volume
    return img[::-1].copy()                                             # แถวบน = ราคาสูง


def stft(w):
    _, _, s = spectrogram(w["ret"].values, nperseg=16, noverlap=14, nfft=32,
                          window="hann", detrend="constant", mode="psd")
    return np.log1p(s * 1e4)


def cwt(w, n_scales=32, w0=6.0):
    seg = w["ret"].values
    n = len(seg)
    x = np.concatenate([seg - seg.mean(), np.zeros(n)])   # pad ท้ายด้วย 0 = ไม่มีข้อมูลอนาคต
    xf = np.fft.fft(x)
    om = 2 * np.pi * np.fft.fftfreq(len(x))
    out = np.empty((n_scales, n))
    for i, s in enumerate(2.0 ** np.linspace(1, np.log2(n / 2), n_scales)):
        psi = np.pi ** -0.25 * np.exp(-0.5 * (s * om - w0) ** 2) * (om > 0) * np.sqrt(s)
        out[i] = np.abs(np.fft.ifft(xf * psi))[:n] ** 2
    return np.log1p(out * 1e4)


def gaf(w):
    seg = w["ret"].values
    lo, hi = seg.min(), seg.max()
    x = np.zeros_like(seg) if hi == lo else 2 * (seg - lo) / (hi - lo) - 1
    phi = np.arccos(np.clip(x, -1, 1))
    return np.cos(phi[:, None] + phi[None, :])


METHODS = {"candle": candle, "stft": stft, "cwt": cwt, "gaf": gaf}
