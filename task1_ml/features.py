"""Research feature group ("research"), added on top of the existing groups of
advanc/ml/task1_session/features/build.py (base, detail, market, world, extra).

Every feature here is known before the forecast is sent:
  morning round   history as of the close of `feature_date` (day d)
  afternoon round history as of the close of the day before (prefix h_, joined on
                  `feature_date`) plus today's morning session (joined on `date`)

Where each one comes from
  morn_ret_avg5/20, aft_ret_avg5/20  return of the same session over the last 5/20 days:
        intraday return persistence (Heston, Korajczyk, Sadka 2010, J. Finance 65(4))
  gap_avg20  mean overnight return: overnight returns persist (Lou, Polk, Skouras 2019,
        J. Financial Economics 134(1), "A tug of war")
  first30_ret  return of the first 30 minutes of today: market intraday momentum, the first
        half hour predicts the last half hour (Gao, Han, Li, Zhou 2018, JFE 129(2))
  gk_vol_20  Garman-Klass (1980) range volatility, 20 days
  amihud_20  Amihud (2002) illiquidity |return| / baht volume, 20-day mean (log)
  vol_z_20   abnormal volume z-score: high-volume return premium (Gervais, Kaniel,
        Mingelgrin 2001, J. Finance 56(3))
  macd_hist, bb_pctb_20, stoch_k_14  the standard technical set of the `ta` library and
        most Kaggle stock notebooks (MACD 12/26/9, Bollinger %b 20/2, stochastic %K 14)
  sec_*, rel_sec_*  sector index (SET:BANK for KBANK, SET:ICT for ADVANC) and the stock
        minus its sector: industry momentum (Moskowitz, Grinblatt 1999, J. Finance 54(4))
  morn_range_z  today's morning range over its 20-day average
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from advanc.ml.task1_session.data.daily import daily_table, load_bars
from advanc.ml.task1_session.data.dataset import load_dividends
from advanc.ml.task1_session.features.build import adjust_for_dividends, bps, price_at

SECTOR = {"ADVANC": "ICT", "KBANK": "BANK"}  # data/<name>_1h.csv
RESEARCH_HIST = ["morn_ret_avg5", "morn_ret_avg20", "aft_ret_avg5", "aft_ret_avg20", "gap_avg20", "gk_vol_20",
                 "amihud_20", "vol_z_20", "macd_hist", "bb_pctb_20", "stoch_k_14", "sec_ret_1d", "sec_ret_5d",
                 "rel_sec_1d"]
RESEARCH_TODAY = ["first30_ret", "morn_range_z", "sec_gap_today", "sec_morn_ret_today", "rel_sec_morn"]


def research_candidates(round_name: str) -> list:
    if round_name == "morning":
        return list(RESEARCH_HIST)
    return ["h_" + f for f in RESEARCH_HIST] + list(RESEARCH_TODAY)


def _stock_days(ticker: str):
    raw = daily_table(load_bars(ticker, "1h"))
    adj, _ = adjust_for_dividends(raw, load_dividends(ticker))
    return raw, adj


def history_research(adj: pd.DataFrame, raw: pd.DataFrame, sec: pd.DataFrame | None) -> pd.DataFrame:
    """Row d uses days <= d only."""
    c, prev = adj["close"], adj["close"].shift(1)
    f = pd.DataFrame(index=adj.index)
    morn = bps(adj["m_close"], prev)
    aft = bps(c, adj["m_close"])
    gap = bps(adj["open"], prev)
    for n in (5, 20):
        f[f"morn_ret_avg{n}"] = pd.Series(morn, index=adj.index).rolling(n).mean()
        f[f"aft_ret_avg{n}"] = pd.Series(aft, index=adj.index).rolling(n).mean()
    f["gap_avg20"] = pd.Series(gap, index=adj.index).rolling(20).mean()
    gk = 0.5 * np.log(adj["high"] / adj["low"]) ** 2 - (2 * np.log(2) - 1) * np.log(c / adj["open"]) ** 2
    f["gk_vol_20"] = np.sqrt(gk.clip(lower=0).rolling(20).mean()) * 1e4
    ret = c / prev - 1.0
    baht = raw["close"] * raw["vol"]
    f["amihud_20"] = np.log1p((ret.abs() / baht.where(baht > 0) * 1e9).rolling(20).mean())
    lv = np.log(raw["vol"].where(raw["vol"] > 0))
    f["vol_z_20"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c * 1e4
    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctb_20"] = (c - (ma - 2 * sd)) / (4 * sd).where(sd > 0)
    lo, hi = adj["low"].rolling(14).min(), adj["high"].rolling(14).max()
    f["stoch_k_14"] = (c - lo) / (hi - lo).where(hi > lo)
    if sec is not None:
        s = sec["close"].reindex(adj.index)
        f["sec_ret_1d"] = bps(s, s.shift(1))
        f["sec_ret_5d"] = bps(s, s.shift(5))
        f["rel_sec_1d"] = bps(c, prev) - f["sec_ret_1d"]
    else:
        f["sec_ret_1d"] = f["sec_ret_5d"] = f["rel_sec_1d"] = np.nan
    return f[RESEARCH_HIST]


def today_research(adj: pd.DataFrame, raw: pd.DataFrame, detail_bars: pd.DataFrame, sec: pd.DataFrame | None) -> pd.DataFrame:
    """Row d uses the morning session of day d (known at 12:30) and days < d."""
    f = pd.DataFrame(index=adj.index)
    days = adj.index
    cut = (pd.DatetimeIndex(days) + pd.Timedelta(hours=10, minutes=30)).tz_localize(detail_bars.index.tz)
    p1030 = price_at(detail_bars, cut)
    # raw intraday price over the raw open of the same day (the dividend adjustment scales
    # whole days before an ex-date, so mixing adjusted and raw prices would be wrong)
    f["first30_ret"] = bps(p1030, raw["open"].reindex(days).values)
    rng = pd.Series(bps(adj["m_high"], adj["m_low"]), index=days)
    f["morn_range_z"] = rng / rng.shift(1).rolling(20).mean()
    stock_morn = bps(adj["m_close"], adj["close"].shift(1))
    if sec is not None:
        s = sec.reindex(days)
        sprev = sec["close"].shift(1).reindex(days)
        f["sec_gap_today"] = bps(s["open"], sprev)
        f["sec_morn_ret_today"] = bps(s["m_close"], sprev)
        f["rel_sec_morn"] = stock_morn - f["sec_morn_ret_today"]
    else:
        f["sec_gap_today"] = f["sec_morn_ret_today"] = f["rel_sec_morn"] = np.nan
    return f[RESEARCH_TODAY]


def add_research(rows: pd.DataFrame, ticker: str, round_name: str, detail_interval: str) -> pd.DataFrame:
    raw, adj = _stock_days(ticker)
    sec_name = SECTOR.get(ticker)
    sec = daily_table(load_bars(sec_name, "1h")) if sec_name else None
    hist = history_research(adj, raw, sec)
    out = rows.copy()
    key = pd.DatetimeIndex(out["feature_date"])
    if round_name == "morning":
        out[RESEARCH_HIST] = hist.reindex(key).values
    else:
        out[["h_" + c for c in RESEARCH_HIST]] = hist.reindex(key).values
        today = today_research(adj, raw, load_bars(ticker, detail_interval), sec)
        out[RESEARCH_TODAY] = today.reindex(pd.DatetimeIndex(out["date"])).values
    return out
