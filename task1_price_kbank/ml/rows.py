"""One row per target day and round: base price, real price, features.

`date` the day whose price is forecast, `feature_date` the trading day before it, `close` the
base price, `y_price` the real target price, `y_ret_bps` the target as a return from the base.

morning   : base = close of day d, minus the dividend if day d+1 is an XD day;
            target = morning close of day d+1; world prices up to 09:00 of day d+1
afternoon : base = morning close of day d, target = close of day d; world prices up to 12:30
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import (AFTERNOON_CUTOFF, DAY_CLOSE_CUT, DETAIL_INTERVAL, MARKET, SECTOR, TARGET_SCALE, TICKER, TZ,
                      WORLD, WORLD_CUTOFF)
from . import features as B
from .data import daily_table, detail_table, load_bars, load_dividends

ID_COLUMNS = ["date", "feature_date", "round", "close", "base_raw", "y_price", "y_ret_bps", "xd_amount"]


@dataclass
class Sources:
    stock: pd.DataFrame                        # 1h bars of the stock (daily table, targets)
    detail: pd.DataFrame                       # finer bars of the stock
    market: pd.DataFrame                       # SET50 1h bars
    sector: pd.DataFrame                       # sector index 1h bars
    world: dict = field(default_factory=dict)  # name -> 1h bars
    dividends: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))

    def cut(self, t: pd.Timestamp) -> "Sources":
        """Only bars that had started before t (what a live run at t would have)."""
        c = lambda b: b[b.index < t]  # noqa: E731
        return Sources(c(self.stock), c(self.detail), c(self.market), c(self.sector),
                       {k: c(v) for k, v in self.world.items()}, self.dividends)


def load_sources(round_name: str) -> Sources:
    return Sources(stock=load_bars(TICKER, "1h"), detail=load_bars(TICKER, DETAIL_INTERVAL[round_name]),
                   market=load_bars(MARKET, "1h"), sector=load_bars(SECTOR, "1h"),
                   world={k: load_bars(v, "1h") for k, v in WORLD.items()}, dividends=load_dividends(TICKER))


def _at(dates, hm: str) -> pd.DatetimeIndex:
    return (pd.DatetimeIndex(dates) + pd.to_timedelta(hm + ":00")).tz_localize(TZ)


def _common(src: Sources, partial_last_day: bool = False):
    raw = daily_table(src.stock, partial_last_day=partial_last_day)
    adj, factor = B.adjust_for_dividends(raw, src.dividends)
    return raw, adj, factor


def morning_rows(src: Sources, next_date=None) -> pd.DataFrame:
    """Row for each pair (d, next trading day). `next_date` adds a live row after the last
    day in the data (its target is unknown)."""
    raw, adj, factor = _common(src)
    days = raw.index
    targets = list(days[1:]) + [pd.Timestamp(next_date) if next_date is not None else pd.NaT]
    rows = B.history_features(adj)
    rows["dow"] = pd.DatetimeIndex(targets).dayofweek
    if src.detail is not None:
        rows = rows.join(B.detail_day_features(detail_table(src.detail)))
    if src.market is not None:
        mkt = daily_table(src.market)
        rows = rows.join(B.market_history_features(mkt, rows))
    t_dates = pd.DatetimeIndex(targets)
    cut_from = _at(days, DAY_CLOSE_CUT)
    cut_to = _at(t_dates.fillna(days[-1]), WORLD_CUTOFF)
    for k, short in (("spx", "spx_ovn"), ("nk", "nk_ovn")):
        if k in src.world:
            w = src.world[k]
            v = B.bps(B.price_at(w, cut_to), B.price_at(w, cut_from))
            rows[short] = np.where(t_dates.isna(), np.nan, v)
    for k, short in (("es", "es_ovn"), ("thb", "thb_ovn"), ("hsi", "hsi_ovn")):
        if k in src.world:
            w = src.world[k]
            v = B.bps(B.price_at(w, cut_to), B.price_at(w, cut_from))
            rows[short] = np.where(t_dates.isna(), np.nan, v)
    if "fut" in src.world:
        fut = daily_table(src.world["fut"]).reindex(days)
        rows["fut_late"] = B.bps(fut["close"].values, B.price_at(src.world["fut"], _at(days, "16:45")))
    if src.detail is not None:
        rows["d_imb"] = B.signed_volume_imbalance(src.detail, morning_only=False).reindex(days).values
    xd = src.dividends.reindex(t_dates).fillna(0.0).values
    rows["feature_date"] = days
    rows["date"] = t_dates
    rows["base_raw"] = raw["close"].values
    rows["close"] = raw["close"].values - xd
    rows["xd_amount"] = xd
    rows["y_price"] = raw["m_close"].shift(-1).values
    hist = B.history_research(adj, raw, None if src.sector is None else daily_table(src.sector))
    rows[B.RESEARCH_HIST] = hist.reindex(days).values
    if next_date is None:
        rows = rows.iloc[:-1]
    return _finish(rows, "morning")


def afternoon_rows(src: Sources, partial_last_day: bool = False) -> pd.DataFrame:
    raw, adj, factor = _common(src, partial_last_day)
    days = raw.index
    hist = B.history_features(adj).shift(1).add_prefix("h_")
    morn = B.morning_features(adj)
    rows = pd.concat([hist, morn], axis=1)
    rows["dow"] = days.dayofweek
    if src.detail is not None:
        prev_today_units = adj["close"].shift(1) / factor
        rows = rows.join(B.detail_morning_features(detail_table(src.detail), prev_today_units))
    if src.market is not None:
        mkt = daily_table(src.market, partial_last_day=partial_last_day)
        rows = rows.join(B.market_morning_features(mkt, detail_table(src.market), morn))
    prev_days = pd.DatetimeIndex([pd.NaT] + list(days[:-1]))
    cut_from = _at(prev_days.fillna(days[0]), DAY_CLOSE_CUT)
    cut_to = _at(days, AFTERNOON_CUTOFF)
    for k, short in (("spx", "spx_since"), ("nk", "nk_since"), ("hsi", "hsi_since")):
        if k in src.world:
            w = src.world[k]
            v = B.bps(B.price_at(w, cut_to), B.price_at(w, cut_from))
            v[0] = np.nan
            rows[short] = v
    for k, short in (("es", "es_since"), ("thb", "thb_since")):
        if k in src.world:
            w = src.world[k]
            v = B.bps(B.price_at(w, cut_to), B.price_at(w, cut_from))
            v[0] = np.nan
            rows[short] = v
    if "fut" in src.world and src.market is not None:
        fut = daily_table(src.world["fut"], partial_last_day=partial_last_day).reindex(days)
        mkt = daily_table(src.market, partial_last_day=partial_last_day).reindex(days)
        basis_m = B.bps(fut["m_close"], mkt["m_close"])
        basis_prev = pd.Series(B.bps(fut["close"], mkt["close"]), index=days).shift(1).values
        rows["fut_basis_chg"] = np.where(B.roll_day(days), np.nan, basis_m - basis_prev)
    if src.detail is not None:
        rows["m_imb"] = B.signed_volume_imbalance(src.detail, morning_only=True).reindex(days).values
    rows["morn_ret_z"] = rows["morn_ret_today"] / rows["h_vola_20"]
    rows["feature_date"] = prev_days
    rows["date"] = days
    rows["base_raw"] = raw["m_close"].values
    rows["close"] = raw["m_close"].values
    rows["xd_amount"] = 0.0
    rows["y_price"] = raw["close"].values
    sec = None if src.sector is None else daily_table(src.sector, partial_last_day=partial_last_day)
    hist = B.history_research(adj, raw, sec)
    rows[["h_" + c for c in B.RESEARCH_HIST]] = hist.reindex(prev_days).values
    rows[B.RESEARCH_TODAY] = B.today_research(adj, raw, src.detail, sec).reindex(days).values
    return _finish(rows, "afternoon")


def _finish(rows: pd.DataFrame, round_name: str) -> pd.DataFrame:
    rows = rows.reset_index(drop=True)
    rows["y_ret_bps"] = (rows["y_price"] / rows["close"] - 1.0) * TARGET_SCALE
    rows["round"] = round_name
    rows["date"] = pd.to_datetime(rows["date"])
    rows = rows[ID_COLUMNS + B.candidates(round_name)].replace([np.inf, -np.inf], np.nan)
    return rows.sort_values("date", kind="stable").reset_index(drop=True)


def build_rows(round_name: str, src: Sources | None = None, target=None) -> pd.DataFrame:
    """Every row the bars allow. With `target` (a live run) the last row is that day, its y_price unknown."""
    src = load_sources(round_name) if src is None else src
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if round_name == "morning":
            return morning_rows(src, next_date=target)
        return afternoon_rows(src, partial_last_day=target is not None)
