"""One sample = one session of one day, built from 5-minute bars.

Label y = 1 if the last close of the session is above its first open ("up"), else 0 ("not up").
Features use only what exists before the answer is sent:
  morning    yesterday: return of each session and of the day, range, volume ratio
  afternoon  this morning: return, range, volume ratio, last-hour return, and the gap from yesterday
The CNN reads the bars themselves (yesterday, or this morning) instead of the 5 features.
"""
import numpy as np
import pandas as pd

from .config import DATA_FILE, DATA_FROM, TZ

# Bar START times in minutes since midnight (Bangkok time), from SET trading hours.
MORNING = (595, 745)      # 09:55 .. 12:25  (pre-open ends randomly 09:55-10:00)
AFTERNOON = (835, 995)    # 13:55 .. 16:35  (16:35 bar = closing auction -> official close)
MORN_GRID = np.arange(MORNING[0], MORNING[1] + 1, 5)       # 31 bars
AFT_GRID = np.arange(AFTERNOON[0], AFTERNOON[1] + 1, 5)    # 33 bars
FULL_GRID = np.concatenate([MORN_GRID, AFT_GRID])          # 64 bars


def load_bars(path=DATA_FILE):
    d = pd.read_csv(path)
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert(TZ)
    d = d[d["datetime"] >= pd.Timestamp(DATA_FROM, tz=TZ)].reset_index(drop=True)
    d["date"] = d.datetime.dt.date
    d["hm"] = d.datetime.dt.hour * 60 + d.datetime.dt.minute
    return d


def _session(day, lo, hi):
    return day[(day.hm >= lo) & (day.hm <= hi)]


def _grid_sequence(day, grid):
    """Reindex a day's bars onto a fixed time grid (forward-fill gaps) -> array (len(grid), 5)."""
    x = day.set_index("hm")[["open", "high", "low", "close", "volume"]]
    x = x[~x.index.duplicated(keep="last")].reindex(grid)
    x[["open", "high", "low", "close"]] = x[["open", "high", "low", "close"]].ffill().bfill()
    x["volume"] = x["volume"].fillna(0.0)
    return x.to_numpy(dtype=float)


def _channels(seq):
    """3 channels per bar, all relative so they do not depend on the price level:
       cumulative return since first open (%), bar range (%), volume / mean volume in the sequence."""
    ref = seq[0, 0]
    cum = (seq[:, 3] / ref - 1.0) * 100
    rng = (seq[:, 1] - seq[:, 2]) / seq[:, 3] * 100
    v = seq[:, 4]
    vrel = v / v.mean() if v.mean() > 0 else np.zeros_like(v)
    return np.stack([cum, rng, vrel], axis=1)  # (T, 3)


def build(bars):
    """{session: dates, X (the 5 features), seq (bar sequence for the CNN), y (1 = up)}."""
    days = {}
    for date, day in bars.groupby("date"):
        m, a = _session(day, *MORNING), _session(day, *AFTERNOON)
        if len(m) < 20 or len(a) < 20:        # skip broken/half days
            continue
        if date == bars.date.max() and a.hm.max() < AFTERNOON[1]:   # newest day, not finished yet
            continue
        days[date] = dict(day=day, m=m, a=a)
    dates = sorted(days)

    rows = []
    for dt in dates:
        m, a = days[dt]["m"], days[dt]["a"]
        rows.append(dict(
            date=dt,
            m_open=m.open.iloc[0], m_close=m.close.iloc[-1], m_high=m.high.max(), m_low=m.low.min(), m_vol=m.volume.sum(),
            a_open=a.open.iloc[0], a_close=a.close.iloc[-1], a_high=a.high.max(), a_low=a.low.min(), a_vol=a.volume.sum(),
        ))
    s = pd.DataFrame(rows).set_index("date")
    s["y_m"] = (s.m_close > s.m_open).astype(int)
    s["y_a"] = (s.a_close > s.a_open).astype(int)
    s["day_vol"] = s.m_vol + s.a_vol

    # ---- features (every column below is shifted so it is known at the deadline) ----
    prev_a_close = s.a_close.shift(1)
    prev_vol_avg5 = s.day_vol.shift(1).rolling(5).mean()          # avg of the 5 days BEFORE yesterday incl. yesterday
    prev_m_vol_avg5 = s.m_vol.shift(1).rolling(5).mean()          # morning volume of previous 5 days

    # afternoon model: today's morning is already known at 13:00
    last_hour_ret = []
    for dt in s.index:
        m = days[dt]["m"]
        lh = m[m.hm >= 685]                                         # bars from 11:25 to 12:25
        last_hour_ret.append(lh.close.iloc[-1] / lh.open.iloc[0] - 1.0)
    FA = pd.DataFrame(index=s.index)
    FA["m_ret"] = s.m_close / s.m_open - 1
    FA["m_range"] = (s.m_high - s.m_low) / s.m_open
    FA["m_vol_ratio"] = s.m_vol / prev_m_vol_avg5
    FA["m_last_hour_ret"] = last_hour_ret
    FA["gap"] = s.m_open / prev_a_close - 1                         # today's open vs yesterday's official close

    # morning model: only yesterday and before
    FM = pd.DataFrame(index=s.index)
    FM["prev_a_ret"] = (s.a_close / s.a_open - 1).shift(1)
    FM["prev_m_ret"] = (s.m_close / s.m_open - 1).shift(1)
    FM["prev_day_ret"] = (s.a_close / s.m_open - 1).shift(1)
    FM["prev_range"] = ((s[["m_high", "a_high"]].max(axis=1) - s[["m_low", "a_low"]].min(axis=1)) / s.a_close).shift(1)
    FM["prev_vol_ratio"] = s.day_vol.shift(1) / s.day_vol.shift(2).rolling(5).mean()

    # ---- sequences for the CNN ----
    seq_a = {dt: _channels(_grid_sequence(days[dt]["day"], MORN_GRID)) for dt in s.index}      # today's morning
    seq_m = {}                                                                                  # yesterday, full day
    for i, dt in enumerate(s.index):
        if i == 0:
            continue
        seq_m[dt] = _channels(_grid_sequence(days[s.index[i - 1]]["day"], FULL_GRID))

    out = {}
    for name, F, y, seqs in [("afternoon", FA, s.y_a, seq_a), ("morning", FM, s.y_m, seq_m)]:
        ok = F.dropna().index
        ok = [d for d in ok if d in seqs]
        out[name] = dict(
            dates=list(ok),
            X=F.loc[ok].to_numpy(float),
            feature_names=list(F.columns),
            seq=np.stack([seqs[d] for d in ok]),
            y=y.loc[ok].to_numpy(int),
        )
    return out


def known_at(bars, date, session):
    """Only what exists before the deadline of `session` on `date`."""
    keep = bars.date < date
    if session == "afternoon":
        keep |= (bars.date == date) & (bars.hm <= MORNING[1])
    return bars[keep]


def with_live_day(known, date, session):
    """Add flat placeholder bars for the part of `date` that has not happened, so build() makes its
    row. No feature of that session reads them (tests/test_task2.py checks it)."""
    grid = AFT_GRID if session == "afternoon" else FULL_GRID
    last = float(known.sort_values("datetime").close.iloc[-1])
    ts = [pd.Timestamp(date, tz=TZ) + pd.Timedelta(minutes=int(h)) for h in grid]
    flat = pd.DataFrame(dict(datetime=ts, open=last, high=last, low=last, close=last, volume=0.0, date=date, hm=grid))
    return pd.concat([known, flat], ignore_index=True)


def live_table(bars, date, session):
    """build() for a live run; the last row is `date` and its y is meaningless."""
    d = build(with_live_day(known_at(bars, date, session), date, session))[session]
    if not d["dates"] or d["dates"][-1] != date:
        raise SystemExit(f"no row for {date} {session}: earlier sessions are missing or incomplete")
    return d
