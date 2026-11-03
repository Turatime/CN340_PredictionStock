"""CNN on every bar interval and both rounds, on the same val/test days as the ML study
(advanc/ml/task1_session/intervals.py, "short": val 2026-08-31..09-25, test 09-28..10-28).

Input: candlestick image (run.py) of the last 30 bars that had ended by time t, so every
interval gets a 32x90 image covering a different span (1m: 30 minutes, 5m: 2.5 hours,
15m: 7.5 hours, 30m: about 3 days, 1h: about 6 days).

  afternoon  forecast time 12:30, target = day close. Train rows: every new bar end from
             10:30 to 12:30.
  morning    forecast time = yesterday's close (sent before 09:30), target = next morning
             close. Train rows: every new bar end from 14:30 to the close of the day before;
             days whose target day is XD are left out of training.

The CNN forecasts the move in bps; the answer is the whole number of price steps nearest
that move (a tie goes toward the base), the same rule as the live ML method.

    python -m advanc.cnn.task1_session.intervals [--fast]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from advanc.cnn.task1_session.run import candle_image, train_predict
from advanc.ml.task1_price.evaluation.metrics import rmse
from advanc.ml.task1_price.evaluation.report import md_table
from advanc.ml.task1_session.config import INTERVALS, ROUNDS, TICKER, TZ
from advanc.ml.task1_session.data.daily import daily_table, load_bars
from advanc.ml.task1_session.data.dataset import load_dividends
from advanc.ml.task1_session.evaluation.extra import diebold_mariano, exact_hit_rate, tick_size
from advanc.ml.task1_session.ticks import nearest_steps

OUT = __import__("pathlib").Path(__file__).resolve().parent / "results" / "intervals"
N_BARS = 30
N_VAL, N_TEST = 20, 20
GRID = {"afternoon": ("10:30", "12:30"), "morning": ("14:30", "17:00")}


def _grid(lo: str, hi: str):
    t = pd.Timestamp("2000-01-01 " + lo)
    out = []
    while t <= pd.Timestamp("2000-01-01 " + hi):
        out.append(t.strftime("%H:%M"))
        t += pd.Timedelta(minutes=5)
    return out


def build_samples(bars: pd.DataFrame, day: pd.DataFrame, divs: pd.Series, round_name: str,
                  n_bars: int = N_BARS) -> pd.DataFrame:
    """Rows (date = day whose price is forecast, t, last bar end, base, y_price, img)."""
    days = list(day.index)
    nxt = {d: days[i + 1] for i, d in enumerate(days[:-1])}
    ends = bars["end"].values
    rows = []
    for d in days:
        if round_name == "afternoon":
            target, feat_day, y = d, d, day.loc[d, "close"]
        else:
            if d not in nxt:
                continue
            target, feat_day, y = nxt[d], d, day.loc[nxt[d], "m_close"]
        seen = set()
        for hm in _grid(*GRID[round_name]):
            t = (pd.Timestamp(feat_day) + pd.Timedelta(hm + ":00")).tz_localize(TZ)
            pos = np.searchsorted(ends, t.to_datetime64(), side="right")
            if pos == 0:
                continue
            last_end = ends[pos - 1]
            if pd.Timestamp(last_end).tz_localize("UTC").tz_convert(TZ).date() != feat_day.date() or last_end in seen:
                continue
            seen.add(last_end)
            win = bars.iloc[max(0, pos - n_bars):pos]
            rows.append({"date": target, "feat_day": feat_day, "t": hm, "price_t": float(win["close"].iloc[-1]),
                         "y_price": float(y), "img": candle_image(win, n_bars)})
    s = pd.DataFrame(rows)
    xd = divs.reindex(s["date"]).fillna(0.0).values if round_name == "morning" else 0.0
    s["xd"] = xd
    s["y_bps"] = (s["y_price"] / (s["price_t"] - s["xd"]) - 1) * 1e4
    return s


def close_morning_at_1230(bars: pd.DataFrame) -> pd.DataFrame:
    """A bar that starts in the morning session ends by 12:30, when the session closes. The
    1h bar from 12:00 would otherwise end at 13:00 and be missing at the 12:30 forecast."""
    b = bars.copy()
    start = b.index.to_series()
    noon = start.dt.normalize() + pd.Timedelta("12:30:00")
    morning = start < noon
    late = morning & (b["end"] > noon)
    b.loc[late, "end"] = noon[late]
    return b


def official_base(last: pd.DataFrame, day: pd.DataFrame, round_name: str) -> pd.DataFrame:
    """Eval rows use the same base as ML naive: the morning close (afternoon) or the official
    close of the day before (morning). The last bar's close can differ from the ATC close."""
    out = last.copy()
    col = "m_close" if round_name == "afternoon" else "close"
    out["price_t"] = day.loc[pd.DatetimeIndex(out["feat_day"]), col].values
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fast", action="store_true", help="1 seed, 5 epochs")
    ap.add_argument("--intervals", nargs="+", default=list(INTERVALS))
    ap.add_argument("--only", nargs="+", default=None, metavar="ROUND:INTERVAL",
                    help="rerun only these and keep the other rows of the result files")
    args = ap.parse_args(argv)
    torch.set_num_threads(4)
    seeds, epochs = ((0,), 5) if args.fast else ((0, 1, 2), 40)
    OUT.mkdir(parents=True, exist_ok=True)
    day = daily_table(load_bars(TICKER, "1h"))
    divs = load_dividends()
    rows, preds = [], []
    for r in ROUNDS:
        # val/test days: the last 40 target days of the 1h table (same as the ML "short" study)
        targets = list(day.index[1:]) if r == "morning" else list(day.index)
        ev_days = targets[-(N_VAL + N_TEST):]
        val_days, test_days = ev_days[:N_VAL], ev_days[N_VAL:]
        for iv in args.intervals:
            if args.only and f"{r}:{iv}" not in args.only:
                continue
            bars = close_morning_at_1230(load_bars(TICKER, iv))
            s = build_samples(bars, day, divs, r)
            last = official_base(s.sort_values("t").groupby("date").tail(1), day, r).set_index("date")
            if not set(ev_days) <= set(last.index):
                print(f"{r} {iv}: missing eval days, skipped")
                continue
            tr = s[(s["date"] < val_days[0]) & (s["xd"] == 0)].reset_index(drop=True)
            va = last.loc[val_days].reset_index()
            te = last.loc[test_days].reset_index()
            pv, pt = [], []
            for seed in seeds:
                a, b, _ = train_predict(tr, va, te, seed, epochs, log=lambda *x: None)
                pv.append(a)
                pt.append(b)
            res = {}
            for part, frame, p in (("val", va, np.mean(pv, axis=0)), ("test", te, np.mean(pt, axis=0))):
                base = frame["price_t"].values - frame["xd"].values
                tick = np.array([tick_size(x) for x in base])
                pred = base + tick * nearest_steps(base * p / 1e4 / tick)
                res[part] = (frame["y_price"].values, base, pred)
                preds.append(pd.DataFrame({"study": "short", "round": r, "interval": iv, "method": "CNN",
                                           "date": frame["date"], "split": part, "y_price": frame["y_price"],
                                           "naive": base, "pred": pred}))
            yv, nv, pv_ = res["val"]
            yt, nt, pt_ = res["test"]
            row = {"study": "short", "round": r, "interval": iv, "method": "CNN", "model": "SmallCNN",
                   "train_days_at_val": int(tr["date"].nunique()), "train_images": len(tr),
                   "val_rmse": rmse(yv, pv_), "val_naive": rmse(yv, nv), "test_rmse": rmse(yt, pt_),
                   "test_naive": rmse(yt, nt), "dm_p": diebold_mariano(yt, pt_, nt)["p_value"],
                   "test_exact": exact_hit_rate(yt, pt_), "test_days_not_naive": int((pt_ != nt).sum())}
            row["val_vs_naive"] = row["val_rmse"] / row["val_naive"]
            row["test_vs_naive"] = row["test_rmse"] / row["test_naive"]
            rows.append(row)
            print(f"{r} {iv}: train {row['train_days_at_val']} days / {len(tr)} images, "
                  f"val {row['val_vs_naive']:.3f} test {row['test_vs_naive']:.3f}", flush=True)
    df, pred = pd.DataFrame(rows), pd.concat(preds)
    if args.only and (OUT / "cnn_intervals.csv").exists():
        keep = lambda old: old[~(old["round"] + ":" + old["interval"]).isin(args.only)]  # noqa: E731
        order = {iv: i for i, iv in enumerate(INTERVALS)}
        df = pd.concat([keep(pd.read_csv(OUT / "cnn_intervals.csv")), df], ignore_index=True)
        df = df.sort_values(["round", "interval"], key=lambda c: c.map(order) if c.name == "interval" else c,
                            ascending=[False, True]).reset_index(drop=True)
        pred = pd.concat([keep(pd.read_csv(OUT / "cnn_predictions.csv", parse_dates=["date"])), pred])
    df.to_csv(OUT / "cnn_intervals.csv", index=False)
    pred.to_csv(OUT / "cnn_predictions.csv", index=False)
    cols = ["interval", "train_days_at_val", "train_images", "val_vs_naive", "test_vs_naive", "test_rmse",
            "test_naive", "dm_p", "test_exact", "test_days_not_naive"]
    lines = [f"# {TICKER} CNN by bar interval{' (--fast)' if args.fast else ''}", ""]
    for r in ROUNDS:
        lines += [f"## {r} round", "", md_table(df[df["round"] == r][cols]), ""]
    (OUT / "CNN_INTERVALS.md").write_text("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
