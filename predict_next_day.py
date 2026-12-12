"""Task 1 forecast for the NEXT trading day, made after the close, without world-market features.

Run after ~16:56 (the free feed is 15 minutes late and the closing auction bar starts at 16:35):

    python predict_next_day.py --fetch                  # target = next weekday after the last day in the data
    python predict_next_day.py --fetch --target 2026-11-17

ADVANC and KBANK, morning and afternoon (4 prices). Only features known at the last close are used
(no overnight S&P / Nikkei / Hang Seng / ES / USD-THB, no futures, nothing of the target day):

  morning    real forecast: base = last close, the task1_ml method (<= 5 features with |corr| <= 0.8,
             Ridge, lambda on inner CV, rounded to the SET tick)
  afternoon  ESTIMATE: the base (the 12:30 price) does not exist yet, so the predicted morning price is
             the base, plus the move a history-only Ridge predicts for the afternoon

Task 2 (up / not up) is printed too. Morning is a real Task 2 forecast: kbank_intraday/predict.py (Logistic, ANN, CNN,
always_not_up) on the 5-minute bars up to the last close. Afternoon is an ESTIMATE: the real Task 2 afternoon features
need the target day's morning bars, so the answer is UP only if the Task 1 afternoon estimate is above its base.

This is a demo. It never writes to any predictions.csv, and the frozen live predictor
(advanc/ml/task1_session/predict.py) is not touched. Results: task1_ml/results/next_day/<target>.csv
--fetch rewrites files in data/; put them back with:  git checkout -- data/
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from advanc.ml.task1_session.data.daily import daily_table, load_bars
from advanc.ml.task1_session.data.dataset import load_sources, morning_rows
from advanc.ml.task1_session.evaluation.extra import round_to_tick, tick_size
from advanc.ml.task1_session.features.build import HIST, history_features
from task1_ml import core
from task1_ml.features import RESEARCH_HIST, SECTOR, _stock_days, add_research, history_research

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "task1_ml" / "results" / "next_day"
CHOICE = ROOT / "task1_ml" / "results" / "walkforward" / "v3" / "choice.json"
# need the overnight world bars of the target day (not there yet) or the futures after the close
DROP_MORNING = ("spx_ovn", "nk_ovn", "es_ovn", "thb_ovn", "hsi_ovn", "fut_late")


def history_only_candidates(round_name: str) -> list:
    if round_name == "morning":
        return [c for c in core.candidates("morning") if c not in DROP_MORNING]
    return ["h_" + f for f in HIST] + ["dow"] + ["h_" + f for f in RESEARCH_HIST]


def next_trading_day(last_day: pd.Timestamp) -> pd.Timestamp:
    d = pd.Timestamp(last_day).normalize() + pd.Timedelta(days=1)
    while d.weekday() >= 5:
        d += pd.Timedelta(days=1)
    return d


def closing_bar_present(bars_5m: pd.DataFrame, day: pd.Timestamp) -> bool:
    """True when the 5-minute bar that starts at 16:35 (the closing auction) of `day` is in the data."""
    on_day = bars_5m[bars_5m.index.normalize().tz_localize(None) == pd.Timestamp(day).normalize()]
    return (not on_day.empty) and on_day.index[-1].strftime("%H:%M") >= "16:35"


def check_fresh(ticker: str, target: pd.Timestamp, allow_partial: bool) -> None:
    """Refuse a stale base: the last day in the data must be the weekday before `target`, closing bar included."""
    prev = pd.Timestamp(target).normalize() - pd.Timedelta(days=1)
    while prev.weekday() >= 5:
        prev -= pd.Timedelta(days=1)
    last = load_bars(ticker, "1h").index.max().normalize().tz_localize(None)
    if last >= target:
        raise SystemExit(f"data/{ticker}_1h.csv already has {last.date()}: pass --target for a later day")
    if last < prev and not allow_partial:
        raise SystemExit(f"data/{ticker}_1h.csv ends {last.date()} but {prev.date()} is needed: run with --fetch "
                         f"(or --allow-partial if {prev.date()} was a market holiday)")
    if not allow_partial and not closing_bar_present(load_bars(ticker, "5m"), prev):
        raise SystemExit(f"data/{ticker}_5m.csv has no closing bar (16:35) of {prev.date()} yet: run after ~16:56 "
                         f"with --fetch, or pass --allow-partial")


def fetch() -> None:
    script = str(ROOT / "scripts" / "fetch_intraday.py")
    for tickers, intervals in ((["ADVANC", "KBANK"], ["1h", "5m"]), (["SET:SET50", "SET:BANK", "SET:ICT"], ["1h"])):
        r = subprocess.run([sys.executable, script, "--tickers", *tickers, "--intervals", *intervals,
                            "--drop-forming", "15"])
        if r.returncode != 0:
            raise SystemExit(f"fetch failed for {tickers} (exit {r.returncode}); nothing forecast")


def window_of(ticker: str, round_name: str):
    return core.parse_window(json.loads(CHOICE.read_text())["windows"][ticker][round_name])


def build_rows(ticker: str, round_name: str, target: pd.Timestamp):
    """(training rows, live row). The live row has the features known at the last close and no y_price."""
    target = pd.Timestamp(target)
    if round_name == "morning":
        rows = morning_rows(load_sources("5m", ticker), next_date=target)
        rows = add_research(rows, ticker, "morning", "5m")
        rows["date"] = pd.to_datetime(rows["date"])
        rows = rows.replace([np.inf, -np.inf], np.nan).sort_values("date", kind="stable").reset_index(drop=True)
        live = rows.iloc[-1]
        if pd.Timestamp(live["date"]) != target:
            raise SystemExit(f"{ticker} morning: the live row is for {pd.Timestamp(live['date']).date()}, not {target.date()}")
        return rows.iloc[:-1], live
    train = core._rows(ticker, "afternoon")
    raw, adj = _stock_days(ticker)
    sec = daily_table(load_bars(SECTOR[ticker], "1h"))
    hist = history_features(adj).iloc[-1]
    res = history_research(adj, raw, sec).iloc[-1]
    live = pd.Series({**{"h_" + f: hist[f] for f in HIST}, **{"h_" + f: res[f] for f in RESEARCH_HIST},
                      "dow": float(target.dayofweek), "date": target, "close": np.nan})
    return train, live


def forecast_set(train: pd.DataFrame, live: pd.Series, cands: list, window, base: float) -> dict:
    """Price for one ticker and round: select <= 5 features, tune Ridge, pick lambda, fit, round to the tick."""
    def naive(note: str) -> dict:
        return {"price": float(base), "base": float(base), "steps": 0, "move": 0.0, "lam": 0.0, "feats": [], "note": note}

    cands = [c for c in cands if c in train.columns]
    train = train.dropna(subset=["y_price", "y_ret_bps"] + cands).reset_index(drop=True)
    target = pd.Timestamp(live["date"])
    hist = core.recent(train, target)
    feats = core.select_features(hist, cands, window, max_feats=5, corr_max=0.8)
    if not feats:
        return naive("no feature helped in cross-validation: naive")
    missing = [f for f in feats if pd.isna(live[f])]
    if missing:
        return naive(f"live feature missing {missing}: naive")
    params = {"Ridge": core.tune(hist, feats, "Ridge", window, grid=core.GRIDS["strong"])}
    y, close, mv = core.inner_moves(hist, feats, ["Ridge"], params, window)
    lam = core.pick_lambda(y, close, mv["Ridge"])
    days = np.unique(train["date"].values)
    past = days[days < np.datetime64(target)]
    w = window if (window is None or len(past) >= window) else None
    tr = train[train["date"].isin(core._train_days(days, np.datetime64(target), w))]
    x = np.asarray([[float(live[f]) for f in feats]])
    move = float(core.fit_moves(["Ridge"], params, tr[feats].values, tr, x, [base])["Ridge"][0]) * lam
    price = float(round_to_tick(np.array([base + move]))[0])
    return {"price": price, "base": float(base), "steps": int(round((price - base) / tick_size(float(base)))),
            "move": move, "lam": lam, "feats": feats, "note": ""}


T2_DIR = ROOT / "kbank_intraday"


def merge_new_bars(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """`old` plus the rows of `new` that are later than its last bar (same rule as kbank_intraday/live.py)."""
    last = pd.to_datetime(old["datetime"], utc=True).max()
    add = new[pd.to_datetime(new["datetime"], utc=True) > last]
    return pd.concat([old, add[old.columns]], ignore_index=True)


def afternoon_up(base: float, price: float) -> bool:
    """Task 2 estimate for the afternoon: up only if the estimated close is above its base (a tie is not up)."""
    return bool(price > base)


def task2_morning(ticker: str, target: pd.Timestamp) -> dict:
    """Real Task 2 morning forecast of `target`: the evaluation's data file (same history start) plus the newer bars of data/."""
    if str(T2_DIR) not in sys.path:
        sys.path.insert(0, str(T2_DIR))
    import predict as t2  # kbank_intraday/predict.py (needs torch for the CNN)

    merged = merge_new_bars(pd.read_csv(T2_DIR / "data" / f"{ticker}_5m.csv"), pd.read_csv(ROOT / "data" / f"{ticker}_5m.csv"))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{ticker}_5m.csv"
        merged.to_csv(path, index=False)
        out, _ = t2.live_predict(path, ticker, pd.Timestamp(target).date(), "morning", verbose=False)
    return out


def task2_rows(t1: pd.DataFrame, target: pd.Timestamp) -> pd.DataFrame:
    submit = json.loads((T2_DIR / "blind_config.json").read_text())["submit"]
    rows = []
    for t in core.TICKERS:
        m = task2_morning(t, target)
        for k, v in m["models"].items():
            rows.append({"target": str(target.date()), "ticker": t, "session": "morning", "label": "forecast", "model": k,
                         "p_up": v["prob_up"], "answer": "UP" if v["pred_up"] else "NOT UP", "submit": k == submit,
                         "n_train": m["n_train"]})
        pm = t1[(t1["ticker"] == t) & (t1["round"] == "afternoon")].iloc[0]
        up = afternoon_up(pm["base"], pm["price"])
        rows.append({"target": str(target.date()), "ticker": t, "session": "afternoon", "label": "estimate", "model": "task1-direction",
                     "p_up": np.nan, "answer": "UP" if up else "NOT UP", "submit": False, "n_train": np.nan})
    return pd.DataFrame(rows)


def answer_table(t1: pd.DataFrame, t2: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker and session: price and up / not up (morning: the submit model; afternoon: the estimate)."""
    rows = []
    for _, r in t1.iterrows():
        sess = "morning" if r["round"] == "morning" else "afternoon"
        a = t2[(t2["ticker"] == r["ticker"]) & (t2["session"] == sess)]
        a = a[a["submit"]] if sess == "morning" else a
        rows.append({"หุ้น": r["ticker"], "รอบ": "เช้า" if sess == "morning" else "บ่าย (ประมาณ)",
                     "ราคา": f"{r['price']:.2f}", "up/not up": a.iloc[0]["answer"]})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", default=None, help="forecast day, default: next weekday after the last day in the data")
    ap.add_argument("--fetch", action="store_true", help="pull fresh bars first (rewrites data/)")
    ap.add_argument("--verbose", action="store_true", help="print the full Task 1 and Task 2 tables, not just the answer")
    ap.add_argument("--allow-partial", action="store_true", help="skip the freshness and closing-bar checks")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    if args.fetch:
        fetch()
    last = load_bars("ADVANC", "1h").index.max().normalize().tz_localize(None)
    target = pd.Timestamp(args.target) if args.target else next_trading_day(last)
    for t in core.TICKERS:
        check_fresh(t, target, args.allow_partial)
    out = []
    for t in core.TICKERS:
        train, live = build_rows(t, "morning", target)
        am = forecast_set(train, live, history_only_candidates("morning"), window_of(t, "morning"), float(live["close"]))
        out.append({"ticker": t, "round": "morning", "label": "forecast", **am})
        train, live = build_rows(t, "afternoon", target)
        pm = forecast_set(train, live, history_only_candidates("afternoon"), window_of(t, "afternoon"), am["price"])
        out.append({"ticker": t, "round": "afternoon", "label": "estimate", **pm})
    df = pd.DataFrame(out)
    df["features"] = df["feats"].map(lambda f: ", ".join(f))
    df.insert(0, "target", str(target.date()))
    cols = ["target", "ticker", "round", "label", "base", "move", "price", "steps", "lam", "features", "note"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{target:%Y-%m-%d}.csv"
    df[cols].to_csv(path, index=False)
    t2 = task2_rows(df, target)
    p2 = OUT_DIR / f"{target:%Y-%m-%d}_task2.csv"
    t2.to_csv(p2, index=False)
    if args.verbose:
        print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(t2.drop(columns=["target"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(answer_table(df, t2).to_string(index=False))
    print(f"\n{target.date()} | บ่าย = ประมาณการ (ฐานคือราคาเช้าที่ทายไว้) | เช้า up/not up = โมเดลที่ตั้งใน blind_config.json | "
          f"ไม่ได้เขียน predictions.csv | เซฟ {path.relative_to(ROOT)}, {p2.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
