"""Forecast the price of one round with the saved models and log it.

    python -m task1_price_<stock>.predict --round morning      # 09:16-09:30, sent before 09:30
    python -m task1_price_<stock>.predict --round afternoon    # 12:46-13:00, sent before 13:00

Fetches the newest bars (free feed, 15 minutes late) unless --no-fetch, asks the model named in config.SEND
and appends a row to results/live/predictions.csv. A model that has not seen the last 5 trading
days is retrained first. If the model cannot answer (missing bars) the run fails and logs nothing:
the base price (naive) is never sent in its place.

The morning base is yesterday's close minus the dividend on an XD day: data/dividends.csv must
list the XD day before that morning.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import warnings

import joblib
import pandas as pd

from . import train as T
from .config import AFTERNOON_CUTOFF, LOG, ML_MODEL, REFIT_DAYS, REPO_ROOT, ROUNDS, SEND, SYMBOLS, TICKER, TZ
from .ml import engine as E
from .ml.data import load_bars, tick_size
from .ml.rows import build_rows, load_sources

FEED_DELAY_MIN = 15
WINDOW = {"morning": ("09:16", "09:27"), "afternoon": ("12:46", "12:57")}   # first bars ready, last moment to wait
LAST_BAR = {"morning": "16:35", "afternoon": "12:25"}                       # 5m bar each round cannot do without



def fetch(symbols) -> list:
    """Download the newest bars; returns the symbols that failed."""
    script = str(REPO_ROOT / "scripts" / "fetch_intraday.py")
    return [s for s in symbols if subprocess.run([sys.executable, script, "--tickers", s, "--intervals", *SYMBOLS[s],
                                                  "--drop-forming", str(FEED_DELAY_MIN)]).returncode != 0]


def ready(round_name: str, target: pd.Timestamp, asof: pd.Timestamp) -> str:
    """"" when the stock's bars are there, otherwise what is missing."""
    b = load_bars(TICKER, "5m")
    b = b[b.index < asof]
    day = b.index.normalize().tz_localize(None)
    if round_name == "morning":
        past = day[day < target]
        if len(past) == 0:
            return f"no bars before {target.date()}"
        need = past[-1]
    else:
        need = target
    if LAST_BAR[round_name] not in set(b.index[day == need].strftime("%H:%M")):
        return f"the {LAST_BAR[round_name]} bar of {need.date()} is not in the data yet"
    return ""


def is_stale(trained_through: str, target: pd.Timestamp) -> bool:
    """REFIT_DAYS or more finished trading days are newer than the model (or the model has seen the target)."""
    last = pd.Timestamp(trained_through)
    days = load_bars(TICKER, "1h").index.normalize().tz_localize(None).unique()
    return last >= target or ((days > last) & (days < target)).sum() >= REFIT_DAYS


def get_ml(round_name: str, target: pd.Timestamp) -> dict:
    path = T.ml_path(round_name)
    if path.exists():
        got = joblib.load(path)
        if not is_stale(got["trained_through"], target):
            return got
    newest = not path.exists() or pd.Timestamp(got["trained_through"]) < target
    got = T.train_ml(target, ML_MODEL[round_name])
    if newest:                      # a replay of an old day must not replace a newer model
        T.save("ml", round_name, got)
    return got


def get_cnn(round_name: str, target: pd.Timestamp) -> list:
    from .cnn import network as N
    path = T.cnn_path(round_name)
    seen = T.read_info().get("rounds", {}).get(round_name, {}).get("trained_through")
    if path.exists() and seen and not is_stale(seen, target):
        return N.load(path)[0]
    got = T.train_cnn(target, round_name)
    if not path.exists() or not seen or pd.Timestamp(seen) < target:
        T.save("cnn", round_name, got)
    return got["nets"]


def live_row(round_name: str, target: pd.Timestamp, asof: pd.Timestamp) -> pd.DataFrame:
    """The row of `target` built only from bars that had started before `asof`."""
    if round_name == "afternoon" and asof < (target + pd.Timedelta(AFTERNOON_CUTOFF + ":00")).tz_localize(TZ):
        raise SystemExit(f"the afternoon round needs the morning close: run after {AFTERNOON_CUTOFF}")
    rows = build_rows(round_name, load_sources(round_name).cut(asof), target)
    row = rows.iloc[[-1]]
    if row["date"].iloc[0] != target or (round_name == "morning" and row["feature_date"].iloc[0] >= target):
        raise SystemExit(f"no {round_name} row for {target.date()} in the data at {asof} (holiday or missing bars?)")
    return row


def ml_move(round_name: str, row: pd.DataFrame, target: pd.Timestamp) -> float:
    m = get_ml(round_name, target)
    x = E.to_stacked(row, round_name, m["columns"])
    if x.isna().any(axis=None):
        raise ValueError(f"missing features: {list(x.columns[x.isna().iloc[0]])}")
    return float(m["model"].predict(x.values)[0]) * m["params"]["lam"]


def cnn_move(round_name: str, target: pd.Timestamp, asof: pd.Timestamp) -> float:
    from .cnn import images as I
    from .cnn import network as N
    bars = load_bars(TICKER, "5m")
    img = I.forecast_image(round_name, bars[bars["end"] <= asof], target, asof)
    if img is None:
        raise ValueError("the picture is not complete")
    return float(N.predict(get_cnn(round_name, target), img[None])[0])


def forecast(round_name: str, target: pd.Timestamp, asof: pd.Timestamp, stale: list | None = None) -> dict:
    row = live_row(round_name, target, asof)
    base = float(row["close"].iloc[0])
    kind = SEND[round_name]
    try:
        if kind == "ml" and stale:
            raise ValueError(f"not fetched: {', '.join(stale)}")
        move = ml_move(round_name, row, target) if kind == "ml" else cnn_move(round_name, target, asof)
    except ValueError as e:
        raise SystemExit(f"{TICKER} {round_name} {target.date()}: the model could not answer, nothing sent ({e})")
    price = float(E.price(base, move, 1.0).item())
    return {"made_at": asof.isoformat(), "round": round_name, "target_date": str(target.date()), "base": base,
            "steps": int(round((price - base) / tick_size(base))), "price": price,
            "method": ML_MODEL[round_name] if kind == "ml" else "CNN",
            "tuned": json.dumps({"move_bps": round(move, 2)}), "note": ""}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--round", required=True, choices=list(ROUNDS))
    ap.add_argument("--target", default=None, help="day to forecast, default the date of --asof")
    ap.add_argument("--asof", default=None, help="ISO time in Bangkok: use only bars known then (a replay); default now")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the forecast, do not log it")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    now = lambda: pd.Timestamp.now(tz=TZ)  # noqa: E731
    asof = pd.Timestamp(a.asof).tz_localize(TZ) if a.asof else now()
    target = pd.Timestamp(a.target) if a.target else asof.normalize().tz_localize(None)
    if target.dayofweek >= 5:
        raise SystemExit(f"{target.date()} is a weekend")
    stale, replay = [], bool(a.asof)
    if not a.asof and not a.no_fetch:
        start, deadline = (target.tz_localize(TZ) + pd.Timedelta(t + ":00") for t in WINDOW[a.round])
        if now() < start and target.date() == now().date():
            if not fetch(list(SYMBOLS)):     # retrain old models now, not in the minutes before the deadline
                (get_ml if SEND[a.round] == "ml" else get_cnn)(a.round, target)
            print(f"waiting until {start:%H:%M} for the last bar (the feed is {FEED_DELAY_MIN} minutes late)")
            time.sleep(max(0.0, (start - now()).total_seconds()))
        todo = list(SYMBOLS)
        while True:
            stale = fetch(todo)
            missing = ready(a.round, target, now())
            if (not missing and not stale) or now() >= deadline or now() < start:
                break
            print(f"not ready ({missing or 'fetch failed: ' + ', '.join(stale)}); trying again in 30 s")
            todo = sorted(set(stale) | {TICKER})
            time.sleep(30)
        asof = now()
        if asof >= deadline:        # started too late: use only what was known in time and mark it
            asof, replay = start, True
    missing = ready(a.round, target, asof)
    if missing:
        raise SystemExit(f"{TICKER} {a.round} {target.date()}: {missing}")
    out = forecast(a.round, target, asof, stale)
    if replay:
        tag = f"replay: run after the deadline on data cut at {asof:%Y-%m-%d %H:%M}; not sent"
        out["note"] = f"{tag}; {out['note']}" if out["note"] else tag
    print(f"{TICKER} {a.round} {out['target_date']}: {out['price']:.2f} from {out['method']} "
          f"(base {out['base']:.2f})" + (f" [{out['note']}]" if out["note"] else ""))
    if not a.dry_run:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([out]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
