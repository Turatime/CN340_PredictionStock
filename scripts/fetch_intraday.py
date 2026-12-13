"""Download intraday SET bars from TradingView and merge them into data/<TICKER>_<interval>.csv.

TradingView only serves about 5,000 bars per interval (1m reaches back ~1 month), so this
script has to run every trading day or older bars are lost. New bars are merged into the
existing file; a bar that already exists is replaced by the newly downloaded one.

    python scripts/fetch_intraday.py                      # ADVANC + KBANK, 1m + 5m
    python scripts/fetch_intraday.py --tickers ADVANC --intervals 5m
    python scripts/fetch_intraday.py --tickers SET:SET50 TVC:NI225 --intervals 1h   # other exchanges

A ticker without an exchange prefix is a SET stock. The file name is the part after
the colon without "!" (CME_MINI:ES1! -> data/ES1_1h.csv).

--drop-forming MIN keeps only bars that had ended MIN minutes before now (the free feed is
15 minutes late), so a bar still forming is never written; a forming bar written by an
earlier run is removed too. SET and TFEX morning bars end at 12:30, when the session closes.

The endpoint is TradingView's public chart websocket (not an official API) and can be
slow or blocked; the script exits with code 1 and leaves the CSV untouched if it gets
fewer than --min-bars bars.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import ssl
import string
import sys
import time
from pathlib import Path

import certifi
import pandas as pd
import websockets
import websockets.exceptions

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data"
TZ = "Asia/Bangkok"
TV_INTERVAL = {"1m": "1", "5m": "5", "15m": "15", "30m": "30", "1h": "60"}
URL = "wss://data.tradingview.com/socket.io/websocket"
HEADERS = {"Origin": "https://www.tradingview.com"}
COLUMNS = ["open", "high", "low", "close", "volume"]


def _frame(msg: str) -> str:
    return f"~m~{len(msg)}~m~{msg}"


def _send(func: str, params: list) -> str:
    return _frame(json.dumps({"m": func, "p": params}, separators=(",", ":")))


def _split(raw: str) -> list:
    return [p for p in re.split(r"~m~\d+~m~", raw) if p]


def _rand(prefix: str) -> str:
    return prefix + "".join(random.choices(string.ascii_lowercase, k=12))


async def _fetch(symbol: str, interval: str, max_bars: int, timeout: float) -> list:
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    cs = _rand("cs_")
    bars = {}
    async with websockets.connect(URL, extra_headers=HEADERS, ssl=ssl_ctx, max_size=2 ** 24) as ws:
        await ws.send(_send("set_auth_token", ["unauthorized_user_token"]))
        await ws.send(_send("chart_create_session", [cs, ""]))
        sym = json.dumps({"symbol": symbol, "adjustment": "splits", "session": "regular"})
        await ws.send(_send("resolve_symbol", [cs, "sds_sym_1", "=" + sym]))
        await ws.send(_send("create_series", [cs, "sds_1", "s1", "sds_sym_1", interval, 5000, ""]))
        last_count = -1
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
            except asyncio.TimeoutError:
                break
            for part in _split(raw):
                if part.startswith("~h~"):
                    await ws.send(_frame(part))  # heartbeat echo
                    continue
                try:
                    msg = json.loads(part)
                except json.JSONDecodeError:
                    continue
                m = msg.get("m")
                if m in ("timescale_update", "du"):
                    series = msg["p"][1].get("sds_1", {}).get("s", [])
                    for bar in series:
                        v = bar["v"]
                        bars[int(v[0])] = v[1:6] + ([0.0] if len(v) < 6 else [])
                elif m == "series_completed":
                    if len(bars) == last_count or len(bars) >= max_bars:
                        return [[ts] + v[:5] for ts, v in sorted(bars.items())]
                    last_count = len(bars)
                    await ws.send(_send("request_more_data", [cs, "sds_1", 5000]))
                elif m in ("critical_error", "symbol_error", "series_error"):
                    raise RuntimeError(f"TradingView error for {symbol}: {msg}")
    return [[ts] + v[:5] for ts, v in sorted(bars.items())]


def fetch_bars(symbol: str, interval: str = "1m", max_bars: int = 20000, timeout: float = 20.0,
               attempts: int = 3, total: float = 180.0) -> pd.DataFrame:
    """`timeout` = longest silence, `total` = longest one attempt may take (heartbeats alone are not silence)."""
    for i in range(attempts):
        try:
            rows = asyncio.run(asyncio.wait_for(_fetch(symbol, TV_INTERVAL[interval], max_bars, timeout), total))
            break
        except (OSError, asyncio.TimeoutError, websockets.exceptions.WebSocketException) as e:
            if i == attempts - 1:
                raise RuntimeError(f"{symbol} {interval}: {type(e).__name__} after {attempts} attempts") from e
            time.sleep(10 * (i + 1))
    df = pd.DataFrame(rows, columns=["ts"] + COLUMNS)
    df["datetime"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(TZ)
    return df.drop(columns="ts").set_index("datetime").sort_index().astype(float)


INTERVAL_MIN = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}


def complete_only(df: pd.DataFrame, interval: str, now: pd.Timestamp, delay_min: int, set_session: bool) -> pd.DataFrame:
    """Bars that had ended `delay_min` minutes before `now`."""
    start = df.index.to_series()
    end = start + pd.Timedelta(minutes=INTERVAL_MIN[interval])
    if set_session:
        noon = start.dt.normalize() + pd.Timedelta("12:30:00")
        end = end.where(~((start < noon) & (end > noon)), noon)
    return df[(end <= now - pd.Timedelta(minutes=delay_min)).values]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz=TZ, name="datetime"))
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_convert(TZ)
    return df.set_index("datetime")[COLUMNS].astype(float)


def merge_bars(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Union of both; when a timestamp is in both, keep the bar from `new`."""
    both = new if old.empty else pd.concat([old, new])
    both = both[~both.index.duplicated(keep="last")]
    return both.sort_index()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    out.index = out.index.strftime("%Y-%m-%dT%H:%M:%S%z").str.replace(r"(\+\d{2})(\d{2})$", r"\1:\2", regex=True)
    out.index.name = "datetime"
    out.to_csv(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tickers", nargs="+", default=["ADVANC", "KBANK"])
    ap.add_argument("--intervals", nargs="+", default=["1m", "5m"], choices=list(TV_INTERVAL))
    ap.add_argument("--min-bars", type=int, default=100)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--drop-forming", type=int, default=None, metavar="MIN",
                    help="keep only bars that had ended MIN minutes before now (feed delay)")
    args = ap.parse_args(argv)
    rc = 0
    for t in args.tickers:
        symbol = t if ":" in t else f"SET:{t}"
        name = symbol.split(":", 1)[1].replace("!", "")
        for iv in args.intervals:
            path = args.data_dir / f"{name}_{iv}.csv"
            new = None
            for attempt in range(3):  # TradingView sometimes answers with no bars; ask again
                try:
                    new = fetch_bars(symbol, iv)
                except Exception as e:  # network / protocol problems: keep the old file
                    print(f"{t} {iv}: fetch failed: {e}")
                    new = None
                    break
                if len(new) >= args.min_bars:
                    break
                if attempt < 2:
                    time.sleep(5)
            if new is None:
                rc = 1
                continue
            if len(new) < args.min_bars:
                print(f"{t} {iv}: only {len(new)} bars, file not written")
                rc = 1
                continue
            old = read_csv(path)
            merged = merge_bars(old, new)
            if args.drop_forming is not None:
                merged = complete_only(merged, iv, pd.Timestamp.now(tz=TZ), args.drop_forming,
                                       symbol.startswith(("SET:", "TFEX:")))
            write_csv(merged, path)
            print(f"{t} {iv}: fetched {len(new)} ({new.index.min()} .. {new.index.max()}), "
                  f"file {len(old)} -> {len(merged)} bars")
    return rc


if __name__ == "__main__":
    sys.exit(main())
