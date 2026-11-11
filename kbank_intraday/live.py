"""One Task 2 session on live data: refresh the 5-minute bars, wait until the bars the session
needs are there, then run predict.py and save its log (results/blind_test/<ticker>_<date>_<session>.json).

    python live.py --session morning                 # today (Bangkok), ticker KBANK
    python live.py --session afternoon --date 2026-11-09 --ticker KBANK

Used by .github/workflows/task2_live.yml. The data file is the one the evaluation used
(data/<ticker>_5m.csv); only bars newer than its last bar are appended, so the training
history keeps the same start as in the evaluation.

Needs (the feed is 15 minutes late):
    morning    the closing bar (16:35) of the previous trading day; send before 09:30
    afternoon  the 12:25 bar of the target day (ends 12:30, shows up about 12:45); send before 13:00
If the bars are still missing at the give-up time the script exits non-zero (no answer is invented).
"""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TZ = "Asia/Bangkok"
FEED_DELAY_MIN = 15
GIVE_UP = {"morning": "09:27", "afternoon": "12:57"}   # Bangkok time
LAST_MORNING_START = 12 * 60 + 25
CLOSE_START = 16 * 60 + 35


def now_bkk() -> pd.Timestamp:
    return pd.Timestamp.now(tz=TZ)


def refresh(ticker: str, path: Path) -> None:
    """Fetch the latest 5m bars and append the ones newer than the file's last bar."""
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "fetch_intraday.py"), "--tickers", ticker,
                            "--intervals", "5m", "--data-dir", tmp, "--drop-forming", str(FEED_DELAY_MIN)])
        new_path = Path(tmp) / f"{ticker}_5m.csv"
        if r.returncode != 0 or not new_path.exists():
            print(f"fetch failed for {ticker} (exit {r.returncode}); keeping the file as it is")
            return
        old = pd.read_csv(path)
        new = pd.read_csv(new_path)
        last = pd.to_datetime(old["datetime"], utc=True).max()
        add = new[pd.to_datetime(new["datetime"], utc=True) > last]
        if add.empty:
            print("no newer bars")
            return
        pd.concat([old, add[old.columns]], ignore_index=True).to_csv(path, index=False)
        print(f"appended {len(add)} bars ({add['datetime'].iloc[0]} .. {add['datetime'].iloc[-1]})")


def ready(path: Path, date, session: str) -> tuple[bool, str]:
    d = pd.read_csv(path)
    t = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert(TZ)
    day, hm = t.dt.date, t.dt.hour * 60 + t.dt.minute
    if session == "afternoon":
        ok = ((day == date) & (hm == LAST_MORNING_START)).any()
        return bool(ok), f"the 12:25 bar of {date} is not in the data yet"
    earlier = day[day < date]
    if earlier.empty:
        return False, f"no data before {date}"
    prev = earlier.max()
    ok = ((day == prev) & (hm == CLOSE_START)).any()
    return bool(ok), f"the closing bar of {prev} is not in the data yet"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="KBANK")
    ap.add_argument("--session", choices=["morning", "afternoon"], required=True)
    ap.add_argument("--date", default=None, help="target date, default today in Bangkok")
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args()
    date = pd.to_datetime(a.date).date() if a.date else now_bkk().date()
    path = HERE / "data" / f"{a.ticker}_5m.csv"
    deadline = pd.Timestamp(f"{date} {GIVE_UP[a.session]}", tz=TZ)

    while True:
        if not a.no_fetch:
            refresh(a.ticker, path)
        ok, why = ready(path, date, a.session)
        if ok:
            break
        if date != now_bkk().date() or now_bkk() >= deadline:
            print(f"::error::Task 2 {a.ticker} {a.session} {date}: {why} and it is not going to arrive in time")
            return 1
        print(f"waiting: {why}")
        time.sleep(60)

    r = subprocess.run([sys.executable, str(HERE / "predict.py"), a.ticker, "--date", str(date),
                        "--session", a.session, "--data", str(path)], cwd=HERE)
    late = date == now_bkk().date() and now_bkk() >= pd.Timestamp(
        f"{date} {'09:30' if a.session == 'morning' else '13:00'}", tz=TZ)
    if late:
        print(f"::error::Task 2 {a.ticker} {a.session} {date} finished after the deadline")
    return r.returncode or (1 if late else 0)


if __name__ == "__main__":
    sys.exit(main())
