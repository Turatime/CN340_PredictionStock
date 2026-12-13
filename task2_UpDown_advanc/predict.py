"""Answer up / not up for one session and log it.

    python -m task2_UpDown_<stock>.predict --session morning      # sent before 09:30
    python -m task2_UpDown_<stock>.predict --session afternoon    # after 12:46, sent before 13:00

Fetches the newest bars (free feed, 15 minutes late) unless --no-fetch, trains both models on
every earlier day (exactly as evaluate.py does), saves the one that is sent in model/ and writes
results/live/<date>_<session>.json. The answer is the model named in config.SEND;
the other one is only logged next to it.
Only bars known before the deadline are read, whatever the data file contains.
"""
import argparse
import json
import subprocess
import sys
import time
import warnings

import pandas as pd

from . import train as T
from .cnn import model as CNN
from .config import LIVE_DIR, MODEL_NAME, REPO_ROOT, SEND, SESSIONS, TICKER, TZ
from .dataset import AFTERNOON, MORNING, known_at, live_table, load_bars
from .ml import model as ML

GIVE_UP = {"morning": "09:27", "afternoon": "12:57"}
DEADLINE = {"morning": "09:30", "afternoon": "13:00"}


def fetch():
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "fetch_intraday.py"), "--tickers", TICKER,
                        "--intervals", "5m", "--drop-forming", "15"])
    if r.returncode != 0:
        print("fetch failed; using the bars already on disk")


def ready(bars, date, session):
    """"" when the bars the session needs are there, otherwise what is missing."""
    known = known_at(bars, date, session)
    past = known[known.date < date]
    if past.empty:
        return f"no bars before {date}"
    prev = past.date.max()
    if AFTERNOON[1] not in set(past[past.date == prev].hm):
        return f"the closing bar of {prev} is not in the data yet"
    if session == "afternoon" and MORNING[1] not in set(known[known.date == date].hm):
        return f"the 12:25 bar of {date} is not in the data yet"
    return ""


def forecast(bars, date, session):
    d = live_table(bars, date, session)
    n = len(d["dates"]) - 1              # the last row is the session to answer
    models = T.fit_both(d, n)
    p = {"ml": float(ML.prob_up(models["ml"], d["X"][n:])[0]), "cnn": float(CNN.prob_up(models["cnn"], d["seq"][n:])[0])}
    out = {"ticker": TICKER, "date": str(date), "session": session, "n_train": n, "train_from": str(d["dates"][0]),
           "train_to": str(d["dates"][n - 1]), "train_share_up": float(d["y"][:n].mean()),
           "features": dict(zip(d["feature_names"], map(float, d["X"][n]))),
           "models": {MODEL_NAME[k]: {"prob_up": v, "pred_up": int(v > 0.5)} for k, v in p.items()},
           "submit": MODEL_NAME[SEND[session]]}
    seen = T.read_info()["sessions"].get(session, {}).get("trained_through", "")
    if out["train_to"] >= seen:          # a replay of an old day must not replace a newer model
        T.save(session, models[SEND[session]], d, n)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", choices=SESSIONS, required=True)
    ap.add_argument("--date", default=None, help="default today in Bangkok")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the answer, do not log it")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    now = lambda: pd.Timestamp.now(tz=TZ)  # noqa: E731
    date = pd.Timestamp(a.date).date() if a.date else now().date()
    if date.weekday() >= 5:
        raise SystemExit(f"{date} is a weekend")
    while True:
        if not a.no_fetch:
            fetch()
        bars = load_bars()
        missing = ready(bars, date, a.session)
        if not missing:
            break
        if a.no_fetch or date != now().date() or now() >= pd.Timestamp(f"{date} {GIVE_UP[a.session]}", tz=TZ):
            raise SystemExit(f"{TICKER} {a.session} {date}: {missing}")
        print(f"waiting: {missing}")
        time.sleep(60)
    out = forecast(bars, date, a.session)
    made = now()
    out["created_utc"] = made.tz_convert("UTC").isoformat(timespec="seconds")
    late = made > pd.Timestamp(f"{date} {DEADLINE[a.session]}", tz=TZ)
    m = out["models"]
    print(f"{TICKER} {a.session} {date}: {'UP' if m[out['submit']]['pred_up'] else 'NOT UP'} from {out['submit']} ("
          + ", ".join(f"P(up) {k} {v['prob_up']:.2f}" for k, v in m.items()) + ")" + (" [after the deadline]" if late else ""))
    if not a.dry_run:
        LIVE_DIR.mkdir(parents=True, exist_ok=True)
        (LIVE_DIR / f"{date}_{a.session}.json").write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
