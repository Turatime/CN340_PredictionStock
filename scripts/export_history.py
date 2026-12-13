"""web/data/history.json: every forecast logged so far with the real result, for the web page.

    python scripts/export_history.py          # predict_all.py does this after every forecast

Task 1  task1_price_<stock>/results/live/predictions.csv (the last row of each date and round wins)
Task 2  task2_UpDown_<stock>/results/{blind_test,live}/<date>_<session>.json
Real prices come from data/<TICKER>_5m.csv, only once the session's last bar is there.
9-13 Nov 2026 comes from web/data/blind.json, the answers that were sent in the blind test, so both
pages show the same numbers. `late` = made after the deadline, `closed` = no trading that day.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web" / "data"
TICKERS = ("ADVANC", "KBANK")
TZ = "Asia/Bangkok"
FIRST_LAST = {"morning": ("09:55", "12:25"), "afternoon": ("13:55", "16:35")}   # 5m bar start times
DEADLINE = {"morning": "09:30", "afternoon": "13:00"}
BLIND_TEST_SUBMIT = "always_not_up"          # logs before December 2026 do not name the model that was sent


def load_5m(ticker: str) -> pd.DataFrame:
    d = pd.read_csv(REPO / "data" / f"{ticker}_5m.csv")
    t = pd.to_datetime(d["datetime"], utc=True).dt.tz_convert(TZ)
    return d.assign(day=t.dt.strftime("%Y-%m-%d"), hm=t.dt.strftime("%H:%M")).set_index(["day", "hm"])


def bar(bars: pd.DataFrame, day: str, hm: str, col: str):
    return float(bars.loc[(day, hm), col]) if (day, hm) in bars.index else None


def price_log(ticker: str, bars: pd.DataFrame) -> dict:
    """{(date, round): forecast}"""
    path = REPO / f"task1_price_{ticker.lower()}" / "results" / "live" / "predictions.csv"
    if not path.exists():
        return {}
    log = pd.read_csv(path).sort_values("made_at").drop_duplicates(["target_date", "round"], keep="last")
    return {(r.target_date, r.round): {"pred": float(r.price), "actual": bar(bars, r.target_date, FIRST_LAST[r.round][1], "close"),
                                       "late": "replay" in str(r.note)} for r in log.itertuples()}


def direction_log(ticker: str, bars: pd.DataFrame) -> dict:
    """{(date, session): answer}; the blind test keeps the answer that was sent then."""
    res, out = REPO / f"task2_UpDown_{ticker.lower()}" / "results", {}
    for f in sorted(res.glob("blind_test/*.json")) + sorted(res.glob("live/*.json")):
        j = json.loads(f.read_text())
        day, session = j["date"], j["session"]
        first, last = FIRST_LAST[session]
        o, c = bar(bars, day, first, "open"), bar(bars, day, last, "close")
        late = pd.Timestamp(j["created_utc"]).tz_convert(TZ) > pd.Timestamp(f"{day} {DEADLINE[session]}", tz=TZ)
        out[(day, session)] = {"pred": bool(j["models"][j.get("submit", BLIND_TEST_SUBMIT)]["pred_up"]),
                               "actual": None if o is None or c is None else c > o, "late": bool(late)}
    return out


def rows() -> list:
    out, days = {}, {}
    for t in TICKERS:
        bars = load_5m(t)
        days[t] = set(bars.index.get_level_values("day"))
        for task, read in (("price", price_log), ("direction", direction_log)):
            out.update({(task, t, *k): v for k, v in read(t, bars).items()})
    for b in json.loads((WEB / "blind.json").read_text()):
        out[(b["task"], b["ticker"], b["date"], b["round"])] = {"pred": b["pred"], "actual": b["actual"], "late": False}
    for (_, t, day, _), v in out.items():
        if v["actual"] is None and day not in days[t] and max(days[t]) > day:
            v["closed"] = True
    return [dict(zip(("task", "ticker", "date", "round"), k), **v) for k, v in sorted(out.items())]


def write() -> int:
    data = rows()
    (WEB / "history.json").write_text("[\n" + ",\n".join(json.dumps(r) for r in data) + "\n]\n")
    return len(data)


if __name__ == "__main__":
    print(f"{write()} forecasts")
