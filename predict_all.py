"""Forecast the next trading day with every saved model, log it and update the web page's table.

    python predict_all.py               # 09:16-09:30 for the morning, 12:46-13:00 for the afternoon
    python predict_all.py --no-fetch    # no internet: use the prices already in data/
    python predict_all.py --dry-run     # only print
    python predict_all.py --push        # also send the log to GitHub, which updates the public web page

Downloads the newest bars into data/ (free feed, 15 minutes late), asks the models in <task>/model/,
adds the answers to the same logs as the per-task predict.py and rewrites web/data/history.json, which
also fills in the real result of earlier forecasts. Nothing is retrained.

Run it as often as you like: the last answer before the deadline counts. An answer made after the
deadline uses only prices known before it, is marked late, and never replaces one made in time.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import unicodedata
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

import export_history  # noqa: E402
import fetch_intraday as feed  # noqa: E402

TZ = "Asia/Bangkok"
DATA = REPO / "data"
STOCKS = ("advanc", "kbank")
ROUNDS = ("morning", "afternoon")
DEADLINE = {"morning": "09:30", "afternoon": "13:00"}
AFTERNOON_READY = "12:46"                                   # the 12:25 bar, 15 minutes late
DAY_DONE = "16:55"                                         # after this the next trading day is forecast
LAST_BAR = {"morning": "16:35", "afternoon": "12:25"}      # 5m bar each round cannot do without
OLD_MODEL = 5                                              # trading days after which a model should be retrained

PUBLISH = ["data", "web/data/history.json", *(f"{t}_{s}/results/live" for t in ("task1_price", "task2_UpDown") for s in STOCKS)]

ROUND = {"morning": "เช้า", "afternoon": "บ่าย"}
DAYS = ("จันทร์", "อังคาร", "พุธ", "พฤหัสบดี", "ศุกร์", "เสาร์", "อาทิตย์")


def mod(name: str):
    return importlib.import_module(name)


def at(day: pd.Timestamp, hm: str) -> pd.Timestamp:
    return (day + pd.Timedelta(hm + ":00")).tz_localize(TZ)


def target_day(now: pd.Timestamp) -> pd.Timestamp:
    day = now.normalize().tz_localize(None)
    if day.dayofweek < 5 and now < at(day, DAY_DONE):
        return day
    day += pd.Timedelta(days=1)
    while day.dayofweek >= 5:
        day += pd.Timedelta(days=1)
    return day


def bars_5m(stock: str) -> pd.DataFrame:
    return feed.read_csv(DATA / f"{stock.upper()}_5m.csv")


# ---- prices ----

def refresh(now: pd.Timestamp) -> list:
    """Newest bars of every series into data/; returns the names that could not be downloaded."""
    jobs = {}
    for s in STOCKS:
        for symbol, intervals in mod(f"task1_price_{s}.config").SYMBOLS.items():
            full = symbol if ":" in symbol else f"SET:{symbol}"
            for iv in intervals:
                jobs[f"{full.split(':', 1)[1].replace('!', '')}_{iv}"] = (full, iv)

    def one(item):
        name, (symbol, iv) = item
        for _ in range(2):
            try:
                new = feed.fetch_bars(symbol, iv, max_bars=1, timeout=8, attempts=1, total=20)
            except Exception:  # noqa: BLE001  network or protocol: try once more, then report the name
                continue
            if len(new) >= 100:
                bars = feed.merge_bars(feed.read_csv(DATA / f"{name}.csv"), new)
                feed.write_csv(feed.complete_only(bars, iv, now, 15, symbol.startswith(("SET:", "TFEX:"))), DATA / f"{name}.csv")
                return None
        return name

    with ThreadPoolExecutor(8) as ex:
        return [n for n in ex.map(one, jobs.items()) if n]


def missing_bar(stock: str, r: str, day: pd.Timestamp) -> str:
    """The stock's own last bar must be there; "" when it is."""
    t = bars_5m(stock).index
    days = t.normalize().tz_localize(None)
    need = day if r == "afternoon" else days[days < day].max()
    if LAST_BAR[r] in set(t[days == need].strftime("%H:%M")):
        return ""
    return f"ยังไม่มีราคาช่วง {LAST_BAR[r]} ของวันที่ {need:%d/%m/%Y} (ตลาดอาจหยุด หรือราคายังมาไม่ถึง)"


# ---- models ----

def price(stock: str, r: str, day: pd.Timestamp, asof: pd.Timestamp) -> dict:
    """A row of task1_price_<stock>/results/live/predictions.csv, without made_at and note."""
    P = mod(f"task1_price_{stock}.predict")
    row = P.live_row(r, day, asof)
    if P.SEND[r] == "ml":
        got = joblib.load(P.T.ml_path(r))
        x = P.E.to_stacked(row, r, got["columns"])
        if x.isna().any(axis=None):
            raise ValueError("ราคาตลาดที่โมเดลต้องใช้ยังมาไม่ครบ")
        move = float(got["model"].predict(x.values)[0]) * got["params"]["lam"]
    else:
        I, N = (mod(f"task1_price_{stock}.cnn.{m}") for m in ("images", "network"))
        bars = P.load_bars(P.TICKER, "5m")
        img = I.forecast_image(r, bars[bars["end"] <= asof], day, asof)
        if img is None:
            raise ValueError("ราคาของรอบก่อนหน้ายังมาไม่ครบ")
        move = float(N.predict(N.load(P.T.cnn_path(r))[0], img[None])[0])
    base = float(row["close"].iloc[0])
    sent = float(P.E.price(base, move, 1.0).item())
    return {"round": r, "target_date": str(day.date()), "base": base, "steps": int(round((sent - base) / P.tick_size(base))),
            "price": sent, "method": P.ML_MODEL[r] if P.SEND[r] == "ml" else "CNN", "tuned": json.dumps({"move_bps": round(move, 2)})}


def direction(stock: str, r: str, day: pd.Timestamp) -> dict:
    """The content of task2_UpDown_<stock>/results/live/<date>_<session>.json, without created_utc."""
    P = mod(f"task2_UpDown_{stock}.predict")
    path = P.T.MODEL_DIR / P.T.read_info()["sessions"][r]["file"]
    d = P.live_table(P.load_bars(), day.date(), r)
    if P.SEND[r] == "ml":
        p = float(P.ML.prob_up(joblib.load(path), d["X"][-1:])[0])
    else:
        p = float(P.CNN.prob_up(P.CNN.load(path), d["seq"][-1:])[0])
    name = P.MODEL_NAME[P.SEND[r]]
    return {"ticker": P.TICKER, "date": str(day.date()), "session": r, "models": {name: {"prob_up": p, "pred_up": int(p > 0.5)}},
            "submit": name}


def answers(now: pd.Timestamp) -> list:
    """One dict per stock and round: price and direction, or the problem why there is no answer yet."""
    day, out = target_day(now), []
    for s in STOCKS:
        for r in ROUNDS:
            a = {"stock": s, "round": r, "late": now > at(day, DEADLINE[r])}
            out.append(a)
            if r == "afternoon" and now < at(day, AFTERNOON_READY):
                a["problem"] = f"ทำนายได้หลัง {AFTERNOON_READY} น. ของวันนั้น"
                continue
            try:
                problem = missing_bar(s, r, day)
                if problem:
                    raise ValueError(problem)
                got = price(s, r, day, min(now, at(day, DEADLINE[r]))), direction(s, r, day)
                a["price"], a["direction"] = got
            except (ValueError, SystemExit) as e:
                a["problem"] = str(e)
    return out


def old_models(day: pd.Timestamp) -> list:
    """Task folders whose model has not seen the last OLD_MODEL trading days."""
    out = []
    for s in STOCKS:
        days = bars_5m(s).index.normalize().tz_localize(None).unique()
        for folder in (f"task1_price_{s}", f"task2_UpDown_{s}"):
            info = json.loads((REPO / folder / "model" / "info.json").read_text())
            seen = min(pd.Timestamp(v["trained_through"]) for v in (info.get("rounds") or info["sessions"]).values())
            if ((days > seen) & (days < day)).sum() >= OLD_MODEL:
                out.append(folder)
    return out


# ---- log ----

def log(rows: list, now: pd.Timestamp) -> int:
    """Add the answers to the logs of the task folders; returns how many were written."""
    n = 0
    for a in (a for a in rows if "price" in a):
        path, p = mod(f"task1_price_{a['stock']}.predict").LOG, a["price"]
        old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["target_date", "round"])
        if not (a["late"] and ((old["target_date"] == p["target_date"]) & (old["round"] == p["round"])).any()):
            note = f"replay: run after the deadline on data cut at {p['target_date']} {DEADLINE[a['round']]}; not sent" if a["late"] else ""
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{"made_at": now.isoformat(), **p, "note": note}]).to_csv(path, mode="a", header=not path.exists(), index=False)
            n += 1
        d = a["direction"]
        path = mod(f"task2_UpDown_{a['stock']}.predict").LIVE_DIR / f"{d['date']}_{d['session']}.json"
        if not (a["late"] and path.exists()):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({**d, "created_utc": now.tz_convert("UTC").isoformat(timespec="seconds")}, indent=2) + "\n")
            n += 1
    return n


# ---- public web page ----

def publish(message: str, repo: Path = REPO) -> tuple[bool, str]:
    """Commit the prices and logs (nothing else) and push them; (sent, what to tell the user)."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=120,
                                  env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(args, 1, "", "หมดเวลารอ GitHub")

    def failed(r):
        return False, f"ยังไม่ได้ส่งขึ้นเว็บจริง แต่คำตอบบันทึกในเครื่องแล้ว ({(r.stderr or r.stdout).strip()[-300:]})"

    branch = git("branch", "--show-current").stdout.strip()
    if branch != "main":
        return False, f"ยังไม่ได้ส่งขึ้นเว็บจริง: ตอนนี้อยู่ที่ branch {branch} แต่เว็บจริงอ่านจาก main คำตอบบันทึกในเครื่องแล้ว"
    paths = [p for p in PUBLISH if (repo / p).exists()]
    r = git("add", "-A", "--", *paths)
    if r.returncode == 0 and git("diff", "--cached", "--quiet", "--", *paths).returncode:
        r = git("commit", "-m", message, "--", *paths)
    if r.returncode:
        return failed(r)
    r = git("pull", "--rebase", "--autostash", "origin", "main")        # forecasts a team mate sent in the meantime
    if r.returncode:
        git("rebase", "--abort")
        return failed(r)
    r = git("push", "origin", "main")
    return failed(r) if r.returncode else (True, "ส่งขึ้นเว็บจริงแล้ว รอประมาณ 1 นาทีแล้วรีเฟรช")


# ---- screen ----

def pad(text: str, width: int) -> str:
    """Thai vowels and tone marks above or below a letter take no space."""
    return text + " " * (width - sum(unicodedata.category(c) != "Mn" for c in text))


def show(day: pd.Timestamp, rows: list, stale: list) -> None:
    print(f"\nทำนายสำหรับวัน{DAYS[day.dayofweek]}ที่ {day:%d/%m/%Y}")
    for s in STOCKS:
        print(f"ราคา {s.upper()} ล่าสุดที่ใช้: {bars_5m(s).index[-1]:%d/%m/%Y %H:%M}")
    print("\n" + pad("หุ้น", 9) + pad("รอบ", 7) + pad("ราคา", 10) + "Up / Not up")
    for a in rows:
        head = pad(a["stock"].upper(), 9) + pad(ROUND[a["round"]], 7)
        if "problem" in a:
            print(head + a["problem"])
            continue
        p = a["direction"]["models"][a["direction"]["submit"]]["prob_up"]
        print(head + pad(f"{a['price']['price']:.2f}", 10) + pad("Up" if p > 0.5 else "Not up", 8) + f"(โอกาส Up {p:.0%})"
              + ("  ย้อนหลัง: เลยเวลาส่งแล้ว" if a["late"] else ""))
    if stale:
        print(f"\nระวัง: ดึงราคาใหม่ไม่ได้ {', '.join(stale)} จึงใช้ราคาเดิมในเครื่อง")
    for folder in old_models(day):
        print(f"\nโมเดลใน {folder} ไม่ได้เทรนมา {OLD_MODEL} วันทำการแล้ว เทรนใหม่ด้วย: python -m {folder}.train")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-fetch", action="store_true", help="use the prices already in data/")
    ap.add_argument("--dry-run", action="store_true", help="print the answers, log nothing")
    ap.add_argument("--push", action="store_true", help="send the log to GitHub, which updates the public web page")
    a = ap.parse_args(argv)
    if a.push and a.dry_run:
        ap.error("--dry-run logs nothing, so there is nothing to push")
    warnings.filterwarnings("ignore")
    stale = []
    if not a.no_fetch:
        print("กำลังดึงราคาล่าสุด...", flush=True)
        stale = refresh(pd.Timestamp.now(tz=TZ))
    now = pd.Timestamp.now(tz=TZ).floor("s")
    rows = answers(now)
    show(target_day(now), rows, stale)
    if not a.dry_run:
        n = log(rows, now)
        export_history.write()
        print(f"\nบันทึกแล้ว {n} คำตอบ และอัปเดตตารางในเว็บแล้ว" if n else "\nไม่มีคำตอบใหม่ให้บันทึก อัปเดตผลจริงในตารางเว็บแล้ว")
    if a.push:
        sent, text = publish(f"forecast {now:%Y-%m-%d %H:%M}")
        print(text)
        if not sent:
            return 1
    return 0 if any("price" in r for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
