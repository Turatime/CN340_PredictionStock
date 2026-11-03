"""Live prediction for ONE session (blind test 9-13 Nov 2026).

    python predict.py KBANK --date 2026-11-09 --session morning   [--data data/KBANK_5m.csv]
    python predict.py KBANK --date 2026-11-09 --session afternoon
    python predict.py KBANK --selftest                            # proves this script == the walk-forward evaluation

What it does (the same models and settings as the evaluation, i.e. run_wfv.py defaults, NOT the tuned ones):
  1. keeps only the bars that exist before the deadline
        morning   (deadline 09:30): all bars of days BEFORE the target date
        afternoon (deadline 13:00): all bars before the target date + the target day's morning bars (<= 12:25)
     (anything later in the CSV is dropped by the code, so a leak is impossible even if the file contains it)
  2. adds flat placeholder bars for the unknown part of the target day so that dataset.build() can be reused unchanged
     (features of the target session never read these bars - audit.py proves it)
  3. trains Logistic / ANN / CNN on ALL earlier sessions (labels known) and predicts the target session
  4. writes a timestamped log to results/blind_test/ so the order of events can be shown to the professor
The script only PREDICTS. Which model's answer is submitted is a team decision that must be made BEFORE 9 Nov
(see README: models do not beat the 'always not-up' baseline in the evaluation).
"""
import argparse, hashlib, json, tempfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import run_wfv as R
from dataset import build, load_bars, MORN_GRID, AFT_GRID, MORNING

HERE = Path(__file__).resolve().parent
LAST_MORNING_BAR = MORNING[1]          # 12:25 bar (starts 12:25)


def truncate(bars, date, session):
    """Keep only what is knowable before the deadline of `session` on `date`."""
    if session == "morning":
        keep = bars[bars.date < date]
    else:
        keep = bars[(bars.date < date) | ((bars.date == date) & (bars.hm <= LAST_MORNING_BAR))]
    return keep.copy()


def placeholder(day_bars, date, hms, price):
    ts = [pd.Timestamp(datetime(date.year, date.month, date.day, h // 60, h % 60), tz="Asia/Bangkok") for h in hms]
    return pd.DataFrame(dict(datetime=ts, open=price, high=price, low=price, close=price, volume=0.0))


def with_placeholders(known, date, session):
    cols = ["datetime", "open", "high", "low", "close", "volume"]
    last_close = float(known.sort_values("datetime").close.iloc[-1])
    parts = [known[cols]]
    if session == "morning":
        parts += [placeholder(known, date, MORN_GRID, last_close), placeholder(known, date, AFT_GRID, last_close)]
    else:
        parts += [placeholder(known, date, AFT_GRID, last_close)]
    out = pd.concat(parts, ignore_index=True)
    out["datetime"] = out["datetime"].dt.strftime("%Y-%m-%dT%H:%M:%S%z").str.replace(r"(\d\d)(\d\d)$", r"\1:\2", regex=True)
    return out


def live_predict(csv_path, ticker, date, session, verbose=True):
    bars = load_bars(csv_path)
    known = truncate(bars, date, session)
    if session == "afternoon":
        today = known[known.date == date]
        if (today.hm == LAST_MORNING_BAR).sum() == 0:
            raise SystemExit(f"The {LAST_MORNING_BAR // 60:02d}:{LAST_MORNING_BAR % 60:02d} bar of {date} is missing - "
                             "run this after 12:30 with the data refreshed.")
        if len(today[(today.hm >= MORNING[0])]) < 31 and verbose:
            print(f"WARNING: only {len(today)} morning bars found for {date} (expected 31)")
    prev = known[known.date < date]
    if verbose:
        print(f"{ticker} {session} {date}: using {len(prev.date.unique())} earlier days"
              + (f" + {len(known[known.date == date])} morning bars of the target day" if session == "afternoon" else ""))
    aug = with_placeholders(known, date, session)
    tmp = Path(tempfile.gettempdir()) / f"{ticker}_{session}_{date}_live.csv"
    aug.to_csv(tmp, index=False)
    d = build(str(tmp))[session]
    if not d["dates"] or d["dates"][-1] != date:
        raise SystemExit(f"No feature row could be built for {date} (need >= 6 earlier days and complete earlier sessions).")
    tr, te = np.arange(len(d["dates"]) - 1), np.array([len(d["dates"]) - 1])
    assert all(x < date for x in np.array(d["dates"])[tr]), "training sample not strictly before the target date"
    out = dict(ticker=ticker, date=str(date), session=session, n_train=int(len(tr)),
               train_from=str(d["dates"][0]), train_to=str(d["dates"][tr[-1]]),
               features=dict(zip(d["feature_names"], map(float, d["X"][te[0]]))), models={})
    for k, f, A, B in [("logreg", R.fit_predict_logreg, d["X"][tr], d["X"][te]),
                       ("ann", R.fit_predict_ann, d["X"][tr], d["X"][te]),
                       ("cnn", R.fit_predict_cnn, d["seq"][tr], d["seq"][te])]:
        p = float(f(A, d["y"][tr], B)[0])
        out["models"][k] = dict(prob_up=p, pred_up=int(p > 0.5))
    out["models"]["always_not_up"] = dict(prob_up=0.0, pred_up=0)
    out["train_share_up"] = float(d["y"][tr].mean())
    return out, d


def selftest(ticker, csv_path, n_days=8):
    """For past days: (a) live features == features from the full-data build, (b) live probabilities == walk-forward (block 1)."""
    full = build(str(csv_path))
    ok_all = True
    for session in ["morning", "afternoon"]:
        wf = pd.read_csv(HERE / "results" / "expanding_block1" / f"{ticker}_{session}_predictions.csv")
        wf["date"] = pd.to_datetime(wf["date"]).dt.date
        dates = list(wf.date)[-n_days:]
        for dt in dates:
            out, d = live_predict(csv_path, ticker, dt, session, verbose=False)
            i = full[session]["dates"].index(dt)
            fe = np.allclose(d["X"][-1], full[session]["X"][i]) and np.allclose(d["seq"][-1], full[session]["seq"][i])
            row = wf[wf.date == dt].iloc[0]
            pe = all(abs(out["models"][k]["prob_up"] - row[f"prob_{k}"]) < 1e-5 for k in ["logreg", "ann", "cnn"])
            print(f"{ticker} {session} {dt}: features equal={fe} | probabilities equal walk-forward={pe}")
            ok_all &= fe and pe
    print("SELFTEST", "PASS" if ok_all else "FAIL")
    return ok_all


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker")
    ap.add_argument("--date")
    ap.add_argument("--session", choices=["morning", "afternoon"])
    ap.add_argument("--data", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    csv_path = Path(a.data) if a.data else R.find_data(a.ticker)
    if a.selftest:
        raise SystemExit(0 if selftest(a.ticker, csv_path) else 1)
    if not (a.date and a.session):
        raise SystemExit("give --date YYYY-MM-DD and --session morning|afternoon")
    date = pd.to_datetime(a.date).date()
    out, _ = live_predict(csv_path, a.ticker, date, a.session)
    out["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out["data_file"] = str(csv_path)
    out["data_sha256"] = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()
    out["code_sha256"] = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:16] for f in ["predict.py", "run_wfv.py", "dataset.py"]}
    log_dir = HERE / "results" / "blind_test"
    log_dir.mkdir(parents=True, exist_ok=True)
    p = log_dir / f"{a.ticker}_{date}_{a.session}.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\n{a.ticker} {a.session} {date}  (trained on {out['n_train']} sessions, {out['train_share_up']:.0%} were 'up')")
    for k, v in out["models"].items():
        print(f"  {k:14s} P(up)={v['prob_up']:.3f}  -> {'UP' if v['pred_up'] else 'NOT UP'}")
    print(f"log saved: {p}")
