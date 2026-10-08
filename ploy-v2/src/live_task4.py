"""
Task 4 LIVE: run ploy-v2's trading-signal layer every trading day (paper trading).

Two modes:

  python src/live_task4.py --train
      Fits the Task 1 / Task 2 winners exactly like train_task4_trading.py (train split,
      model chosen on val), picks the strategy with the highest NET return on val (after
      commission + spread, 'no trade' allowed) per ticker, and freezes everything into models/task4_live.pkl. Run once (or when retraining) so the
      daily decisions don't drift between runs (MLP sweeps are not bit-for-bit reproducible).

  python src/live_task4.py            (daily, after the SET close)
      Loads the frozen artifact, rebuilds the same indicators on the full price history
      (shared CSV + newer Yahoo Finance bars), predicts from the latest close and logs the
      target position for the next day to paper_trading/logs/task4_decisions.csv, together
      with the realized return of yesterday's position (idealized and after costs).

  python src/live_task4.py --reselect
      Keeps the frozen models and only re-runs the strategy selection.

Positions follow ploy-v2: in [-1, +1] (short allowed); a long-only book is tracked alongside. See TASK4_PLAN.md for the
known limitations and the plan to move this onto the production models with costs.
"""

import argparse
import datetime
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from features import build_features
from train_task1_price import train_and_evaluate as run_task1
from train_task2_direction import train_and_evaluate as run_task2

ARTIFACT = config.PROJECT_ROOT / "models" / "task4_live.pkl"
REPO_ROOT = config.PROJECT_ROOT.parent
DECISIONS_CSV = REPO_ROOT / "paper_trading" / "logs" / "task4_decisions.csv"
# one-way cost per unit of position change: commission 0.157% + VAT 7%, plus half a 1-tick spread
COMMISSION_PCT = 0.157 * 1.07
# strategies are chosen by NET profit on val (after costs), no minimum number of trades
HURDLE_FRACTIONS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]


def set_tick(price):
    """SET tick-size table (vectorized)."""
    price = np.asarray(price, dtype=float)
    return np.select(
        [price < 2, price < 5, price < 10, price < 25, price < 100, price < 200, price < 400],
        [0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00], default=2.00)


def cost_rate(close):
    """One-way cost as a fraction of the traded value (commission + half a tick of spread)."""
    return COMMISSION_PCT / 100 + set_tick(close) / 2 / np.asarray(close, dtype=float)


def net_metrics(position, actual_return, close) -> dict:
    """Daily close-to-close backtest, paying cost_rate on every change of position."""
    position = np.asarray(position, dtype=float)
    changes = np.abs(np.diff(np.r_[0.0, position]))
    gross = position * actual_return
    net = gross - changes * cost_rate(close)
    return {
        "net_return_pct": float((np.prod(1 + net) - 1) * 100),
        "gross_return_pct": float((np.prod(1 + gross) - 1) * 100),
        "long_only_net_return_pct": float((np.prod(1 + np.maximum(position, 0) * actual_return
                                                  - np.abs(np.diff(np.r_[0.0, np.maximum(position, 0)])) * cost_rate(close)) - 1) * 100),
        "position_changes": int((changes > 0).sum()),
        "days_in_market": int((position != 0).sum()),
    }


def select_strategy(pred_return, proba_up, actual_return, close):
    """Pick the strategy with the highest NET return on val. 'No trade' is a candidate, so a
    ticker whose signals can't beat the costs stays flat instead of bleeding fees."""
    cap1 = float(np.percentile(np.abs(pred_return), 90))
    signal2 = (proba_up - 0.5) * 2
    cands = {"No trade (no strategy beats costs on val)": ({"kind": "flat"}, np.zeros_like(pred_return)),
             "Task1 return-sized (continuous)": ({"kind": "t1_continuous", "cap": cap1}, np.clip(pred_return / cap1, -1, 1)),
             "Task2 confidence-sized (continuous)": ({"kind": "t2_continuous"}, signal2)}
    for f in HURDLE_FRACTIONS:
        cands[f"Task1 hurdle ({f:.2f}xcap)"] = ({"kind": "t1_hurdle", "hurdle": f * cap1},
                                               np.where(np.abs(pred_return) >= f * cap1, np.sign(pred_return), 0.0))
        if f <= 1.0:  # Task 2 signal lives in [-1, 1] (cap = 1.0, as in ploy-v2)
            cands[f"Task2 hurdle ({f:.2f}xcap)"] = ({"kind": "t2_hurdle", "hurdle": f},
                                                   np.where(np.abs(signal2) >= f, np.sign(signal2), 0.0))
    scored = {name: (st, net_metrics(pos, actual_return, close)) for name, (st, pos) in cands.items()}
    name, (strategy, metrics) = max(scored.items(), key=lambda kv: kv[1][1]["net_return_pct"])
    strategy["name"] = name
    return strategy, metrics


DECISION_COLUMNS = [
    "Timestamp", "Ticker", "Bar_Date", "Close", "Strategy", "T1_Model", "T2_Model",
    "Pred_Return_%", "Proba_Up", "Signal", "Prev_Position", "Target_Position", "Action",
    "Prev_Bar_Date", "Day_Return_%", "Gross_PnL_%", "Cost_%", "Net_PnL_%",
    "Equity_Gross", "Equity_Net",
    # long-only version of the same signal (short -> flat), for SET cash accounts
    "LO_Prev_Position", "LO_Target_Position", "LO_Action",
    "LO_Gross_PnL_%", "LO_Cost_%", "LO_Net_PnL_%", "LO_Equity_Gross", "LO_Equity_Net",
]


def position_for(strategy: dict, pred_return: float, proba_up: float) -> tuple[float, float]:
    """Returns (signal, target position) for the chosen strategy."""
    kind = strategy["kind"]
    if kind == "flat":
        return pred_return, 0.0
    if kind.startswith("t1"):
        signal = pred_return
        if kind == "t1_continuous":
            return signal, float(np.clip(signal / strategy["cap"], -1, 1))
    else:
        signal = (proba_up - 0.5) * 2
        if kind == "t2_continuous":
            return signal, float(signal)
    return signal, float(np.sign(signal)) if abs(signal) >= strategy["hurdle"] else 0.0


# --------------------------------------------------------------------------------------
# --train
# --------------------------------------------------------------------------------------
def val_predictions(ticker: str, art: dict):
    """Val-set predictions of the frozen models (same rows/targets as train_task4_trading)."""
    from data_utils import get_feature_cols, load_split
    from train_task1_price import prepare_xy_return
    val = load_split(ticker, "val")
    cols = get_feature_cols(val)
    _, _, price_tomorrow, close, dates = prepare_xy_return(val, cols)
    clean = val.dropna(subset=cols + [config.TARGET_CLOSE_PRICE]).reset_index(drop=True)
    pred_return = art["t1"]["model"].predict(clean[art["t1"]["features"]].to_numpy(dtype=float))
    proba_up = art["t2"]["model"].predict_proba(clean[art["t2"]["features"]].to_numpy(dtype=float))[:, 1]
    return pred_return, proba_up, (price_tomorrow - close) / close, close


def choose(artifact: dict):
    for ticker, art in artifact["tickers"].items():
        pred_return, proba_up, actual_return, close = val_predictions(ticker, art)
        art["strategy"], art["val_metrics"] = select_strategy(pred_return, proba_up, actual_return, close)
        bh = net_metrics(np.ones_like(actual_return), actual_return, close)
        art["val_metrics"]["buy_and_hold_net_return_pct"] = bh["net_return_pct"]
        m = art["val_metrics"]
        print(f"{ticker}: {art['strategy']['name']} | val net {m['net_return_pct']:+.2f}% "
              f"(gross {m['gross_return_pct']:+.2f}%, long-only net {m['long_only_net_return_pct']:+.2f}%, "
              f"{m['position_changes']} position changes) | Buy & Hold net {bh['net_return_pct']:+.2f}%")
    artifact["selection"] = "max net return on val (commission+VAT+half-tick spread), no min trades"
    artifact["selected_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ARTIFACT)
    print(f"Saved {ARTIFACT}")


def train():
    """Fit the Task 1 / Task 2 winners (train split, chosen on val) and freeze them + the strategy."""
    artifact = {"trained_at": datetime.datetime.now().isoformat(timespec="seconds"), "tickers": {}}
    for ticker in config.TICKERS:
        t1, t2 = run_task1(ticker), run_task2(ticker)
        m1, m2 = t1["models"][t1["best_model_name"]], t2["models"][t2["best_model_name"]]
        artifact["tickers"][ticker] = {
            "t1": {"name": t1["best_model_name"], "model": m1["model"],
                   "features": [t1["feature_cols"][i] for i in t1["feature_idx"]]},
            "t2": {"name": t2["best_model_name"], "model": m2["model"],
                   "features": [t2["feature_cols"][i] for i in t2["feature_idx"]]},
        }
    choose(artifact)


# --------------------------------------------------------------------------------------
# daily run
# --------------------------------------------------------------------------------------
def load_history(ticker: str, use_yahoo: bool = True) -> pd.DataFrame:
    """Shared CSV history + newer Yahoo Finance daily bars (dividend-adjusted, like the CSV)."""
    raw = pd.read_csv(config.RAW_DATA_DIR / config.RAW_FILENAME_TEMPLATE.format(ticker=ticker), parse_dates=["Date"])
    raw = raw[["Date", "Adj Close", "Close", "High", "Low", "Open", "Volume"]]
    if use_yahoo:
        root_dir = str(Path(__file__).resolve().parents[2])
        if root_dir not in sys.path:
            sys.path.insert(0, root_dir)
        from paper_trading.paper_trader import fetch_history_bars, fetch_backup_quote
        yf_df = fetch_history_bars(ticker, days=120)
        if yf_df is None or yf_df.empty:
            raise RuntimeError(f"Failed to fetch market data across all APIs for {ticker}.BK")
        yf_df = yf_df[["Date", "Close", "High", "Low", "Open", "Volume"]].copy()
        yf_df["Date"] = pd.to_datetime(yf_df["Date"]).dt.tz_localize(None).dt.normalize()
        if len(yf_df) > 0 and pd.isna(yf_df["Close"].iloc[-1]):
            quote = fetch_backup_quote(ticker)
            if quote:
                last_idx = yf_df.index[-1]
                for col in ["Close", "High", "Low", "Open", "Volume"]:
                    yf_df.loc[last_idx, col] = quote[col]
        yf_df["Adj Close"] = yf_df["Close"]
        raw = pd.concat([raw, yf_df[yf_df["Date"] > raw["Date"].max()]], ignore_index=True)
    return raw.dropna(subset=["Close"]).sort_values("Date").reset_index(drop=True)


def market_open_now() -> bool:
    bkk = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=7)
    minutes = bkk.hour * 60 + bkk.minute
    return bkk.weekday() < 5 and 10 * 60 <= minutes <= 16 * 60 + 40


def action_for(prev: float, target: float) -> str:
    if abs(target - prev) < 1e-9:
        return "hold"
    if target > prev:
        return "cover" if prev < 0 and target <= 0 else "buy"
    return "sell" if prev > 0 and target >= 0 else "short"


def settle(prev, prefix: str, target: float, day_ret, close: float):
    """Settle yesterday's position (columns with `prefix`) at today's close and pay the cost of
    moving to `target`. Returns (prev_pos, gross, cost, net, equity_gross, equity_net)."""
    def col(name, default):
        v = prev.get(prefix + name) if prev is not None else None
        return default if v is None or v == "" or pd.isna(v) else float(v)
    prev_pos = col("Target_Position", 0.0)
    eq_g, eq_n = col("Equity_Gross", 1.0), col("Equity_Net", 1.0)
    gross = prev_pos * day_ret if day_ret is not None else None
    if gross is not None:
        eq_g *= 1 + gross
    cost = abs(target - prev_pos) * float(cost_rate(close))
    net = (gross or 0.0) - cost
    eq_n *= 1 + net
    return prev_pos, gross, cost, net, eq_g, eq_n


def run_daily(use_yahoo: bool = True):
    if use_yahoo and market_open_now():
        print("SET is open: the latest Yahoo bar is intraday, not the close. Run after 16:45 ICT.")
        return
    artifact = joblib.load(ARTIFACT)
    log = pd.read_csv(DECISIONS_CSV, dtype={"Bar_Date": str}) if DECISIONS_CSV.exists() else pd.DataFrame(columns=DECISION_COLUMNS)
    new_rows = []
    for ticker, art in artifact["tickers"].items():
        hist = build_features(load_history(ticker, use_yahoo))
        last = hist.iloc[-1]
        bar_date = last["Date"].strftime("%Y-%m-%d")
        mine = log[log["Ticker"] == ticker]
        if (mine["Bar_Date"] == bar_date).any():
            print(f"{ticker}: {bar_date} already decided, skipping.")
            continue

        x1 = last[art["t1"]["features"]].to_numpy(dtype=float).reshape(1, -1)
        x2 = last[art["t2"]["features"]].to_numpy(dtype=float).reshape(1, -1)
        if np.isnan(x1).any() or np.isnan(x2).any():
            raise RuntimeError(f"{ticker}: NaN features on {bar_date} (not enough history?)")
        pred_return = float(art["t1"]["model"].predict(x1)[0])
        proba_up = float(art["t2"]["model"].predict_proba(x2)[0, 1])
        signal, target = position_for(art["strategy"], pred_return, proba_up)
        close = float(last["Close"])

        prev = mine.iloc[-1] if len(mine) else None
        day_ret = close / float(prev["Close"]) - 1 if prev is not None else None
        ls = settle(prev, "", target, day_ret, close)                 # long + short (ploy-v2 as-is)
        lo = settle(prev, "LO_", max(0.0, target), day_ret, close)    # long-only
        prev_pos, gross, cost, net, eq_g, eq_n = ls

        row = {
            "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Ticker": ticker, "Bar_Date": bar_date, "Close": round(close, 4),
            "Strategy": art["strategy"]["name"], "T1_Model": art["t1"]["name"], "T2_Model": art["t2"]["name"],
            "Pred_Return_%": round(pred_return * 100, 4), "Proba_Up": round(proba_up, 4),
            "Signal": round(signal, 6), "Prev_Position": round(prev_pos, 4), "Target_Position": round(target, 4),
            "Action": action_for(prev_pos, target),
            "Prev_Bar_Date": prev["Bar_Date"] if prev is not None else "",
            "Day_Return_%": round(day_ret * 100, 4) if day_ret is not None else "",
            "Gross_PnL_%": round(gross * 100, 4) if gross is not None else "",
            "Cost_%": round(cost * 100, 4), "Net_PnL_%": round(net * 100, 4),
            "Equity_Gross": round(eq_g, 6), "Equity_Net": round(eq_n, 6),
            "LO_Prev_Position": round(lo[0], 4), "LO_Target_Position": round(max(0.0, target), 4),
            "LO_Action": action_for(lo[0], max(0.0, target)),
            "LO_Gross_PnL_%": round(lo[1] * 100, 4) if lo[1] is not None else "",
            "LO_Cost_%": round(lo[2] * 100, 4), "LO_Net_PnL_%": round(lo[3] * 100, 4),
            "LO_Equity_Gross": round(lo[4], 6), "LO_Equity_Net": round(lo[5], 6),
        }
        new_rows.append(row)
        print(f"{ticker} {bar_date}: {row['Strategy']} | pred {row['Pred_Return_%']:+.3f}% P(up)={proba_up:.3f} "
              f"-> position {prev_pos:+.2f} -> {target:+.2f} ({row['Action']}) | equity net {eq_n:.4f} "
              f"| long-only {lo[0]:+.2f} -> {max(0.0, target):+.2f} ({row['LO_Action']}) equity net {lo[5]:.4f}")

    if new_rows:
        out = pd.concat([log, pd.DataFrame(new_rows, columns=DECISION_COLUMNS)], ignore_index=True)
        DECISIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(DECISIONS_CSV, index=False)
        print(f"Logged {len(new_rows)} Task 4 decisions -> {DECISIONS_CSV}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ploy-v2 Task 4 live paper trading")
    ap.add_argument("--train", action="store_true", help="fit + freeze models/strategy into models/task4_live.pkl")
    ap.add_argument("--reselect", action="store_true", help="keep the frozen models, re-pick the strategy (max net return on val)")
    ap.add_argument("--offline", action="store_true", help="use only the shared CSV (no Yahoo Finance), for testing")
    args = ap.parse_args()
    if args.train:
        train()
    elif args.reselect:
        choose(joblib.load(ARTIFACT))
    else:
        run_daily(use_yahoo=not args.offline)
