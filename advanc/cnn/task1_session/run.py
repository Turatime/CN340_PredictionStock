"""CNN for Task 1 (session close), afternoon round: 1m bars vs 5m bars on the same days.

The input is a candlestick image of the bars that had ended by time t, in the style of
Jiang, Kelly, Xiu (2023) "(Re-)Imag(in)ing Price Trends", Journal of Finance 78(6): each
bar is 3 pixels wide (open tick, high-low bar, close tick), prices are scaled to the
window, volume is drawn in the bottom fifth. The window is the last 150 minutes of the
morning session (150 bars of 1m, 30 bars of 5m); if the session started later, the left
side is blank.

Task 1 gives one forecast a day, too few rows for a CNN (1m data covers 67 days). So the
training rows are every 5 minutes from 10:30 to 12:30: the target is the move from the
price at t to the day close. Val and test use only t = 12:30, the real forecast time,
where the base price is the morning close and naive is the ML naive.

Arms, all scored on the same val and test days:
  cnn_1m        1m images, train days = days with 1m data
  cnn_5m        5m images, the same train days as cnn_1m
  cnn_5m_long   5m images, train days = every 5m day before val (about 280 days)

    python -m advanc.cnn.task1_session.run [--fast]
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from advanc.ml.task1_price.evaluation.metrics import rmse  # noqa: E402
from advanc.ml.task1_price.evaluation.report import md_table  # noqa: E402
from advanc.ml.task1_session.config import TICKER, TZ  # noqa: E402
from advanc.ml.task1_session.data.daily import daily_table, load_bars  # noqa: E402
from advanc.ml.task1_session.evaluation.extra import diebold_mariano, exact_hit_rate  # noqa: E402

OUT = __import__("pathlib").Path(__file__).resolve().parent / "results"
ML_PRED = (__import__("pathlib").Path(__file__).resolve().parents[2]
           / "ml" / "task1_session" / "results" / "improve" / "afternoon_predictions.csv")
ML_COL = "chosen/volscale/shrunk"

WINDOW_MIN = 150
H = 32
TIMES = [f"{h:02d}:{m:02d}" for h in (10, 11, 12) for m in range(0, 60, 5)
         if "10:30" <= f"{h:02d}:{m:02d}" <= "12:30"]
N_TEST, N_VAL = 20, 12
SEEDS = (0, 1, 2)


def candle_image(win: pd.DataFrame, n_bars: int) -> np.ndarray:
    """H x (3 * n_bars) image, 1 = ink. The last bar is at the right edge."""
    img = np.zeros((H, 3 * n_bars), dtype=np.float32)
    if len(win) == 0:
        return img
    win = win.iloc[-n_bars:]
    price_h = H - H // 5 - 1          # top part for prices, bottom fifth for volume
    lo, hi = win["low"].min(), win["high"].max()
    span = hi - lo if hi > lo else 1.0
    row = lambda p: price_h - 1 - int(round((p - lo) / span * (price_h - 1)))  # noqa: E731
    vmax = win["volume"].max() or 1.0
    start = n_bars - len(win)
    for i, b in enumerate(win.itertuples()):
        x = 3 * (start + i)
        img[row(b.high):row(b.low) + 1, x + 1] = 1
        img[row(b.open), x] = 1
        img[row(b.close), x + 2] = 1
        v = int(round(b.volume / vmax * (H // 5)))
        if v:
            img[H - v:, x + 1] = 1
    return img


def build_samples(bars: pd.DataFrame, day_close: pd.Series, times=TIMES) -> pd.DataFrame:
    """One row per (day, t): image of bars ended by t in the last WINDOW_MIN minutes,
    price at t (close of the last such bar), target = day close."""
    step = int((bars["end"] - bars.index.to_series()).dt.total_seconds().median() // 60)
    n_bars = WINDOW_MIN // step
    rows = []
    for d, g in bars.groupby(bars.index.date):
        d = pd.Timestamp(d)
        if d not in day_close.index:
            continue
        for hm in times:
            t = (d + pd.Timedelta(hm + ":00")).tz_localize(TZ)
            win = g[(g["end"] <= t) & (g.index >= t - pd.Timedelta(minutes=WINDOW_MIN))]
            if len(win) == 0:
                continue
            rows.append({"date": d, "t": hm, "price_t": float(win["close"].iloc[-1]),
                         "y_price": float(day_close[d]), "img": candle_image(win, n_bars)})
    s = pd.DataFrame(rows)
    s["y_bps"] = (s["y_price"] / s["price_t"] - 1) * 1e4
    return s


class SmallCNN(nn.Module):
    """Conv 3x3 -> BatchNorm -> ReLU -> MaxPool, three times, then global average pool,
    dropout and one output. Global pooling lets 1m (450 px) and 5m (90 px) images share it."""

    def __init__(self, width: int = 16, dropout: float = 0.3):
        super().__init__()
        layers, c = [], 1
        for k in (width, 2 * width, 4 * width):
            layers += [nn.Conv2d(c, k, 3, padding=1), nn.BatchNorm2d(k), nn.ReLU(), nn.MaxPool2d(2)]
            c = k
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def _tensor(s: pd.DataFrame):
    return torch.from_numpy(np.stack(s["img"].values)[:, None])


def train_predict(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, seed: int, epochs: int,
                  scale: float = 100.0, log=print, lr: float = 1e-3):
    """Fit on train rows (all t), early stop on `val` (its rows at the forecast time). Returns val and test
    predicted moves in bps and the training curve."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    Xtr, ytr = _tensor(train), torch.tensor(train["y_bps"].values / scale, dtype=torch.float32)
    Xva, Xte = _tensor(val), _tensor(test)
    best, best_state, wait, curve = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        loss_sum = 0.0
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            pv = model(Xva).numpy() * scale
        v = rmse(val["y_price"], val["price_t"] * (1 + pv / 1e4))
        curve.append({"epoch": ep + 1, "train_mse": loss_sum / len(Xtr), "val_rmse": v})
        if v < best - 1e-6:
            best, wait = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(Xva).numpy() * scale, model(Xte).numpy() * scale, pd.DataFrame(curve)


def check_causal_images(bars: pd.DataFrame, samples: pd.DataFrame, n: int = 10) -> dict:
    """L1 for images: rebuild sampled images from only the bars that had started before t."""
    rng = np.random.default_rng(0)
    bad = []
    for i in rng.choice(len(samples), size=min(n, len(samples)), replace=False):
        r = samples.iloc[i]
        t = (r["date"] + pd.Timedelta(r["t"] + ":00")).tz_localize(TZ)
        cut = bars[bars.index < t]
        again = build_samples(cut, pd.Series({r["date"]: r["y_price"]}), times=[r["t"]])
        if len(again) != 1 or not np.array_equal(again["img"].iloc[0], r["img"]) \
                or again["price_t"].iloc[0] != r["price_t"]:
            bad.append(f"{r['date'].date()} {r['t']}")
    return {"check": "L1 images rebuilt from only the bars available at t are identical",
            "passed": not bad, "detail": f"{n} sampled images; mismatches: {bad or 'none'}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fast", action="store_true", help="1 seed, 5 epochs")
    args = ap.parse_args(argv)
    torch.set_num_threads(4)
    seeds, epochs = ((0,), 5) if args.fast else (SEEDS, 40)
    OUT.mkdir(parents=True, exist_ok=True)

    close = daily_table(load_bars(TICKER, "1h"))["close"]
    bars = {iv: load_bars(TICKER, iv) for iv in ("1m", "5m")}
    samples = {iv: build_samples(b, close) for iv, b in bars.items()}
    at_close = {iv: s[s["t"] == "12:30"] for iv, s in samples.items()}
    common = sorted(set(at_close["1m"]["date"]) & set(at_close["5m"]["date"]))
    test_days, val_days = common[-N_TEST:], common[-(N_TEST + N_VAL):-N_TEST]
    short_train = common[:-(N_TEST + N_VAL)]
    print(f"common days {len(common)}: train {short_train[0].date()}..{short_train[-1].date()} ({len(short_train)}), "
          f"val {val_days[0].date()}..{val_days[-1].date()} ({len(val_days)}), "
          f"test {test_days[0].date()}..{test_days[-1].date()} ({len(test_days)})")

    arms = {"cnn_1m": ("1m", short_train), "cnn_5m": ("5m", short_train),
            "cnn_5m_long": ("5m", sorted(d for d in at_close["5m"]["date"] if d < val_days[0]))}
    checks = [dict(check_causal_images(bars[iv], samples[iv]), interval=iv) for iv in ("1m", "5m")]

    ref_val = at_close["1m"].set_index("date").loc[val_days]
    ref_test = at_close["1m"].set_index("date").loc[test_days]
    # the morning close from 1m and 5m bars should be the same price
    same_base = {iv: bool(np.allclose(at_close[iv].set_index("date").loc[test_days, "price_t"], ref_test["price_t"]))
                 for iv in ("5m",)}
    preds_test, preds_val, rows, curves = {}, {}, [], []
    for arm, (iv, tr_days) in arms.items():
        s = samples[iv]
        tr = s[s["date"].isin(tr_days)].reset_index(drop=True)
        va = at_close[iv][at_close[iv]["date"].isin(val_days)].sort_values("date").reset_index(drop=True)
        te = at_close[iv][at_close[iv]["date"].isin(test_days)].sort_values("date").reset_index(drop=True)
        pv, pt = [], []
        for seed in seeds:
            a, b, c = train_predict(tr, va, te, seed, epochs)
            pv.append(a)
            pt.append(b)
            curves.append(c.assign(arm=arm, seed=seed))
        pv, pt = np.mean(pv, axis=0), np.mean(pt, axis=0)
        preds_val[arm] = va["price_t"].values * (1 + pv / 1e4)
        preds_test[arm] = te["price_t"].values * (1 + pt / 1e4)
        print(f"{arm}: {len(tr)} train images from {len(tr_days)} days, image {tr['img'].iloc[0].shape}")
        rows.append({"model": arm, "interval": iv, "train_days": len(tr_days), "train_images": len(tr)})

    yv, yt = ref_val["y_price"].values, ref_test["y_price"].values
    naive_v, naive_t = ref_val["price_t"].values, ref_test["price_t"].values
    preds_val["naive"], preds_test["naive"] = naive_v, naive_t
    ml = pd.read_csv(ML_PRED, parse_dates=["date"]).set_index("date")
    if set(test_days) <= set(ml.index):
        preds_test["ml_ensemble"] = ml.loc[test_days, ML_COL].values
        rows.append({"model": "ml_ensemble", "interval": "30m", "train_days": None, "train_images": None})
    rows.append({"model": "naive", "interval": "", "train_days": None, "train_images": None})
    for r in rows:
        m = r["model"]
        r["val_rmse"] = rmse(yv, preds_val[m]) if m in preds_val else np.nan
        r["test_rmse"] = rmse(yt, preds_test[m])
        r["test_vs_naive"] = r["test_rmse"] / rmse(yt, naive_t)
        r["dm_p"] = diebold_mariano(yt, preds_test[m], naive_t)["p_value"] if m != "naive" else np.nan
        r["test_exact_hit"] = exact_hit_rate(yt, preds_test[m])
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "scores.csv", index=False)
    pd.concat(curves).to_csv(OUT / "training_curves.csv", index=False)
    pd.DataFrame({"date": test_days, "y_price": yt, **preds_test}).to_csv(OUT / "test_predictions.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3))
    for ax, iv, title in zip(axes, ("1m", "5m", "5m"), ("1m, 150 bars", "5m, 30 bars", "")):
        if not title:
            ax.axis("off")
            continue
        ex = samples[iv][(samples[iv]["t"] == "12:30")].iloc[-1]
        ax.imshow(ex["img"], cmap="gray_r", aspect="auto")
        ax.set_title(f"{TICKER} {ex['date'].date()} 12:30, {title}")
        ax.set_xticks([]); ax.set_yticks([])  # noqa: E702
    fig.tight_layout()
    fig.savefig(OUT / "example_images.png", dpi=120)
    plt.close(fig)

    lines = [f"# {TICKER} CNN, Task 1 afternoon round: 1m vs 5m{' (--fast)' if args.fast else ''}", "",
             "Written by `run.py`. Val and test are scored at 12:30 only (base = morning close). "
             f"Common days with both 1m and 5m: {len(common)}. Seeds averaged: {list(seeds)}.", "",
             f"- train (cnn_1m, cnn_5m): {short_train[0].date()}..{short_train[-1].date()} ({len(short_train)} days)",
             f"- cnn_5m_long train: {arms['cnn_5m_long'][1][0].date()}..{arms['cnn_5m_long'][1][-1].date()} "
             f"({len(arms['cnn_5m_long'][1])} days)",
             f"- val: {val_days[0].date()}..{val_days[-1].date()} ({len(val_days)} days)",
             f"- test: {test_days[0].date()}..{test_days[-1].date()} ({len(test_days)} days)", "",
             md_table(scores), "",
             "| check | passed | detail |", "|---|---|---|"]
    lines += [f"| {c['check']} ({c['interval']}) | {'yes' if c['passed'] else 'NO'} | {c['detail']} |" for c in checks]
    lines += [f"| morning close from 5m equals 1m on test days | {'yes' if same_base['5m'] else 'NO'} | |", ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines))
    (OUT / "split.json").write_text(json.dumps({"train": [str(d.date()) for d in short_train],
                                                "val": [str(d.date()) for d in val_days],
                                                "test": [str(d.date()) for d in test_days]}, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
