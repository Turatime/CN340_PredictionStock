"""Shadow experiment: candlestick PICTURE -> small 2-D CNN -> "session up / not up" (walk-forward).
Settings are fixed in PREDECLARED_CANDLE_CNN.txt. Nothing here touches results/blind_test/.

Run (on the Mac, inside the team's kbank_intraday folder with the venv that has torch):
    python3 run_candle_cnn.py --repo . --out candle_out            # full run
    python3 run_candle_cnn.py --repo . --out candle_out --stub     # quick pipeline test, no torch (logistic on pixels)
    python3 run_candle_cnn.py --repo . --out candle_out --seeds 1  # faster, but NOT the predeclared setting
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

P = argparse.ArgumentParser()
P.add_argument("--repo", default=".")          # folder that contains dataset.py and data/
P.add_argument("--out", default="candle_out")
P.add_argument("--stub", action="store_true")
P.add_argument("--seeds", type=int, default=3)
P.add_argument("--stocks", default="ADVANC,KBANK")
A = P.parse_args()
sys.path.insert(0, str(Path(A.repo).resolve()))
from dataset import build, load_bars, _session, _grid_sequence, MORNING, AFTERNOON, MORN_GRID, AFT_GRID  # noqa

MIN_TRAIN, H, W_BARS = 35, 32, 31
PRICE_ROWS, VOL_ROWS = 26, 6
EPOCHS, BATCH, LR, WD = 40, 32, 1e-3, 1e-2


def render(seq):
    """seq: (31,5) = open, high, low, close, volume  ->  (32, 93) float image."""
    img = np.zeros((H, 3 * W_BARS), dtype=np.float32)
    lo, hi = seq[:, 2].min(), seq[:, 1].max()
    span = hi - lo

    def row(p):
        return PRICE_ROWS // 2 if span <= 0 else int(round((hi - p) / span * (PRICE_ROWS - 1)))
    vmax = seq[:, 4].max()
    for i, (o, h, l, c, v) in enumerate(seq):
        x = 3 * i
        img[row(h):row(l) + 1, x + 1] = 1.0                                   # wick
        r0, r1 = sorted((row(o), row(c)))
        img[r0:r1 + 1, x:x + 3] = 1.0 if c > o else 0.5                        # body (up = bright, down = grey)
        if vmax > 0:
            hv = int(round(v / vmax * VOL_ROWS))
            if hv > 0:
                img[H - hv:H, x:x + 2] = 0.6                                   # volume
    return img


def build_rows(ticker):
    path = Path(A.repo) / "data" / f"{ticker}_5m.csv"
    d = build(path)
    s = d["summary"]
    bars = load_bars(path)
    day_df = {dt: g for dt, g in bars.groupby("date")}
    dates = list(s.index)
    rows = []
    for i, dt in enumerate(dates):
        g = day_df[dt]
        m = _grid_sequence(g, MORN_GRID)                                       # (31,5) today's morning
        rows.append(dict(date=dt, sess=1, img=render(m), y=int(s.y_a.loc[dt])))
        if i > 0:
            prev = day_df[dates[i - 1]]
            a = _grid_sequence(prev, AFT_GRID)[-W_BARS:]                       # last 31 bars of previous afternoon
            rows.append(dict(date=dt, sess=0, img=render(a), y=int(s.y_m.loc[dt])))
    test_dates = {1: set(d["afternoon"]["dates"][MIN_TRAIN:]), 0: set(d["morning"]["dates"][MIN_TRAIN:])}
    return rows, test_dates


def fit_predict_stub(Xtr, ftr, ytr, Xte, fte):
    from sklearn.linear_model import LogisticRegression
    f = lambda X, fl: np.c_[X.reshape(len(X), -1), fl]
    m = LogisticRegression(C=0.01, class_weight="balanced", max_iter=300).fit(f(Xtr, ftr), ytr)
    return m.predict_proba(f(Xte, fte))[:, 1]


def make_torch():
    import torch, torch.nn as nn
    torch.set_num_threads(2)

    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()
            def blk(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
            self.f = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64))
            self.drop = nn.Dropout(0.3)
            self.fc = nn.Linear(65, 1)

        def forward(self, x, flag):
            z = self.f(x).mean(dim=(2, 3))
            return self.fc(torch.cat([self.drop(z), flag[:, None]], 1)).squeeze(1)

    def fit_predict(Xtr, ftr, ytr, Xte, fte):
        Xt = torch.tensor(Xtr)[:, None]; Ft = torch.tensor(ftr, dtype=torch.float32); Yt = torch.tensor(ytr, dtype=torch.float32)
        Xe = torch.tensor(Xte)[:, None]; Fe = torch.tensor(fte, dtype=torch.float32)
        npos = max(int(ytr.sum()), 1); pw = torch.tensor((len(ytr) - ytr.sum()) / npos, dtype=torch.float32)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        ps = []
        for sd in range(A.seeds):
            torch.manual_seed(sd); g = torch.Generator().manual_seed(sd)
            net = SmallCNN(); opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
            n = len(Yt)
            for _ in range(EPOCHS):
                net.train(); perm = torch.randperm(n, generator=g)
                for b in range(0, n, BATCH):
                    idx = perm[b:b + BATCH]
                    if len(idx) < 2:
                        continue                      # BatchNorm needs >= 2 samples
                    opt.zero_grad(); loss = lossf(net(Xt[idx], Ft[idx]), Yt[idx]); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                ps.append(torch.sigmoid(net(Xe, Fe)).numpy())
        return np.mean(ps, axis=0)

    n_par = sum(p.numel() for p in SmallCNN().parameters())
    print("parameters:", n_par, "(expected 23586 incl. flag weight)")
    return fit_predict


def main():
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    fit_predict = fit_predict_stub if A.stub else make_torch()
    recs = []
    for tk in A.stocks.split(","):
        rows, tdates = build_rows(tk)
        all_test = sorted(tdates[0] | tdates[1])
        t0 = time.time()
        for k, t in enumerate(all_test):
            tr = [r for r in rows if r["date"] < t]
            te = [r for r in rows if r["date"] == t and t in tdates[r["sess"]]]
            if not te:
                continue
            assert max(r["date"] for r in tr) < t                     # no future data in training
            ytr = np.array([r["y"] for r in tr])
            assert 0 < ytr.sum() < len(ytr)
            Xtr = np.stack([r["img"] for r in tr]); ftr = np.array([r["sess"] for r in tr], float)
            Xte = np.stack([r["img"] for r in te]); fte = np.array([r["sess"] for r in te], float)
            p = fit_predict(Xtr, ftr, ytr, Xte, fte)
            for r, pi in zip(te, p):
                recs.append(dict(stock=tk, session="afternoon" if r["sess"] else "morning", date=str(t), y=r["y"],
                                 pred=int(pi > 0.5), prob=float(pi), n_train=len(tr)))
            print(f"{tk} {t} ({k+1}/{len(all_test)}) n_train={len(tr)}  {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(recs).to_csv(out / "candle_predictions.csv", index=False)       # saved after every stock
    print("done ->", out / "candle_predictions.csv")


if __name__ == "__main__":
    main()
