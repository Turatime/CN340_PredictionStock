"""Look-back sweep (see PREDECLARED.txt). Read-only use of the team's dataset.py / run_wfv.py logic."""
import sys, warnings, itertools
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
REPO = sys.argv[1]; OUT = sys.argv[2]
sys.path.insert(0, REPO)
from dataset import build
MIN_TRAIN = 35; SEEDS = [0, 1, 2, 3, 4]; KS = [0, 1, 2, 3, 5, 10, 20]

def oversample(X, y, rng):
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(i1) == 0 or len(i0) == 0: return X, y
    small, big = (i1, i0) if len(i1) < len(i0) else (i0, i1)
    extra = rng.choice(small, size=len(big) - len(small), replace=True)
    keep = np.concatenate([big, small, extra]); return X[keep], y[keep]
def logreg(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000).fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1]
def ann(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr); A, B = sc.transform(Xtr), sc.transform(Xte); ps = []
    for sd in SEEDS:
        Xo, yo = oversample(A, ytr, np.random.default_rng(sd))
        m = MLPClassifier(hidden_layer_sizes=(8,), alpha=0.1, max_iter=500, random_state=sd).fit(Xo, yo)
        ps.append(m.predict_proba(B)[:, 1])
    return np.mean(ps, axis=0)

def extras(s, k):
    """ret_k, rng_k per daily row of s (index = date). NaN where fewer than k prior days exist."""
    n = len(s); ret = np.full(n, np.nan); rng = np.full(n, np.nan)
    dayrng = ((s[["m_high", "a_high"]].max(axis=1) - s[["m_low", "a_low"]].min(axis=1)) / s.a_close).to_numpy()
    for i in range(k, n):
        ret[i] = s.a_close.iloc[i - 1] / s.m_open.iloc[i - k] - 1
        rng[i] = dayrng[i - k:i].mean()
    return pd.Series(ret, s.index), pd.Series(rng, s.index)

def job(args):
    stock, session, k = args
    d = build(f"{REPO}/data/{stock}_5m.csv"); s = d["summary"]; sl = d[session]
    dates, X, y = sl["dates"], sl["X"], sl["y"]
    if k > 0:
        r, g = extras(s, k)
        X = np.column_stack([X, r.loc[dates].to_numpy(), g.loc[dates].to_numpy()])
    valid = ~np.isnan(X).any(axis=1)
    rows = []
    for start in range(MIN_TRAIN, len(y)):
        tr = np.array([i for i in range(start) if valid[i]]); te = np.array([start])
        if not valid[start]: continue
        for mname, f in [("logreg", logreg), ("ann", ann)]:
            p = f(X[tr], y[tr], X[te])[0]
            rows.append(dict(stock=stock, session=session, k=k, model=mname, date=str(dates[start]),
                             y=int(y[start]), pred=int(p > 0.5), prob=float(p), n_train=int(len(tr))))
    return rows

if __name__ == "__main__":
    jobs = list(itertools.product(["ADVANC", "KBANK"], ["morning", "afternoon"], KS))
    with Pool() as pool: res = pool.map(job, jobs)
    df = pd.DataFrame([r for rr in res for r in rr]); df.to_csv(f"{OUT}/sweep_predictions.csv", index=False)
    print(df.groupby(["k", "model"]).size().head(), len(df))
