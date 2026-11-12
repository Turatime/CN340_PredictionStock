import sys, warnings, itertools
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
REPO, OUT = sys.argv[1], sys.argv[2]; sys.path.insert(0, REPO)
from dataset import build
SEEDS = [0,1,2,3,4]; WINS = [20, 35, 50, 0]; VARS = ["sep", "pool", "poolx"]; MIN_TRAIN = 35

def oversample(X, y, rng):
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(i1) == 0 or len(i0) == 0: return X, y
    small, big = (i1, i0) if len(i1) < len(i0) else (i0, i1)
    extra = rng.choice(small, size=len(big) - len(small), replace=True)
    keep = np.concatenate([big, small, extra]); return X[keep], y[keep]
def logreg(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    return LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000).fit(sc.transform(Xtr), ytr).predict_proba(sc.transform(Xte))[:, 1]
def ann(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr); A, B = sc.transform(Xtr), sc.transform(Xte); ps = []
    for sd in SEEDS:
        Xo, yo = oversample(A, ytr, np.random.default_rng(sd))
        ps.append(MLPClassifier(hidden_layer_sizes=(8,), alpha=0.1, max_iter=500, random_state=sd).fit(Xo, yo).predict_proba(B)[:, 1])
    return np.mean(ps, axis=0)

def shared_table(s):
    """One row per (day, session) with the 4 shared features. Position i = day index in s."""
    mr = (s.m_close / s.m_open - 1).to_numpy(); ar = (s.a_close / s.a_open - 1).to_numpy()
    mg = ((s.m_high - s.m_low) / s.m_open).to_numpy(); ag = ((s.a_high - s.a_low) / s.a_open).to_numpy()
    mv, av = s.m_vol.to_numpy(float), s.a_vol.to_numpy(float)
    rows = []
    for i in range(7, len(s)):
        # afternoon target: preceding = today's morning
        rows.append(dict(date=s.index[i], i=i, sess=1, f1=mr[i], f2=mg[i], f3=mv[i] / mv[i-5:i].mean(), f4=ar[i-1], y=int(s.y_a.iloc[i])))
        # morning target: preceding = yesterday's afternoon (volume baseline = the 5 afternoons before that)
        rows.append(dict(date=s.index[i], i=i, sess=0, f1=ar[i-1], f2=ag[i-1], f3=av[i-1] / av[i-6:i-1].mean(), f4=mr[i-1], y=int(s.y_m.iloc[i])))
    return pd.DataFrame(rows)

def job(args):
    stock, var, win = args
    d = build(f"{REPO}/data/{stock}_5m.csv"); R = shared_table(d["summary"])
    test_dates = {1: set(map(str, d["afternoon"]["dates"][MIN_TRAIN:])), 0: set(map(str, d["morning"]["dates"][MIN_TRAIN:]))}
    R["ds"] = R.date.astype(str); days = sorted(R.ds.unique()); out = []
    for t in days:
        for sess in (0, 1):
            if t not in test_dates[sess]: continue
            past = [x for x in days if x < t]; use = past if win == 0 else past[-win:]
            tr = R[R.ds.isin(use)] if var != "sep" else R[R.ds.isin(use) & (R.sess == sess)]
            te = R[(R.ds == t) & (R.sess == sess)]
            assert tr.ds.max() < t                      # no future data in training
            def mk(df):
                X = df[["f1", "f2", "f3", "f4"]].to_numpy()
                if var == "pool": X = np.column_stack([X, df.sess.to_numpy()])
                if var == "poolx": X = np.column_stack([X, df.sess.to_numpy(), X * df.sess.to_numpy()[:, None]])
                return X
            for mname, f in [("logreg", logreg), ("ann", ann)]:
                p = f(mk(tr), tr.y.to_numpy(), mk(te))[0]
                out.append(dict(stock=stock, session="afternoon" if sess else "morning", var=var, win=win, model=mname, date=t,
                                y=int(te.y.iloc[0]), pred=int(p > 0.5), prob=float(p), n_train=len(tr)))
    return out

if __name__ == "__main__":
    jobs = list(itertools.product(["ADVANC", "KBANK"], VARS, WINS))
    with Pool() as pool: res = pool.map(job, jobs)
    df = pd.DataFrame([r for rr in res for r in rr]); df.to_csv(f"{OUT}/pooled_predictions.csv", index=False); print("rows", len(df))
