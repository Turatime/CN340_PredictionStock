import numpy as np, pandas as pd
df = pd.read_csv("sweep_predictions.csv")
df["correct"] = (df.pred == df.y).astype(int); df["base"] = (df.y == 0).astype(int)   # always-not-up correct if y==0
df["gap"] = df.correct - df.base
df["period"] = np.where(df.date <= "2026-10-28", "dev", np.where(df.date <= "2026-11-06", "holdout", "other"))
print("period sizes per slot:\n", df[(df.k==0)&(df.model=="ann")].groupby(["stock","session","period"]).size().unstack())
# sanity: k=0 on the same test days as the team's table (all test days up to 28 Oct)
chk = df[(df.k==0)&(df.period=="dev")].groupby(["stock","session","model"]).agg(acc=("correct","mean"),base=("base","mean"),n=("y","size"))
print((chk*[100,100,1]).round(1))
rng = np.random.default_rng(0)
def summarize(sub):  # mean gap pooled
    return sub.gap.mean()*100
out = []
for k in sorted(df.k.unique()):
    r = dict(k=k)
    for per in ["dev", "holdout"]:
        sub = df[(df.k==k)&(df.period==per)]; r[f"{per}_acc"]=sub.correct.mean()*100; r[f"{per}_gap"]=sub.gap.mean()*100; r[f"{per}_n"]=len(sub)
    # paired bootstrap of (k minus k=0) on dev, resampling days
    a = df[(df.k==k)&(df.period=="dev")].set_index(["stock","session","model","date"]).gap
    b = df[(df.k==0)&(df.period=="dev")].set_index(["stock","session","model","date"]).gap
    dd = (a - b).dropna()
    days = dd.reset_index().groupby("date").gap.mean().to_numpy()   # resample by date (days are the independent units)
    bs = [rng.choice(days, len(days)).mean()*100 for _ in range(4000)]
    r["dev_diff_vs_k0"] = dd.mean()*100; r["ci_lo"], r["ci_hi"] = np.percentile(bs,[2.5,97.5])
    ah = df[(df.k==k)&(df.period=="holdout")].set_index(["stock","session","model","date"]).gap
    bh = df[(df.k==0)&(df.period=="holdout")].set_index(["stock","session","model","date"]).gap
    r["holdout_diff_vs_k0"] = (ah-bh).dropna().mean()*100
    out.append(r)
res = pd.DataFrame(out).round(2); print(res.to_string(index=False)); res.to_csv("sweep_summary.csv", index=False)
# per-slot (dev)
ps = df[df.period=="dev"].groupby(["stock","session","k"]).gap.mean().unstack()*100
print(ps.round(1).to_string())
