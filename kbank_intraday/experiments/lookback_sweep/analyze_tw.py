import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Loma"; plt.rcParams["axes.unicode_minus"] = False
df = pd.read_csv("trainwindow_predictions.csv")
df["correct"] = (df.pred == df.y).astype(int); df["base"] = (df.y == 0).astype(int); df["gap"] = df.correct - df.base
df["period"] = np.where(df.date <= "2026-10-28", "dev", np.where(df.date <= "2026-11-06", "holdout", "other"))
order = [15, 20, 25, 35, 50, 70, 0]; name = {0: "expanding"}; nm = lambda w: name.get(w, f"{w} วัน")
# sanity: expanding must equal earlier k=0 run
k0 = pd.read_csv("sweep_predictions.csv"); k0 = k0[k0.k == 0]
m = df[df.win == 0].merge(k0, on=["stock","session","model","date"], suffixes=("","_k0"))
print("expanding == earlier k=0 predictions:", (m.pred == m.pred_k0).all(), len(m))
rng = np.random.default_rng(0); rows = []
def key(sub): return sub.set_index(["stock","session","model","date"]).gap
for w in order:
    r = dict(win=w)
    for per in ["dev","holdout"]:
        s = df[(df.win==w)&(df.period==per)]; r[f"{per}_acc"]=s.correct.mean()*100; r[f"{per}_gap"]=s.gap.mean()*100
    a, b = key(df[(df.win==w)&(df.period=="dev")]), key(df[(df.win==0)&(df.period=="dev")])
    dd = (a-b).dropna().reset_index().groupby("date").gap.mean().to_numpy()
    bs = [rng.choice(dd, len(dd)).mean()*100 for _ in range(4000)]
    r["dev_diff_vs_exp"]=dd.mean()*100; r["ci_lo"],r["ci_hi"]=np.percentile(bs,[2.5,97.5])
    ah, bh = key(df[(df.win==w)&(df.period=="holdout")]), key(df[(df.win==0)&(df.period=="holdout")])
    r["holdout_diff_vs_exp"]=(ah-bh).dropna().mean()*100
    rows.append(r)
res = pd.DataFrame(rows).round(2); print(res.to_string(index=False)); res.to_csv("trainwindow_summary.csv", index=False)
# folds = blocks of 5 test days (dev+holdout days, not blind day)
days = sorted(d for d in df.date.unique() if d <= "2026-11-06"); fold = {d: i//5+1 for i, d in enumerate(days)}
df2 = df[df.date <= "2026-11-06"].copy(); df2["fold"] = df2.date.map(fold)
hm = df2.groupby(["win","fold"]).correct.mean().unstack().loc[order]*100
bm = df2[df2.win==0].groupby("fold").base.mean()*100
print(hm.round(0).to_string()); print("baseline per fold:", bm.round(0).to_dict())
fr = {f: (min(d for d in days if fold[d]==f)[5:], max(d for d in days if fold[d]==f)[5:]) for f in sorted(set(fold.values()))}
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios":[1,1.35]})
a = ax[0]; x = np.arange(len(order))
col = ["#8a8c8d" if w == 0 else "#397298" for w in order]
a.bar(x, res.dev_diff_vs_exp, color=col)
a.errorbar(x, res.dev_diff_vs_exp, yerr=[res.dev_diff_vs_exp-res.ci_lo, res.ci_hi-res.dev_diff_vs_exp], fmt="none", ecolor="#e0a030", capsize=5, lw=2)
a.axhline(0, color="red", lw=1.2); a.set_xticks(x); a.set_xticklabels([nm(w) for w in order], fontsize=9)
a.set_ylabel("ต่างจาก expanding (จุด %)")
a.set_title("จำนวนวันที่ใช้เรียน เทียบกับใช้ทั้งหมด (DEV ถึง 28 ต.ค.)\nแถบส้ม = ช่วงเชื่อมั่น 95%", fontsize=11)
for i, v in enumerate(res.dev_diff_vs_exp): a.text(i, res.ci_hi.iloc[i]+0.4, f"{v:+.1f}", ha="center", fontsize=9)
hm.loc["baseline (ไม่ขึ้นทุกวัน)"] = bm.values
b = ax[1]; im = b.imshow(hm.values, cmap="RdYlGn", vmin=20, vmax=90, aspect="auto")
b.set_yticks(range(len(hm))); b.set_yticklabels([nm(w) if w in name or isinstance(w, (int, np.integer)) else w for w in hm.index], fontsize=9)
b.set_xticks(range(hm.shape[1])); b.set_xticklabels([f"{f}\n{fr[f][0]}" for f in hm.columns], fontsize=8)
b.set_xlabel("fold (ทีละ 5 วันทดสอบ) ตัวเลขใต้ = วันที่เริ่ม"); 
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]): b.text(j, i, f"{hm.values[i,j]:.0f}", ha="center", va="center", fontsize=8)
b.set_title("accuracy (%) ในแต่ละ fold  (ทุกโมเดล 4 ช่อง รวมกัน)", fontsize=11)
fig.suptitle("เรียนจากกี่วันดีที่สุด (Logistic + ANN, 4 ช่อง)", fontsize=13)
plt.tight_layout(); plt.savefig("trainwindow.png", dpi=150); print("saved")
