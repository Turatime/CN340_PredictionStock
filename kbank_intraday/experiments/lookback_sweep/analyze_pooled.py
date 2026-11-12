import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Loma"; plt.rcParams["axes.unicode_minus"] = False
df = pd.read_csv("pooled_predictions.csv")
df["correct"] = (df.pred == df.y).astype(int); df["base"] = (df.y == 0).astype(int); df["gap"] = df.correct - df.base
df["period"] = np.where(df.date <= "2026-10-28", "dev", np.where(df.date <= "2026-11-06", "holdout", "other"))
K = ["stock","session","model","date"]
key = lambda sub: sub.set_index(K).gap
WINS = [20, 35, 50, 0]; VARS = ["sep", "pool", "poolx"]; wn = {0: "expanding"}
rng = np.random.default_rng(0); rows = []
for v in VARS:
    for w in WINS:
        r = dict(var=v, win=w)
        for per in ["dev", "holdout"]:
            s = df[(df["var"]==v)&(df.win==w)&(df.period==per)]; r[f"{per}_acc"]=s.correct.mean()*100; r[f"{per}_gap"]=s.gap.mean()*100; r[f"{per}_n"]=len(s)
        a, b = key(df[(df["var"]==v)&(df.win==w)&(df.period=="dev")]), key(df[(df["var"]=="sep")&(df.win==w)&(df.period=="dev")])
        dd = (a-b).dropna().reset_index().groupby("date").gap.mean().to_numpy()
        bs = [rng.choice(dd, len(dd)).mean()*100 for _ in range(4000)]
        r["dev_diff_vs_sep"]=dd.mean()*100; r["ci_lo"],r["ci_hi"]=np.percentile(bs,[2.5,97.5])
        ah, bh = key(df[(df["var"]==v)&(df.win==w)&(df.period=="holdout")]), key(df[(df["var"]=="sep")&(df.win==w)&(df.period=="holdout")])
        r["holdout_diff_vs_sep"]=(ah-bh).dropna().mean()*100
        rows.append(r)
res = pd.DataFrame(rows).round(2); res.to_csv("pooled_summary.csv", index=False); print(res.to_string(index=False))
# reference: original features, separate, expanding (earlier k=0 run)
ref = pd.read_csv("sweep_predictions.csv"); ref = ref[(ref.k==0)]
ref["gap"] = (ref.pred==ref.y).astype(int) - (ref.y==0).astype(int)
refdev = ref[ref.date<="2026-10-28"].gap.mean()*100; refho = ref[(ref.date>"2026-10-28")&(ref.date<="2026-11-06")].gap.mean()*100
print("reference original features sep expanding: dev gap %.2f holdout gap %.2f" % (refdev, refho))
# per-slot dev gap for poolx vs sep expanding
ps = df[(df.period=="dev")&(df.win==0)].groupby(["stock","session","var"]).gap.mean().unstack()*100; print(ps.round(1))
# plot
fig, ax = plt.subplots(1, 2, figsize=(14, 5.6)); x = np.arange(len(WINS)); w = 0.26; col = {"sep":"#8a8c8d","pool":"#397298","poolx":"#e0a030"}
lab = {"sep":"แยกโมเดล (ฟีเจอร์ร่วม)","pool":"รวม + ธง","poolx":"รวม + ธง + ตัวคูณ"}
a = ax[0]
for j, v in enumerate(VARS):
    sub = res[res["var"]==v].set_index("win").loc[WINS]; a.bar(x+(j-1)*w, sub.dev_gap, w, color=col[v], label=lab[v])
a.axhline(refdev, color="black", ls="--", lw=1, label=f"โมเดลเดิม (ฟีเจอร์เดิม, expanding) {refdev:.1f}")
a.axhline(0, color="red", lw=1.2); a.set_xticks(x); a.set_xticklabels([wn.get(k, f"{k} วัน") for k in WINS])
a.set_ylabel("accuracy ลบ baseline (จุด %)"); a.set_title("ช่วงเลือก (DEV ถึง 28 ต.ค.): เทียบ baseline 'ไม่ขึ้นทุกวัน' (0 = เท่า baseline)", fontsize=11); a.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
b = ax[1]
for j, v in enumerate(["pool","poolx"]):
    sub = res[res["var"]==v].set_index("win").loc[WINS]; xx = x+(j-0.5)*w*1.3
    b.bar(xx, sub.dev_diff_vs_sep, w*1.2, color=col[v], label=lab[v])
    b.errorbar(xx, sub.dev_diff_vs_sep, yerr=[sub.dev_diff_vs_sep-sub.ci_lo, sub.ci_hi-sub.dev_diff_vs_sep], fmt="none", ecolor="black", capsize=4)
b.axhline(0, color="red", lw=1.2); b.set_xticks(x); b.set_xticklabels([wn.get(k, f"{k} วัน") for k in WINS])
b.set_ylabel("ต่างจากแยกโมเดล (จุด %)"); b.set_title("การรวมโมเดลช่วยไหม (DEV): ต่างจากโมเดลแยกที่ใช้จำนวนวันเท่ากัน\nแถบดำ = ช่วงเชื่อมั่น 95%", fontsize=11); b.legend(fontsize=8)
fig.suptitle("โมเดลรวม morning/afternoon และจำนวนวันที่ใช้เรียน (Logistic + ANN, 4 ช่อง)", fontsize=13); plt.tight_layout(); plt.savefig("pooled.png", dpi=150); print("saved")
