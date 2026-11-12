import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Loma"; plt.rcParams["axes.unicode_minus"] = False
r = pd.read_csv("sweep_summary.csv"); x = np.arange(len(r))
lab = [f"k={int(k)}\n{g:+.1f}".replace("-", "−" if False else "-") for k, g in zip(r.k, r.dev_gap)]
fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
a = ax[0]
col = ["#8a8c8d" if k == 0 else "#397298" for k in r.k]
a.bar(x, r.dev_diff_vs_k0, color=col)
a.errorbar(x, r.dev_diff_vs_k0, yerr=[r.dev_diff_vs_k0 - r.ci_lo, r.ci_hi - r.dev_diff_vs_k0], fmt="none", ecolor="#e0a030", capsize=5, lw=2)
a.axhline(0, color="red", lw=1.2); a.set_xticks(x); a.set_xticklabels([f"k={int(k)}" for k in r.k])
a.set_ylabel("ต่างจาก k=0 (จุด %)")
a.set_title("ช่วงเลือก (DEV) ทดสอบถึง 28 ต.ค. n=332\nแถบส้ม = ช่วงเชื่อมั่น 95%  (คร่อมเลข 0 = ไม่ต่างจาก k=0)", fontsize=11)
for i, v in enumerate(r.dev_diff_vs_k0):
    a.text(i, r.ci_hi.iloc[i] + 0.4, f"{v:+.1f}", ha="center", fontsize=9)
b = ax[1]
b.bar(x, r.holdout_diff_vs_k0, color=col); b.axhline(0, color="red", lw=1.2)
b.set_xticks(x); b.set_xticklabels([f"k={int(k)}" for k in r.k])
b.set_title("ช่วงตรวจซ้ำ (HOLDOUT) 29 ต.ค. ถึง 6 พ.ย.\nn=56 มีแค่ 7 วัน จึงเชื่อถือน้อยมาก", fontsize=11)
for i, v in enumerate(r.holdout_diff_vs_k0):
    b.text(i, v + (0.5 if v >= 0 else -0.5), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
fig.suptitle("เพิ่มข้อมูลย้อนหลัง k วัน แล้วดีขึ้นกว่าเดิม (k=0) ไหม  (Logistic + ANN, 4 ช่อง)", fontsize=13)
fig.text(0.5, 0.01, "ทุก k ยังต่ำกว่า baseline 'ไม่ขึ้นทุกวัน' ใน DEV (ช่องว่างกับ baseline: " + ", ".join(f"k={int(k)}: {g:.1f}" for k, g in zip(r.k, r.dev_gap)) + ")", ha="center", fontsize=9)
plt.tight_layout(rect=[0, 0.04, 1, 0.95]); plt.savefig("lookback_sweep.png", dpi=150); print("ok")
