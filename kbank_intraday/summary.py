"""Collect every run into tidy tables: results/summary_long.csv and results/SUMMARY.md."""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CONFIGS = ["expanding_block5", "expanding_block1", "rolling35_block5", "rolling35_block1", "tuned_expanding_block1"]
MODELS = ["logreg", "ann", "cnn"]
BASES = ["always_not_up", "always_up", "prev_label", "random_by_train_share", "coin_flip"]
LABEL = {"expanding_block5": "ขยาย/ทุก5วัน (รอบแรก)", "expanding_block1": "ขยาย/ทุกเซสชัน (ตัวหลัก)",
         "rolling35_block5": "เลื่อน35/ทุก5วัน", "rolling35_block1": "เลื่อน35/ทุกเซสชัน", "tuned_expanding_block1": "ขยาย/ทุกเซสชัน+จูน"}

rows = []
for cfg in CONFIGS:
    for tk in ["KBANK", "ADVANC"]:
        p = RES / cfg / f"{tk}_results.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        for sess in ["afternoon", "morning"]:
            for m in MODELS + BASES:
                v = r[sess][m]
                rows.append(dict(config=cfg, ticker=tk, session=sess, name=m, kind="model" if m in MODELS else "baseline",
                                 n=v["n"], acc=v["acc"], acc_fold_mean=v["acc_fold_mean"], acc_fold_min=v["acc_fold_min"],
                                 acc_fold_max=v["acc_fold_max"], precision=v.get("precision"), recall=v.get("recall"), f1_up=v.get("f1_up")))
df = pd.DataFrame(rows)
df.to_csv(RES / "summary_long.csv", index=False)

pct = lambda x: "-" if pd.isna(x) else f"{100 * x:.1f}"
out = ["# สรุปผลทุกแบบ (สร้างอัตโนมัติจาก summary.py)\n",
       "ตัวเลขเป็น % ของวันทดสอบทั้งหมด (accuracy แบบรวม) ยกเว้นที่ระบุ · baseline ที่ใช้เทียบ accuracy = ตัวที่สูงสุดในกลุ่ม baseline · "
       "baseline ที่ใช้เทียบ F1 ของคลาส 'ขึ้น' = ตัวที่สูงสุดในกลุ่ม baseline ที่ทำนายได้ (always_up, always_not_up, prev_label)\n"]
for tk in ["KBANK", "ADVANC"]:
    for sess in ["afternoon", "morning"]:
        sub = df[(df.ticker == tk) & (df.session == sess)]
        if sub.empty:
            continue
        n = int(sub.n.iloc[0])
        out.append(f"\n## {tk} · {'รอบบ่าย' if sess == 'afternoon' else 'รอบเช้า'} (วันทดสอบ {n} วัน)\n")
        out.append("### Accuracy รวม (ค่าเฉลี่ยของ fold ในวงเล็บ)\n")
        out.append("| | " + " | ".join(LABEL[c] for c in CONFIGS if c in set(sub.config)) + " |")
        out.append("|---|" + "---|" * len(set(sub.config)))
        for nm in MODELS + BASES:
            cells = []
            for c in CONFIGS:
                x = sub[(sub.config == c) & (sub.name == nm)]
                if not x.empty:
                    cells.append(f"{pct(x.acc.iloc[0])} ({pct(x.acc_fold_mean.iloc[0])})")
            out.append(f"| {nm} | " + " | ".join(cells) + " |")
        out.append("\n### F1 ของคลาส 'ขึ้น' (%)\n")
        out.append("| | " + " | ".join(LABEL[c] for c in CONFIGS if c in set(sub.config)) + " |")
        out.append("|---|" + "---|" * len(set(sub.config)))
        for nm in MODELS + ["always_up", "always_not_up", "prev_label"]:
            cells = []
            for c in CONFIGS:
                x = sub[(sub.config == c) & (sub.name == nm)]
                if not x.empty:
                    cells.append(pct(x.f1_up.iloc[0]))
            out.append(f"| {nm} | " + " | ".join(cells) + " |")

# verdict table: best model vs best baseline, in days
out.append("\n## โมเดลที่ดีที่สุด เทียบ baseline ที่แข็งที่สุด (ส่วนต่างเป็นจำนวนวัน)\n")
out.append("| หุ้น/เซสชัน | แบบ | accuracy: โมเดลดีสุด | accuracy: baseline ดีสุด | ต่าง (วัน) | F1: โมเดลดีสุด | F1: baseline ดีสุด |")
out.append("|---|---|---|---|---|---|---|")
for tk in ["KBANK", "ADVANC"]:
    for sess in ["afternoon", "morning"]:
        for c in CONFIGS:
            s = df[(df.ticker == tk) & (df.session == sess) & (df.config == c)]
            if s.empty:
                continue
            m = s[s.kind == "model"].sort_values("acc", ascending=False).iloc[0]
            b = s[s.kind == "baseline"].sort_values("acc", ascending=False).iloc[0]
            mf = s[s.kind == "model"].sort_values("f1_up", ascending=False).iloc[0]
            bf = s[s.name.isin(["always_up", "always_not_up", "prev_label"])].sort_values("f1_up", ascending=False).iloc[0]
            days = (m.acc - b.acc) * m.n
            out.append(f"| {tk} {'บ่าย' if sess == 'afternoon' else 'เช้า'} | {LABEL[c]} | {m['name']} {pct(m.acc)} | {b['name']} {pct(b.acc)} | {days:+.1f} | "
                       f"{mf['name']} {pct(mf.f1_up)} | {bf['name']} {pct(bf.f1_up)} |")
(RES / "SUMMARY.md").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out[-30:]))
