"""Step E: REPORT.md, the architecture diagram (sizes read from the real model) and example
input images of both stocks.

    python -m task1_cnn.report
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from task1_cnn import data as D  # noqa: E402
from task1_cnn.model import CandleCNN, Config, n_params  # noqa: E402
from task1_ml import core as C  # noqa: E402

ROOT = Path(__file__).resolve().parent / "results"
TH = {"morning": "เช้า", "afternoon": "บ่าย"}


def layer_shapes(cfg: Config = Config()) -> list:
    """(name, output shape C x H x W, parameters) of every layer, from a forward pass."""
    m = CandleCNN(cfg).eval()
    x = torch.zeros(1, 1, 32, 3 * cfg.n_bars)
    rows = [("Input", tuple(x.shape[1:]), 0)]
    for mod in list(m.features) + list(m.head):
        x = mod(x)
        rows.append((mod.__class__.__name__, tuple(x.shape[1:]), sum(p.numel() for p in mod.parameters())))
    return rows


def diagram(path: Path, cfg: Config = Config()):
    rows = layer_shapes(cfg)
    # one box per Conv block output and per pooling output
    keep = [r for r in rows if r[0] in ("Input", "BatchNorm2d", "MaxPool2d", "AdaptiveAvgPool2d", "Linear")]
    fig, ax = plt.subplots(figsize=(13, 4.2))
    x = 0.0
    convs = iter([r for r in rows if r[0] == "Conv2d"])
    for name, shape, _ in keep:
        if len(shape) == 3:
            c, h, w = shape
            bw, bh = 0.25 + 0.12 * np.log2(c + 1), 0.6 + h / 12
            depth = w / 45
        else:
            c, h, w = shape[0], 1, 1
            bw, bh, depth = 0.25 + 0.12 * np.log2(c + 1), 0.4, 0.0
        if name == "BatchNorm2d":
            conv = next(convs)
            title = f"Conv 3x3, {conv[1][0]}\n+BN+ReLU\n({conv[2] + sum(r[2] for r in rows if r[0] == 'BatchNorm2d' and r[1] == shape)} par.)"
            color = "#6a9fd8"
        elif name == "MaxPool2d":
            title, color = "MaxPool 2x2\n(0 par.)", "#f2b45c"
        elif name == "AdaptiveAvgPool2d":
            title, color = "Global Avg\nPool (0 par.)", "#f2b45c"
        elif name == "Linear":
            title, color = f"Dropout {cfg.dropout}\n+ Linear\n({rows[-1][2]} par.)", "#8cc68c"
        else:
            title, color = "Input image\n0/1, 1 channel", "#cccccc"
        for k in range(3 if depth else 1):  # a little 3D stack
            ax.add_patch(Rectangle((x + k * 0.06 * depth, k * 0.06 * depth), bw, bh, fc=color, ec="black", lw=0.8))
        size = "x".join(map(str, shape))
        ax.text(x + bw / 2, -0.35, size, ha="center", va="top", fontsize=9, fontweight="bold")
        ax.text(x + bw / 2, bh + 0.3, title, ha="center", va="bottom", fontsize=8)
        x += bw + 0.55
        if name != "Linear":
            ax.annotate("", xy=(x - 0.12, bh / 2 - 0.1), xytext=(x - 0.45, bh / 2 - 0.1),
                        arrowprops=dict(arrowstyle="->", lw=1))
    ax.text(x - 0.3, 0.2, "move\n(bps)", fontsize=9)
    total = n_params(CandleCNN(cfg))
    ax.set_title(f"CandleCNN (default = SmallCNN): {total:,} parameters; sizes are channels x height x width, "
                 f"from a forward pass of the code", fontsize=10)
    ax.set_xlim(-0.2, x + 0.6)
    ax.set_ylim(-1.0, 6.2)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def examples(path: Path, day: str = "2026-10-20"):
    fig, axes = plt.subplots(2, 2, figsize=(11, 4.6))
    for i, t in enumerate(C.TICKERS):
        for j, r in enumerate(C.ROUNDS):
            meta, X = D.load(t, r, 30)
            fc = meta[meta["forecast"]].set_index("date")
            d = pd.Timestamp(day)
            k = int(np.where((meta["date"] == d) & meta["forecast"])[0][0])
            ax = axes[i, j]
            ax.imshow(np.asarray(X[k]), cmap="gray_r", aspect="auto", interpolation="nearest")
            row = fc.loc[d]
            ax.set_title(f"{t} {r}: image at {row['t']} of {row['image_day'].date()} | base {row['base']:.1f} "
                         f"-> target {row['y_price']:.1f}", fontsize=8)
            ax.set_xticks([0, 44, 89])
            ax.set_xticklabels(["oldest bar", "", "latest bar"], fontsize=7)
            ax.set_yticks([0, 25, 31])
            ax.set_yticklabels(["high", "price | volume", ""], fontsize=7)
    fig.suptitle("Forecast-time input images (32 x 90 pixels, 30 bars of 5m, one session only)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


CURRENT = {"ADVANC": "ML (advanc/ml/task1_session/predict.py)", "KBANK": "naive"}


def decide(summary: pd.DataFrame) -> list:
    """Apply DECISION.md: the CNN is sent only if it beats naive by more than 1 SE, beats the best
    ML on the same 184 days, and is not worse than naive on the 10 untouched days."""
    out = []
    for r in summary.itertuples():
        beats_naive = bool(r.ratio < 1 - r.se)
        beats_ml = bool(r.ratio < getattr(r, "ml_ratio", np.inf))
        live_ok = bool(r.live_ratio <= 1.0)
        ok = beats_naive and beats_ml and live_ok
        out.append({"ticker": r.ticker, "round": r.round, "beats_naive": beats_naive, "beats_ml": beats_ml,
                    "live_ok": live_ok, "send": "CNN (task1_cnn/predict.py)" if ok else CURRENT[r.ticker]})
    return out


def md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    diagram(ROOT / "architecture.png")
    examples(ROOT / "example_images.png")
    out = ["# Task 1 CNN (แท่งเทียน → พิกเซล): ผล ADVANC และ KBANK", "",
           "สร้างด้วย `python -m task1_cnn.report` ตัวเลขทุกตัวมาจากไฟล์ใน `results/` วิธีทำอยู่ที่ [FLOW.md](../FLOW.md)", "",
           "ตัววัด: `ratio = RMSE ของราคาที่ส่ง (ปัด tick) ÷ RMSE ของ naive` บนวันเดียวกัน ต่ำกว่า 1 = ดีกว่า naive",
           "184 วัน (20 ม.ค.–28 ต.ค. 2026) 5 fold และ 10 วันไม่แตะ (29 ต.ค.–11 พ.ย.) ชุดเดียวกับ `task1_ml`", ""]
    wdir = ROOT / "window" / "full"
    if (wdir / "chosen.json").exists():
        chosen = json.loads((wdir / "chosen.json").read_text())
        sc = pd.read_csv(wdir / "scores.csv")
        out += ["## A. จำนวนวัน train (W)", "",
                "ตรึงโมเดลค่าตั้งต้น (30 แท่ง 5m, lr 1e-3, 3 seed) เปลี่ยนแค่ W ทายเป็นบล็อก 20 วัน เทรนใหม่ทุกบล็อก",
                "ค่าในตาราง = ratio รวม 184 วัน (CNN ใช้ λ ที่เลือกจาก holdout; ในวงเล็บ = CNN ดิบ λ = 1)", ""]
        order = ["20", "40", "60", "80", "125", "all"]
        rows = []
        for t in C.TICKERS:
            for r in C.ROUNDS:
                g = sc[(sc["ticker"] == t) & (sc["round"] == r) & (sc["fold"].astype(str) == "all")]
                g = g.assign(window=g["window"].astype(str))
                row = {"ชุด": f"{t} {TH[r]}"}
                for w in order:
                    a = g[(g["window"] == w) & (g["arm"] == "cnn")]["ratio"]
                    b = g[(g["window"] == w) & (g["arm"] == "cnn_raw")]["ratio"]
                    row[w] = f"{a.iloc[0]:.3f} ({b.iloc[0]:.3f})" if len(a) else ""
                p = chosen[t][r]
                row["เลือก (ต่ำสุด)"] = f"{p['window']} ({p['ratio']:.3f} ± {p['se']:.3f})"
                row["สั้นสุดใน 1 SE"] = f"{p['window_1se']} ({p['ratio_1se']:.3f})"
                rows.append(row)
        out += [md(pd.DataFrame(rows)), "",
                "กราฟ: " + " · ".join(f"[{t} {TH[r]}](window/full/{t}_{r}.png)" for t in C.TICKERS for r in C.ROUNDS), ""]
    wf = ROOT / "walkforward"
    if (wf / "summary.csv").exists():
        s = pd.read_csv(wf / "summary.csv")
        tune = pd.read_csv(wf / "tuning.csv")
        ch = tune[tune["chosen"]].copy()
        ch["period"] = ch["period"].astype(str)
        tab = ch.pivot_table(index=["ticker", "round"], columns="period", values="config", aggfunc="first").reset_index()
        out += ["## B. จูนต้นแต่ละช่วง (ใน 20 วันก่อนช่วงเท่านั้น)", "",
                "ตัวเลือก: ค่าตั้งต้น, lr 3e-4, width 8, หัว flat (เก็บตำแหน่ง), 15 แท่ง, `train_on=full` (เทรนเฉพาะภาพที่แท่งครบ 30 หรือ 15 แท่ง), "
                "`train_on=forecast` (เทรนด้วยภาพตอนทายวันละ 1 ภาพ) เปลี่ยนจากค่าตั้งต้นเมื่อดีกว่าเกิน 1 SE เท่านั้น", "",
                md(tab.rename(columns={"ticker": "หุ้น", "round": "รอบ"})), "",
                "## C. Walk-forward 5 fold และ D. 10 วันไม่แตะ", ""]
        cols = ["ticker", "round", "window", "fold1", "fold2", "fold3", "fold4", "fold5", "ratio", "se", "raw_ratio",
                "dm_p_vs_naive", "hit_when_moved", "days_moved", "passes", "live_ratio"]
        extra = [c for c in ("ml_model", "ml_ratio", "dm_p_vs_ml") if c in s.columns]
        out += [md(s[cols + extra]), "",
                "- `ratio` รวม 184 วัน, `se` = SE ของ 5 fold, `raw_ratio` = CNN ไม่หด (λ = 1)",
                "- `dm_p_vs_naive` / `dm_p_vs_ml`: Diebold–Mariano แบบด้านเดียว ค่าต่ำ = CNN ดีกว่า",
                "- `passes`: ratio < 1 − SE (เกณฑ์เดียวกับ ML)",
                "- `hit_when_moved`: สัดส่วนทายทิศถูกในวันที่ CNN ไม่ส่งเท่า naive", ""]
        dec = decide(s)
        (ROOT / "decision.json").write_text(json.dumps(dec, indent=2))
        rows = [{"ชุด": f"{d['ticker']} {TH[d['round']]}", "1. ชนะ naive เกิน 1 SE": d["beats_naive"],
                 "2. ดีกว่า ML": d["beats_ml"], "3. 10 วันไม่แตะ ≤ 1": d["live_ok"], "ส่ง": d["send"]} for d in dec]
        out += ["## Decision (กติกาใน [DECISION.md](../DECISION.md) เขียนไว้ก่อนเห็นผล B–D)", "",
                md(pd.DataFrame(rows)), ""]
    out += ["## สถาปัตยกรรม", "", "![architecture](architecture.png)", "",
            "| ชั้น | ขนาดออก | พารามิเตอร์ |", "|---|---|---|"]
    out += [f"| {n} | {'x'.join(map(str, s_))} | {p:,} |" for n, s_, p in layer_shapes()]
    out += [f"| **รวม** | | **{n_params(CandleCNN(Config())):,}** |", "",
            "## ภาพที่ป้อนเข้า", "", "![examples](example_images.png)", ""]
    (ROOT / "REPORT.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
