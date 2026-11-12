"""Tables of every result file in one markdown page: task1_ml/results/REPORT.md

    python -m task1_ml.report [--kbank-wf-tag v3-div] [--kbank-win-tag v2-div]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from task1_ml import core as C

ORDER = ["20", "40", "60", "80", "125", "all"]


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def kbank_dividend_bug_section() -> str:
    return (
        "## การแก้ไขบั๊กเงินปันผล KBANK (KBANK Dividend Bug Fix: v2-div และ v3-div)\n\n"
        "**สาเหตุ:** ข้อมูลเดิมใน `data/dividends.csv` ไม่มีเงินปันผลของ KBANK "
        "ทำให้ราคาฐานรอบเช้าในวันขึ้นเครื่องหมาย XD ไม่ถูกปรับลดเงินปันผลออก ส่งผลให้ราคาฐานรอบเช้าคลาดเคลื่อน\n\n"
        "**การแก้ไข:** เพิ่มเงินปันผลของ KBANK ใน `data/dividends.csv` และทำการรันโมเดลของ KBANK ใหม่ทั้งหมดเป็น "
        "`v2-div` (Window Study) และ `v3-div` (Walk-forward) โดย ADVANC ไม่ได้รับผลกระทบ (ใช้ v2/v3 เดิม)\n\n"
        "**ผลลัพธ์ที่เปลี่ยนแปลง:**\n"
        "- **หน้าต่างที่เลือก (W)**:\n"
        "  - เช้า: $60 \\rightarrow 20$ วัน\n"
        "  - บ่าย: $80 \\rightarrow 60$ วัน\n"
        "- **โมเดลที่เลือก (Walk-forward v3)**:\n"
        "  - เช้า: เดิม HistGB (unified, 0.993 ผ่านเฉียด) $\\rightarrow$ **naive** (ไม่มีโมเดลใดชนะ naive, ตัวดีสุด HistGB separate dev_ratio = 1.003)\n"
        "  - บ่าย: เดิม naive (1.000) $\\rightarrow$ **RandomForest (unified)** (dev_ratio = 0.996 ± 0.004 ผ่านเกณฑ์ ratio < 1 − SE ทุก fold)\n"
    )


def window_section(tag: str, kbank_tag: str | None = None) -> str:
    header_tag = f"{tag} (KBANK: {kbank_tag})" if kbank_tag else tag
    parts = [f"## Window study {header_tag}\n"]
    for t in C.TICKERS:
        t_tag = kbank_tag if (t == "KBANK" and kbank_tag) else tag
        d = C.RESULTS / "window" / t_tag
        chosen = json.loads((d / "chosen.json").read_text())
        for r in C.ROUNDS:
            tab = pd.read_csv(d / f"{t}_{r}.csv", dtype={"window": str})
            p = tab[tab["fold"].astype(str) == "all"].pivot(index="model", columns="window", values="ratio")
            p = p[[w for w in ORDER if w in p.columns]].reset_index()
            c = chosen[t][r]
            pick = c.get("window")
            parts.append(f"**{t} {r}** (ratio = RMSE / naive RMSE, pooled over 5 folds; picked: {pick})"
                         f" ![]({'window/' + t_tag + '/' + t + '_' + r + '.png'})\n\n{md(p)}\n")
    return "\n".join(parts)


def walkforward_section(tag: str, kbank_tag: str | None = None) -> str:
    d = C.RESULTS / "walkforward" / tag
    s = pd.read_csv(d / "summary.csv")
    choice = json.loads((d / "choice.json").read_text())
    f = pd.read_csv(d / "features_by_fold.csv")

    if kbank_tag and (C.RESULTS / "walkforward" / kbank_tag / "summary.csv").exists():
        d_k = C.RESULTS / "walkforward" / kbank_tag
        s_k = pd.read_csv(d_k / "summary.csv")
        s = pd.concat([s[s["ticker"] == "ADVANC"], s_k[s_k["ticker"] == "KBANK"]], ignore_index=True)
        choice_k = json.loads((d_k / "choice.json").read_text())
        choice["windows"]["KBANK"] = choice_k["windows"]["KBANK"]
        choice["choice"]["KBANK"] = choice_k["choice"]["KBANK"]
        f_k = pd.read_csv(d_k / "features_by_fold.csv")
        f = pd.concat([f[f["ticker"] == "ADVANC"], f_k[f_k["ticker"] == "KBANK"]], ignore_index=True)

    header_tag = f"{tag} (KBANK: {kbank_tag})" if kbank_tag else tag
    parts = [f"## Walk-forward {header_tag} (feature selection + tuning per fold)\n",
             f"Windows: `{json.dumps(choice['windows'])}`  Settings: `{json.dumps(choice.get('settings', {}))}`"
             f"  ![](walkforward/{tag}/summary.png)\n"]
    for (t, r), g in s.groupby(["ticker", "round"]):
        g = g[["approach", "model", "dev_ratio", "se", "fold1", "fold2", "fold3", "fold4", "fold5", "live_ratio", "live_n"]]
        parts.append(f"**{t} {r}**: choice = `{json.dumps(choice['choice'][t][r], default=str)}`\n\n{md(g)}\n")
    f = f[f["n_folds"] >= 3][["ticker", "round", "feature", "group", "n_folds"]]
    parts.append("### Features picked in at least 3 of 5 folds\n\n" + md(f) + "\n")
    return "\n".join(parts)


SPLIT = "2026-04-29"  # end of the old train period; the old live config was judged on the days after it


def _ratio(x: pd.DataFrame) -> float:
    return C.scores(x["y_price"], x["pred"], x["close"])["ratio"]


def direction_table(pred: pd.DataFrame, models=("Ridge",)) -> pd.DataFrame:
    """How often a model moves away from naive, and whether the move has the right sign."""
    pred = pred.assign(approach=pred["approach"].str.replace(r":.*", "", regex=True))
    rows = []
    for (t, r, a, m), g in pred[pred["model"].isin(models)].groupby(["ticker", "round", "approach", "model"]):
        for period, x in (("dev", g[g["period"] != "live"]), ("live", g[g["period"] == "live"])):
            moved = x["pred"] != x["close"]
            real = (x["y_price"] - x["close"]).apply(lambda v: (v > 0) - (v < 0))
            said = (x["pred"] - x["close"]).apply(lambda v: (v > 0) - (v < 0))
            n = int(moved.sum())
            right = float((said[moved] == real[moved]).mean()) if n else float("nan")
            wrong = float((said[moved] == -real[moved]).mean()) if n else float("nan")
            row = {"set": f"{t} {r}", "approach": a, "model": m, "period": period, "days": len(x),
                   "days_moved": n, "right_direction": right, "wrong_direction": wrong, "ratio": _ratio(x)}
            if period == "dev":
                d = pd.to_datetime(x["date"])
                row[f"ratio_to_{SPLIT}"] = _ratio(x[d <= SPLIT])
                row[f"ratio_after_{SPLIT}"] = _ratio(x[d > SPLIT])
            rows.append(row)
    return pd.DataFrame(rows)


def real_moves(pred: pd.DataFrame) -> pd.DataFrame:
    # y_price and close are the same for every model; read them from one
    g = pred[(pred["model"] == "Ridge") & pred["approach"].str.startswith("separate") & (pred["period"] != "live")]
    out = []
    for (t, r), x in g.groupby(["ticker", "round"]):
        mv = (x["y_price"] - x["close"]).abs()
        out.append({"set": f"{t} {r}", "days": len(x), "share_unchanged": float((mv == 0).mean()),
                    "mean_abs_move_baht": float(mv.mean())})
    return pd.DataFrame(out)


def direction_section(tag: str, kbank_tag: str | None = None) -> str:
    pred = pd.read_csv(C.RESULTS / "walkforward" / tag / "predictions.csv")
    if kbank_tag and (C.RESULTS / "walkforward" / kbank_tag / "predictions.csv").exists():
        pred_k = pd.read_csv(C.RESULTS / "walkforward" / kbank_tag / "predictions.csv")
        pred = pd.concat([pred[pred["ticker"] == "ADVANC"], pred_k[pred_k["ticker"] == "KBANK"]], ignore_index=True)
    d = direction_table(pred)
    d.to_csv(C.RESULTS / "walkforward" / tag / "ridge_direction.csv", index=False)
    header_tag = f"{tag} (KBANK: {kbank_tag})" if kbank_tag else tag
    return (f"## Ridge: how often it moves and in which direction ({header_tag})\n\n"
            "days_moved = days the price sent differs from naive; right/wrong_direction = share of those days "
            "with the same/opposite sign as the real move (the rest: the real price did not move). "
            f"ratio_to/after_{SPLIT}: dev days before/after the end of the old train period.\n\n"
            f"{md(d)}\n\n### Real moves (dev days)\n\n{md(real_moves(pred))}\n")


def main():
    ap = argparse.ArgumentParser(description="Generate REPORT.md from results")
    ap.add_argument("--wf-tag", default="v3", help="Primary walkforward tag (default: v3)")
    ap.add_argument("--kbank-wf-tag", default="v3-div", help="KBANK walkforward tag (default: v3-div)")
    ap.add_argument("--win-tag", default="v2", help="Primary window tag (default: v2)")
    ap.add_argument("--kbank-win-tag", default="v2-div", help="KBANK window tag (default: v2-div)")
    ap.add_argument("--out", default=None, help="Output markdown path (default: results/REPORT.md)")
    args = ap.parse_args()

    page = ["# Task 1 ML results (generated by task1_ml/report.py)\n",
            "ratio < 1 beats naive. dev = folds 1-5 (184 days, 2026-01-20..2026-10-28). "
            "live = 2026-10-29..2026-11-11, never used to choose anything.\n"]

    page.append(kbank_dividend_bug_section())

    # Walkforward v3 (ADVANC from v3, KBANK from v3-div)
    page.append(walkforward_section(args.wf_tag, kbank_tag=args.kbank_wf_tag))

    # Older walkforward tags
    for tag in ("v2", "v1"):
        if (C.RESULTS / "walkforward" / tag / "summary.csv").exists():
            page.append(walkforward_section(tag))

    # Direction sections
    page.append(direction_section(args.wf_tag, kbank_tag=args.kbank_wf_tag))
    if (C.RESULTS / "walkforward" / "v2" / "predictions.csv").exists():
        page.append(direction_section("v2"))

    # Overfit sections
    for tag in ("v3", "v2"):
        f = C.RESULTS / "walkforward" / tag / "overfit_summary.csv"
        if f.exists():
            page.append(f"## Overfitting check {tag} (train vs test, lambda = 1 unless test_lam)\n\n"
                        f"{md(pd.read_csv(f))}\n")

    # Window sections (ADVANC from v2, KBANK from v2-div)
    page.append(window_section(args.win_tag, kbank_tag=args.kbank_win_tag))
    if (C.RESULTS / "window" / "v1" / "chosen.json").exists():
        page.append(window_section("v1"))

    out_file = Path(args.out) if args.out else (C.RESULTS / "REPORT.md")
    out_file.write_text("\n".join(page), encoding="utf-8")
    print(f"Generated report at: {out_file}")


if __name__ == "__main__":
    main()
