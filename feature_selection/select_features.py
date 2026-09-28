"""
feature_selection/select_features.py
-------------------------------------------------------------------------
Feature Selection สำหรับทั้ง 6 Tasks x 2 หุ้น (ADVANC, KBANK)

Phase A: ตัดฟีเจอร์ซ้ำซ้อน (|r| >= 0.88) คำนวณบน Train Window ของ Fold 1 เท่านั้น
Phase B: Backward Elimination บน 3 Inner Expanding Splits (Embargo 5 วัน)
         ใช้ Proxy Model (Ridge / L2-LogisticRegression) วัดด้วย Return MAE / Log-Loss
         ตัดทีละตัวจนเหลือ 1 ตัว (ไม่มีการล็อกจำนวนขั้นต่ำ)
การเลือก: ใช้จุด (k) ที่ Mean Score ดีที่สุด (Min Mean Validation Loss)
         ถ้าคะแนนเท่ากันให้เลือกชุดที่มีฟีเจอร์น้อยกว่า

ใช้ข้อมูลเฉพาะ Fold 1 Train (2021-01-01 ถึง 2023-12-31 ตัด Embargo 5 วันท้าย)
ไม่มีการแตะข้อมูล Test ปี 2024-2026

Output (feature_selection/results/):
  - selected_features.json         : ฟีเจอร์ที่เลือกได้ราย Task/หุ้น
  - trajectory_<task>_<ticker>.csv : ประวัติการตัดทีละขั้น (k, ตัวที่ตัด, Mean, SE)
  - summary.md                     : ตารางก่อน/หลัง

วิธีรัน:
  python3 feature_selection/select_features.py           # คัดเลือกและบันทึกผล
  python3 feature_selection/select_features.py --check   # ตรวจว่ารายการในโค้ดตรงกับผลล่าสุด
  python3 feature_selection/select_features.py --stability  # รันซ้ำบน Train ของทั้ง 3 Folds เพื่อดูความเสถียร
-------------------------------------------------------------------------
"""

import os
import sys
import json
import importlib.util
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, log_loss

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(CURRENT_DIR, "results")

TRAIN_START = "2021-01-01"
TRAIN_END = "2023-12-31"
# Train Windows ของทั้ง 3 Folds (ใช้เฉพาะโหมด --stability เพื่อตรวจความเสถียร ไม่ใช้เลือกฟีเจอร์จริง)
FOLD_TRAIN_WINDOWS = [("2021-01-01", "2023-12-31"), ("2022-01-01", "2024-12-31"), ("2023-01-01", "2025-12-31")]
EMBARGO_DAYS = 5
CORR_THRESHOLD = 0.88
# ให้ตรงกับค่าที่ task*/run.py ใช้ตอน Train (มีผลเฉพาะฟีเจอร์ Tick_Spread)
TICK_SIZES = {"ADVANC": 0.50, "KBANK": 1.00}

# ฟีเจอร์หลักที่ไม่อนุญาตให้ตัดออก (Morning Gap Anchor)
PROTECTED_FEATURES = {"Overnight_Gap", "Adj_Overnight_Gap"}

# (task_dir, builder, target, task_type, {ticker: candidate constant})
TASKS = [
    ("task1_price", "build_features", "Y_Price_Return", "regression",
     {"ADVANC": "TASK1_ADVANC_CANDIDATE_FEATURES", "KBANK": "TASK1_KBANK_CANDIDATE_FEATURES"}),
    ("task2_direction", "build_features", "Y_Direction", "classification",
     {"ADVANC": "TASK2_ADVANC_CANDIDATE_FEATURES", "KBANK": "TASK2_KBANK_CANDIDATE_FEATURES"}),
    ("task3_evenodd", "build_features", "Y_EvenOdd", "classification",
     {"ADVANC": "TASK3_ADVANC_CANDIDATE_FEATURES", "KBANK": "TASK3_KBANK_CANDIDATE_FEATURES"}),
    ("task1_next_day_price", "build_next_day_features", "Y_Return_Next", "regression",
     {"ADVANC": "NEXT_DAY_CANDIDATE_FEATURES", "KBANK": "NEXT_DAY_CANDIDATE_FEATURES"}),
    ("task2_next_day_direction", "build_next_day_features", "Y_Direction_Next", "classification",
     {"ADVANC": "NEXT_DAY_DIR_CANDIDATE_FEATURES", "KBANK": "NEXT_DAY_DIR_CANDIDATE_FEATURES"}),
    ("task3_next_day_evenodd", "build_next_day_features", "Y_EvenOdd_Next", "classification",
     {"ADVANC": "NEXT_DAY_EO_CANDIDATE_FEATURES", "KBANK": "NEXT_DAY_EO_CANDIDATE_FEATURES"}),
]

# กฎเลือกตัวที่ตัดเมื่อเจอคู่ซ้ำซ้อน: (ฟีเจอร์ที่ตัด, ฟีเจอร์ที่เก็บ)
COLLINEAR_PRIORITY = [
    ("Intraday_Return", "Overnight_Gap"),
    ("Intraday_Return", "Adj_Overnight_Gap"),
    ("Dist_EMA5", "Price_vs_SMA5"),
    ("Dist_EMA20", "Price_vs_SMA20"),
    ("Dist_EMA10", "Price_vs_SMA20"),
    ("Dist_EMA10", "Dist_EMA5"),
    ("Dist_EMA10", "Dist_EMA20"),
    ("Tick_Spread", "Price_Fractional"),
    ("Market_Urgency", "Norm_Intraday_Range"),
    ("Parkinson_Vol", "Garman_Klass_Vol"),
    ("VWAP_Slope", "ROC_1D"),
    ("ROC_3D", "Price_vs_SMA5"),
    ("EMA_Cross_5_20", "Price_vs_SMA20"),
    ("BB_PercentB", "Price_vs_SMA20"),
    ("BB_PercentB", "Stoch_K"),
]


def load_task_features_module(task_dir: str):
    """โหลด features/task_features.py ของแต่ละ Task แยกกัน (ทุก Task ใช้ชื่อ package 'features' ซ้ำกัน)"""
    path = os.path.join(PROJECT_ROOT, task_dir, "features", "task_features.py")
    spec = importlib.util.spec_from_file_location(f"{task_dir}_task_features", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_fold1_train(df_all: pd.DataFrame, start: str = TRAIN_START, end: str = TRAIN_END) -> pd.DataFrame:
    df_all = df_all.copy()
    df_all["Date"] = pd.to_datetime(df_all["Date"])
    df_tr = df_all[(df_all["Date"] >= start) & (df_all["Date"] <= end)]
    return df_tr.iloc[:-EMBARGO_DAYS].reset_index(drop=True)


# 1. Phase A: Unsupervised Multicollinearity Pruning
def prune_collinear_features(df_train: pd.DataFrame, feature_cols: list, threshold: float = CORR_THRESHOLD):
    corr = df_train[feature_cols].corr().abs()
    to_drop = []
    for i, f1 in enumerate(feature_cols):
        for f2 in feature_cols[i + 1:]:
            if f1 in to_drop or f2 in to_drop or corr.loc[f1, f2] < threshold:
                continue
            pair = {f1, f2}
            drop_f = next((d for d, k in COLLINEAR_PRIORITY if pair == {d, k}), None)
            if drop_f is None:
                # ตัดตัวที่มีสหสัมพันธ์เฉลี่ยกับฟีเจอร์อื่นสูงกว่า
                avg_r1 = corr.loc[f1].drop([f1, f2]).mean()
                avg_r2 = corr.loc[f2].drop([f1, f2]).mean()
                drop_f = f1 if avg_r1 > avg_r2 else f2
            if drop_f in PROTECTED_FEATURES:
                drop_f = f2 if drop_f == f1 else f1
            to_drop.append(drop_f)
    kept = [f for f in feature_cols if f not in to_drop]
    return kept, to_drop


# 2. Phase B: Nested Expanding Walk-Forward Backward Elimination
def build_inner_splits(df_train: pd.DataFrame, embargo: int = EMBARGO_DAYS):
    n = len(df_train)
    split_points = [int(0.55 * n), int(0.70 * n), int(0.85 * n)]
    splits = []
    for idx, sp in enumerate(split_points):
        val_end = split_points[idx + 1] if idx + 1 < len(split_points) else n
        splits.append((df_train.iloc[:sp - embargo], df_train.iloc[sp:val_end]))
    return splits


def evaluate_features(inner_splits, feats: list, target_col: str, task_type: str):
    scores = []
    for tr_sub, val_sub in inner_splits:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(tr_sub[feats].values)
        X_val = scaler.transform(val_sub[feats].values)
        y_tr = tr_sub[target_col].values
        y_val = val_sub[target_col].values
        if task_type == "regression":
            model = Ridge(alpha=1.0)
            model.fit(X_tr, y_tr)
            scores.append(mean_absolute_error(y_val, model.predict(X_val)))
        else:
            model = LogisticRegression(C=0.1, max_iter=500, random_state=42)
            model.fit(X_tr, y_tr)
            probs = np.clip(model.predict_proba(X_val)[:, 1], 1e-6, 1 - 1e-6)
            scores.append(log_loss(y_val, probs, labels=[0, 1]))
    return float(np.mean(scores)), float(np.std(scores, ddof=1) / np.sqrt(len(scores)))


def backward_elimination(df_train: pd.DataFrame, feature_cols: list, target_col: str, task_type: str):
    inner_splits = build_inner_splits(df_train)
    current = list(feature_cols)
    mean_sc, se_sc = evaluate_features(inner_splits, current, target_col, task_type)
    history = [{"k": len(current), "dropped": None, "mean_score": mean_sc, "se_score": se_sc, "features": list(current)}]

    while len(current) > 1:
        best = None
        for feat in current:
            if feat in PROTECTED_FEATURES:
                continue
            cand = [f for f in current if f != feat]
            m, s = evaluate_features(inner_splits, cand, target_col, task_type)
            if best is None or m < best[1]:
                best = (feat, m, s, cand)
        if best is None:
            break
        current = best[3]
        history.append({"k": len(current), "dropped": best[0], "mean_score": best[1], "se_score": best[2], "features": list(current)})

    # เลือกจุดที่ Mean Validation Loss ต่ำที่สุด (เสมอกันเลือก k น้อยกว่า)
    selected = min(history, key=lambda h: (round(h["mean_score"], 10), h["k"]))
    return selected, history


def run_selection():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results = {}
    summary_rows = []

    for task_dir, builder_name, target_col, task_type, cand_map in TASKS:
        module = load_task_features_module(task_dir)
        builder = getattr(module, builder_name)
        results[task_dir] = {}

        for ticker, cand_const in cand_map.items():
            candidates = list(getattr(module, cand_const))
            df_raw = pd.read_csv(os.path.join(DATA_DIR, f"{ticker}_full_2021_2026.csv"))
            df_train = get_fold1_train(builder(df_raw, tick_size=TICK_SIZES[ticker]))

            kept_a, dropped_a = prune_collinear_features(df_train, candidates)
            selected, history = backward_elimination(df_train, kept_a, target_col, task_type)
            # คงลำดับตามรายการ Candidate เดิมเพื่อให้อ่านง่าย
            selected_feats = [f for f in candidates if f in selected["features"]]

            metric = "Return MAE" if task_type == "regression" else "Log-Loss"
            print(f"[{task_dir}] {ticker}: {len(candidates)} -> Phase A {len(kept_a)} -> Selected {len(selected_feats)} "
                  f"({metric} {history[0]['mean_score']:.4f} -> {selected['mean_score']:.4f})")
            print(f"    {selected_feats}")

            pd.DataFrame([{
                "step": i, "k_features": h["k"], "removed_feature": h["dropped"] or "(Baseline หลัง Phase A)",
                "mean_score": h["mean_score"], "se_score": h["se_score"],
                "selected": h is selected,
            } for i, h in enumerate(history)]).to_csv(
                os.path.join(RESULTS_DIR, f"trajectory_{task_dir}_{ticker}.csv"), index=False)

            results[task_dir][ticker] = {
                "metric": metric,
                "n_candidates": len(candidates),
                "phase_a_dropped": dropped_a,
                "n_after_phase_a": len(kept_a),
                "baseline_score": history[0]["mean_score"],
                "selected_score": selected["mean_score"],
                "selected_se": selected["se_score"],
                "selected_features": selected_feats,
            }
            summary_rows.append((task_dir, ticker, metric, len(candidates), len(kept_a), len(selected_feats),
                                 history[0]["mean_score"], selected["mean_score"], selected_feats))

    with open(os.path.join(RESULTS_DIR, "selected_features.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    lines = [
        "# Feature Selection Summary (Fold 1 Train 2021-2023, Min Mean Validation Loss)",
        "",
        "| Task | หุ้น | Metric | Candidate | หลัง Phase A | เลือกได้ | Loss (หลัง Phase A) | Loss (ที่เลือก) | ฟีเจอร์ที่เลือก |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- |",
    ]
    for task_dir, ticker, metric, n_c, n_a, n_s, base, sel, feats in summary_rows:
        lines.append(f"| {task_dir} | {ticker} | {metric} | {n_c} | {n_a} | **{n_s}** | {base:.4f} | {sel:.4f} | "
                     f"{', '.join(f'`{x}`' for x in feats)} |")
    with open(os.path.join(RESULTS_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\nSaved results to {RESULTS_DIR}")
    return results


def run_stability():
    """รันการคัดเลือกซ้ำแยกอิสระบน Train Window ของทั้ง 3 Folds แล้วนับว่าฟีเจอร์ที่ใช้จริงถูกเลือกกี่ Fold"""
    with open(os.path.join(RESULTS_DIR, "selected_features.json"), encoding="utf-8") as f:
        results = json.load(f)
    rows = []
    for task_dir, builder_name, target_col, task_type, cand_map in TASKS:
        module = load_task_features_module(task_dir)
        builder = getattr(module, builder_name)
        for ticker, cand_const in cand_map.items():
            candidates = list(getattr(module, cand_const))
            df_all = builder(pd.read_csv(os.path.join(DATA_DIR, f"{ticker}_full_2021_2026.csv")), tick_size=TICK_SIZES[ticker])
            per_fold = []
            for start, end in FOLD_TRAIN_WINDOWS:
                df_train = get_fold1_train(df_all, start, end)
                kept_a, _ = prune_collinear_features(df_train, candidates)
                selected, _ = backward_elimination(df_train, kept_a, target_col, task_type)
                per_fold.append(set(selected["features"]))
            used = results[task_dir][ticker]["selected_features"]
            counts = {f: sum(f in s for s in per_fold) for f in used}
            print(f"[{task_dir}] {ticker}: k per fold = {[len(s) for s in per_fold]} | " +
                  ", ".join(f"{f} {c}/3" for f, c in counts.items()))
            rows.append({"task": task_dir, "ticker": ticker,
                         "k_per_fold": "/".join(str(len(s)) for s in per_fold),
                         "selected_in_fold_counts": "; ".join(f"{f}={c}/3" for f, c in counts.items())})
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "cross_fold_stability.csv"), index=False)
    print(f"\nSaved {os.path.join(RESULTS_DIR, 'cross_fold_stability.csv')}")


def check_code_matches_results() -> bool:
    """ตรวจว่า get_feature_columns() ในแต่ละ Task ตรงกับ selected_features.json"""
    with open(os.path.join(RESULTS_DIR, "selected_features.json"), encoding="utf-8") as f:
        results = json.load(f)
    ok = True
    for task_dir, _, _, _, cand_map in TASKS:
        module = load_task_features_module(task_dir)
        for ticker in cand_map:
            in_code = list(module.get_feature_columns(ticker))
            expected = results[task_dir][ticker]["selected_features"]
            if in_code != expected:
                ok = False
                print(f"❌ {task_dir} {ticker}\n   code:     {in_code}\n   expected: {expected}")
    print("✅ รายการฟีเจอร์ในโค้ดตรงกับผลคัดเลือกทั้งหมด" if ok else "❌ พบรายการที่ไม่ตรงกัน")
    return ok


if __name__ == "__main__":
    if "--stability" in sys.argv:
        run_stability()
        sys.exit(0)
    if "--check" in sys.argv:
        sys.exit(0 if check_code_matches_results() else 1)
    run_selection()
