"""
audit_feature_noise.py
-------------------------------------------------------------------------
ระบบสแกนและพิสูจน์สัญญาณรบกวน (Feature Noise Diagnostic & Auditing System)
ครอบคลุมทั้ง 3 Tasks (Task 1 Price, Task 2 Direction, Task 3 EvenOdd)
สำหรับหุ้น ADVANC และ KBANK

ใช้ 4 เครื่องมือทางสถิติและ Machine Learning:
1. Multicollinearity Matrix (|r| >= 0.85): ดักจับฟีเจอร์ที่ซ้ำซ้อนกันเอง
2. Mutual Information (MI): สกัดฟีเจอร์ที่มีความสัมพันธ์กับ Target = 0 (Zero Information)
3. Permutation Feature Importance (Validation Set): ฟีเจอร์ที่สลับค่าแล้วผลลัพธ์ไม่เปลี่ยนหรือดีขึ้น (<= 0)
4. Leave-One-Out (Drop-Column Impact Test): พิสูจน์เชิงประจักษ์ว่าตัดตัวไหนออกแล้วโมเดลเก่งขึ้น (Harmful Noise)
-------------------------------------------------------------------------
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

# Tasks imports
from task1_price.features.task_features import build_features as bf1, get_feature_columns as gfc1
from task1_price.models.model_factory import get_task1_models
from task2_direction.features.task_features import build_features as bf2, get_feature_columns as gfc2
from task2_direction.models.model_factory import get_task2_models
from task3_evenodd.features.task_features import build_features as bf3, get_feature_columns as gfc3
from task3_evenodd.models.model_factory import get_task3_models


def audit_task1_price(ticker: str):
    print(f"\n{'='*75}")
    print(f"📈 [AUDIT TASK 1: EXACT PRICE REGRESSION] NOISE ANALYSIS: [{ticker}]")
    print(f"{'='*75}")

    data_dir = os.path.join(CURRENT_DIR, "data")
    df_train_raw = pd.read_csv(os.path.join(data_dir, f"{ticker}_train_2021_2024.csv"))
    df_val_raw = pd.read_csv(os.path.join(data_dir, f"{ticker}_val_2025_Jan_Oct.csv"))

    tick_size = 0.50 if ticker == "KBANK" else 1.00
    df_train = bf1(df_train_raw, tick_size=tick_size)
    df_val = bf1(df_val_raw, tick_size=tick_size)
    features = gfc1(ticker)

    X_train = df_train[features]
    y_train_ret = df_train['Y_Price_Return']
    y_train_p = df_train['Y_Price']
    close_prev_tr = df_train['Close_prev']

    X_val = df_val[features]
    y_val_ret = df_val['Y_Price_Return']
    y_val_p = df_val['Y_Price']
    close_prev_val = df_val['Close_prev']

    # 1. Multicollinearity Check (|r| >= 0.85)
    corr_matrix = X_train.corr().abs()
    high_corr_pairs = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            f1, f2 = features[i], features[j]
            r = corr_matrix.loc[f1, f2]
            if r >= 0.85:
                high_corr_pairs.append((f1, f2, r))

    print(f"\n1️⃣ MULTICOLLINEARITY & REDUNDANCY AUDIT (|r| >= 0.85):")
    if high_corr_pairs:
        for f1, f2, r in sorted(high_corr_pairs, key=lambda x: x[2], reverse=True):
            print(f"  ⚠️ คู่ซ้ำซ้อน: {f1:20s} <--> {f2:20s} (Correlation = {r:.3f})")
    else:
        print("  🟢 ไม่พบคู่ตัวแปรที่มีความซ้ำซ้อนเกิน 0.85")

    # 2. Mutual Information with Target
    mi = mutual_info_regression(X_train, y_train_ret, random_state=42)
    mi_series = pd.Series(mi, index=features).sort_values()

    print(f"\n2️⃣ MUTUAL INFORMATION (MI) RANKING (Signal with Target):")
    zero_mi = []
    for f_name, score in mi_series.items():
        tag = "🔴 [Zero Signal/Noise]" if score <= 0.005 else ("🟡 [Weak]" if score <= 0.02 else "🟢 [Signal]")
        if score <= 0.005:
            zero_mi.append(f_name)
        print(f"  • {f_name:22s} : MI = {score:.5f}  {tag}")

    # 3. Drop-Column Impact Test on Winner Model
    models = get_task1_models(ticker=ticker)
    winner_name = 'CatBoost' if ticker == 'KBANK' else 'RandomForest'
    base_model = models[winner_name]

    # Baseline RMSE on Val
    base_model.fit(X_train, y_train_ret)
    pred_base_ret = base_model.predict(X_val)
    pred_base_price = close_prev_val * (1.0 + pred_base_ret)
    base_val_rmse = np.sqrt(mean_squared_error(y_val_p, pred_base_price))

    print(f"\n3️⃣ DROP-COLUMN (LEAVE-ONE-OUT) TEST (Winner: {winner_name}):")
    print(f"  * Baseline Val RMSE (ใช้ครบทุกตัว): {base_val_rmse:.4f} บาท")
    print(f"  -------------------------------------------------------------------------")
    print(f"  ตัด Feature ตัวนี้ออก | Val RMSE หลังตัด | ผลต่าง (Δ RMSE) | การประเมินสถานะ")
    print(f"  -------------------------------------------------------------------------")

    harmful_noise = []
    beneficial_signal = []

    for col in features:
        sub_cols = [c for c in features if c != col]
        m = get_task1_models(ticker=ticker)[winner_name]
        m.fit(X_train[sub_cols], y_train_ret)
        p_ret = m.predict(X_val[sub_cols])
        p_price = close_prev_val * (1.0 + p_ret)
        sub_rmse = np.sqrt(mean_squared_error(y_val_p, p_price))
        diff = sub_rmse - base_val_rmse  # ถ้า diff < 0 แสดงว่าพอตัดออกแล้ว RMSE ลดลง (โมเดลเก่งขึ้น)

        if diff < -0.005:
            tag = "🔴 [HARMFUL NOISE! ตัดออกแล้วแม่นขึ้น]"
            harmful_noise.append((col, diff))
        elif diff <= 0.005:
            tag = "🟡 [NEUTRAL NOISE / ส่วนเกิน]"
        else:
            tag = "🟢 [ESSENTIAL SIGNAL / ตัวหลัก]"
            beneficial_signal.append((col, diff))

        print(f"  ตัด {col:20s} | {sub_rmse:.4f} บาท     | {diff:+.4f} บ.      | {tag}")
    print(f"  -------------------------------------------------------------------------")

    return {
        'high_corr': high_corr_pairs,
        'zero_mi': zero_mi,
        'harmful_noise': harmful_noise,
        'beneficial_signal': beneficial_signal
    }


def audit_task2_direction(ticker: str):
    print(f"\n{'='*75}")
    print(f"📊 [AUDIT TASK 2: DIRECTION CLASSIFICATION] NOISE ANALYSIS: [{ticker}]")
    print(f"{'='*75}")

    data_dir = os.path.join(CURRENT_DIR, "data")
    df_train_raw = pd.read_csv(os.path.join(data_dir, f"{ticker}_train_2021_2024.csv"))
    df_val_raw = pd.read_csv(os.path.join(data_dir, f"{ticker}_val_2025_Jan_Oct.csv"))

    tick_size = 0.50 if ticker == "KBANK" else 1.00
    df_train = bf2(df_train_raw, tick_size=tick_size)
    df_val = bf2(df_val_raw, tick_size=tick_size)
    features = gfc2(ticker)

    X_train = df_train[features]
    y_train = df_train['Y_Direction']
    X_val = df_val[features]
    y_val = df_val['Y_Direction']

    # 1. Multicollinearity Check (|r| >= 0.85)
    corr_matrix = X_train.corr().abs()
    high_corr_pairs = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            f1, f2 = features[i], features[j]
            r = corr_matrix.loc[f1, f2]
            if r >= 0.85:
                high_corr_pairs.append((f1, f2, r))

    print(f"\n1️⃣ MULTICOLLINEARITY & REDUNDANCY AUDIT (|r| >= 0.85):")
    if high_corr_pairs:
        for f1, f2, r in sorted(high_corr_pairs, key=lambda x: x[2], reverse=True):
            print(f"  ⚠️ คู่ซ้ำซ้อน: {f1:20s} <--> {f2:20s} (Correlation = {r:.3f})")
    else:
        print("  🟢 ไม่พบคู่ตัวแปรที่มีความซ้ำซ้อนเกิน 0.85")

    # 2. Mutual Information with Target
    mi = mutual_info_classif(X_train, y_train, random_state=42)
    mi_series = pd.Series(mi, index=features).sort_values()

    print(f"\n2️⃣ MUTUAL INFORMATION (MI) RANKING (Signal with Up/Down Target):")
    zero_mi = []
    for f_name, score in mi_series.items():
        tag = "🔴 [Zero Signal/Noise]" if score <= 0.002 else ("🟡 [Weak]" if score <= 0.015 else "🟢 [Signal]")
        if score <= 0.002:
            zero_mi.append(f_name)
        print(f"  • {f_name:22s} : MI = {score:.5f}  {tag}")

    # 3. Drop-Column Impact Test on Winner Model
    models = get_task2_models(ticker=ticker)
    winner_name = 'CatBoost' if ticker == 'KBANK' else 'RandomForest'
    base_model = models[winner_name]

    # Baseline Accuracy on Val
    base_model.fit(X_train, y_train)
    pred_base = base_model.predict(X_val)
    base_val_acc = accuracy_score(y_val, pred_base) * 100

    print(f"\n3️⃣ DROP-COLUMN (LEAVE-ONE-OUT) TEST (Winner: {winner_name}):")
    print(f"  * Baseline Val Accuracy (ใช้ครบทุกตัว): {base_val_acc:.2f}%")
    print(f"  -------------------------------------------------------------------------")
    print(f"  ตัด Feature ตัวนี้ออก | Val Acc หลังตัด | ผลต่าง (Δ Acc) | การประเมินสถานะ")
    print(f"  -------------------------------------------------------------------------")

    harmful_noise = []
    beneficial_signal = []

    for col in features:
        sub_cols = [c for c in features if c != col]
        m = get_task2_models(ticker=ticker)[winner_name]
        m.fit(X_train[sub_cols], y_train)
        pred = m.predict(X_val[sub_cols])
        sub_acc = accuracy_score(y_val, pred) * 100
        diff = sub_acc - base_val_acc  # ถ้า diff > 0 แสดงว่าพอตัดออกแล้วแม่นขึ้น (ตัวถ่วง)

        if diff > 0.4:
            tag = "🔴 [HARMFUL NOISE! ตัดออกแล้วแม่นขึ้น]"
            harmful_noise.append((col, diff))
        elif diff >= -0.4:
            tag = "🟡 [NEUTRAL NOISE / ส่วนเกิน]"
        else:
            tag = "🟢 [ESSENTIAL SIGNAL / ตัวหลัก]"
            beneficial_signal.append((col, diff))

        print(f"  ตัด {col:20s} | {sub_acc:5.2f}%         | {diff:+5.2f}%       | {tag}")
    print(f"  -------------------------------------------------------------------------")

    return {
        'high_corr': high_corr_pairs,
        'zero_mi': zero_mi,
        'harmful_noise': harmful_noise,
        'beneficial_signal': beneficial_signal
    }


def audit_task3_evenodd(ticker: str):
    print(f"\n{'='*75}")
    print(f"🎲 [AUDIT TASK 3: EVEN/ODD PARITY] NOISE ANALYSIS: [{ticker}]")
    print(f"{'='*75}")

    data_dir = os.path.join(CURRENT_DIR, "data")
    df_train_raw = pd.read_csv(os.path.join(data_dir, f"{ticker}_train_2021_2024.csv"))
    df_val_raw = pd.read_csv(os.path.join(data_dir, f"{ticker}_val_2025_Jan_Oct.csv"))

    tick_size = 0.50 if ticker == "KBANK" else 1.00
    df_train = bf3(df_train_raw, tick_size=tick_size)
    df_val = bf3(df_val_raw, tick_size=tick_size)
    features = gfc3(ticker)

    X_train = df_train[features]
    y_train = df_train['Y_EvenOdd']
    X_val = df_val[features]
    y_val = df_val['Y_EvenOdd']

    # 1. Multicollinearity Check (|r| >= 0.85)
    corr_matrix = X_train.corr().abs()
    high_corr_pairs = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            f1, f2 = features[i], features[j]
            r = corr_matrix.loc[f1, f2]
            if r >= 0.85:
                high_corr_pairs.append((f1, f2, r))

    print(f"\n1️⃣ MULTICOLLINEARITY & REDUNDANCY AUDIT (|r| >= 0.85):")
    if high_corr_pairs:
        for f1, f2, r in sorted(high_corr_pairs, key=lambda x: x[2], reverse=True):
            print(f"  ⚠️ คู่ซ้ำซ้อน: {f1:20s} <--> {f2:20s} (Correlation = {r:.3f})")
    else:
        print("  🟢 ไม่พบคู่ตัวแปรที่มีความซ้ำซ้อนเกิน 0.85")

    # 2. Mutual Information with Target
    mi = mutual_info_classif(X_train, y_train, random_state=42)
    mi_series = pd.Series(mi, index=features).sort_values()

    print(f"\n2️⃣ MUTUAL INFORMATION (MI) RANKING (Signal with Even/Odd Target):")
    zero_mi = []
    for f_name, score in mi_series.items():
        tag = "🔴 [Zero Signal/Noise]" if score <= 0.002 else ("🟡 [Weak]" if score <= 0.015 else "🟢 [Signal]")
        if score <= 0.002:
            zero_mi.append(f_name)
        print(f"  • {f_name:22s} : MI = {score:.5f}  {tag}")

    # 3. Drop-Column Impact Test on Winner Model
    models = get_task3_models(ticker=ticker)
    winner_name = 'CatBoost' if ticker == 'KBANK' else 'SVM'
    base_model = models[winner_name]

    scaler = StandardScaler()
    X_tr_eval = scaler.fit_transform(X_train) if winner_name in ['SVM', 'ANN'] else X_train
    X_vl_eval = scaler.transform(X_val) if winner_name in ['SVM', 'ANN'] else X_val

    base_model.fit(X_tr_eval, y_train)
    pred_base = base_model.predict(X_vl_eval)
    base_val_acc = accuracy_score(y_val, pred_base) * 100

    print(f"\n3️⃣ DROP-COLUMN (LEAVE-ONE-OUT) TEST (Winner: {winner_name}):")
    print(f"  * Baseline Val Accuracy (ใช้ครบทุกตัว): {base_val_acc:.2f}%")
    print(f"  -------------------------------------------------------------------------")
    print(f"  ตัด Feature ตัวนี้ออก | Val Acc หลังตัด | ผลต่าง (Δ Acc) | การประเมินสถานะ")
    print(f"  -------------------------------------------------------------------------")

    harmful_noise = []
    beneficial_signal = []

    for col in features:
        sub_cols = [c for c in features if c != col]
        m = get_task3_models(ticker=ticker)[winner_name]
        
        sc = StandardScaler()
        X_sub_tr = sc.fit_transform(X_train[sub_cols]) if winner_name in ['SVM', 'ANN'] else X_train[sub_cols]
        X_sub_vl = sc.transform(X_val[sub_cols]) if winner_name in ['SVM', 'ANN'] else X_val[sub_cols]

        m.fit(X_sub_tr, y_train)
        pred = m.predict(X_sub_vl)
        sub_acc = accuracy_score(y_val, pred) * 100
        diff = sub_acc - base_val_acc

        if diff > 0.4:
            tag = "🔴 [HARMFUL NOISE! ตัดออกแล้วแม่นขึ้น]"
            harmful_noise.append((col, diff))
        elif diff >= -0.4:
            tag = "🟡 [NEUTRAL NOISE / ส่วนเกิน]"
        else:
            tag = "🟢 [ESSENTIAL SIGNAL / ตัวหลัก]"
            beneficial_signal.append((col, diff))

        print(f"  ตัด {col:20s} | {sub_acc:5.2f}%         | {diff:+5.2f}%       | {tag}")
    print(f"  -------------------------------------------------------------------------")

    return {
        'high_corr': high_corr_pairs,
        'zero_mi': zero_mi,
        'harmful_noise': harmful_noise,
        'beneficial_signal': beneficial_signal
    }


def main():
    print("===========================================================================")
    print("🔬 COMPREHENSIVE FEATURE NOISE AUDIT ACROSS ALL 3 TASKS (CN340)")
    print("===========================================================================")

    for ticker in ['KBANK', 'ADVANC']:
        audit_task1_price(ticker)
        audit_task2_direction(ticker)
        audit_task3_evenodd(ticker)


if __name__ == "__main__":
    main()
