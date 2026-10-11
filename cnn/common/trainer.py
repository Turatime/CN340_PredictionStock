"""
cnn/common/trainer.py
-------------------------------------------------------------------------
ฝึก CNN 1 ตัว ตามขั้นตอนใน Image.pdf ("What Actually Changes When AI Learns?"):
  forward -> คำนวณ loss -> backpropagation -> update weights (Adam) -> ทำซ้ำหลาย epoch
- มี Validation: early stopping (val loss ไม่ดีขึ้น PATIENCE รอบติด -> หยุด) แล้วคืนน้ำหนักรอบที่ดีที่สุด
- ไม่มี Validation (ฝึกบน Train-Full): ฝึกเท่าจำนวน epoch ที่ได้จาก early stopping
- Loss: Task 1 = MSE (regression), Task 2/3 = Binary Cross-Entropy ถ่วงน้ำหนัก
  pos_weight = #คลาส0 / #คลาส1 ของชุดฝึก กันโมเดลทายคลาสส่วนใหญ่อย่างเดียว
  (Image.pdf "High Accuracy Can Be Misleading")
- Regularization: weight decay (L2) + Dropout ในชั้น FC
ตั้ง CNN_QUICK=1 เพื่อทดสอบ pipeline แบบเร็ว (epoch น้อย, seed เดียว)
-------------------------------------------------------------------------
"""

import copy
import os

import numpy as np
import torch
import torch.nn as nn

from .cnn_model import StockCNN

QUICK = os.environ.get("CNN_QUICK") == "1"
MAX_EPOCHS = 3 if QUICK else 50
PATIENCE = 8
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3
SEEDS = 1 if QUICK else 3       # ฝึกหลาย seed แล้วเฉลี่ยคำทำนาย (ลดความแกว่งจากข้อมูลน้อย)


def make_loss(kind, y_train):
    if kind == "reg":
        return nn.MSELoss()
    pos = float(np.mean(y_train))
    pos_weight = (1.0 - pos) / max(pos, 1e-6)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32))


def train_one(X_tr, y_tr, kind, seed, X_val=None, y_val=None, epochs=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = StockCNN(X_tr.shape[-2:])
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = make_loss(kind, y_tr)
    Xt = torch.as_tensor(X_tr, dtype=torch.float32)
    yt = torch.as_tensor(y_tr, dtype=torch.float32)
    has_val = X_val is not None
    if has_val:
        Xv = torch.as_tensor(X_val, dtype=torch.float32)
        yv = torch.as_tensor(y_val, dtype=torch.float32)

    history = {"train_loss": [], "val_loss": []}
    best_val, best_epoch, best_state, bad = np.inf, 0, None, 0
    for epoch in range(1, (MAX_EPOCHS if has_val else max(int(epochs), 1)) + 1):
        model.train()
        perm = torch.randperm(len(Xt))
        total = 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history["train_loss"].append(total / len(Xt))

        if has_val:
            model.eval()
            with torch.no_grad():
                v = loss_fn(model(Xv), yv).item()
            history["val_loss"].append(v)
            if v < best_val - 1e-4:
                best_val, best_epoch, bad = v, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= PATIENCE:
                    break

    if has_val:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history["train_loss"])
    model.eval()
    return {"model": model, "history": history, "best_epoch": best_epoch,
            "best_val": float(best_val) if has_val else None}


def predict(models, X, kind):
    """เฉลี่ยคำทำนายของทุก seed: Task 1 = ค่า (standardized), Task 2/3 = ความน่าจะเป็นคลาส 1"""
    Xt = torch.as_tensor(X, dtype=torch.float32)
    with torch.no_grad():
        outs = [m(Xt).numpy() for m in models]
    if kind == "reg":
        return np.mean(outs, axis=0)
    return np.mean([1.0 / (1.0 + np.exp(-o)) for o in outs], axis=0)
