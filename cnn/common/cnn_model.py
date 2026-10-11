"""
cnn/common/cnn_model.py
-------------------------------------------------------------------------
โครงสร้าง ConvNet ตามเนื้อหา Sheet Final (lecture_5.pdf + Image.pdf หน้า "CNN Architecture"):

  Input (1 x H x W)
   -> [Conv 3x3 (P=1, S=1) -> ReLU -> MaxPool 2x2 (S=2)] x 3     ส่วนสกัด feature
   -> Flatten -> Dropout -> Fully-Connected -> 1 ค่า               ส่วนตัดสินใจ

- Conv 3x3 + padding 1 = "same" padding (P = (K-1)/2) ขนาด H, W ไม่หด
- ขนาด output:   H' = (H - K + 2P) / S + 1        (conv)
                 H' = floor((H - K) / S) + 1       (pool, ไม่มีพารามิเตอร์)
- พารามิเตอร์ Conv = Cout x (Cin x K x K + 1)      (+1 = bias ของแต่ละ filter)
- Output 1 ค่า: Task 1 = return (MSE loss), Task 2/3 = logit ของคลาส 1 (BCE loss)
-------------------------------------------------------------------------
"""

import torch.nn as nn

CHANNELS = (8, 16, 16)      # จำนวน filter ของ conv แต่ละชั้น
KERNEL, PAD, STRIDE = 3, 1, 1
POOL = 2
DROPOUT = 0.3


def conv_out(n, k=KERNEL, p=PAD, s=STRIDE):
    return (n - k + 2 * p) // s + 1


def pool_out(n, k=POOL, s=POOL):
    return (n - k) // s + 1


class StockCNN(nn.Module):
    def __init__(self, in_hw, channels=CHANNELS, dropout=DROPOUT):
        super().__init__()
        layers, c_in = [], 1
        h, w = in_hw
        for c_out in channels:
            layers += [nn.Conv2d(c_in, c_out, KERNEL, stride=STRIDE, padding=PAD),
                       nn.ReLU(),
                       nn.MaxPool2d(POOL, POOL)]
            h, w = pool_out(conv_out(h)), pool_out(conv_out(w))
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.flat_dim = c_in * h * w
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(self.flat_dim, 1))

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)


def save_artifact(path, entry, method, in_hw, **extra):
    """บันทึกโมเดลสุดท้าย (ทุก seed) + ค่า normalize ไว้ใช้ทำนายต่อ"""
    import torch
    torch.save({"method": method, "in_hw": tuple(in_hw), "channels": CHANNELS,
                "state_dicts": [m.state_dict() for m in entry["models"]],
                "norm": {k: entry[k] for k in ("mu", "sd", "ymu", "ysd")}, **extra}, path)


def describe(in_hw, channels=CHANNELS):
    """ตาราง markdown: ขนาด output และจำนวนพารามิเตอร์ทีละชั้น คำนวณด้วยสูตรใน lecture แล้วตรวจกับ PyTorch"""
    h, w = in_hw
    c_in = 1
    rows = [("Input", f"1 x {h} x {w}", 0, "")]
    for i, c_out in enumerate(channels, 1):
        h1, w1 = conv_out(h), conv_out(w)
        n = c_out * (c_in * KERNEL * KERNEL + 1)
        rows.append((f"Conv{i} {KERNEL}x{KERNEL}, P={PAD}, S={STRIDE}", f"{c_out} x {h1} x {w1}", n,
                     f"H: ({h}-{KERNEL}+2x{PAD})/{STRIDE}+1 = {h1} · params: {c_out}x({c_in}x{KERNEL}x{KERNEL}+1) = {n}"))
        rows.append(("ReLU", f"{c_out} x {h1} x {w1}", 0, "max(0, z)"))
        h2, w2 = pool_out(h1), pool_out(w1)
        rows.append((f"MaxPool {POOL}x{POOL}, S={POOL}", f"{c_out} x {h2} x {w2}", 0, f"H: floor(({h1}-{POOL})/{POOL})+1 = {h2}"))
        h, w, c_in = h2, w2, c_out
    flat = c_in * h * w
    rows.append(("Flatten", f"{flat}", 0, f"{c_in}x{h}x{w}"))
    rows.append((f"Dropout {DROPOUT}", f"{flat}", 0, "ปิด neuron แบบสุ่มตอนฝึก กัน overfitting"))
    rows.append(("Fully-Connected", "1", flat + 1, f"{flat}x1 + 1 bias"))
    total = sum(r[2] for r in rows)
    check = sum(p.numel() for p in StockCNN(in_hw, channels).parameters())
    assert total == check, f"param mismatch {total} != {check}"
    lines = ["| Layer | Output (C x H x W) | Params | คำนวณ |", "|---|---|---:|---|"]
    lines += [f"| {a} | {b} | {c:,} | {d} |" for a, b, c, d in rows]
    lines.append(f"| **รวม** | | **{total:,}** | ตรวจกับ PyTorch แล้วตรงกัน |")
    return "\n".join(lines), total
