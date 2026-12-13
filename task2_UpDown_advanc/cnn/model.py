"""CNN: a small 1-D network over the 5-minute bars (289 parameters), mean of 5 random seeds.

Three channels per bar: return since the first open, range, relative volume.
"""
import numpy as np
import torch
import torch.nn as nn

SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 60


class Cnn1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, 8, 3, padding=1), nn.ReLU(),
            nn.Conv1d(8, 8, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(8, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _t(seq, mean, std):
    return torch.tensor(((seq - mean) / std).transpose(0, 2, 1), dtype=torch.float32)


def fit(seq, y):
    """{"mean", "std", "nets"}; the scaling comes from the training days only."""
    torch.set_num_threads(2)
    mean, std = seq.mean(axis=(0, 1)), seq.std(axis=(0, 1)) + 1e-9
    A, t = _t(seq, mean, std), torch.tensor(y, dtype=torch.float32)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), dtype=torch.float32))
    nets = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = Cnn1d()
        opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-2)
        for _ in range(EPOCHS):
            net.train()
            opt.zero_grad()
            loss(net(A), t).backward()
            opt.step()
        nets.append(net.eval())
    return {"mean": mean, "std": std, "nets": nets}


def prob_up(model, seq):
    B = _t(seq, model["mean"], model["std"])
    with torch.no_grad():
        return np.mean([torch.sigmoid(n(B)).numpy() for n in model["nets"]], axis=0)


def save(model, path):
    torch.save({"mean": torch.tensor(model["mean"]), "std": torch.tensor(model["std"]),
                "nets": [n.state_dict() for n in model["nets"]]}, path)


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    nets = []
    for state in d["nets"]:
        n = Cnn1d()
        n.load_state_dict(state)
        nets.append(n.eval())
    return {"mean": d["mean"].numpy(), "std": d["std"].numpy(), "nets": nets}
