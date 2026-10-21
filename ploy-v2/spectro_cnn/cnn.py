"""
Small CNN + training loop (PyTorch, CPU).

Deliberately small (~12k parameters with pool_t=8; pool_t=1 is the v1 global-average-pool variant) because there are only ~900 training images and
neighbouring days' images are almost identical (63 of 64 days shared), so the
effective sample size is much smaller than the row count.

fit_one() trains on TRAIN only. VAL is used only to pick the epoch (early stopping on
val loss), exactly like the team uses val to pick hyper-parameters. TEST is never
looked at here -- it is only predicted with the chosen epoch's weights.
"""
import copy

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(2)


class SmallCNN(nn.Module):
    def __init__(self, in_ch: int = 3, n_aux: int = 0, dropout: float = 0.3, pool_t: int = 8):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, pool_t)), nn.Flatten(),   # keep pool_t time slots: recency matters
        
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(32 * pool_t + n_aux, 16), nn.ReLU(), nn.Dropout(dropout), nn.Linear(16, 1))

    def forward(self, x, aux=None):
        h = self.drop(self.features(x))
        if aux is not None:
            h = torch.cat([h, aux], dim=1)
        return self.head(h).squeeze(1)


def _loss_fn(task: str, pos_weight: float | None):
    if task == "reg":
        return nn.MSELoss()
    pw = None if pos_weight is None else torch.tensor(float(pos_weight))
    return nn.BCEWithLogitsLoss(pos_weight=pw)


@torch.no_grad()
def _predict(model, X, A):
    model.eval()
    return model(X, A).numpy()


def fit_one(task, Xtr, ytr, Xva, yva, Xte, Atr=None, Ava=None, Ate=None, seed=0,
            max_epochs=60, patience=10, lr=1e-3, wd=1e-2, batch=64, pos_weight=None, pool_t=8):
    """task: 'reg' (y standardized) or 'clf' (y in {0,1}). Returns raw outputs
    (regression value or logit) for val and test at the best-val-loss epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_aux = 0 if Atr is None else Atr.shape[1]
    model = SmallCNN(Xtr.shape[1], n_aux, pool_t=pool_t)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = _loss_fn(task, pos_weight)

    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva.astype(np.float32))
    Xte_t = torch.from_numpy(Xte)
    Atr_t = None if Atr is None else torch.from_numpy(Atr.astype(np.float32))
    Ava_t = None if Ava is None else torch.from_numpy(Ava.astype(np.float32))
    Ate_t = None if Ate is None else torch.from_numpy(Ate.astype(np.float32))

    best = {"loss": np.inf, "epoch": 0, "state": None}
    bad = 0
    n = len(Xtr)
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(n)
        for s in range(0, n, batch):
            b = order[s:s + batch]
            if len(b) < 2:                       # BatchNorm needs >1 sample
                continue
            opt.zero_grad()
            out = model(Xtr_t[b], None if Atr_t is None else Atr_t[b])
            loss_fn(out, ytr_t[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Xva_t, Ava_t), yva_t))
        if val_loss < best["loss"] - 1e-5:
            best = {"loss": val_loss, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best["state"])
    return {"val": _predict(model, Xva_t, Ava_t), "test": _predict(model, Xte_t, Ate_t),
            "epoch": best["epoch"], "val_loss": best["loss"]}


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_fixed(task, Xtr, ytr, Xte, Atr=None, Ate=None, seed=0, epochs=10,
              lr=1e-3, wd=1e-2, batch=64, pos_weight=None, pool_t=8):
    """Refit on the FULL train window for a fixed number of epochs (chosen earlier on the
    inner-val split). No validation data, no early stopping. Returns raw test outputs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_aux = 0 if Atr is None else Atr.shape[1]
    model = SmallCNN(Xtr.shape[1], n_aux, pool_t=pool_t)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = _loss_fn(task, pos_weight)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    Atr_t = None if Atr is None else torch.from_numpy(Atr.astype(np.float32))
    Ate_t = None if Ate is None else torch.from_numpy(Ate.astype(np.float32))
    n = len(Xtr)
    for _ in range(int(epochs)):
        model.train()
        order = rng.permutation(n)
        for s in range(0, n, batch):
            b = order[s:s + batch]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss_fn(model(Xtr_t[b], None if Atr_t is None else Atr_t[b]), ytr_t[b]).backward()
            opt.step()
    return {"test": _predict(model, torch.from_numpy(Xte), Ate_t)}
