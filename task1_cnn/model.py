"""CNN for candlestick images and its training loop.

CandleCNN with the default config (width 16, dropout 0.3, head "gap") is the same network
as advanc.cnn.task1_session.run.SmallCNN (23,585 parameters, test in tests/task1_cnn):

  input 1 x 32 x 3n
  3 x [Conv 3x3 (padding 1) -> BatchNorm -> ReLU -> MaxPool 2x2]   (16, 32, 64 channels)
  head "gap":  global average pool -> dropout -> Linear(64, 1)
  head "flat": flatten (keeps where a pattern is: left = old, right = latest) -> dropout -> Linear

The output is the move from the price at t, in bps / 100.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from advanc.cnn.task1_session.run import H

SCALE = 100.0  # target in the loss = bps / SCALE


@dataclass(frozen=True)
class Config:
    n_bars: int = 30
    width: int = 16
    dropout: float = 0.3
    head: str = "gap"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 64
    max_epochs: int = 40
    patience: int = 6
    # which images to train (and stop) on: "all" = every 5 minutes (also earlier, partly blank
    # images), "full" = only images that show all n_bars bars of the session, "forecast" = only
    # the forecast-time image of each past day (1 per day, exactly what is used to forecast)
    train_on: str = "all"

    def changed(self) -> dict:
        """Settings that differ from the default (max_epochs is a run budget, not a setting)."""
        base = asdict(Config())
        return {k: v for k, v in asdict(self).items() if v != base[k] and k != "max_epochs"}

    def name(self) -> str:
        c = self.changed()
        return "default" if not c else ",".join(f"{k}={v}" for k, v in c.items())


class CandleCNN(nn.Module):
    def __init__(self, cfg: Config = Config()):
        super().__init__()
        layers, c = [], 1
        for k in (cfg.width, 2 * cfg.width, 4 * cfg.width):
            layers += [nn.Conv2d(c, k, 3, padding=1), nn.BatchNorm2d(k), nn.ReLU(), nn.MaxPool2d(2)]
            c = k
        self.features = nn.Sequential(*layers)
        if cfg.head == "gap":
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(cfg.dropout), nn.Linear(c, 1))
        elif cfg.head == "flat":
            h, w = H, 3 * cfg.n_bars
            for _ in range(3):
                h, w = h // 2, w // 2
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(cfg.dropout), nn.Linear(c * h * w, 1))
        else:
            raise ValueError(cfg.head)

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _t(x) -> torch.Tensor:
    return torch.from_numpy(np.asarray(x, dtype=np.float32))[:, None]


def fit_predict(cfg: Config, Xtr, ytr, Xho, yho, Xout: list, seed: int):
    """Fit on (Xtr, ytr), stop on the holdout loss (patience epochs without a better one),
    restore the best epoch and predict each array of Xout. y and the output are in bps.
    Returns (list of predictions, best epoch)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CandleCNN(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    Xtr, Xho = _t(Xtr), _t(Xho)
    ytr = torch.tensor(np.asarray(ytr) / SCALE, dtype=torch.float32)
    yho = torch.tensor(np.asarray(yho) / SCALE, dtype=torch.float32)
    best, best_state, best_ep, wait = np.inf, None, 0, 0
    for ep in range(cfg.max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), cfg.batch):
            idx = perm[i:i + cfg.batch]
            if len(idx) < 2:  # BatchNorm needs more than one image
                continue
            opt.zero_grad()
            nn.functional.mse_loss(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = float(nn.functional.mse_loss(model(Xho), yho))
        if loss < best - 1e-9:
            best, best_ep, wait = loss, ep + 1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out = [model(_t(x)).numpy() * SCALE if len(x) else np.zeros(0) for x in Xout]
    return out, best_ep
