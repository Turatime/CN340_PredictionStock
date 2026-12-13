"""The CNN: 3 x [Conv 3x3 -> BatchNorm -> ReLU -> MaxPool], then one output (23,585 parameters).

The output is the predicted move from the price in the picture. Trained on the last `window`
days; the newest 20% of them are a holdout that only decides when to stop. The forecast is the
mean of 3 networks with different random seeds.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from .images import H, bars_in_image

SCALE = 100.0      # the network learns bps / SCALE
SEEDS = (0, 1, 2)
HOLDOUT = 0.2


@dataclass(frozen=True)
class Config:
    n_bars: int = 30
    width: int = 16
    dropout: float = 0.3
    head: str = "gap"          # "gap" = average over the picture, "flat" = keep positions
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 64
    max_epochs: int = 40
    patience: int = 6
    train_on: str = "all"      # "all" pictures, only "full" ones, or only the "forecast" one of each day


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
        else:
            size = c * (H // 8) * (3 * cfg.n_bars // 2 // 2 // 2)
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(cfg.dropout), nn.Linear(size, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


def _t(images) -> torch.Tensor:
    return torch.from_numpy(np.asarray(images, dtype=np.float32))[:, None]


def train_one(cfg: Config, Xtr, ytr, Xho, yho, seed: int) -> CandleCNN:
    """Fit one network, stop when the holdout loss has not improved for `patience` epochs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CandleCNN(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    Xtr, Xho = _t(Xtr), _t(Xho)
    ytr, yho = (torch.tensor(np.asarray(y) / SCALE, dtype=torch.float32) for y in (ytr, yho))
    best, best_state, wait = np.inf, None, 0
    for _ in range(cfg.max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), cfg.batch):
            idx = perm[i:i + cfg.batch]
            if len(idx) < 2:   # BatchNorm needs more than one picture
                continue
            opt.zero_grad()
            nn.functional.mse_loss(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = float(nn.functional.mse_loss(model(Xho), yho))
        if loss < best - 1e-9:
            best, wait, best_state = loss, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def fit(meta: pd.DataFrame, images, start, window: int, cfg: Config = Config()) -> list:
    """The 3 networks trained on the `window` target days before `start`."""
    dates = meta["date"].values
    days = np.unique(dates)
    days = days[days < np.datetime64(pd.Timestamp(start))][-window:]
    n_ho = max(1, int(round(HOLDOUT * len(days))))
    use = meta["xd"].values == 0          # a dividend day is not a normal move
    if cfg.train_on == "full":
        use &= bars_in_image(images) == cfg.n_bars
    elif cfg.train_on == "forecast":
        use &= meta["forecast"].values
    tr, ho = np.isin(dates, days[:-n_ho]) & use, np.isin(dates, days[-n_ho:]) & use
    y = meta["y_bps"].values
    return [train_one(cfg, images[tr], y[tr], images[ho], y[ho], s) for s in SEEDS]


def predict(nets: list, images) -> np.ndarray:
    """Predicted move in bps, mean of the networks."""
    with torch.no_grad():
        return np.mean([n(_t(images)).numpy() * SCALE for n in nets], axis=0)


def save(nets: list, cfg: Config, path) -> None:
    torch.save({"config": asdict(cfg), "nets": [n.state_dict() for n in nets]}, path)


def load(path) -> tuple:
    d = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Config(**d["config"])
    nets = []
    for state in d["nets"]:
        n = CandleCNN(cfg)
        n.load_state_dict(state)
        nets.append(n.eval())
    return nets, cfg
