"""Train the models that are sent (config.SEND) on every day so far and save them in model/.

    python -m task1_price_<stock>.train      # ML: seconds to a minute; a CNN takes a few minutes

model/ml_<name>.joblib   the ML model (one file serves both rounds when both send it)
model/cnn_<round>.pt     the CNN (3 networks), only for a round that sends the CNN
model/info.json          for each round: the model file, its inputs, the days it was trained on, its score
"""
from __future__ import annotations

import json

import joblib
import pandas as pd

from .config import CNN_WINDOW, ML_MODEL, MODEL_DIR, RESULTS_DIR, ROUNDS, SEND, TICKER
from .ml import engine as E


def ml_path(round_name: str):
    return MODEL_DIR / f"ml_{ML_MODEL[round_name].lower()}.joblib"


def cnn_path(round_name: str):
    return MODEL_DIR / f"cnn_{round_name}.pt"


def train_ml(start, name: str) -> dict:
    """Model `name` trained on the days before `start`."""
    frames = E.load_frames()
    d = E.design(frames, start, models=[name])
    st = E.stack(frames, d["columns"])
    used = E.before(st, start, E.model_window())["date"]
    return {"model": E.fit(st, d["columns"], name, d["params"][name], start), "name": name,
            "features": d["features"], "columns": d["columns"], "params": d["params"][name],
            "trained_from": str(used.min().date()), "trained_through": str(used.max().date()), "days": int(used.nunique())}


def train_cnn(start, round_name: str) -> dict:
    from .cnn import images as I
    from .cnn import network as N
    cfg = N.Config()
    meta, images = I.build(round_name, cfg.n_bars)
    keep = (meta["date"] <= max(f["date"].max() for f in E.load_frames().values())).values
    meta, images = meta[keep].reset_index(drop=True), images[keep]
    nets = N.fit(meta, images, start, CNN_WINDOW[round_name], cfg)
    days = sorted(meta.loc[meta["date"] < pd.Timestamp(start), "date"].unique())[-CNN_WINDOW[round_name]:]
    return {"nets": nets, "config": cfg, "trained_from": str(pd.Timestamp(days[0]).date()),
            "trained_through": str(pd.Timestamp(days[-1]).date()), "days": len(days)}


def read_info() -> dict:
    p = MODEL_DIR / "info.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save(kind: str, round_name: str, got: dict) -> None:
    """Write the model file and describe it in info.json."""
    MODEL_DIR.mkdir(exist_ok=True)
    info = read_info() or {"ticker": TICKER, "task": "price", "rounds": {}}
    scores = pd.read_csv(RESULTS_DIR / "scores.csv").set_index(["round", "kind"])
    when = {k: got[k] for k in ("trained_from", "trained_through", "days")}
    if kind == "ml":
        joblib.dump(got, ml_path(round_name))
        targets = [r for r in ROUNDS if SEND[r] == "ml" and ML_MODEL[r] == got["name"]]
        text = {"file": ml_path(round_name).name, "model": got["name"], "params": got["params"], "columns": got["columns"]}
    else:
        from .cnn import network as N
        N.save(got["nets"], got["config"], cnn_path(round_name))
        targets = [round_name]
        text = {"file": cnn_path(round_name).name, "model": "CNN", "input": "picture 32 x 90 of the last 30 five-minute bars"}
    for r in targets:
        info["rounds"][r] = {**text, **when, "score_vs_base": round(float(scores.loc[(r, kind), "ratio"]), 4)}
    (MODEL_DIR / "info.json").write_text(json.dumps(info, indent=2) + "\n")


def main() -> int:
    start = pd.Timestamp("2100-01-01")     # every day in the data
    done = set()
    for r in ROUNDS:
        path = ml_path(r) if SEND[r] == "ml" else cnn_path(r)
        if path not in done:
            save(SEND[r], r, train_ml(start, ML_MODEL[r]) if SEND[r] == "ml" else train_cnn(start, r))
            done.add(path)
            print(f"saved {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
