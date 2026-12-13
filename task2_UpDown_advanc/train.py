"""Train on every finished session so far and save the model that is sent (config.SEND) in model/.

    python -m task2_UpDown_<stock>.train

model/ml_<session>.joblib  logistic regression, for a session that sends it
model/cnn_<session>.pt     the CNN (5 networks), for a session that sends it
model/info.json            for each session: the model file, its inputs, the days it was trained on, its scores

predict.py does the same before every forecast, so the files always match the last answer.
"""
import json

import joblib
import pandas as pd

from .cnn import model as CNN
from .config import MODEL_DIR, MODEL_NAME, RESULTS_DIR, SEND, SESSIONS, TICKER
from .dataset import build, load_bars
from .ml import model as ML


def fit_both(d, n):
    """Both models on the first n sessions of a build() table."""
    return {"ml": ML.fit(d["X"][:n], d["y"][:n]), "cnn": CNN.fit(d["seq"][:n], d["y"][:n])}


def read_info():
    p = MODEL_DIR / "info.json"
    return json.loads(p.read_text()) if p.exists() else {"ticker": TICKER, "task": "up / not up", "sessions": {}}


def save(session, model, d, n):
    """Write the model that is sent and describe it in info.json."""
    MODEL_DIR.mkdir(exist_ok=True)
    kind = SEND[session]
    path = MODEL_DIR / (f"ml_{session}.joblib" if kind == "ml" else f"cnn_{session}.pt")
    joblib.dump(model, path) if kind == "ml" else CNN.save(model, path)
    scores = pd.read_csv(RESULTS_DIR / "scores.csv").set_index(["session", "kind"])
    info = read_info()
    info["sessions"][session] = {
        "file": path.name, "model": MODEL_NAME[kind],
        "input": d["feature_names"] if kind == "ml" else f"{d['seq'].shape[1]} five-minute bars x 3 channels",
        "answer": "up when the probability is above 0.5",
        "trained_from": str(d["dates"][0]), "trained_through": str(d["dates"][n - 1]), "days": n,
        **{m: float(scores.loc[(session, kind), m]) for m in ("accuracy", "f1_up", "mcc")}}
    (MODEL_DIR / "info.json").write_text(json.dumps(info, indent=2) + "\n")


def main():
    data = build(load_bars())
    for s in SESSIONS:
        d, n = data[s], len(data[s]["y"])
        save(s, fit_both(d, n)[SEND[s]], d, n)
        print(f"{TICKER} {s}: trained on {n} days up to {d['dates'][-1]}")


if __name__ == "__main__":
    main()
