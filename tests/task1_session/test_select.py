import numpy as np
import pandas as pd

from advanc.ml.task1_session import select, ticks
from advanc.ml.task1_session.config import TRAIN_END


def test_answer_threshold():
    base, tick = np.array([300.0] * 3), np.array([1.0] * 3)
    value = np.tile(ticks.CLASSES.astype(float), (3, 1))

    def prob_for(e):  # a distribution whose mean is e, between the two nearest classes
        p = np.zeros(len(ticks.CLASSES))
        lo = int(np.floor(e))
        w = e - lo
        p[ticks.CLASSES == lo] = 1 - w
        if w:
            p[ticks.CLASSES == lo + 1] = w
        return p

    assert ticks.answer(prob_for(0.6)[None], value[:1], base[:1], tick[:1], tau=0.75)[0] == 300.0
    assert ticks.answer(prob_for(-0.8)[None], value[:1], base[:1], tick[:1], tau=0.75)[0] == 299.0
    assert ticks.answer(prob_for(0.5)[None], value[:1], base[:1], tick[:1], tau=0.5)[0] == 300.0
    assert ticks.answer(prob_for(1.6)[None], value[:1], base[:1], tick[:1], tau=0.5)[0] == 302.0


def test_selection_never_reads_val(monkeypatch):
    seen = []
    real = select.score_probs

    def spy(frame, *a, **k):
        seen.append(pd.to_datetime(frame["date"]).max())
        return real(frame, *a, **k)

    monkeypatch.setattr(select, "score_probs", spy)
    select.run_round("afternoon", intervals=["1h"], group_sets=[("base", "detail")], fast=True, log=lambda *x: None)
    assert seen and max(seen) <= pd.Timestamp(TRAIN_END)
