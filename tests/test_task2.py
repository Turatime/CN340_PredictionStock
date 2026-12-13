"""Task 2: no future data in a live answer, and the 'bars are there' check."""
import importlib
from datetime import date

import numpy as np
import pytest

pytest.importorskip("torch")
STOCKS = ("advanc", "kbank")


@pytest.mark.parametrize("stock", STOCKS)
@pytest.mark.parametrize("session", ["morning", "afternoon"])
def test_live_row_equals_the_training_row_and_ignores_later_bars(stock, session):
    D = importlib.import_module(f"task2_UpDown_{stock}.dataset")
    bars, day = D.load_bars(), date(2026, 10, 20)
    full = D.build(bars)[session]
    i = full["dates"].index(day)
    later = bars.copy()
    cut = (later.date > day) | ((later.date == day) & (later.hm > (D.MORNING[1] if session == "afternoon" else 0)))
    later.loc[cut, ["open", "high", "low", "close"]] *= 1.5       # must not matter
    live = D.live_table(later, day, session)
    assert live["dates"] == full["dates"][:i + 1]
    assert np.allclose(live["X"], full["X"][:i + 1]) and np.allclose(live["seq"], full["seq"][:i + 1])
    assert np.array_equal(live["y"][:i], full["y"][:i])


def test_an_unfinished_last_day_is_not_a_training_row():
    D = importlib.import_module("task2_UpDown_kbank.dataset")
    bars, day = D.load_bars(), date(2026, 10, 20)
    half = bars[(bars.date < day) | ((bars.date == day) & (bars.hm < D.AFTERNOON[1]))]
    assert day not in D.build(half)["morning"]["dates"]


def test_ready_waits_for_the_bars_each_session_needs():
    P = importlib.import_module("task2_UpDown_kbank.predict")
    bars, day = P.load_bars(), date(2026, 10, 20)
    assert P.ready(bars, day, "morning") == "" and P.ready(bars, day, "afternoon") == ""
    assert "12:25" in P.ready(bars[(bars.date < day) | (bars.hm < 745)], day, "afternoon")
    prev = max(d for d in bars.date.unique() if d < day)
    assert "closing bar" in P.ready(bars[~((bars.date == prev) & (bars.hm == 995))], day, "morning")


@pytest.mark.parametrize("stock", STOCKS)
def test_the_sent_model_is_never_a_constant_answer(stock):
    C = importlib.import_module(f"task2_UpDown_{stock}.config")
    assert set(C.SEND.values()) <= {"ml", "cnn"}
