"""predict_all.py: which day it answers, and that a late run never replaces an answer made in time."""
import asyncio
import importlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import predict_all as A  # noqa: E402

ts = lambda s: pd.Timestamp(s, tz=A.TZ)  # noqa: E731


@pytest.mark.parametrize("now,target", [("2026-12-11 08:00", "2026-12-11"), ("2026-12-11 16:54", "2026-12-11"),
                                        ("2026-12-11 16:55", "2026-12-14"), ("2026-12-13 12:00", "2026-12-14"),
                                        ("2026-12-14 17:30", "2026-12-15")])
def test_target_day(now, target):
    assert A.target_day(ts(now)).date() == date.fromisoformat(target)


def test_a_price_feed_that_only_sends_heartbeats_is_given_up(monkeypatch):
    async def forever(*a):
        await asyncio.sleep(60)

    monkeypatch.setattr(A.feed, "_fetch", forever)
    with pytest.raises(RuntimeError, match="TimeoutError"):
        A.feed.fetch_bars("SET:KBANK", "5m", attempts=1, total=0.2)


@pytest.mark.parametrize("now,answered,late", [("2026-12-11 08:00", ["morning"], []), ("2026-12-11 12:50", ["morning", "afternoon"], ["morning"]),
                                               ("2026-12-10 12:50", ["morning"], ["morning"])])     # 10 Dec: the market was closed
def test_rounds_answered(now, answered, late):
    for stock in A.STOCKS:
        rows = [a for a in A.answers(ts(now)) if a["stock"] == stock]
        assert [a["round"] for a in rows if "price" in a] == answered
        assert [a["round"] for a in rows if a["late"]] == late
        assert all(a["problem"] for a in rows if "price" not in a)


def test_log_keeps_the_last_answer_made_in_time(tmp_path, monkeypatch):
    P1, P2 = (importlib.import_module(f"{t}_kbank.predict") for t in ("task1_price", "task2_UpDown"))
    monkeypatch.setattr(P1, "LOG", tmp_path / "task1_price_kbank/results/live/predictions.csv")
    monkeypatch.setattr(P2, "LIVE_DIR", tmp_path / "task2_UpDown_kbank/results/live")
    H = A.export_history
    (tmp_path / "data").mkdir()
    (tmp_path / "data/KBANK_5m.csv").write_text("datetime,open,high,low,close,volume\n2026-12-11T09:55:00+07:00,250,0,0,250,1\n")
    monkeypatch.setattr(H, "REPO", tmp_path)

    def run(now, r, price, up):
        now = ts(now)
        row = {"round": r, "target_date": "2026-12-14", "base": 248.0, "steps": 0, "price": price, "method": "CNN", "tuned": "{}"}
        way = {"ticker": "KBANK", "date": "2026-12-14", "session": r, "models": {"cnn": {"prob_up": 0.5, "pred_up": up}}, "submit": "cnn"}
        n = A.log([{"stock": "kbank", "round": r, "late": now > A.at(pd.Timestamp("2026-12-14"), A.DEADLINE[r]), "price": row, "direction": way}], now)
        one, two = (f("KBANK", H.load_5m("KBANK"))[("2026-12-14", r)] for f in (H.price_log, H.direction_log))
        return n, one["pred"], two["pred"], one["late"], two["late"]

    assert run("2026-12-13 20:00", "morning", 248.0, 0) == (2, 248.0, False, False, False)
    assert run("2026-12-14 09:20", "morning", 249.0, 1) == (2, 249.0, True, False, False)       # the newer one counts
    assert run("2026-12-14 12:50", "morning", 250.0, 0) == (0, 249.0, True, False, False)       # too late: ignored
    assert run("2026-12-14 14:00", "afternoon", 251.0, 1) == (2, 251.0, True, True, True)       # nothing was sent in time


def test_push_sends_only_the_log_and_only_from_main(tmp_path):
    def git(*a, cwd=tmp_path / "mine"):
        r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=cwd, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return r.stdout

    git("init", "-q", "--bare", "-b", "main", "web.git", cwd=tmp_path)
    for name in ("mine", "friend"):
        git("clone", "-q", "web.git", name, cwd=tmp_path)
        git("config", "user.name", "t", cwd=tmp_path / name)
        git("config", "user.email", "t@example.com", cwd=tmp_path / name)
    mine, friend = tmp_path / "mine", tmp_path / "friend"
    git("checkout", "-q", "-B", "main")
    for p in A.PUBLISH:
        f = mine / p if p.endswith(".json") else mine / p / "log.csv"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("old\n")
    (mine / "code.py").write_text("old\n")
    git("add", "-A")
    git("commit", "-qm", "start")
    git("push", "-q", "-u", "origin", "main")
    git("pull", "-q", "origin", "main", cwd=friend)
    (friend / "other.txt").write_text("from a friend\n")
    git("add", "-A", cwd=friend)
    git("commit", "-qm", "friend", cwd=friend)
    git("push", "-q", "origin", "HEAD:main", cwd=friend)

    (mine / "web/data/history.json").write_text("new\n")
    (mine / "task2_UpDown_kbank/results/live/new.json").write_text("new\n")
    (mine / "code.py").write_text("half finished\n")
    git("checkout", "-q", "-b", "work")
    assert not A.publish("forecast", mine)[0] and git("log", "--format=%s").split() == ["start"]
    git("checkout", "-q", "main")
    assert A.publish("forecast", mine) == (True, "ส่งขึ้นเว็บจริงแล้ว รอประมาณ 1 นาทีแล้วรีเฟรช")
    assert git("log", "origin/main", "--format=%s").split() == ["forecast", "friend", "start"]
    assert git("show", "--name-only", "--format=", "origin/main").split() == ["task2_UpDown_kbank/results/live/new.json", "web/data/history.json"]
    assert (mine / "code.py").read_text() == "half finished\n"
    git("remote", "set-url", "origin", str(tmp_path / "gone.git"))
    assert not A.publish("forecast", mine)[0]
