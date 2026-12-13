"""The logs as the web page reads them: blind-test answers stay as they were sent, results only when the session is over."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_history as H  # noqa: E402


def setup(tmp_path, monkeypatch, bars):
    monkeypatch.setattr(H, "REPO", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "KBANK_5m.csv").write_text(
        "datetime,open,high,low,close,volume\n" + "".join(f"2026-11-{t}:00+07:00,{o},0,0,{c},1\n" for t, o, c in bars))
    return H.load_5m("KBANK")


def log(tmp_path, folder, day, hour="02:20", **extra):
    d = tmp_path / "task2_UpDown_kbank" / "results" / folder
    d.mkdir(parents=True, exist_ok=True)
    j = {"date": day, "session": "morning", "created_utc": f"{day}T{hour}:00+00:00",
         "models": {"logreg": {"prob_up": 0.61, "pred_up": 1}, "cnn": {"prob_up": 0.45, "pred_up": 0}}, **extra}
    if folder == "blind_test":
        j["models"].update(ann={"prob_up": 0.4, "pred_up": 0}, always_not_up={"prob_up": 0.0, "pred_up": 0})
    (d / f"{day}_morning.json").write_text(json.dumps(j))


def test_blind_answers_stay_and_later_ones_use_the_named_model(tmp_path, monkeypatch):
    bars = setup(tmp_path, monkeypatch, [("09T09:55", 100, 100), ("09T12:25", 101, 102), ("16T09:55", 100, 100)])
    log(tmp_path, "blind_test", "2026-11-09")
    log(tmp_path, "live", "2026-11-16", hour="02:31", submit="logreg")
    got = H.direction_log("KBANK", bars)
    assert got[("2026-11-09", "morning")] == {"pred": False, "actual": True, "late": False}
    assert got[("2026-11-16", "morning")] == {"pred": True, "actual": None, "late": True}     # no 12:25 bar yet; made 09:31


def test_last_price_wins_and_the_result_waits_for_the_closing_bar(tmp_path, monkeypatch):
    bars = setup(tmp_path, monkeypatch, [("09T12:25", 241, 243), ("09T16:30", 244, 244)])
    d = tmp_path / "task1_price_kbank" / "results" / "live"
    d.mkdir(parents=True)
    (d / "predictions.csv").write_text(
        "made_at,round,target_date,base,steps,price,method,tuned,note\n"
        "2026-11-09T09:16:00+07:00,morning,2026-11-09,241,0,241,naive,,\n"
        "2026-11-09T09:20:00+07:00,morning,2026-11-09,241,1,242,CNN,,\n"
        "2026-11-09T12:46:00+07:00,afternoon,2026-11-09,243,0,243,ANN,,replay: run after the deadline\n")
    assert H.price_log("KBANK", bars) == {("2026-11-09", "morning"): {"pred": 242.0, "actual": 243.0, "late": False},
                                          ("2026-11-09", "afternoon"): {"pred": 243.0, "actual": None, "late": True}}
