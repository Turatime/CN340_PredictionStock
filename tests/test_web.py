"""The two web pages: the numbers come from the logs, and no page names a model."""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
sys.path.insert(0, str(REPO / "scripts"))
import export_history as H  # noqa: E402


def test_history_is_up_to_date_and_agrees_with_the_blind_test():
    saved = json.loads((WEB / "data" / "history.json").read_text())
    assert saved == json.loads(json.dumps(H.rows()))
    blind = json.loads((WEB / "data" / "blind.json").read_text())
    assert len(blind) == 40 and all({**b, "late": False} in saved for b in blind)


def test_a_day_without_trading_is_marked_closed(monkeypatch):
    monkeypatch.setattr(H, "price_log", lambda t, bars: {(d, "morning"): {"pred": 1.0, "actual": None, "late": False}
                                                         for d in ("2026-12-10", "2099-01-05")})
    got = {r["date"]: r.get("closed") for r in H.rows() if r["task"] == "price" and r["date"] >= "2026-12-01"}
    assert got == {"2026-12-10": True, "2099-01-05": None}


def test_the_page_never_names_a_model():
    names = re.compile(r"naive|histgb|logistic|logreg|\bann\b|\bcnn\b|always_not_up|random ?forest|ridge", re.I)
    shown = [*WEB.glob("*.html"), *(WEB / "data").glob("*"), *(WEB / "js").glob("*.js")]
    assert len(shown) >= 5
    for p in shown:
        assert not names.search(p.read_text()), f"{p.name}: {names.search(p.read_text()).group()}"
