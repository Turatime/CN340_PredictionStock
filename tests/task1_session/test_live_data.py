import importlib.util
import json

import pandas as pd

from advanc.ml.task1_session import predict as P
from advanc.ml.task1_session.config import RESULTS_DIR

spec = importlib.util.spec_from_file_location("fetch_intraday", "scripts/fetch_intraday.py")
FI = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FI)
TZ = "Asia/Bangkok"


def bars(times, day="2026-10-28"):
    idx = pd.DatetimeIndex([f"{day} {t}" for t in times]).tz_localize(TZ)
    return pd.DataFrame({c: 1.0 for c in FI.COLUMNS}, index=idx)


def test_complete_only_drops_forming_bars():
    b = bars(["10:00", "11:00", "12:00"])
    now = pd.Timestamp("2026-10-28 12:40", tz=TZ)  # 12:00-12:30 bar is out only at 12:45 with a 15-minute delay
    assert list(FI.complete_only(b, "1h", now, 15, set_session=True).index.strftime("%H:%M")) == ["10:00", "11:00"]
    now = pd.Timestamp("2026-10-28 12:46", tz=TZ)
    assert list(FI.complete_only(b, "1h", now, 15, set_session=True).index.strftime("%H:%M")) == ["10:00", "11:00", "12:00"]
    q = bars(["12:00", "12:15"])
    assert list(FI.complete_only(q, "15m", pd.Timestamp("2026-10-28 12:44", tz=TZ), 15, True).index.strftime("%H:%M")) == ["12:00"]


def test_needed_sources_follow_the_features():
    cfg = json.loads((RESULTS_DIR / "live" / "config.json").read_text())
    for rnd in ("morning", "afternoon"):
        got = P.needed_sources(cfg[rnd])
        feats = [f for m in P.members(cfg[rnd]) for f in m["features"]]
        assert {"1h", cfg[rnd]["interval"]} <= set(got["ADVANC"])
        for sym in {s for _, s in P.SOURCE_OF}:  # a source is fetched exactly when one of its features is used
            used = any(f.startswith(p) for p, s in P.SOURCE_OF if s == sym for f in feats)
            assert (sym in got) == used, (rnd, sym)


def test_missing_last_morning_bar_falls_back(monkeypatch):
    real = P.load_bars

    def no_1215(name, interval):
        b = real(name, interval)
        if interval == "15m":
            b = b.drop(pd.Timestamp("2026-10-28 12:15", tz=TZ))
        return b

    monkeypatch.setattr(P, "load_bars", no_1215)
    cfg = json.loads((RESULTS_DIR / "live" / "config.json").read_text())["afternoon"]
    out = P.forecast("afternoon", cfg, pd.Timestamp("2026-10-28 12:46", tz=TZ))
    assert out["method"] == "naive-fallback" and "12:30" in out["note"]


def test_fetch_retries_an_empty_reply(monkeypatch, tmp_path):
    full = bars([f"{h:02d}:00" for h in range(10, 17)] * 1)
    full = pd.concat([full.shift(i, freq="D") for i in range(20)]).sort_index()
    replies = [full.iloc[:0], full]
    monkeypatch.setattr(FI, "fetch_bars", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(FI.time, "sleep", lambda s: None)
    assert FI.main(["--tickers", "SP:SPX", "--intervals", "1h", "--data-dir", str(tmp_path)]) == 0
    assert (tmp_path / "SPX_1h.csv").exists()
