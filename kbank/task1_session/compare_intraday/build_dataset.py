"""Build the approved, development-only KBANK 5m next-bar dataset.

This script never writes the source CSV and never numeric-parses rows at or
after the frozen test cutoff. Run artifacts are exclusive and test-free.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
TASK_DIR = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "KBANK_5m.csv"
PROTOCOL = Path(__file__).resolve().with_name("PROTOCOL.md")
RUN_ID = "compare_20261101_v1"
RUN_DIR = TASK_DIR / "runs" / RUN_ID
CUTOFF = "2026-10-21"
TZ_OFFSET = timedelta(hours=7)
BAR_MINUTES = 5
SESSION_SLOTS = {
    "morning": tuple(f"09:{m:02d}" for m in range(55, 60, 5))
    + tuple(f"{h:02d}:{m:02d}" for h in range(10, 12) for m in range(0, 60, 5))
    + tuple(f"12:{m:02d}" for m in range(0, 30, 5)),
    "afternoon": tuple(f"13:{m:02d}" for m in range(55, 60, 5))
    + tuple(f"{h:02d}:{m:02d}" for h in range(14, 16) for m in range(0, 60, 5))
    + tuple(f"16:{m:02d}" for m in range(0, 30, 5)),
}
WINDOWS = (6, 12, 24)
HORIZONS = (1, 3, 6)
OUTER_FOLDS = 5
VALIDATION_DATES = 20
EMBARGO_DATES = 1
OHLC_CHANNELS = ("open", "high", "low", "close")
OHLCV_CHANNELS = OHLC_CHANNELS + (
    "log1p_volume",
    "range_rel",
    "cumulative_log_return",
    "trailing_3_bar_rv",
)
EXPECTED_TRACK_SAMPLES = {
    "w6_h1_ohlc": 15686,
    "w6_h3_ohlc": 14386,
    "w6_h6_ohlc": 12458,
    "w12_h1_ohlc": 11821,
    "w12_h3_ohlc": 10549,
    "w12_h6_ohlc": 8653,
    "w24_h1_ohlc": 4289,
    "w24_h3_ohlc": 3057,
    "w24_h6_ohlc": 1219,
    "w12_h1_ohlcv": 11821,
}
EXPECTED_PRIMARY_FOLD_COUNTS = (
    (8026, 760),
    (8786, 759),
    (9545, 760),
    (10305, 744),
    (11053, 734),
)
CONFIG = {
    "cutoff": CUTOFF,
    "bar_minutes": BAR_MINUTES,
    "session_slots": SESSION_SLOTS,
    "windows": WINDOWS,
    "horizons": HORIZONS,
    "outer_folds": OUTER_FOLDS,
    "validation_dates": VALIDATION_DATES,
    "embargo_dates": EMBARGO_DATES,
    "ohlc_channels": OHLC_CHANNELS,
    "ohlcv_channels": OHLCV_CHANNELS,
    "expected_track_samples": EXPECTED_TRACK_SAMPLES,
    "expected_primary_fold_counts": EXPECTED_PRIMARY_FOLD_COUNTS,
}


@dataclass(frozen=True)
class Bar:
    timestamp: datetime
    values: tuple[float, float, float, float, float]
    source_line: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def read_development_source(path: Path) -> tuple[list[Bar], dict]:
    """Hash the complete file, but only parse OHLCV before CUTOFF."""
    initial_hash = sha256_file(path)
    bars_by_timestamp: dict[datetime, Bar] = {}
    source_rows = development_rows = post_cutoff_rows = 0
    exact_duplicate_rows = conflicting_duplicate_rows = 0
    unsorted_adjacent_rows = 0
    previous_timestamp = None
    offsets = Counter()
    expected_header = ["datetime", "open", "high", "low", "close", "volume"]

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != expected_header:
            raise ValueError(f"Unexpected source columns: {reader.fieldnames!r}")
        for line_number, row in enumerate(reader, start=2):
            source_rows += 1
            timestamp_text = row["datetime"]
            if not timestamp_text or len(timestamp_text) < 10:
                raise ValueError(f"Invalid datetime at source line {line_number}")
            date_text = timestamp_text[:10]
            timestamp = datetime.fromisoformat(timestamp_text)
            if timestamp.tzinfo is None or timestamp.utcoffset() != TZ_OFFSET:
                raise ValueError(
                    f"Expected explicit Asia/Bangkok +07:00 timestamp at line {line_number}"
                )
            offsets[str(timestamp.utcoffset())] += 1
            if date_text >= CUTOFF:
                post_cutoff_rows += 1
                continue

            development_rows += 1
            if previous_timestamp is not None and timestamp < previous_timestamp:
                unsorted_adjacent_rows += 1
            previous_timestamp = timestamp
            values = tuple(float(row[key]) for key in ("open", "high", "low", "close", "volume"))
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite OHLCV at source line {line_number}")
            open_, high, low, close, volume = values
            if min(open_, high, low, close) <= 0 or volume < 0:
                raise ValueError(f"Invalid OHLCV sign at source line {line_number}")
            if high < max(open_, close, low) or low > min(open_, close, high):
                raise ValueError(f"Inconsistent OHLC bounds at source line {line_number}")

            current = Bar(timestamp, values, line_number)
            prior = bars_by_timestamp.get(timestamp)
            if prior is not None:
                if prior.values == current.values:
                    exact_duplicate_rows += 1
                    continue
                conflicting_duplicate_rows += 1
                continue
            bars_by_timestamp[timestamp] = current

    final_hash = sha256_file(path)
    if final_hash != initial_hash:
        raise RuntimeError("Source data changed while being read; refusing to build artifacts.")
    if conflicting_duplicate_rows:
        raise ValueError(
            f"Found {conflicting_duplicate_rows} conflicting duplicate timestamps; "
            "no row was chosen."
        )

    bars = sorted(bars_by_timestamp.values(), key=lambda bar: bar.timestamp)
    if not bars:
        raise ValueError("No development rows exist before the test cutoff.")
    metadata = {
        "source_path": str(path.relative_to(ROOT)),
        "source_sha256_full_file": initial_hash,
        "source_sha256_verified_after_read": final_hash,
        "source_rows_total": source_rows,
        "source_rows_before_cutoff_including_exact_duplicates": development_rows,
        "source_rows_at_or_after_cutoff_timestamp_only": post_cutoff_rows,
        "unique_development_bars": len(bars),
        "exact_duplicate_rows_removed_explicitly": exact_duplicate_rows,
        "conflicting_duplicate_rows": conflicting_duplicate_rows,
        "unsorted_adjacent_development_rows": unsorted_adjacent_rows,
        "timestamp_utc_offsets": dict(offsets),
        "development_first_timestamp": bars[0].timestamp.isoformat(),
        "development_last_timestamp": bars[-1].timestamp.isoformat(),
        "development_dates": len({bar.timestamp.date() for bar in bars}),
    }
    return bars, metadata


def session_slots_for_date(date_text: str, session: str) -> tuple[datetime, ...]:
    return tuple(
        datetime.fromisoformat(f"{date_text}T{hm}:00+07:00")
        for hm in SESSION_SLOTS[session]
    )


def make_quality_report(bars: list[Bar]) -> tuple[dict, list[dict]]:
    by_timestamp = {bar.timestamp: bar for bar in bars}
    by_date: dict[str, list[Bar]] = defaultdict(list)
    for bar in bars:
        by_date[bar.timestamp.date().isoformat()].append(bar)

    expected_all: set[datetime] = set()
    missing_rows: list[dict] = []
    date_rows: list[dict] = []
    missing_counts = Counter()
    incomplete_sessions = Counter()
    outside_continuous = []
    for date_text, day_bars in sorted(by_date.items()):
        present_by_session = {}
        for session in SESSION_SLOTS:
            expected = session_slots_for_date(date_text, session)
            expected_all.update(expected)
            present = [timestamp for timestamp in expected if timestamp in by_timestamp]
            absent = [timestamp for timestamp in expected if timestamp not in by_timestamp]
            present_by_session[session] = len(present)
            missing_counts[session] += len(absent)
            if absent:
                incomplete_sessions[session] += 1
                missing_rows.extend(
                    {
                        "date": date_text,
                        "session": session,
                        "missing_timestamp": timestamp.isoformat(),
                        "classification": "absent_bar_unknown_no_trade_or_data_omission",
                    }
                    for timestamp in absent
                )
        observed_times = {bar.timestamp for bar in day_bars}
        for timestamp in sorted(observed_times - expected_all):
            if timestamp.date().isoformat() == date_text:
                outside_continuous.append(timestamp.isoformat())
        date_rows.append(
            {
                "date": date_text,
                "observed_bars": len(day_bars),
                "morning_expected": len(SESSION_SLOTS["morning"]),
                "morning_observed": present_by_session["morning"],
                "morning_absent": len(SESSION_SLOTS["morning"]) - present_by_session["morning"],
                "afternoon_expected": len(SESSION_SLOTS["afternoon"]),
                "afternoon_observed": present_by_session["afternoon"],
                "afternoon_absent": len(SESSION_SLOTS["afternoon"]) - present_by_session["afternoon"],
            }
        )

    report = {
        "date_count": len(by_date),
        "first_date": min(by_date),
        "last_date": max(by_date),
        "continuous_session_slots_per_complete_date": sum(map(len, SESSION_SLOTS.values())),
        "expected_continuous_slots": len(expected_all),
        "observed_continuous_slots": sum(timestamp in by_timestamp for timestamp in expected_all),
        "absent_continuous_slots_by_session": dict(missing_counts),
        "dates_with_absent_slots_by_session": dict(incomplete_sessions),
        "absent_slot_classification": (
            "The CSV has no trade/no-trade or feed-arrival flag; absent expected timestamps "
            "cannot be attributed to no trades versus a data omission."
        ),
        "off_continuous_session_bar_count": len(outside_continuous),
        "off_continuous_session_bars_by_time": dict(
            Counter(datetime.fromisoformat(value).strftime("%H:%M") for value in outside_continuous)
        ),
        "off_continuous_session_timestamps": outside_continuous,
        "official_calendar_verified": False,
        "holiday_and_partial_session_caveat": (
            "A date present in the file is not proof of a full normal session; "
            "no external SET calendar was used."
        ),
        "timezone": "All development timestamps have explicit +07:00 offsets (Asia/Bangkok).",
        "price_adjustment": (
            "Source documentation identifies TradingView Premium, SET regular session, "
            "split-adjusted data. Corporate-action adjustment was not independently verified."
        ),
        "bar_timestamp_semantics": (
            "Source documentation says timestamps are bar starts; this was not independently "
            "verified against exchange event timestamps."
        ),
        "target_and_window_policy": (
            "Only exact consecutive 5-minute bars inside 09:55-12:30 or 13:55-16:30 "
            "sessions are eligible; no missing bar is synthesized. The 16:35 feed bar is "
            "outside the continuous sessions and is excluded."
        ),
    }
    return report, missing_rows + date_rows


def add_window_features(
    window: list[Bar], base_close: float, feature_set: str
) -> np.ndarray:
    values = np.asarray([bar.values for bar in window], dtype=np.float64)
    relative_ohlc = values[:, :4] / base_close - 1.0
    if feature_set == "ohlc":
        return relative_ohlc
    log_volume = np.log1p(values[:, 4:5])
    range_relative = ((values[:, 1] - values[:, 2]) / base_close)[:, None]
    log_closes = np.log(values[:, 3])
    cumulative_return = (log_closes - log_closes[0])[:, None]
    returns = np.diff(log_closes, prepend=log_closes[0])
    trailing_rv = np.zeros(len(window), dtype=np.float64)
    for index in range(len(window)):
        recent = returns[max(1, index - 2) : index + 1]
        trailing_rv[index] = float(np.sqrt(np.sum(recent**2)))
    return np.column_stack(
        [relative_ohlc, log_volume, range_relative, cumulative_return, trailing_rv]
    )


def build_track(
    bars: list[Bar], window_size: int, horizon: int, feature_set: str
) -> dict[str, np.ndarray]:
    by_timestamp = {bar.timestamp: bar for bar in bars}
    dates = sorted({bar.timestamp.date().isoformat() for bar in bars})
    samples_x = []
    targets = []
    base_prices = []
    target_prices = []
    origins = []
    target_times = []
    target_dates = []
    sessions = []
    sample_keys = set()

    for date_text in dates:
        for session in SESSION_SLOTS:
            slots = session_slots_for_date(date_text, session)
            present = [timestamp in by_timestamp for timestamp in slots]
            index = 0
            while index < len(slots):
                if not present[index]:
                    index += 1
                    continue
                end = index + 1
                while end < len(slots) and present[end]:
                    end += 1
                run = slots[index:end]
                last_origin = len(run) - horizon - 1
                first_origin = window_size - 1
                for origin_index in range(first_origin, last_origin + 1):
                    input_bars = [
                        by_timestamp[timestamp]
                        for timestamp in run[origin_index - window_size + 1 : origin_index + 1]
                    ]
                    origin = run[origin_index]
                    target_time = run[origin_index + horizon]
                    base = by_timestamp[origin].values[3]
                    target = by_timestamp[target_time].values[3]
                    key = (origin.isoformat(), target_time.isoformat())
                    if key in sample_keys:
                        raise AssertionError(f"Duplicate sample key: {key}")
                    sample_keys.add(key)
                    samples_x.append(add_window_features(input_bars, base, feature_set))
                    targets.append(math.log(target / base))
                    base_prices.append(base)
                    target_prices.append(target)
                    origins.append(origin.isoformat())
                    target_times.append(target_time.isoformat())
                    target_dates.append(date_text)
                    sessions.append(session)
                index = end

    channels = OHLC_CHANNELS if feature_set == "ohlc" else OHLCV_CHANNELS
    x = np.asarray(samples_x, dtype=np.float32).reshape(-1, window_size, len(channels))
    return {
        "X": x,
        "y_log_return": np.asarray(targets, dtype=np.float64),
        "base_close": np.asarray(base_prices, dtype=np.float64),
        "target_close": np.asarray(target_prices, dtype=np.float64),
        "origin_timestamp": np.asarray(origins, dtype="U32"),
        "target_timestamp": np.asarray(target_times, dtype="U32"),
        "target_date": np.asarray(target_dates, dtype="U10"),
        "session": np.asarray(sessions, dtype="U10"),
        "channels": np.asarray(channels, dtype="U32"),
    }


def make_outer_folds(dates: list[str]) -> list[dict]:
    validation_total = OUTER_FOLDS * VALIDATION_DATES
    first_validation_index = len(dates) - validation_total
    if first_validation_index <= EMBARGO_DATES:
        raise ValueError("Not enough dates for the configured outer folds.")
    folds = []
    for fold_number in range(OUTER_FOLDS):
        validation_start = first_validation_index + fold_number * VALIDATION_DATES
        validation_end = validation_start + VALIDATION_DATES
        embargo_index = validation_start - 1
        folds.append(
            {
                "fold": fold_number + 1,
                "train_dates": dates[:embargo_index],
                "embargo_dates": [dates[embargo_index]],
                "validation_dates": dates[validation_start:validation_end],
            }
        )
    return folds


def fit_channel_scaler(train_x: np.ndarray, train_dates: np.ndarray) -> dict:
    if len(train_x) == 0 or len(train_dates) != len(train_x):
        raise ValueError("Scaler must receive non-empty fit-fold samples and their dates.")
    mean = train_x.mean(axis=(0, 1), dtype=np.float64)
    scale = train_x.std(axis=(0, 1), dtype=np.float64)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return {
        "mean": mean,
        "scale": scale,
        "fit_dates": sorted(set(str(date) for date in train_dates)),
        "fit_samples": len(train_x),
    }


def verify_scaler_scope(
    dataset: dict[str, np.ndarray], fold: dict, fold_id: int, track_name: str
) -> dict:
    target_dates = dataset["target_date"]
    train_mask = np.isin(target_dates, fold["train_dates"])
    validation_mask = np.isin(target_dates, fold["validation_dates"])
    train_x = dataset["X"][train_mask]
    validation_x = dataset["X"][validation_mask]
    if not len(train_x) or not len(validation_x):
        raise AssertionError(f"Empty train/validation samples: {track_name} fold {fold_id}")
    scaler = fit_channel_scaler(train_x, target_dates[train_mask])
    expected_fit_dates = sorted(set(target_dates[train_mask].tolist()))
    if scaler["fit_dates"] != expected_fit_dates:
        raise AssertionError("Scaler fit-date manifest differs from training samples.")
    if set(scaler["fit_dates"]) & set(fold["embargo_dates"] + fold["validation_dates"]):
        raise AssertionError("Embargo or validation dates entered scaler fitting.")
    validation_z = (validation_x - scaler["mean"]) / scaler["scale"]
    if not np.isfinite(validation_z).all():
        raise AssertionError("Validation transform produced non-finite values.")
    return {
        "track": track_name,
        "fold": fold_id,
        "fit_samples": scaler["fit_samples"],
        "fit_first_date": scaler["fit_dates"][0],
        "fit_last_date": scaler["fit_dates"][-1],
        "fit_dates_match_training_samples": True,
        "embargo_and_validation_excluded": True,
        "validation_transform_finite": True,
    }


def verify_dataset_track(
    dataset: dict[str, np.ndarray], window_size: int, horizon: int, cutoff: str
) -> dict:
    count = len(dataset["X"])
    if not count:
        raise AssertionError(f"Empty dataset for W={window_size}, h={horizon}")
    if not np.isfinite(dataset["X"]).all() or not np.isfinite(dataset["y_log_return"]).all():
        raise AssertionError("Dataset contains non-finite values.")
    if np.any(dataset["target_date"] >= cutoff):
        raise AssertionError("A target at/after the cutoff entered development dataset.")
    if np.any(dataset["origin_timestamp"] >= f"{cutoff}T00:00:00+07:00"):
        raise AssertionError("An origin at/after the cutoff entered development dataset.")
    reconstructed = dataset["base_close"] * np.exp(dataset["y_log_return"])
    if not np.allclose(reconstructed, dataset["target_close"], rtol=0, atol=1e-10):
        raise AssertionError("Log-return to close-price target roundtrip failed.")
    origins = [datetime.fromisoformat(value) for value in dataset["origin_timestamp"]]
    targets = [datetime.fromisoformat(value) for value in dataset["target_timestamp"]]
    for origin, target, date_text, session in zip(
        origins, targets, dataset["target_date"], dataset["session"]
    ):
        if (target - origin) != timedelta(minutes=BAR_MINUTES * horizon):
            raise AssertionError("A target is not exactly h five-minute bars after its origin.")
        if origin.date().isoformat() != target.date().isoformat() or origin.date().isoformat() != date_text:
            raise AssertionError("A sample crossed a trading-date boundary.")
        slots = session_slots_for_date(str(date_text), str(session))
        try:
            origin_index = slots.index(origin)
            target_index = slots.index(target)
        except ValueError as exc:
            raise AssertionError("A sample origin or target is outside its continuous session.") from exc
        if target_index - origin_index != horizon or origin_index < window_size - 1:
            raise AssertionError("A sample window or horizon crossed its continuous session.")
    if len(set(zip(dataset["origin_timestamp"].tolist(), dataset["target_timestamp"].tolist()))) != count:
        raise AssertionError("Duplicate sample keys detected.")
    return {
        "samples": count,
        "all_target_dates_before_cutoff": True,
        "all_origins_before_cutoff": True,
        "exact_horizon_and_same_date": True,
        "all_windows_and_targets_inside_one_continuous_session": True,
        "unique_sample_keys": True,
        "target_price_roundtrip": True,
        "finite_features_and_targets": True,
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def data_quality_markdown(source_meta: dict, quality: dict, fold_rows: list[dict]) -> str:
    missing = quality["absent_continuous_slots_by_session"]
    out = [
        "# KBANK 5m development data-quality report",
        "",
        f"- Source: `{source_meta['source_path']}`",
        f"- Full-file SHA-256: `{source_meta['source_sha256_full_file']}`",
        f"- Rows before cutoff (including exact duplicates): {source_meta['source_rows_before_cutoff_including_exact_duplicates']:,}",
        f"- Unique development bars after exact duplicate removal: {source_meta['unique_development_bars']:,}",
        f"- Development range: {source_meta['development_first_timestamp']} to {source_meta['development_last_timestamp']}",
        f"- Cutoff: `{CUTOFF}`; no post-cutoff OHLCV was parsed or written to the development snapshot.",
        f"- Exact duplicate rows removed: {source_meta['exact_duplicate_rows_removed_explicitly']}; conflicting duplicate timestamps: {source_meta['conflicting_duplicate_rows']}.",
        f"- Timezone offsets: `{json.dumps(source_meta['timestamp_utc_offsets'], sort_keys=True)}`.",
        f"- Expected continuous slots: {quality['expected_continuous_slots']:,}; observed: {quality['observed_continuous_slots']:,}.",
        f"- Absent expected timestamps: morning {missing.get('morning', 0):,} across {quality['dates_with_absent_slots_by_session'].get('morning', 0)} dates; "
        f"afternoon {missing.get('afternoon', 0):,} across {quality['dates_with_absent_slots_by_session'].get('afternoon', 0)} dates.",
        f"- Bars outside continuous windows (including feed close/auction bars): {quality['off_continuous_session_bar_count']:,} "
        f"(`{json.dumps(quality['off_continuous_session_bars_by_time'], sort_keys=True)}`); these are not model inputs.",
        "- Absent timestamps are reported as unknown no-trade versus data omission; no bar was imputed.",
        f"- Adjustment/source caveat: {quality['price_adjustment']}",
        f"- Calendar caveat: {quality['holiday_and_partial_session_caveat']}",
        "",
        "## Eligible primary-track samples by outer fold (W=12, h=1, OHLC)",
        "",
        "| Fold | Fit samples | Fit eligible dates | Embargo date | Validation samples | Validation eligible dates |",
        "|---:|---:|---:|---|---:|---:|",
    ]
    for row in fold_rows:
        out.append(
            f"| {row['fold']} | {row['train_samples']:,} | {row['train_eligible_dates']} | "
            f"{row['embargo_dates']} | {row['validation_samples']:,} | {row['validation_eligible_dates']} |"
        )
    out += [
        "",
        "Counts are recomputed from exact, observed 5m windows. They are overlapping "
        "forecast samples, not independent observations. See `fold_counts.csv`, "
        "`date_quality.csv`, and `absent_session_timestamps.csv` for details.",
        "",
        "No models were trained and no test metrics were computed.",
        "",
    ]
    return "\n".join(out)


def main() -> int:
    if RUN_DIR.exists():
        raise FileExistsError(f"Run directory already exists; refusing to overwrite: {RUN_DIR}")
    if not SOURCE.is_file() or not PROTOCOL.is_file():
        raise FileNotFoundError("Required data source or approved protocol is missing.")
    RUN_DIR.mkdir(parents=True, exist_ok=False)

    source_hash_before = sha256_file(SOURCE)
    protocol_hash = sha256_file(PROTOCOL)
    source_bars, source_meta = read_development_source(SOURCE)
    development_snapshot = RUN_DIR / "KBANK_5m_pre_cutoff.csv"
    with development_snapshot.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["datetime", "open", "high", "low", "close", "volume"])
        for bar in source_bars:
            writer.writerow(
                [bar.timestamp.isoformat(), *(format(value, ".15g") for value in bar.values)]
            )

    quality, quality_rows = make_quality_report(source_bars)
    # Separate the missing-slot audit from the per-date coverage table.
    missing_rows = [row for row in quality_rows if "missing_timestamp" in row]
    date_rows = [row for row in quality_rows if "observed_bars" in row]
    write_csv(
        RUN_DIR / "absent_session_timestamps.csv",
        ["date", "session", "missing_timestamp", "classification"],
        missing_rows,
    )
    write_csv(
        RUN_DIR / "date_quality.csv",
        ["date", "observed_bars", "morning_expected", "morning_observed", "morning_absent",
         "afternoon_expected", "afternoon_observed", "afternoon_absent"],
        date_rows,
    )

    observed_dates = sorted({bar.timestamp.date().isoformat() for bar in source_bars})
    folds = make_outer_folds(observed_dates)
    track_specs = [
        (window_size, horizon, "ohlc")
        for window_size in WINDOWS
        for horizon in HORIZONS
    ] + [(12, 1, "ohlcv")]
    fold_count_rows = []
    dataset_checks = {}
    scaler_checks = []
    for window_size, horizon, feature_set in track_specs:
        track_name = f"w{window_size}_h{horizon}_{feature_set}"
        dataset = build_track(source_bars, window_size, horizon, feature_set)
        if len(dataset["X"]) != EXPECTED_TRACK_SAMPLES[track_name]:
            raise AssertionError(
                f"{track_name} sample count changed: expected "
                f"{EXPECTED_TRACK_SAMPLES[track_name]}, got {len(dataset['X'])}"
            )
        dataset_checks[track_name] = verify_dataset_track(
            dataset, window_size, horizon, CUTOFF
        )
        np.savez_compressed(RUN_DIR / f"{track_name}.npz", **dataset)
        for fold in folds:
            target_dates = dataset["target_date"]
            train_mask = np.isin(target_dates, fold["train_dates"])
            validation_mask = np.isin(target_dates, fold["validation_dates"])
            embargo_mask = np.isin(target_dates, fold["embargo_dates"])
            if np.any(train_mask & embargo_mask) or np.any(validation_mask & embargo_mask):
                raise AssertionError("Embargo dates entered a dataset partition.")
            if not train_mask.any() or not validation_mask.any():
                raise AssertionError(f"Empty fold partition: {track_name} fold {fold['fold']}")
            if np.intersect1d(target_dates[train_mask], target_dates[validation_mask]).size:
                raise AssertionError("Train and validation target dates overlap.")
            if np.any(dataset["target_date"][validation_mask] >= CUTOFF):
                raise AssertionError("Validation includes a target at/after cutoff.")
            if feature_set == "ohlc" and window_size == 12:
                scaler_checks.append(
                    verify_scaler_scope(dataset, fold, fold["fold"], track_name)
                )
            fold_count_rows.append(
                {
                    "track": track_name,
                    "window": window_size,
                    "horizon": horizon,
                    "feature_set": feature_set,
                    "fold": fold["fold"],
                    "train_first_date": fold["train_dates"][0],
                    "train_last_date": fold["train_dates"][-1],
                    "train_dates": len(fold["train_dates"]),
                    "train_samples": int(train_mask.sum()),
                    "train_eligible_dates": len(set(target_dates[train_mask].tolist())),
                    "embargo_dates": ";".join(fold["embargo_dates"]),
                    "validation_first_date": fold["validation_dates"][0],
                    "validation_last_date": fold["validation_dates"][-1],
                    "validation_dates": len(fold["validation_dates"]),
                    "validation_samples": int(validation_mask.sum()),
                    "validation_eligible_dates": len(set(target_dates[validation_mask].tolist())),
                }
            )

    write_csv(
        RUN_DIR / "fold_counts.csv",
        list(fold_count_rows[0]),
        fold_count_rows,
    )
    primary_rows = [
        row for row in fold_count_rows
        if row["track"] == "w12_h1_ohlc"
    ]
    actual_primary_fold_counts = tuple(
        (row["train_samples"], row["validation_samples"]) for row in primary_rows
    )
    if actual_primary_fold_counts != EXPECTED_PRIMARY_FOLD_COUNTS:
        raise AssertionError(
            "Primary fold sample counts differ from the approved protocol: "
            f"{actual_primary_fold_counts}"
        )
    quality["all_tracks_no_target_at_or_after_cutoff"] = all(
        result["all_target_dates_before_cutoff"] for result in dataset_checks.values()
    )
    quality["primary_fold_sample_counts"] = [
        {
            "fold": row["fold"],
            "train_samples": row["train_samples"],
            "train_eligible_dates": row["train_eligible_dates"],
            "embargo_dates": row["embargo_dates"],
            "validation_samples": row["validation_samples"],
            "validation_eligible_dates": row["validation_eligible_dates"],
        }
        for row in primary_rows
    ]

    source_hash_after = sha256_file(SOURCE)
    if source_hash_before != source_hash_after:
        raise RuntimeError("Source data changed during dataset generation.")
    provenance = {
        "run_id": RUN_ID,
        "branch": "feat/kbank-task1-session",
        "commit": None,
        "test_cutoff": CUTOFF,
        "test_data_used_for_dataset_or_quality_counts": False,
        "test_ohlcv_numeric_parsed": False,
        "source_sha256_before_run": source_hash_before,
        "source_sha256_after_run": source_hash_after,
        "source_unchanged_during_run": source_hash_before == source_hash_after,
        "source_rows_total": source_meta["source_rows_total"],
        "source_rows_before_cutoff_including_exact_duplicates":
            source_meta["source_rows_before_cutoff_including_exact_duplicates"],
        "unique_development_bars": source_meta["unique_development_bars"],
        "protocol_sha256": protocol_hash,
        "config_sha256": sha256_bytes(
            json.dumps(CONFIG, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ),
        "builder_sha256": sha256_file(Path(__file__)),
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "source": source_meta,
        "dataset_track_checks": dataset_checks,
        "train_only_scaler_scope_checks": scaler_checks,
        "models_trained": False,
        "model_dependencies_loaded": False,
        "development_snapshot_sha256": sha256_file(development_snapshot),
        "output_directory": str(RUN_DIR.relative_to(TASK_DIR)),
    }
    try:
        import subprocess
        provenance["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        provenance["commit"] = "unavailable"
    (RUN_DIR / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (RUN_DIR / "data_quality.json").write_text(
        json.dumps(quality, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    primary_fold_rows = [
        {
            "fold": row["fold"],
            "train_samples": row["train_samples"],
            "train_eligible_dates": row["train_eligible_dates"],
            "embargo_dates": row["embargo_dates"],
            "validation_samples": row["validation_samples"],
            "validation_eligible_dates": row["validation_eligible_dates"],
        }
        for row in primary_rows
    ]
    (RUN_DIR / "DATA_QUALITY_REPORT.md").write_text(
        data_quality_markdown(source_meta, quality, primary_fold_rows), encoding="utf-8"
    )
    (RUN_DIR / "LEAKAGE_CHECKS.json").write_text(
        json.dumps(
            {
                "passed": True,
                "source_unchanged_during_run": source_hash_before == source_hash_after,
                "cutoff_applied_before_numeric_ohlcv_parse": True,
                "all_dataset_targets_before_cutoff": True,
                "all_windows_exact_horizon_and_same_date": True,
                "all_sample_keys_unique": True,
                "all_log_return_price_roundtrips_pass": True,
                "embargo_dates_excluded_from_all_fold_partitions": True,
                "train_validation_target_dates_disjoint": True,
                "scalers_fit_on_train_samples_only": scaler_checks,
                "models_trained": False,
                "test_labels_or_metrics_read": False,
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "run_id": RUN_ID,
        "source_sha256": source_hash_before,
        "source_rows_before_cutoff": source_meta["source_rows_before_cutoff_including_exact_duplicates"],
        "unique_development_bars": len(source_bars),
        "development_dates": len(observed_dates),
        "primary_fold_counts": primary_fold_rows,
        "models_trained": False,
        "run_directory": str(RUN_DIR),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
