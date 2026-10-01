"""Supabase helpers: safe upserts and job logging.

Only the GitHub Actions jobs use this file (service_role key, from env vars).
"""
import datetime as dt
import math
import os
from contextlib import contextmanager

import numpy as np
import pandas as pd

CHUNK = 500  # rows per request; keeps each HTTP call small


class DataUnavailable(Exception):
    """A data source failed. Jobs log it and exit 0 instead of crashing."""


def get_client():
    """Create the Supabase client from env vars (imported lazily so tests don't need it)."""
    from supabase import create_client
    url, key = os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError("Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY")
    return create_client(url, key)


def clean_value(v):
    """Turn numpy/pandas values into plain JSON types.
    Why: JSON can't hold NaN, numpy ints or Timestamps; NaN becomes NULL."""
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(v, (dt.datetime, dt.date)):  # pd.Timestamp is a datetime
        return v.isoformat()
    if isinstance(v, dict):
        return {k: clean_value(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean_value(x) for x in v]
    return v


def upsert(client, table: str, rows: list[dict], on_conflict: str) -> int:
    """Insert-or-update rows keyed by `on_conflict` (e.g. "ticker,date").
    Why: re-running a job must never create duplicates (idempotent)."""
    rows = [{k: clean_value(v) for k, v in r.items()} for r in rows]
    for i in range(0, len(rows), CHUNK):
        client.table(table).upsert(rows[i:i + CHUNK], on_conflict=on_conflict).execute()
    return len(rows)


class JobRun:
    """Holds what a job wants to report in its job_runs row."""
    def __init__(self, run_id):
        self.id = run_id
        self.status = "ok"          # a job may set: ok / partial / market_closed
        self.data_source = None
        self.message = None


@contextmanager
def job_run(client, job: str):
    """Write one job_runs row per run.

        with job_run(client, "morning") as run:
            ...                      # set run.status / run.data_source if needed

    DataUnavailable -> logged as 'failed' and swallowed (workflow exits 0).
    Any other error -> logged as 'failed' and re-raised (workflow goes red)."""
    now = lambda: dt.datetime.now(dt.timezone.utc).isoformat()
    row = client.table("job_runs").insert({"job": job, "started_at": now()}).execute()
    run = JobRun(row.data[0]["id"])
    try:
        yield run
    except DataUnavailable as e:
        run.status, run.message = "failed", str(e)[:500]
    except Exception as e:
        run.status, run.message = "failed", repr(e)[:500]
        raise
    finally:
        client.table("job_runs").update({
            "finished_at": now(), "status": run.status,
            "data_source": run.data_source, "message": run.message,
        }).eq("id", run.id).execute()