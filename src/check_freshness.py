"""
check_freshness.py - turn the daily refresh red when the committed data are old.

Runs after the commit, so a red run never blocks new data. Prints the age of
each source and exits 1 if one is over its limit.

Usage:
    python src/check_freshness.py
"""
from __future__ import annotations

import pandas as pd

from fetch_shn_ops import RAW_DIR
from fetcher import OUT_PATH

# limit = longest normal age, plus a margin
OPS_LIMIT   = pd.Timedelta(days=7)      # longest gap between two op starts, Nov 2025 - Dec 2026: 3 days
SMARD_LIMIT = pd.Timedelta(hours=48)    # oldest value in 60 daily commits, Oct - Nov 2026: 39 h


def check(newest: dict[str, pd.Timestamp], now: pd.Timestamp) -> list[str]:
    """One text per source that is over its limit. NaT means no value at all."""
    stale = []
    for name, ts in newest.items():
        limit = OPS_LIMIT if name == 'SHN ops' else SMARD_LIMIT
        age = now - ts
        print(f'[freshness] {name}: newest {ts}, limit {limit}')
        if not age <= limit:            # `not <=`, so that NaT counts as stale
            stale.append(f'{name}: newest value {ts}, limit {limit}')
    return stale


def newest_values() -> dict[str, pd.Timestamp]:
    # `start` is local time without a zone. Read as UTC it is at most 2 h off.
    starts = [pd.to_datetime(pd.read_parquet(f, columns=['start'])['start'], format='ISO8601').max()
              for f in RAW_DIR.glob('chunk_*.parquet')]
    smard = pd.read_parquet(OUT_PATH, columns=['timestamp', 'total_load', 'day_ahead'])
    smard = smard.set_index(pd.to_datetime(smard['timestamp'], utc=True))
    # Newest non-empty value: the cache can end with empty hours.
    return {
        'SHN ops': pd.Timestamp(max(starts), tz='UTC') if starts else pd.NaT,
        **{f'SMARD {c}': smard[c].dropna().index.max() for c in ('total_load', 'day_ahead')},
    }


def main() -> None:
    stale = check(newest_values(), pd.Timestamp.now(tz='UTC'))
    for text in stale:
        print(f'::error::Old data on the dashboard. {text}')
    if stale:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
