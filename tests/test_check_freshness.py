"""The daily freshness check: limits, empty values and empty hours at the end."""
from __future__ import annotations

import pandas as pd
import pytest

import check_freshness

NOW = pd.Timestamp('2026-12-29 12:00', tz='UTC')


@pytest.mark.parametrize(('name', 'newest', 'is_stale'), [
    ('SHN ops',          '2026-12-22 12:00', False),    # exactly 7 days
    ('SHN ops',          '2026-12-22 11:00', True),
    ('SMARD total_load', '2026-12-27 12:00', False),    # exactly 48 h
    ('SMARD total_load', '2026-12-27 11:00', True),
    ('SMARD day_ahead',  '2026-12-30 22:00', False),    # tomorrow's prices are out
    ('SMARD day_ahead',  None,               True),     # no value at all
])
def test_limits(name, newest, is_stale):
    ts = pd.Timestamp(newest, tz='UTC') if newest else pd.NaT
    assert bool(check_freshness.check({name: ts}, NOW)) == is_stale


def test_newest_values_skips_empty_hours(tmp_path, monkeypatch):
    pd.DataFrame({'start': ['2026-12-01 10:00:00', '2026-12-02 11:00:00']}).to_parquet(tmp_path / 'chunk_a.parquet')
    hours = pd.date_range('2026-12-01', periods=3, freq='h', tz='UTC')
    pd.DataFrame({'timestamp': hours, 'total_load': [1.0, None, None], 'day_ahead': [1.0, 2.0, None]}
                 ).to_parquet(tmp_path / 'smard.parquet')
    monkeypatch.setattr(check_freshness, 'RAW_DIR', tmp_path)
    monkeypatch.setattr(check_freshness, 'OUT_PATH', tmp_path / 'smard.parquet')

    assert check_freshness.newest_values() == {
        'SHN ops':          pd.Timestamp('2026-12-02 11:00', tz='UTC'),
        'SMARD total_load': hours[0],
        'SMARD day_ahead':  hours[1],
    }
