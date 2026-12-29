"""Tests for the window logic in build_timeseries.py."""
import pandas as pd

import build_timeseries as bt


def _write_chunk(path, starts):
    start = pd.to_datetime(pd.Series(starts))
    pd.DataFrame({
        'start': start.dt.strftime('%Y-%m-%d %H:%M:%S'),
        'end': (start + pd.Timedelta(hours=1)).dt.strftime('%Y-%m-%d %H:%M:%S'),
        'location': 'UW Husum',
        'reason': 'Netzengpass',
        'liabilityOfCompensation': 'EEG',
        'controlStage': 0,
    }).to_parquet(path)


def test_window_follows_latest_op():
    assert bt.window_start(pd.Timestamp('2026-05-07 13:09')) == pd.Timestamp('2025-11-01')


def test_build_keeps_the_last_months_of_a_stopped_feed(tmp_path, monkeypatch):
    """A stalled SHN feed must not empty the window, whatever today's date is."""
    monkeypatch.setattr(bt, 'OPS_DIR', tmp_path)
    monkeypatch.setattr(bt, 'OUT_DIR', tmp_path)
    monkeypatch.setattr(bt, 'OUT_WIDE', tmp_path / 'wide.parquet')
    monkeypatch.setattr(bt, 'OUT_LONG', tmp_path / 'long.parquet')
    _write_chunk(tmp_path / 'chunk_1.parquet',
                 ['2019-01-31 10:00', '2019-02-01 10:00', '2019-08-07 13:00'])
    bt.main()
    wide = pd.read_parquet(tmp_path / 'wide.parquet')
    assert wide.index.min() == pd.Timestamp('2019-02-01')
    assert int((wide > 0).values.sum()) == 8      # two 1-hour ops; January is out
    ts_long = pd.read_parquet(tmp_path / 'long.parquet')
    assert ts_long['ts'].min() == pd.Timestamp('2019-02-01 10:00')
