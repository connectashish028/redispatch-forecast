"""SHN ops are in German local time, SMARD and weather in UTC. The feature table must join the same hour."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'v2'))
import build_features as bf


@pytest.mark.parametrize('utc, german', [('2026-01-15 11:00', '2026-01-15 12:00'), ('2026-07-15 10:00', '2026-07-15 12:00')])
def test_utc_hour_becomes_the_german_hour(utc, german):
    out = bf.to_german_time(pd.DataFrame({'timestamp': [pd.Timestamp(utc, tz='UTC')], 'solar': [1.0]}))
    assert out['ts'].tolist() == [pd.Timestamp(german)]


def test_october_clock_change_gives_each_hour_once():
    hours = pd.date_range('2026-10-24 22:00', '2026-10-25 22:00', freq='h', tz='UTC')      # 25 hours
    out = bf.to_german_time(pd.DataFrame({'timestamp': hours}))
    assert out['ts'].is_unique and len(out) == 24
