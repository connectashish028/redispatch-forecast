"""Tests for the hours that SMARD publishes late."""
from datetime import datetime

import pandas as pd

import fetcher

HOURS = pd.date_range('2026-06-01', periods=4, freq='h', tz='UTC')


def frame(hours, load, hydro=1.0):
    df = pd.DataFrame({'timestamp': hours, **{c: 1.0 for c in fetcher.SMARD_COLS}, 'hydro': hydro})
    return df.assign(total_load=load)


def test_refetch_starts_at_the_first_empty_model_input():
    cache = frame(HOURS, load=[1.0, None, 1.0, None])
    assert fetcher.refetch_start(cache) == datetime(2026, 6, 1, 1)


def test_refetch_starts_after_a_cache_without_empty_model_inputs():
    cache = frame(HOURS, load=1.0, hydro=[None, 1.0, 1.0, 1.0])     # the model does not use hydro
    assert fetcher.refetch_start(cache) == datetime(2026, 6, 1, 4)


def test_merge_fills_and_revises_but_never_empties():
    cache = frame(HOURS[:3], load=[None, 2.0, 3.0])
    new = frame(HOURS, load=[10.0, 20.0, None, 40.0])
    pd.testing.assert_frame_equal(fetcher.merge_new(cache, new),
                                  frame(HOURS, load=[10.0, 20.0, 3.0, 40.0]),
                                  check_freq=False)
