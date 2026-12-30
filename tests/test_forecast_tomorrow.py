"""The stored forecasts are a live record: right day, enough data, no later change."""
import pandas as pd
import pytest

from v2 import forecast_tomorrow as ft

NOW = pd.Timestamp('2026-06-09 11:20')
DAY = pd.Timestamp('2026-06-10')


def test_target_is_tomorrow_from_the_cutoff_on():
    assert ft.target_day(pd.Timestamp('2026-06-09 10:00')) == DAY


@pytest.mark.parametrize('now', ['2026-06-09 09:59', '2026-06-10 00:36'])
def test_too_early_raises(now):
    with pytest.raises(ValueError, match='too early'):
        ft.target_day(pd.Timestamp(now))


def test_record_grows_and_a_stored_day_stays(tmp_path):
    path = tmp_path / 'record.parquet'
    ft.add_to_record(path, DAY - ft.DAY, pd.Series({'Husum': .1}), NOW - ft.DAY)
    ft.add_to_record(path, DAY, pd.Series({'Husum': .2}), NOW)
    assert not ft.add_to_record(path, DAY, pd.Series({'Husum': .9}), NOW)
    assert pd.read_parquet(path)['chance'].tolist() == [.1, .2]


def test_score_leaves_out_days_that_can_still_get_orders():
    record = pd.DataFrame({'day': [DAY, DAY, DAY + ft.DAY, DAY + ft.DAY], 'town': ['Heide', 'Husum'] * 2,
                           'chance': [.1, .9, .9, .1]})
    orders = pd.DataFrame({'town': ['Husum'], 'start': [DAY], 'end': [DAY + pd.Timedelta(hours=1)]})
    got = ft.score_record(record, orders, ['Heide', 'Husum'], today=DAY + 2 * ft.DAY)
    assert (got['last_day'], got['chance']['roc_auc']) == ('2026-06-10', 1.0)
