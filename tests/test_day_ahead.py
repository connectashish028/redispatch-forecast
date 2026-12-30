"""The day-ahead model may use only what was known at 10:00 on the day before."""
import json
import re

import pandas as pd
import pytest

from v2 import day_ahead as da

TOWNS = ['Heide', 'Husum']
GEO = pd.DataFrame({'town': TOWNS, 'lat': [54.2, 54.5], 'lon': [9.1, 9.0]})
DAY = pd.Timestamp('2026-06-10')            # cutoff: 9 June, 10:00


def orders(*rows):
    df = pd.DataFrame(rows, columns=['town', 'start', 'end'])
    return df.assign(start=pd.to_datetime(df['start']), end=pd.to_datetime(df['end']))


def forecast(first, last):
    """Hourly forecast with a different value in each hour."""
    hours = pd.date_range(first, pd.Timestamp(last) + da.DAY, freq='h', tz='Europe/Berlin', inclusive='left')
    return pd.DataFrame({f'{s}_{v}': range(len(hours)) for s in da.SITES for v in da.VARIABLES}, index=hours, dtype=float)


@pytest.mark.parametrize('start, end, hours', [
    ('2026-06-09 07:10', '2026-06-09 10:00', 3),    # ended exactly at the cutoff
    ('2026-06-09 07:10', '2026-06-09 10:01', 0),    # still open, so not published
    ('2026-06-08 08:00', '2026-06-08 12:00', 2),    # only 10:00 to 12:00 is in the last 24 hours
])
def test_only_hours_known_at_the_cutoff_count(start, end, hours):
    got = da.activity_inputs(orders(('Husum', start, end)), DAY, TOWNS)
    assert got['active_24h'].to_dict() == {'Heide': 0, 'Husum': hours}


def test_two_orders_in_one_hour_count_once():
    got = da.activity_inputs(orders(('Husum', '2026-06-09 07:00', '2026-06-09 07:20'),
                                    ('Husum', '2026-06-09 07:30', '2026-06-09 08:00')), DAY, TOWNS)
    assert got.loc['Husum', ['active_24h', 'active_7d', 'active_28d', 'active_all_24h']].tolist() == [1, 1, 1, .5]


def test_one_day_gives_the_same_inputs_as_a_long_training_period():
    ops = orders(('Husum', '2026-06-05 07:00', '2026-06-05 09:00'), ('Heide', '2026-06-09 11:00', '2026-06-09 12:00'))
    hourly = forecast('2026-06-01', '2026-06-12')
    long = da.build_inputs(ops, hourly, GEO, pd.date_range('2026-06-01', '2026-06-12'))
    pd.testing.assert_frame_equal(da.build_inputs(ops, hourly, GEO, pd.DatetimeIndex([DAY])), long.loc[[DAY]])


def test_label_covers_the_calendar_day():
    y = da.labels(orders(('Husum', '2026-06-09 23:30', '2026-06-10 00:00'), ('Heide', '2026-06-10 23:59', '2026-06-11 00:01')),
                  TOWNS, pd.date_range('2026-06-09', '2026-06-11'))
    assert y.unstack().to_dict('list') == {'Heide': [0, 1, 1], 'Husum': [1, 0, 0]}


@pytest.mark.parametrize('day, hours', [('2026-03-29', 23), ('2026-10-25', 25)])
def test_clock_change_day_uses_all_its_hours(day, hours):
    got = da.weather_inputs(forecast(day, day), pd.DatetimeIndex([day]))
    assert got['wx_wind_husum_max'].tolist() == [hours - 1]


@pytest.mark.parametrize('damage', [lambda h: h.iloc[:-1], lambda h: h.mask(h == 5)], ids=['missing', 'empty'])
def test_incomplete_forecast_raises(damage):
    with pytest.raises(ValueError, match='forecast lacks values'):
        da.weather_inputs(damage(forecast(DAY, DAY)), pd.DatetimeIndex([DAY]))


def test_fetch_forecast_returns_german_days_across_a_new_year():
    def get(url, params):
        time = pd.date_range(params['start_date'], pd.Timestamp(params['end_date']) + da.DAY, freq='h', inclusive='left')
        values = {v: [float(t.hour) for t in time] for v in da.VARIABLES.values()}
        return [{'hourly': {'time': list(time.strftime('%Y-%m-%dT%H:%M')), **values}}] * len(da.SITES)
    got = da.fetch_forecast(pd.Timestamp('2025-12-31'), pd.Timestamp('2026-01-01'), get=get)
    assert list(got.index) == list(pd.date_range('2025-12-31', '2026-01-02', freq='h', tz='Europe/Berlin', inclusive='left'))
    assert got['heide_speed'].iloc[0] == 23         # midnight in Berlin is 23:00 UTC


def test_model_inputs_match_the_stored_model():
    X = da.build_inputs(orders(), forecast(DAY, DAY), GEO, pd.DatetimeIndex([DAY]))
    names = re.search(r'^feature_names=(.*)$', da.MODEL_PATH.read_text(), re.M)[1].split()
    assert list(X.columns) == names


def test_readme_table_matches_the_metrics():
    text = (da.ROOT / 'README.md').read_text(encoding='utf-8')
    metrics = json.loads(da.METRICS_PATH.read_text())
    for name, label in {'model': 'Day-ahead model', 'logistic': 'Logistic model, four inputs',
                        'model_without_weather': 'Day-ahead model without weather',
                        'rule_28d': 'Rule: active hours in the last 28 days'}.items():
        assert f'| {label} | {metrics[name]["pr_auc"]:.2f} | {metrics[name]["roc_auc"]:.2f} |' in text
