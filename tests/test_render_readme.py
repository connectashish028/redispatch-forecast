"""The README chart, the README numbers and the interactive map come from docs/data/map.json."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import render_readme as rr


@pytest.fixture(scope='module')
def stored():
    return json.loads((ROOT / 'docs/data/map.json').read_text(encoding='utf-8'))


def _ops(*rows):
    df = pd.DataFrame(rows, columns=['start', 'end', 'town', 'reason'])
    return df.assign(start=pd.to_datetime(df['start']), end=pd.to_datetime(df['end']))


NEWEST = ('2026-01-04 08:00', '2026-01-04 09:00', 'Husum', 'Netzengpass I')


def test_overlapping_orders_count_once():
    hours = rr.hours_per_day(_ops(('2026-01-01 10:00', '2026-01-01 12:00', 'Husum', 'Netzengpass I'),
                                  ('2026-01-01 11:00', '2026-01-01 13:00', 'Husum', 'Netzengpass'), NEWEST))
    assert hours.loc['2026-01-01', 'Husum'] == 3


def test_an_order_over_midnight_counts_on_both_days_and_the_newest_day_is_left_out():
    hours = rr.hours_per_day(_ops(('2026-01-01 22:00', '2026-01-02 01:00', 'Husum', 'Netzengpass I'), NEWEST))
    assert hours['Husum'].tolist() == [2, 1, 0]
    assert str(hours.index[-1].date()) == '2026-01-03'


def test_only_bottleneck_orders_of_named_towns_count():
    hours = rr.hours_per_day(_ops(('2026-01-01 10:00', '2026-01-01 12:00', 'Husum', 'Funktionsnachweis'),
                                  ('2026-01-01 10:00', '2026-01-01 12:00', 'UW', 'Netzengpass I'),
                                  ('2026-01-01 10:00', '2026-01-01 12:00', 'Str?bbel', 'Netzengpass I'),
                                  ('2026-01-01 10:00', '2026-01-01 12:00', '110kV Haby (Privat)', 'Netzengpass I'), NEWEST))
    assert hours.loc['2026-01-01'].to_dict() == {'Haby (private)': 2, 'Husum': 0, 'Strübbel': 2}


def test_wind_uses_the_german_day_and_is_empty_when_hours_are_missing():
    ts = pd.date_range('2025-12-31 23:00', periods=24 + 20, freq='h', tz='UTC')     # 1 Jan and 20 h of 2 Jan
    smard = pd.DataFrame({'timestamp': ts.astype(str), 'wind_onshore': 20000.0, 'wind_offshore': 5000.0})
    smard.loc[0, 'wind_onshore'] += 24000       # 00:00 German time is 23:00 UTC of the day before
    wind = rr.wind_per_day(smard, pd.date_range('2026-01-01', '2026-01-02'))
    assert wind.iloc[0] == 26 and pd.isna(wind.iloc[1])


def test_position_prefers_the_substation_and_drops_a_place_far_from_the_grid():
    features = [{'properties': {'kind': 'line'}, 'geometry': {'coordinates': [[9.0, 54.0], [10.0, 54.0]]}},
                {'properties': {'kind': 'substation', 'name': 'Umspannwerk Holm'}, 'geometry': {'coordinates': [9.5, 54.0]}}]
    geo = pd.DataFrame({'town': ['Holm', '110kV Haby (Privat)', 'BOSA'], 'lat': [54.8, 54.1, 51.5], 'lon': [8.9, 9.8, 7.2]})
    assert rr.positions(['Holm', 'Haby (private)', 'BOSA', 'Schastrum'], geo, features) == {
        'Holm': rr.project(9.5, 54.0), 'Haby (private)': rr.project(9.8, 54.1), 'BOSA': None, 'Schastrum': None}


@pytest.mark.parametrize('colors', [rr.LIGHT, rr.DARK])
def test_chart_is_valid_svg_without_gaps(stored, colors):
    svg = rr.draw(stored, colors)
    ElementTree.fromstring(svg)
    assert not re.search(r'nan|None|inf', svg)


def test_stored_data_have_no_missing_day_and_a_position_entry_for_each_town(stored):
    days = pd.DatetimeIndex(stored['days'])
    assert list(days) == list(pd.date_range(rr.START, days[-1]))
    assert {t for d in stored['days'].values() for t in d['hours']} <= set(stored['towns'])
    assert all(0 < h <= 24 for d in stored['days'].values() for h in d['hours'].values())


def test_readme_numbers_match_the_data(stored):
    """The README states a fixed period. The source can still add orders, so a small difference is allowed."""
    text = (ROOT / 'README.md').read_text(encoding='utf-8')
    days = {d: v for d, v in stored['days'].items() if d <= '2026-12-26'}
    hours, totals = rr.wind_groups(days)['hours'], rr.town_totals(days)
    ratio, share = float(re.search(r'\*\*([\d.]+) ×\*\*', text)[1]), int(re.search(r'\*\*(\d+) %\*\*', text)[1])
    assert hours.iloc[-1] / hours.iloc[0] == pytest.approx(ratio, abs=0.11)
    assert 100 * totals.iloc[:10].sum() / totals.sum() == pytest.approx(share, abs=1)
    assert f'{totals.index[0]} is first' in text and f'{len(totals)} towns' in text


def test_readme_model_table_matches_the_metrics():
    text = (ROOT / 'README.md').read_text(encoding='utf-8')
    metrics = json.loads((ROOT / 'models/metrics.json').read_text(encoding='utf-8'))
    for h in ('1h', '6h', '24h'):
        t = metrics[f'y_{h}']['test']
        assert (f'| {h} | {t["roc_auc"]:.2f} | {t["pr_auc_cal"]:.2f} | {t["base_rate"]:.2f} | {t["brier_cal"]:.3f} |') in text
