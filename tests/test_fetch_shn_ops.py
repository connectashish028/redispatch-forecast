"""Tests for the SHN fetcher. A fake `get` stands in for redispatchdaten.de."""
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

import fetch_shn_ops as fs

HEADER = ';'.join(header for header, _ in fs.COLUMNS.values())
TODAY = pd.Timestamp('2026-06-03')
OLD = ('SHN1', 'A1', '20.05.2026 10:00:00', '20.05.2026 11:00:00')


def row(op, asset, start, end, location='UW Husum'):
    return f'{op};;{start};{end};60;{location};T121;0;Netzengpass I;{asset};SHN;EEG;1;SHN'


def site(**bodies):
    """Fake requests.get: month ('m05') -> CSV body."""
    def get(url, params, timeout):
        body = bodies.get('m' + params['start'][5:7], '')
        return SimpleNamespace(content=body.encode(), raise_for_status=lambda: None)
    return get


def csv(*rows):
    return '\n'.join([HEADER, *rows])


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, 'RAW_DIR', tmp_path)
    monkeypatch.setattr(fs, 'GEO_PATH', tmp_path / 'geo.parquet')
    pd.DataFrame({'town': ['Husum', 'Niebüll']}).to_parquet(tmp_path / 'geo.parquet')
    pd.DataFrame([['SHN1', 'A1', '2026-05-20 10:00:00', '2026-05-20 11:00:00']],
                 columns=fs.KEY).to_parquet(tmp_path / 'chunk_old.parquet')
    return tmp_path


def new_ops(raw_dir):
    path = raw_dir / f'chunk_{TODAY:%Y-%m-%d}.parquet'
    return pd.read_parquet(path)['operationId'].tolist() if path.exists() else None


def test_adds_new_ops_and_late_finishers_but_not_known_ops(raw_dir):
    late = ('SHN0', 'A9', '18.05.2026 08:00:00', '22.05.2026 08:00:00')   # starts before SHN1
    new = ('SHN2', 'A1', '02.06.2026 10:00:00', '02.06.2026 11:00:00')
    fs.update(None, TODAY, get=site(m05=csv(row(*late), row(*OLD)), m06=csv(row(*new), row(*new))))
    assert new_ops(raw_dir) == ['SHN0', 'SHN2']


def test_second_run_on_the_same_day_keeps_the_first(raw_dir):
    a = ('SHN2', 'A1', '02.06.2026 10:00:00', '02.06.2026 11:00:00')
    b = ('SHN3', 'A1', '02.06.2026 12:00:00', '02.06.2026 13:00:00')
    fs.update(None, TODAY, get=site(m05=csv(row(*OLD)), m06=csv(row(*a))))
    fs.update(None, TODAY, get=site(m05=csv(row(*OLD)), m06=csv(row(*a), row(*b))))
    assert new_ops(raw_dir) == ['SHN2', 'SHN3']


def test_stores_the_text_format_of_the_older_chunks(raw_dir):
    new = ('SHN2', 'A1', '02.06.2026 10:00:00', '02.06.2026 11:00:00')
    fs.update(None, TODAY, get=site(m05=csv(row(*OLD)), m06=csv(row(*new, 'UW Niebuell'))))
    stored = pd.read_parquet(raw_dir / 'chunk_2026-06-03.parquet').iloc[0]
    assert (stored['start'], stored['end'], stored['location']) == (
        '2026-06-02 10:00:00', '2026-06-02 11:00:00', 'UW Niebüll')


@pytest.mark.parametrize('body', [
    '<!DOCTYPE html><html><body>Error</body></html>',
    HEADER.replace('Grund', 'Ursache') + '\n' + row(*OLD),
    HEADER,
    '',
], ids=['html', 'renamed column', 'header only', 'empty body'])
def test_bad_answer_raises_and_writes_nothing(raw_dir, body):
    with pytest.raises(ValueError):
        fs.update(None, TODAY, get=site(m05=body))
    assert new_ops(raw_dir) is None


def test_order_without_length_has_an_empty_duration():
    t = '02.06.2026 10:00:00'
    got = fs.parse_export(csv(row('SHN2', 'A1', t, t).replace(';60;', ';;')))
    assert got['duration'].tolist() == [0]


def test_export_at_the_row_limit_raises(monkeypatch):
    monkeypatch.setattr(fs, 'MAX_ROWS', 2)
    with pytest.raises(ValueError, match='limit'):
        fs.parse_export(csv(row(*OLD), row(*OLD)))


def test_failed_second_month_writes_nothing(raw_dir, monkeypatch):
    monkeypatch.setattr(fs.time, 'sleep', lambda s: None)
    late = ('SHN0', 'A9', '18.05.2026 08:00:00', '22.05.2026 08:00:00')
    may = site(m05=csv(row(*OLD), row(*late)))

    def get(url, params, timeout):
        if params['start'] == '2026-06-01':
            raise requests.ConnectionError
        return may(url, params, timeout)
    with pytest.raises(requests.ConnectionError):
        fs.update(None, TODAY, get=get)
    assert new_ops(raw_dir) is None


def test_month_without_ops_is_fine(raw_dir):
    late = ('SHN0', 'A9', '18.05.2026 08:00:00', '22.05.2026 08:00:00')
    fs.update(None, TODAY, get=site(m05=csv(row(*OLD), row(*late)), m06=''))
    assert new_ops(raw_dir) == ['SHN0']


def test_restore_umlauts():
    got = fs.restore_umlauts(
        pd.Series(['UW Niebuell', 'UW Husum, UW Niebuell ', 'Niebuell', 'UW Schastrum', 'UW', None,
                   '110kV UW Suedermarsch (privat)'], dtype='string'),
        ['Husum', 'Niebüll', '110kV Südermarsch (privat)'])
    assert got.tolist() == ['UW Niebüll', 'UW Husum, UW Niebüll ', 'Niebüll', 'UW Schastrum',
                            'UW', 'UW', '110kV Südermarsch (privat)']
