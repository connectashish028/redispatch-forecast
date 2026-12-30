"""
fetch_shn_ops.py - incremental fetch of SHN redispatch operations.

Source:
    https://redispatchdaten.de, the public site for redispatch measures.
    One CSV export per calendar month. No login needed below 100,000 rows.

What it does:
    1. Finds the newest op start in data/raw/shn_operations_last_2y/*.parquet.
    2. Exports every month from LOOKBACK before that op up to today. An op is
       published only after it ends, so a long op can arrive after newer ones.
    3. Drops ops that are already on disk (same operation, asset, start and end).
    4. Writes the new ops to data/raw/shn_operations_last_2y/chunk_<YYYY-MM-DD>.parquet.

Nothing is written unless every month arrives. Any bad answer raises, so the
exit code is 1 and the daily workflow turns red.

Usage:
    python src/fetch_shn_ops.py                     # incremental from latest local
    python src/fetch_shn_ops.py --since 2026-04-20  # force start date instead of auto-detect
    python src/fetch_shn_ops.py --dry-run           # fetch + report, do not write
"""
from __future__ import annotations

import argparse
import io
import re
import time
from pathlib import Path

import pandas as pd
import requests

ROOT      = Path(__file__).resolve().parents[1]
RAW_DIR   = ROOT / 'data' / 'raw' / 'shn_operations_last_2y'
GEO_PATH  = ROOT / 'data' / 'external' / 'towns_geo.parquet'

EXPORT_URL = 'https://redispatchdaten.de/api/v1/download/csv'
MAX_ROWS   = 100_000                    # the site's limit for one export without a login
LOOKBACK   = pd.Timedelta(days=14)      # build_timeseries.py drops ops longer than 7 days
KEY        = ['operationId', 'assetKey', 'start', 'end']

# column name in the request -> (German header in the CSV, column name on disk)
COLUMNS = {
    'operation_id':              ('Einsatz-ID', 'operationId'),
    'sr_id':                     ('Steuerbare-Ressourcen-ID', 'srId'),
    'start':                     ('Start', 'start'),
    'end':                       ('Ende', 'end'),
    'duration':                  ('Dauer', 'duration'),
    'location':                  ('Gebiet', 'location'),
    'location_bottleneck':       ('Ort', 'locationBottleneck'),
    'control_stage':             ('Stufe', 'controlStage'),
    'reason':                    ('Grund', 'reason'),
    'asset_key':                 ('Anlagenschluessel', 'assetKey'),
    'requestor':                 ('Anforderer', 'requestor'),
    'liability_of_compensation': ('Entschädigungspflicht', 'liabilityOfCompensation'),
    'dso_key':                   ('Anlagen-ID', 'DSOKey'),
    'inducing_no':               ('Netzbetreiber', 'inducingNO'),
}
UMLAUTS = str.maketrans({'ä': 'ae', 'ö': 'oe', 'ü': 'ue', 'ß': 'ss',
                         'Ä': 'Ae', 'Ö': 'Oe', 'Ü': 'Ue'})


def load_local() -> pd.DataFrame:
    """KEY columns of every op on disk, with real timestamps."""
    files = sorted(RAW_DIR.glob('chunk_*.parquet'))
    if not files:
        raise FileNotFoundError(f'no chunks under {RAW_DIR}')
    ops = pd.concat([pd.read_parquet(f, columns=KEY) for f in files], ignore_index=True)
    for c in ('start', 'end'):
        ops[c] = pd.to_datetime(ops[c], format='ISO8601')
    return ops


def fetch_month(first: pd.Timestamp, get=requests.get, retries: int = 3) -> str:
    """CSV export of the ops that start in the month of `first`. Retries network
    errors, but not 4xx/5xx answers."""
    params = {
        'type': 'finished', 'tenant': 'shn', 'orderBy': 'start', 'orderDirection': 'asc',
        'start': f'{first:%Y-%m-%d}', 'end': f'{first + pd.offsets.MonthEnd(1):%Y-%m-%d}',
        'columns': ','.join(COLUMNS),
    }
    for attempt in range(1, retries + 1):
        try:
            r = get(EXPORT_URL, params=params, timeout=120)
            break
        except requests.RequestException as e:
            if attempt == retries:
                raise
            wait = 5 * 2 ** (attempt - 1)
            print(f'[fetch] retry {attempt}/{retries} after {wait}s: {type(e).__name__}')
            time.sleep(wait)
    r.raise_for_status()
    return r.content.decode('utf-8')


def parse_export(text: str) -> pd.DataFrame:
    """One export as a frame with the column names on disk."""
    if not text.strip():                # the site sends an empty body for a month without ops
        return pd.DataFrame(columns=[name for _, name in COLUMNS.values()])
    df = pd.read_csv(io.StringIO(text), sep=';', dtype='string')
    missing = {header for header, _ in COLUMNS.values()} - set(df.columns)
    if missing:
        raise ValueError(f'export lacks the columns {sorted(missing)}; got {list(df.columns)[:5]}')
    if len(df) >= MAX_ROWS:
        raise ValueError(f'export has {len(df):,} rows, at or over the limit of {MAX_ROWS:,}')
    df = df.rename(columns=dict(COLUMNS.values()))[[name for _, name in COLUMNS.values()]]
    for c in ('start', 'end'):
        df[c] = pd.to_datetime(df[c], format='%d.%m.%Y %H:%M:%S')
    df['duration'] = df['duration'].fillna('0')     # the site leaves it empty when start == end
    return df.astype({'duration': 'int64', 'controlStage': 'int64'})


def restore_umlauts(location: pd.Series, towns: list[str]) -> pd.Series:
    """The site writes 'UW Niebuell'; towns_geo, the model and the older chunks
    use 'UW Niebüll'. An op without a location gets the placeholder 'UW', which
    build_timeseries.py drops."""
    spelling = {t.translate(UMLAUTS): t for t in towns}
    location = location.fillna('UW')
    # 'UW ' can also sit inside a name ('110kV UW Suedermarsch (privat)')
    names = location.str.split(',').explode().str.replace('UW ', '', regex=False).str.strip()
    unknown = names[~names.isin([*towns, *spelling, 'UW'])].value_counts()
    if len(unknown):
        print(f'[names] not in towns_geo, kept as they are: {unknown.to_dict()}')

    def town(m: re.Match) -> str:
        return m[1] + spelling.get(m[2].replace('UW ', ''), m[2])
    return location.str.replace(r'((?:^|,)\s*(?:UW\s+)?)([^,]*[^,\s])', town, regex=True)


def update(since: pd.Timestamp | None, today: pd.Timestamp, dry_run: bool = False,
           get=requests.get) -> None:
    local = load_local()
    newest = local['start'].max()
    since = since if since is not None else newest - LOOKBACK
    print(f'[scan] {len(local):,} local ops, newest start {newest}; fetching from {since:%Y-%m-%d}')

    months = []
    for first in pd.date_range(since.normalize().replace(day=1), today, freq='MS'):
        months.append(parse_export(fetch_month(first, get)))
        print(f'[fetch] {first:%Y-%m}: {len(months[-1]):,} ops')
    ops = pd.concat([m for m in months if len(m)] or months, ignore_index=True)
    if ops.empty or ops['start'].max() < newest:
        raise ValueError(f'the export ends before the newest local op ({newest})')

    ops = ops[ops['start'] >= since].drop_duplicates(subset=KEY)
    known = pd.MultiIndex.from_frame(local[KEY])
    new = ops[~pd.MultiIndex.from_frame(ops[KEY]).isin(known)].copy()
    print(f'[diff] {len(ops):,} distinct ops fetched, {len(new):,} are new')
    if new.empty:
        return
    print(f'[diff] new starts: {new["start"].min()} -> {new["start"].max()}')

    new['location'] = restore_umlauts(new['location'], pd.read_parquet(GEO_PATH)['town'].tolist())
    for c in ('start', 'end'):          # same text format as the older chunks
        new[c] = new[c].dt.strftime('%Y-%m-%d %H:%M:%S').astype('string')

    out_path = RAW_DIR / f'chunk_{today:%Y-%m-%d}.parquet'
    if dry_run:
        print(f'[dry-run] would write {len(new):,} ops to {out_path}')
        return
    if out_path.exists():               # second run on the same day
        new = pd.concat([pd.read_parquet(out_path), new], ignore_index=True)
    new.to_parquet(out_path, index=False)
    print(f'[done] wrote {out_path.name} with {len(new):,} ops')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--since', type=pd.Timestamp, default=None,
                    help='YYYY-MM-DD; override auto-detected cutoff.')
    ap.add_argument('--dry-run', action='store_true',
                    help='Fetch and report, do not write the chunk file.')
    args = ap.parse_args()
    today = pd.Timestamp.now(tz='Europe/Berlin').tz_localize(None).normalize()
    update(args.since, today, args.dry_run)


if __name__ == '__main__':
    main()
