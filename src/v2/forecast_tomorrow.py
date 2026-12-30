"""
forecast_tomorrow.py - store the day-ahead model's forecast for tomorrow.

Adds one row per town to data/predictions/day_ahead_forecasts.parquet. A stored day
is not changed again, so the file is a live record of the model.

Runs in the daily job after a successful fetch of the SHN orders. Raises before
10:00 German time, because the model needs all orders that ended by then, and when
the weather forecast has a hole.

Usage:
    python src/v2/forecast_tomorrow.py            # forecast tomorrow
    python src/v2/forecast_tomorrow.py --score    # compare stored forecasts with the orders
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day_ahead import (  # noqa: E402
    CUTOFF_HOUR, DAY, GEO_PATH, MODEL_PATH, ROOT, bottleneck_orders, build_inputs, fetch_forecast, labels, scores,
)
from fetch_shn_ops import RAW_DIR  # noqa: E402

RECORD_PATH = ROOT / 'data' / 'predictions' / 'day_ahead_forecasts.parquet'


def target_day(now: pd.Timestamp) -> pd.Timestamp:
    """Tomorrow. `now` is German local time without a zone."""
    if now.hour < CUTOFF_HOUR:
        raise ValueError(f'too early: it is {now:%H:%M} in Germany, the forecast needs the orders up to {CUTOFF_HOUR}:00')
    return now.normalize() + DAY


def add_to_record(path: Path, day: pd.Timestamp, chance: pd.Series, now: pd.Timestamp) -> bool:
    """Add the chance per town. False, and no change, if the record has the day."""
    new = pd.DataFrame({'day': day, 'town': chance.index, 'chance': chance.to_numpy(), 'made_at': now})
    if path.exists():
        old = pd.read_parquet(path)
        if (old['day'] == day).any():
            return False
        new = pd.concat([old, new], ignore_index=True)
    new.to_parquet(path, index=False)
    return True


def stored_orders(towns: list[str]) -> pd.DataFrame:
    raw = pd.concat([pd.read_parquet(f) for f in sorted(RAW_DIR.glob('chunk_*.parquet'))], ignore_index=True)
    for c in ('start', 'end'):
        raw[c] = pd.to_datetime(raw[c], format='ISO8601')
    return bottleneck_orders(raw, towns)


def score_record(record: pd.DataFrame, orders: pd.DataFrame, towns: list[str], today: pd.Timestamp) -> dict:
    """Scores of the stored forecasts for days that ended at least one full day ago."""
    done = record[record['day'] < today - DAY].set_index(['day', 'town'])[['chance']]
    if done.empty:
        raise ValueError('no stored forecast is old enough to score')
    days = pd.date_range(done.index.get_level_values('day').min(), done.index.get_level_values('day').max())
    return scores(done, labels(orders, towns, days))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--score', action='store_true', help='compare stored forecasts with the orders')
    args = ap.parse_args()
    now = pd.Timestamp.now(tz='Europe/Berlin').tz_localize(None).floor('s')
    geo = pd.read_parquet(GEO_PATH)
    towns = geo['town'].tolist()
    if args.score:
        print(json.dumps(score_record(pd.read_parquet(RECORD_PATH), stored_orders(towns), towns, now.normalize()), indent=2))
        return

    import lightgbm as lgb      # not in requirements.txt, so the tests can run without it
    day = target_day(now)
    X = build_inputs(stored_orders(towns), fetch_forecast(day, day), geo, pd.DatetimeIndex([day]))
    chance = pd.Series(lgb.Booster(model_file=str(MODEL_PATH)).predict(X), index=towns)
    added = add_to_record(RECORD_PATH, day, chance, now)
    print(f'{day:%Y-%m-%d}: {"stored" if added else "already stored, not changed"}')
    print(chance.sort_values(ascending=False).head(10).round(2).to_string())


if __name__ == '__main__':
    main()
