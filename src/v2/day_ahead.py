"""
day_ahead.py - chance of a redispatch order per town for the next day.

One row per (day, town). The label is "at least one order for a grid bottleneck
on that German calendar day". Each input is known at CUTOFF_HOUR on the day before:
  - active hours of the town, and the mean over all towns, before the cutoff.
    An order counts only if it ended by then: SHN publishes it after it ends.
  - the Open-Meteo wind and sun forecast for three places in Schleswig-Holstein,
    made at least 48 h before each hour.
  - weekday, day of the year and position.

main() loads all orders since 2024 and the forecasts, tests the model quarter by
quarter (each one only on earlier training days) and writes:
  models/day_ahead.txt             LightGBM model, trained on all days
  models/day_ahead_metrics.json    result of the test, with simple methods

Usage:
    python src/v2/day_ahead.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_timeseries import KEEP_REASONS, split_towns  # noqa: E402
from fetch_shn_ops import GEO_PATH, fetch_month, parse_export, restore_umlauts  # noqa: E402
from weather_client import _get_with_retry  # noqa: E402

ROOT         = Path(__file__).resolve().parents[2]
MODEL_PATH   = ROOT / 'models' / 'day_ahead.txt'
METRICS_PATH = ROOT / 'models' / 'day_ahead_metrics.json'

CUTOFF_HOUR  = 10                               # German time, on the day before
LOOKBACKS    = {'24h': 24, '7d': 168, '28d': 672}
FIRST_DAY    = pd.Timestamp('2024-03-01')       # the archive has these forecasts from mid-February 2024
FIRST_TEST   = pd.Timestamp('2025-07-01')
HOUR         = pd.Timedelta(hours=1)
DAY          = pd.Timedelta(days=1)

FORECAST_URL = 'https://historical-forecast-api.open-meteo.com/v1/forecast'
SITES        = {'husum': (54.48, 9.05), 'heide': (54.20, 9.10), 'fehmarn': (54.30, 10.90)}
VARIABLES    = {'speed': 'wind_speed_120m_previous_day2',
                'direction': 'wind_direction_120m_previous_day2',
                'sun': 'shortwave_radiation_previous_day2'}

PARAMS = dict(objective='binary', n_estimators=200, learning_rate=0.04, num_leaves=31,
              min_child_samples=300, feature_fraction=0.6, bagging_fraction=0.8,
              bagging_freq=1, reg_lambda=5, random_state=0, verbosity=-1)


def bottleneck_orders(raw: pd.DataFrame, towns: list[str]) -> pd.DataFrame:
    """Town, start and end of each order for a grid bottleneck, in German local time."""
    orders = split_towns(raw[raw['reason'].isin(KEEP_REASONS)])
    return orders.loc[orders['town'].isin(towns), ['town', 'start', 'end']]


def active_hours(orders: pd.DataFrame, first: pd.Timestamp, hours: int, towns: list[str]) -> np.ndarray:
    """(hour, town) matrix from `first` on: True if an order touches the hour."""
    # shortcut: hours on the local clock, so one hour is off on the two clock-change days
    active = np.zeros((hours, len(towns)), dtype=bool)
    lo = np.floor((orders['start'] - first) / HOUR).clip(0, hours).astype(int)
    hi = np.ceil((orders['end'] - first) / HOUR).clip(0, hours).astype(int)
    for a, b, t in zip(lo, hi, pd.Index(towns).get_indexer(orders['town'])):
        active[a:b, t] = True
    return active


def activity_inputs(orders: pd.DataFrame, day: pd.Timestamp, towns: list[str]) -> pd.DataFrame:
    """Active hours per town in each lookback, from the orders that ended by the cutoff."""
    cutoff = day - DAY + CUTOFF_HOUR * HOUR
    longest = max(LOOKBACKS.values())
    first = cutoff - longest * HOUR
    known = orders[(orders['end'] <= cutoff) & (orders['end'] > first)]
    active = active_hours(known, first, longest, towns)
    out = pd.DataFrame({f'active_{name}': active[-h:].sum(axis=0) for name, h in LOOKBACKS.items()}, index=towns)
    out['active_all_24h'] = out['active_24h'].mean()
    out['active_all_7d'] = out['active_7d'].mean()
    return out


def fetch_forecast(first: pd.Timestamp, last: pd.Timestamp, get=_get_with_retry) -> pd.DataFrame:
    """Hourly forecast for the German days first..last, one column per site and variable."""
    parts = []
    for year in range(first.year, last.year + 1):       # one request per year
        lo = max(first, pd.Timestamp(year, 1, 1))
        hi = min(last, pd.Timestamp(year, 12, 31))
        answer = get(FORECAST_URL, {
            'latitude':  ','.join(str(lat) for lat, _ in SITES.values()),
            'longitude': ','.join(str(lon) for _, lon in SITES.values()),
            'start_date': f'{lo - DAY:%Y-%m-%d}', 'end_date': f'{hi:%Y-%m-%d}',    # UTC days
            'hourly': ','.join(VARIABLES.values()), 'wind_speed_unit': 'ms', 'timezone': 'UTC',
        })
        sites = [pd.DataFrame(a['hourly']).set_index('time').rename(columns={v: k for k, v in VARIABLES.items()})
                 .add_prefix(f'{site}_') for site, a in zip(SITES, answer, strict=True)]
        part = pd.concat(sites, axis=1)
        part.index = pd.to_datetime(part.index, utc=True).tz_convert('Europe/Berlin')
        parts.append(part[(part.index >= lo.tz_localize('Europe/Berlin'))
                          & (part.index < (hi + DAY).tz_localize('Europe/Berlin'))])
    return pd.concat(parts)


def weather_inputs(hourly: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per day. Raises if an hour is missing or empty: LightGBM would accept it silently."""
    want = pd.date_range(days[0], days[-1] + DAY, freq='h', tz='Europe/Berlin', inclusive='left')
    hourly = hourly.reindex(want)
    if hourly.isna().any(axis=None):
        raise ValueError(f'forecast lacks values, first at {hourly.index[hourly.isna().any(axis=1)][0]}')
    date = hourly.index.tz_localize(None).normalize()
    out = {}
    for site in SITES:
        speed, angle = hourly[f'{site}_speed'], np.deg2rad(hourly[f'{site}_direction'])
        for how in ('mean', 'max', 'min'):
            out[f'wx_wind_{site}_{how}'] = speed.groupby(date).agg(how)
        out[f'wx_wind_{site}_east'] = (speed * np.sin(angle)).groupby(date).mean()
        out[f'wx_wind_{site}_north'] = (speed * np.cos(angle)).groupby(date).mean()
        out[f'wx_shortwave_{site}'] = hourly[f'{site}_sun'].groupby(date).mean()
    return pd.DataFrame(out).reindex(days)


def build_inputs(orders: pd.DataFrame, hourly: pd.DataFrame, geo: pd.DataFrame,
                 days: pd.DatetimeIndex) -> pd.DataFrame:
    """Model inputs, indexed by (day, town). Training and the daily forecast both use this."""
    geo = geo.set_index('town')[['lat', 'lon']]
    weather = weather_inputs(hourly, days)
    rows = {day: activity_inputs(orders, day, list(geo.index)).join(geo)
                 .assign(**weather.loc[day], dow=day.dayofweek, day_of_year=day.dayofyear) for day in days}
    return pd.concat(rows, names=['day', 'town'])


def labels(orders: pd.DataFrame, towns: list[str], days: pd.DatetimeIndex) -> pd.Series:
    """1 if the town has an order on the day. `days` has no gaps."""
    active = active_hours(orders, days[0], 24 * len(days), towns)
    y = active.reshape(len(days), 24, len(towns)).any(axis=1).astype(int)
    return pd.Series(y.ravel(), index=pd.MultiIndex.from_product([days, towns], names=['day', 'town']))


def simple_inputs(X: pd.DataFrame) -> pd.DataFrame:
    """The four inputs of the logistic model: past activity, wind, and both together."""
    out = np.log1p(X[['active_24h', 'active_7d', 'active_28d']])
    return out.assign(wind=X['wx_wind_husum_mean'], wind_x_28d=X['wx_wind_husum_mean'] * out['active_28d'])


def backtest(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Chance per test row and method. Each quarter is trained only on days known before it."""
    import lightgbm as lgb      # not in requirements.txt, so the tests can run without it
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    day = X.index.get_level_values('day')
    quiet = [c for c in X if not c.startswith('wx_')]
    parts = []
    for quarter in pd.date_range(FIRST_TEST, day.max(), freq='QS'):
        train = day < quarter - DAY
        test = (day >= quarter) & (day < quarter + pd.offsets.QuarterBegin(startingMonth=1))
        tree = {name: lgb.LGBMClassifier(**PARAMS).fit(X.loc[train, cols], y[train])
                      .predict_proba(X.loc[test, cols])[:, 1]
                for name, cols in {'model': list(X), 'model_without_weather': quiet}.items()}
        simple = make_pipeline(StandardScaler(), LogisticRegression()).fit(simple_inputs(X[train]), y[train])
        parts.append(pd.DataFrame({
            **tree, 'logistic': simple.predict_proba(simple_inputs(X[test]))[:, 1],
            'rule_28d': X.loc[test, 'active_28d']}, index=X.index[test]))
    return pd.concat(parts)


def scores(chance: pd.DataFrame, y: pd.Series) -> dict:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    y = y[chance.index]
    day = chance.index.get_level_values('day')
    out = {'first_day': f'{day.min():%Y-%m-%d}', 'last_day': f'{day.max():%Y-%m-%d}',
           'rows': len(y), 'base_rate': float(y.mean())}
    for name, p in chance.items():
        out[name] = {'pr_auc': float(average_precision_score(y, p)), 'roc_auc': float(roc_auc_score(y, p))}
        if name != 'rule_28d':      # the rule gives hours, not a chance
            out[name]['brier'] = float(brier_score_loss(y, p))
    return out


def fetch_history(last: pd.Timestamp, towns: list[str]) -> pd.DataFrame:
    """All orders from the first lookback of the training data to the month of `last`."""
    months = pd.date_range((FIRST_DAY - 60 * DAY).replace(day=1), last, freq='MS')
    raw = pd.concat([parse_export(fetch_month(m)) for m in months], ignore_index=True)
    raw['location'] = restore_umlauts(raw['location'], towns)
    return raw


def main() -> None:
    import lightgbm as lgb

    geo = pd.read_parquet(GEO_PATH)
    towns = geo['town'].tolist()
    # two days back: an order still open today is not published yet
    last = pd.Timestamp.now(tz='Europe/Berlin').tz_localize(None).normalize() - 2 * DAY
    days = pd.date_range(FIRST_DAY, last, freq='D')

    print(f'loading orders and forecasts up to {last:%Y-%m-%d}...')
    orders = bottleneck_orders(fetch_history(last, towns), towns)
    X = build_inputs(orders, fetch_forecast(FIRST_DAY, last), geo, days)
    y = labels(orders, towns, days)[X.index]

    print(f'testing on {len(X):,} rows...')
    result = scores(backtest(X, y), y)
    print(json.dumps(result, indent=2))

    lgb.LGBMClassifier(**PARAMS).fit(X, y).booster_.save_model(str(MODEL_PATH))
    METRICS_PATH.write_text(json.dumps(result, indent=2) + '\n')
    print(f'wrote {MODEL_PATH.name} and {METRICS_PATH.name}')


if __name__ == '__main__':
    main()
