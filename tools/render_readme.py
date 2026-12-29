"""
render_readme.py - data for the interactive map and the README chart.

Reads:
  data/raw/shn_operations_last_2y/*.parquet, SMARD cache, towns_geo.parquet, shn_grid.geojson
Writes:
  docs/data/map.json               per day: hours with an order per town, German wind output (GW).
                                   Per town: map position, or null. docs/index.html reads this file.
  docs/images/orders-{light,dark}.svg

The daily GitHub Action runs this after the fetch. An order counts here when its reason is a grid
bottleneck, as in ts_15min_wide.parquet. SVG text uses system fonts, because GitHub blocks web fonts.

Usage:
    python tools/render_readme.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import build_timeseries as bt

START    = pd.Timestamp('2025-11-10')   # first op on disk
EXT      = ROOT / 'data' / 'external'
FAR_KM   = 50                           # a town this far from every 110 kV line has a wrong position
SCALE    = 290                          # map units per degree of latitude
KM_PER_DEGREE = 111.3
LON_SHRINK = float(np.cos(np.radians(54.2)))
GROUPS   = ('Calm', 'Light wind', 'Windy', 'Very windy')
LIGHT = {'ink': '#16202c', 'muted': '#5b6672', 'grid': '#e6e9ed', 'axis': '#b9c0c8',
         'line': '#c3cbd3', 'mark': '#d9541e', 'bg': '#ffffff'}
DARK  = {'ink': '#efefef', 'muted': '#a5adb6', 'grid': '#2b3138', 'axis': '#4b535c',
         'line': '#3b434d', 'mark': '#f0763c', 'bg': '#0d1117'}


# --- Data ----------------------------------------------------------------

def hours_per_day(ops: pd.DataFrame) -> pd.DataFrame:
    """Hours with at least one bottleneck order, one row per full day, one column per town.

    The day of the newest op is not over, so it is left out.
    """
    ops = ops[ops['reason'].isin(bt.KEEP_REASONS) & (ops['town'] != 'UW')]   # 'UW' = substation without a name
    last = ops['start'].max().normalize() - pd.Timedelta(days=1)
    ops = ops.assign(town=ops['town'].str.replace('?', 'ü', regex=False)      # one broken 'Strübbel' at the source
                                     .str.replace(r'^110kV (.*) \(privat\)$', r'\1 (private)', regex=True, case=False))
    slots, _ = bt.expand_to_slots(ops)
    slots = slots[['ts', 'town']].drop_duplicates()
    hours = (slots.groupby([slots['ts'].dt.normalize(), 'town']).size() / 4).unstack(fill_value=0)
    return hours.reindex(pd.date_range(hours.index[0], last), fill_value=0)


def wind_per_day(smard: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """Average German wind output in GW per German day. NaN when more than one hour is missing."""
    day = pd.to_datetime(smard['timestamp'], utc=True).dt.tz_convert('Europe/Berlin').dt.tz_localize(None).dt.normalize()
    by_day = (smard['wind_onshore'] + smard['wind_offshore']).groupby(day)
    return (by_day.mean().where(by_day.count() >= 23) / 1000).reindex(days)


def _place(name: str) -> str:
    """Name of a town or substation without prefix, case and punctuation."""
    name = re.sub(r'110 ?kv|\(private?\)|umspannwerk|schaltanlage|\buw\b', '', name.lower())
    return re.sub(r'[^a-zäöüß0-9]', '', name)


def positions(towns: list[str], geo: pd.DataFrame, features: list[dict]) -> dict[str, list[float] | None]:
    """Map position per town: the substation of that name in OpenStreetMap, else the town centre.

    towns_geo.parquet holds town centres, and some belong to another town of the same name.
    The model uses that file as an input, so it stays as it is.
    """
    substations: dict[str, list] = {}
    for f in features:
        if f['properties']['kind'] == 'substation' and f['properties'].get('name'):
            substations.setdefault(_place(f['properties']['name']), []).append(f['geometry']['coordinates'])
    centre = {_place(t): [lon, lat] for t, lat, lon in geo[['town', 'lat', 'lon']].itertuples(index=False)}
    lines = np.array([p for f in features if f['properties']['kind'] == 'line' for p in f['geometry']['coordinates']])
    out = {}
    for town in towns:
        found = substations.get(_place(town), [])
        lonlat = found[0] if len(found) == 1 else centre.get(_place(town))
        if lonlat is not None:
            km = np.hypot(*((lines - lonlat) * [LON_SHRINK * KM_PER_DEGREE, KM_PER_DEGREE]).T).min()
            lonlat = lonlat if km < FAR_KM else None
        out[town] = None if lonlat is None else project(*lonlat)
    return out


def project(lon: float, lat: float) -> list[float]:
    return [round((lon - 8.25) * LON_SHRINK * SCALE, 1), round((54.95 - lat) * SCALE, 1)]


def grid_path(features: list[dict]) -> str:
    """All 110 kV lines as one SVG path, in whole map units."""
    path = []
    for f in features:
        if f['properties']['kind'] == 'line':
            points = [tuple(round(v) for v in project(*p)) for p in f['geometry']['coordinates']]
            points = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]
            if len(points) > 1:
                path.append('M' + 'L'.join(f'{x} {y}' for x, y in points))
    return ''.join(dict.fromkeys(path))


def build(ops: pd.DataFrame, smard: pd.DataFrame, geo: pd.DataFrame, features: list[dict]) -> dict:
    hours = hours_per_day(ops)
    wind = wind_per_day(smard, hours.index)
    return {
        'grid': grid_path(features),
        'towns': positions(list(hours.columns), geo, features),
        'days': {f'{day:%Y-%m-%d}': {'wind': None if np.isnan(wind[day]) else round(float(wind[day]), 1),
                                     'hours': {t: float(h) for t, h in row.items() if h > 0}}
                 for day, row in hours.iterrows()},
    }


# --- Statistics ----------------------------------------------------------

def wind_groups(days: dict) -> pd.DataFrame:
    """Average town-hours per day in four equal groups of days, sorted by wind."""
    df = pd.DataFrame([(d['wind'], sum(d['hours'].values())) for d in days.values() if d['wind'] is not None],
                      columns=['wind', 'hours'])
    group = pd.qcut(df['wind'].rank(method='first'), 4, labels=GROUPS)
    return df.groupby(group, observed=True).agg(hours=('hours', 'mean'), low=('wind', 'min'),
                                                high=('wind', 'max'), days=('hours', 'size'))


def town_totals(days: dict) -> pd.Series:
    return pd.DataFrame([d['hours'] for d in days.values()]).sum().sort_values(ascending=False)


# --- Drawing -------------------------------------------------------------

def _nice(day: str) -> str:
    d = pd.Timestamp(day)
    return f'{d.day} {d:%b %Y}'


def _text(x, y, s, size, fill, anchor='start', weight=400, extra='') -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}"{extra}>{s}</text>')


def draw(data: dict, c: dict) -> str:
    """Left: hours per town on the map. Right: town-hours per day in four groups of days by wind."""
    days, totals, groups = data['days'], town_totals(data['days']), wind_groups(data['days'])
    ratio = groups['hours'].iloc[-1] / groups['hours'].iloc[0]
    period = f'{_nice(min(days))} to {_nice(max(days))}'
    label = f'Very windy days bring {ratio:.1f} times as many hours with a grid order as calm days'
    parts = [_text(0, 24, label, 20, c['ink'], weight=700),
             _text(0, 48, f'Redispatch orders in Schleswig-Holstein, {period}, {len(days)} days', 14, c['muted']),
             _text(0, 84, 'Where: hours with an order, per town', 13, c['ink'], weight=600),
             f'<svg x="0" y="96" width="430" height="358" viewBox="0 0 560 466"><path d="{data["grid"]}" '
             f'fill="none" stroke="{c["line"]}" stroke-width="1.5"/>']
    shown = [(t, h, data['towns'][t]) for t, h in totals.items() if data['towns'][t]]
    for _, h, (x, y) in shown:
        parts.append(f'<circle cx="{x}" cy="{y}" r="{np.sqrt(h / totals.max()) * 24:.1f}" fill="{c["mark"]}" fill-opacity="0.5"/>')
    parts.append('</svg>')
    labels = []
    for t, h, (x, y) in shown:                                    # the busiest towns that do not overlap
        if len(labels) < 4 and all(np.hypot(x - a, y - b) > 90 for a, b in labels):
            labels.append((x, y))
            k, r = 430 / 560, np.sqrt(h / totals.max()) * 24 + 5
            side = -1 if x > 400 else 1
            parts.append(_text((x + side * r) * k, 96 + y * k + 4, t, 13, c['ink'], 'end' if side < 0 else 'start', 600,
                               f' stroke="{c["bg"]}" stroke-width="3" paint-order="stroke"'))

    step = next(s for s in (10, 20, 50, 100, 200, 500) if groups['hours'].max() / s <= 5)
    top = step * int(np.ceil(groups['hours'].max() / step))
    parts.append(_text(462, 84, 'When: average town-hours with an order, per day', 13, c['ink'], weight=600))
    for v in range(0, top + 1, step):
        y = 404 - v / top * 280
        parts += [f'<line x1="492" x2="860" y1="{y:.1f}" y2="{y:.1f}" stroke="{c["grid"] if v else c["axis"]}"/>',
                  _text(484, y + 4, v, 12, c['muted'], 'end')]
    for i, (name, g) in enumerate(groups.iterrows()):
        x, height = 492 + i * 92 + 46, g['hours'] / top * 280
        parts += [f'<rect x="{x - 14}" y="{404 - height:.1f}" width="28" height="{height:.1f}" rx="3" fill="{c["mark"]}"/>',
                  _text(x, 395 - height, f'{g["hours"]:.0f}', 15, c['ink'], 'middle', 700),
                  _text(x, 424, name, 13, c['ink'], 'middle', 500),
                  _text(x, 442, f'{g["low"]:.0f} to {g["high"]:.0f} GW', 12, c['muted'], 'middle')]
    parts += [_text(492, 464, 'Four equal groups of days, by average German wind output.', 12, c['muted']),
              _text(0, 492, 'Data: SH Netz, SMARD, OpenStreetMap. Only orders for a grid bottleneck.', 12, c['muted'])]
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 502" role="img" '
            f'aria-label="{label}" font-family="system-ui, -apple-system, \'Segoe UI\', Roboto, Helvetica, Arial, '
            f'sans-serif"><rect width="860" height="502" fill="{c["bg"]}"/>' + '\n'.join(parts) + '</svg>\n')


def main(docs: Path = ROOT / 'docs') -> None:
    bt.START_CUTOFF = START
    ops, _ = bt.load_and_clean()
    data = build(ops,
                 pd.read_parquet(EXT / 'smard_weather_2024_to_mar2026.parquet',
                                 columns=['timestamp', 'wind_onshore', 'wind_offshore']),
                 pd.read_parquet(EXT / 'towns_geo.parquet'),
                 json.loads((EXT / 'shn_grid.geojson').read_text(encoding='utf-8'))['features'])
    print('no map position:', [t for t, p in data['towns'].items() if p is None])

    for folder in ('data', 'images'):
        (docs / folder).mkdir(parents=True, exist_ok=True)

    def dump(value) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'))

    # One line per day keeps the daily diff small.
    days = ',\n'.join(f'"{d}":{dump(v)}' for d, v in data['days'].items())
    (docs / 'data' / 'map.json').write_text(
        f'{{"grid":{dump(data["grid"])},\n"towns":{dump(data["towns"])},\n"days":{{\n{days}\n}}}}\n', encoding='utf-8')
    for theme, colors in (('light', LIGHT), ('dark', DARK)):
        (docs / 'images' / f'orders-{theme}.svg').write_text(draw(data, colors), encoding='utf-8')
    print(f'wrote docs/data/map.json ({len(data["days"])} days) and 2 charts')


if __name__ == '__main__':
    main()
