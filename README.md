# Redispatch in Schleswig-Holstein

[![tests](https://github.com/connectashish028/redispatch-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/connectashish028/redispatch-forecast/actions/workflows/tests.yml)
[![Daily refresh](https://github.com/connectashish028/redispatch-forecast/actions/workflows/refresh-data.yml/badge.svg)](https://github.com/connectashish028/redispatch-forecast/actions/workflows/refresh-data.yml)

Shows **where and when the grid operator tells power plants to change their output**, and explains which conditions drive it.

**[Open the interactive map](https://connectashish028.github.io/redispatch-forecast/)** · [Full app](https://redispatch-forecast-project.streamlit.app/) (it can need a minute to wake up)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/orders-dark.svg">
  <img src="docs/images/orders-light.svg" alt="Left: map with hours with a grid order per town. Right: average town-hours per day in four groups of days by wind." width="100%">
</picture>

| Very windy days against calm days | Ten busiest towns | 24-hour model |
|---|---|---|
| **3.2 ×** | **31 %** | **0.41** PR-AUC |
| as many hours with an order. 10 November 2025 to 26 December 2026, 412 days. | of all hours, out of 165 towns. Lensahn is first. Eight of the ten are in the east, near the Baltic Sea. | 9 June to 28 December 2026. A random guess gives 0.13. The rule "busy in the last 24 hours" also gives 0.41. |

**Redispatch in one example:** wind farms in the north make more power than the 110 kV lines can move. Before a line has too much load, the grid operator tells a wind farm to make less power for some hours. The operator pays for the lost energy, and the grid fees in each electricity bill carry this cost.

## How it works

- Reads each order that SH Netz publishes for its grid, and keeps the orders for a grid bottleneck.
- Turns the orders into hours per town, in 15-minute steps.
- Three LightGBM models give the chance of an order in the next 1, 6 and 24 hours.
- SHAP values show how wind, season and recent activity move each day up or down.
- A daily GitHub Action gets new orders and redraws the chart and the map.

## Limits

- Wind does not explain all orders. From 22 May to 17 June 2026 there were many orders, also on days with little wind. The data do not say why.
- The model ranks hours and towns better than the simple rule on ROC-AUC (0.80 against 0.72), but not on PR-AUC. It uses measured wind, not a wind forecast.
- SH Netz publishes an order only after it ends. The last days can still grow.
- Wind is the average output of all of Germany, not the local wind.
- A circle marks the substation of that name, or the town centre if the substation is not in OpenStreetMap. Four names have no known position.
- Only the grid of SH Netz. No costs and no energy amounts.

## More

<details>
<summary><b>The app, tab by tab</b></summary>

**Tab 1 — *Today***

Pick a date. The map shows every 110 kV line in Schleswig-Holstein,
coloured by the highest concurrent-op count among nearby substations:

| Colour | Meaning |
|---|---|
| 🟢 light green | no activity |
| 🔵 cyan | 1-3 concurrent ops |
| 🟦 blue | 4-9 |
| 🟧 orange | 10-19 |
| 🟥 red | 20+ (critical) |

Above the map: a one-line headline ("It was a busy day · top 12 % of
days in 2024–25") and a KPI strip.

Below the map, the **Why?** panel — the part that's actually new:

```
Why did today look this way?

256 town-hours of redispatch today — about 1.9× a typical day (135).
Below, the model attributes the elevated stress to today's grid
conditions.

  Wind                +29.8 %  ████████████  (a lot)
  Recent activity      +7.8 %  ███           (a little)
  Calendar             +4.4 %  ██
  Load & price         +1.0 %  ░
  Solar & temperature  -1.8 %  ░
  Location             -0.5 %  ░
                       ←  made today calmer  ·  busier  →
```

Two further drill-downs in expanders:
- *What does each driver mean?* — plain-English explanation of why each
  family matters in SHN (windy days clog the export lines, etc.).
- *See the numbers* — top-5 individual signals as TreeSHAP log-odds for
  the technically-curious reader.

**Tab 1 — *Recent days animation* and *Custom window animation***

Same map, but moving. Pick a preset (last 3 / 7 / 14 / 30 / 90 days)
or a custom range with explicit hourly/daily granularity. Drag the
slider, press play, watch the grid heat and cool.

**Tab 2 — *By town***

Pick a substation, get:
- 90-day daily-active-hours bar chart with a 7-day rolling average
- 7-day × 24-hour heatmap (was that 3am Tuesday active?)
- KPI strip: total active hours, days with redispatch, busiest day, %
  of time congested
- Substation-level breakdown — which transformer inside the town
  actually got curtailed

</details>

<details>
<summary><b>30-day animation</b></summary>

![30-day animation of redispatch activity](docs/animation_30d.gif)

An older 30-day period. Make a new one with `python tools/render_animation_gif.py`.

</details>

<details>
<summary><b>Model results and method</b></summary>

The app has three calibrated **LightGBM** models, one per
forecast horizon (1h, 6h, 24h-ahead). The 24h model is the one whose
output drives the Why? panel — it predicts the probability that any
given (hour × substation) cell will see redispatch in the next 24
hours.

The models trained on January 2024 to June 2025, with July to December 2025 for the calibration. Results on the test period, 1 January to 28 December 2026. The base rate is the PR-AUC of a random guess.

| Horizon | ROC-AUC | PR-AUC | Base rate | Brier |
|---|---|---|---|---|
| 1h | 0.86 | 0.25 | 0.04 | 0.036 |
| 6h | 0.86 | 0.32 | 0.07 | 0.051 |
| 24h | 0.82 | 0.40 | 0.12 | 0.087 |

On a part of this period, 9 June to 28 December 2026, the 24-hour model gives PR-AUC 0.41 and ROC-AUC 0.80. The rule "hours with an order in the last 24 hours" gives 0.41 and 0.72. The rule sees orders up to the current hour, but SH Netz publishes them later. Run `python src/v2/baseline.py` to repeat this.

**Day-ahead model.** `src/v2/day_ahead.py` gives the chance that a town has an order on the next day. It uses only what is known at 10:00 on the day before: orders that ended by then, and a wind and sun forecast for Husum, Heide and Fehmarn. The daily job stores its forecast for the next day in `data/predictions/day_ahead_forecasts.parquet` and does not change it later. Run `python src/v2/forecast_tomorrow.py --score` to compare the stored days with the orders. The app does not show it yet. The test covers 1 July 2025 to 28 December 2026, and each quarter is trained only on earlier days. It is a test on past days, not a live record. A random guess gives PR-AUC 0.13.

| Method | PR-AUC | ROC-AUC |
|---|---|---|
| Day-ahead model | 0.56 | 0.87 |
| Logistic model, four inputs | 0.52 | 0.85 |
| Day-ahead model without weather | 0.36 | 0.78 |
| Rule: active hours in the last 28 days | 0.36 | 0.79 |

These numbers are per town and day. Do not compare them with the table above, which is per town and hour.

For each day, **TreeSHAP** decomposes every per-cell prediction into
per-feature contributions. We aggregate the 201 features into six
operator-friendly families:

- **Recent activity** — has the grid been busy in the last 24h / 7d?
- **Wind** — onshore, offshore, hub-height speed, gusts, direction
- **Solar & temperature** — solar generation, irradiance, cloud cover
- **Load & price** — total demand, residual load, day-ahead price
- **Calendar** — hour, day-of-week, season, holiday
- **Location** — per-town identity priors, lat/lon

The bars on the Why? panel are these six families' average per-cell
log-odds contribution for the day, expressed as an odds-ratio change
(`exp(logodds) - 1`).

</details>

<details>
<summary><b>Run it yourself</b></summary>

```bash
pip install -r requirements.txt
streamlit run app.py                      # http://localhost:8501, no API key
```

A full local rebuild also needs `pip install -r requirements-dev.txt`:

```bash
python src/build_timeseries.py            # 15-min activity matrix
python src/v2/build_features.py           # ML feature table
python src/v2/baseline.py                 # model against the simple rule
python src/v2/day_ahead.py                # train and test the day-ahead model (loads its own data)
python src/v2/score_today.py --date 2026-12-15  # one day's prediction + attribution
python tools/render_readme.py             # README chart and map data
pytest tests/ -v
```

</details>

<details>
<summary><b>Daily refresh</b></summary>

A GitHub Actions cron runs once a day:

1. Pull new SHN ops from [redispatchdaten.de](https://redispatchdaten.de)
2. Refresh the SMARD market + Open-Meteo weather caches
3. Rebuild the 15-min activity matrix
4. Rebuild the ML feature table
5. Score the most recent fully-coverable date
6. Append today's attribution to the rolled-up summary parquet
7. Redraw the README chart and the map data
8. Store the day-ahead model's forecast for tomorrow
9. Commit + push the small artifacts; Streamlit Cloud picks up the
   redeploy automatically

Per-day TreeSHAP parquets stay on the runner (~600 KB × 800+ days =
half a gigabyte). Only the rolled-up daily-summary file (~50 KB total
for the entire history) ships in git.

</details>

<details>
<summary><b>Repository layout</b></summary>

```
.
├── app.py                              Streamlit dashboard
├── docs/
│   ├── index.html                      interactive map (GitHub Pages)
│   ├── data/map.json                   hours per town and day, wind, map positions
│   ├── images/                         README chart, light and dark
│   └── animation_30d.gif               30-day animation
│
├── src/
│   ├── build_timeseries.py             SHN ops chunks → 15-min activity matrix
│   ├── build_daily_summary.py          per-day contribs → rolled-up summary
│   ├── driver_attribution.py           TreeSHAP grouping + decomposition (pure)
│   ├── fetcher.py                      incremental SMARD + weather cache
│   ├── grid_topology.py                OSM Overpass → 110 kV GeoJSON
│   ├── smard_client.py, weather_client.py, fetch_shn_ops.py
│   ├── theme.py                        dark Operator palette + Plotly template
│   │
│   └── v2/                             ML pipeline (production)
│       ├── build_features.py           hourly features for training + scoring
│       ├── train.py                    three calibrated LightGBM models
│       ├── score_today.py              writes predictions + TreeSHAP per day
│       ├── day_ahead.py                chance of an order per town for the next day
│       ├── forecast_tomorrow.py        daily forecast, stored as a live record
│       └── predict.py, baseline.py, review_model.py, labels.py
│
├── models/                             trained boosters + isotonic calibrators
├── tools/
│   ├── render_readme.py                README chart and map data (daily)
│   └── render_animation_gif.py         30-day animation
│
├── data/                               (mostly gitignored, regenerable)
│   ├── raw/shn_operations_last_2y/     daily SHN ops chunks (committed)
│   ├── external/                       SMARD/weather cache, towns_geo, grid topology
│   ├── processed/                      ts_15min_*.parquet, features.parquet
│   └── predictions/contributions_daily_summary.parquet  (committed; ~50 KB)
│
└── .github/workflows/refresh-data.yml  the daily cron above
```

</details>

<details>
<summary><b>Data sources and license</b></summary>

- **SHN ops** — Schleswig-Holstein Netz, published on [redispatchdaten.de](https://redispatchdaten.de) (public, daily refresh)
- **SMARD market data** — [smard.de](https://www.smard.de) (regulator-published, hourly)
- **Weather** — [Open-Meteo Historical Weather API](https://open-meteo.com) (ERA5 reanalysis, ~9 km grid)
- **Grid topology** — OpenStreetMap via [Overpass API](https://overpass-api.de) (110 kV substations + lines, refreshed monthly)

Code: MIT, see [LICENSE](LICENSE).

</details>
