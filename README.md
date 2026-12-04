# ⚡ WattCast

![CI](https://github.com/HamzaOuba00-1/eco2mix-grandest/actions/workflows/ci.yml/badge.svg)

Hourly electricity consumption forecasting for the Grand Est region (France), built on RTE
eCO2mix open data: ingestion, storage, gradient-boosting model, HTTP API and web page.

> **Work in progress.** This README is a stopgap while the project is being reworked; a full
> version (live app, architecture diagram, screenshots) comes later. Every figure below comes
> from a dated run.

## Results

WattCast issues one **day-ahead forecast** per day: at 12:00 (Paris time) on day D-1 it
forecasts every hour of day D, using only data known at that time (up to the hour starting
at 10:00, to allow for publication delay). Horizons therefore range from 14 to 38 hours.

Rolling-origin backtests, run on 2026-12-04 with `wattcast evaluate`. The model is retrained
every 7 days, as planned in production: 105 training runs, each on all data up to two days
before its first forecast. Test period: 2024-12-01 → 2026-12-04 (17,599 hours, two full
winters). Full reports: [with weather](reports/backtest-2026-12-04-weather-forecast.md)
(code of commit `82936c5`), [without weather](reports/backtest-2026-12-04-weather-none.md)
(code of commit `83063ec`).

| Forecast | MAE (MW) | RMSE (MW) | MAPE |
|---|---|---|---|
| **WattCast with weather forecasts (28 features)** | **147** | **198** | **3.03 %** |
| WattCast without weather (21 features) | 177 | 238 | 3.61 % |
| Mean of the two persistences below | 310 | 405 | 6.48 % |
| Persistence, same hour 7 days before | 339 | 465 | 6.82 % |
| Climatology (month × weekday × hour) | 376 | 485 | 8.04 % |
| Persistence, same hour 2 days before | 432 | 552 | 9.25 % |

- MAE 95 % interval (bootstrap over days), with weather: 142–154 MW.
- MAE by season with weather: winter 195 MW, spring 135, summer 114, autumn 146
  (without weather: 237, 168, 132, 171).
- Hours with the 5 % highest load: MAE 207 MW. Daily peak level: MAE 158 MW; peak timing
  off by 2.7 h on average.

The weather inputs are the forecasts that were available at issue time: archived ECMWF IFS
forecasts from [Open-Meteo](https://open-meteo.com/), averaged over the five largest cities of
the region. A forecast made 24 hours before the target hour is used only if its run was
published by noon on D-1, otherwise the one made 48 hours before. Models are trained on
observed weather (ERA5 reanalysis), counted as available only 6 days after the fact. On the
test period the temperature forecast is off by 1.0 °C on average (bias −0.3 °C). With
observed instead of forecast weather, a reference that cannot be reached in operation, the
MAE would be 134 MW (control run retrained every 28 days, same day).

### Prediction intervals

Each hourly forecast comes with 80 % and 95 % intervals, from adaptive split conformal
prediction: the relative errors of the forecasts of the previous 84 days whose actuals were
known at issue time, taken per horizon group, with a nominal level corrected week after week
when the observed coverage drifts (Adaptive Conformal Inference, Gibbs and Candès, 2021).
Measured on the weekly backtest with weather above, from 2025-02-16 (15,751 hours; the first
weeks lack 70 days of known errors):

| Nominal | Coverage | Mean width | Lowest season |
|---|---|---|---|
| 80 % | 79.2 % | 430 MW | autumn, 76.9 % |
| 95 % | 94.6 % | 705 MW | autumn, 93.8 % |

The method (relative errors, four horizon groups, 84 days, adaptation rate 0.05) was chosen
among about ten variants scored on this same backtest, so these coverages are slightly
optimistic.

The baselines are the ones available at day-ahead issue time: "same hour yesterday" is
unknown at noon for the afternoon and evening of D. They are weaker than the
24-hour-ahead persistence used in earlier versions of this README, so the skill
percentages of the two setups are not comparable.

## Known limitations

- Winter remains the hardest season (MAE 195 MW against 114 MW in summer).
- Archived weather forecasts exist only from February 2024, so models learn the weather
  effect from observed weather and are tested on forecasts.
- Online monitoring starts with the first issued forecast: no live track record yet.
- Promotion guardrails compare holdout scores, which catch broken training runs but not small
  regressions.
- The RTE forecast is not published per region in the open data, so there is no official
  benchmark for Grand Est.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```powershell
uv sync --all-extras
uv run wattcast ingest history    # one-off backfill, 2013 to end of month M-1 (~2 min)
uv run wattcast ingest realtime   # latest months, safe to rerun at any time
uv run wattcast ingest weather    # Open-Meteo weather, 2013 to now (~3 min the first time)
uv run wattcast train             # score, register the model, promote it if it passes
uv run wattcast issue             # after 12:00 Paris: issue and archive tomorrow's forecast
uv run wattcast monitor           # score the issued forecasts against the actuals
uv run wattcast evaluate --weather forecast   # rolling-origin backtest, weekly retraining
uv run wattcast backfill reports/backtest-2026-12-04-weather-forecast.parquet  # optional: history
uv run uvicorn wattcast.api:app   # page on http://localhost:8000, API docs on /docs
```

Local stack with Docker Compose (API and page, Prefect server, hourly ingestion), after the
commands above: `docker compose up -d`, then http://localhost:8000 and http://localhost:4200
(Prefect).

The page is static HTML, CSS and plain JavaScript served by the API itself: no framework, no
external request, no cookie. Days before the service started come from the out-of-sample
backtest (`wattcast backfill`) and are marked as such; they are never counted in the live
scores.

## API

| Endpoint | Purpose |
|---|---|
| `GET /forecast?day=YYYY-MM-DD` | Day-ahead forecast of a local day (default: the latest issued), with 80 % and 95 % intervals, and actuals once known |
| `GET /history?hours=168` | Most recent observed hours |
| `GET /monitoring` | Online MAE and interval coverage of the forecasts actually issued |
| `GET /health` | 200 when the model is loaded and data is fresh (≤ 6 h), 503 otherwise |

`/forecast` serves the forecast as it was issued that day (`"source": "archive"`); for days
issued before the archive existed it is recomputed with the data known at issue time
(`"source": "recomputed"`).

## Model operations

Models, issued forecasts and monitoring results live in an artifact store: a local folder
(`artifacts/`) or a Cloud Storage bucket (`WATTCAST_ARTIFACTS_URI=gs://bucket/prefix`), with
the same code.

- **Registry.** Every `wattcast train` registers an immutable version
  (`models/<version>/`). It becomes the champion (`champion.json`) only if its holdout MAE
  is finite, at least 20 % below the best baseline, at most 10 % above the current
  champion's, and if it has calibrated intervals. Otherwise the champion stays in place.
- **Rollback.** `wattcast models rollback` serves the previous champion again;
  `wattcast models promote <version>` serves any registered version. Each change is kept in
  the champion history with its reason. The API picks it up within 5 minutes.
- **Quality checks.** Before publication a forecast must cover every hour of the local day,
  stay within 1,000–12,000 MW, vary during the day, and have nested intervals. A rejected
  forecast is kept under `forecasts/rejected/` and the command fails.
- **Forecast archive.** `wattcast issue` writes `forecasts/<day>.json` once and never
  overwrites it: values, intervals, the weather forecast used, the model version, the data
  cutoff and the real issue time.
- **Online monitoring.** `wattcast monitor` scores the archived forecasts against the
  actuals. The status turns `degraded` when the MAE of the last 28 days exceeds the
  champion's holdout MAE by 30 % (after at least 14 scored days).

## Data pipeline

| Source | Role | Step | Coverage |
|---|---|---|---|
| `eco2mix-regional-cons-def` | one-off backfill | 30 min | 2013 → end of month M-1 |
| `eco2mix-regional-tr` | hourly incremental updates | 15 min | last few months, reloaded by RTE at the start of each month |

Both are averaged to hourly UTC values and stored in DuckDB with the hour as primary key, so
every ingestion is idempotent. Realtime downloads use the export endpoint and are rejected if
the row count changes during the download (RTE reloads that dataset in place). Hours with a
missing quarter-hour are skipped until complete, and values outside 1,000–12,000 MW fail the
quality checks.

## Development

```powershell
uv run pytest --cov      # tests and coverage
uv run mypy              # strict type checking
uv run ruff check src tests
uv run pre-commit install
```

## Data source and licence

Consumption data: RTE eCO2mix via [ODRÉ](https://odre.opendatasoft.com), Licence Ouverte v2.0
(Etalab). WattCast is not affiliated with RTE. No personal data is collected.

[Weather data by Open-Meteo.com](https://open-meteo.com/), CC BY 4.0: ECMWF IFS 0.25° forecasts
(ECMWF open data) and ERA5 reanalysis (Copernicus Climate Change Service; Hersbach et al., 2023,
ERA5 hourly data on single levels from 1940 to present, DOI 10.24381/cds.adbb2d47). Values are
population-weighted averages over Strasbourg, Reims, Metz, Mulhouse and Nancy.
