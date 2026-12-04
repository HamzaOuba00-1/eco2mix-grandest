# ⚡ WattCast

![CI](https://github.com/HamzaOuba00-1/eco2mix-grandest/actions/workflows/ci.yml/badge.svg)

Hourly electricity consumption forecasting for the Grand Est region (France), built on RTE
eCO2mix open data: ingestion, storage, gradient-boosting model, HTTP API and dashboard.

> **Work in progress.** This README is a stopgap while the project is being reworked; a full
> version (live app, architecture diagram, screenshots) comes later. Every figure below comes
> from a dated run.

## Results

WattCast issues one **day-ahead forecast** per day: at 12:00 (Paris time) on day D-1 it
forecasts every hour of day D, using only data known at that time (up to the hour starting
at 10:00, to allow for publication delay). Horizons therefore range from 14 to 38 hours.

Rolling-origin backtest, run on 2026-12-04 with `wattcast evaluate` (code of commit
`83063ec`; full report in [`reports/backtest-2026-12-04.md`](reports/backtest-2026-12-04.md)).
The model is retrained every 7 days, as planned in production: 105 training runs, each on all
data up to two days before its first forecast. Test period: 2024-12-01 → 2026-12-04
(17,599 hours, two full winters).

| Forecast | MAE (MW) | RMSE (MW) | MAPE |
|---|---|---|---|
| **WattCast (gradient boosting, 21 features)** | **177** | **238** | **3.61 %** |
| Mean of the two persistences below | 310 | 405 | 6.48 % |
| Persistence, same hour 7 days before | 339 | 465 | 6.82 % |
| Climatology (month × weekday × hour) | 376 | 485 | 8.04 % |
| Persistence, same hour 2 days before | 432 | 552 | 9.25 % |

- MAE 95 % interval (bootstrap over days): 169–185 MW.
- Winter MAE 237 MW, summer 132 MW: the model has no weather data yet.
- Hours with the 5 % highest load: MAE 240 MW. Daily peak level: MAE 190 MW; peak timing
  off by 2.6 h on average.

The baselines are the ones available at day-ahead issue time: "same hour yesterday" is
unknown at noon for the afternoon and evening of D. They are weaker than the
24-hour-ahead persistence used in earlier versions of this README, so the skill
percentages of the two setups are not comparable.

## Known limitations

- No weather data yet: the winter error is almost twice the summer error.
- No automatic retraining in production yet.
- The RTE forecast is not published per region in the open data, so there is no official
  benchmark for Grand Est.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```powershell
uv sync --all-extras
uv run wattcast ingest history    # one-off backfill, 2013 to end of month M-1 (~2 min)
uv run wattcast ingest realtime   # latest months, safe to rerun at any time
uv run wattcast ingest weather    # Open-Meteo weather, 2013 to now (~3 min the first time)
uv run wattcast train             # score on the held-out period, save models/model.joblib
uv run wattcast evaluate --weather forecast   # rolling-origin backtest, weekly retraining
uv run uvicorn wattcast.api:app   # API on http://localhost:8000/docs
```

Local stack with Docker Compose (API, dashboard, Prefect server, hourly ingestion), after the
commands above: `docker compose up -d`, then http://localhost:8501 (dashboard) and
http://localhost:4200 (Prefect).

## API

| Endpoint | Purpose |
|---|---|
| `GET /forecast?day=YYYY-MM-DD` | Day-ahead forecast of a local day (default: the latest issued), with actuals once known |
| `GET /history?hours=168` | Most recent observed hours |
| `GET /health` | 200 when the model is loaded and data is fresh (≤ 6 h), 503 otherwise |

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
