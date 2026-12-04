# ⚡ WattCast

![CI](https://github.com/HamzaOuba00-1/eco2mix-grandest/actions/workflows/ci.yml/badge.svg)

Hourly electricity consumption forecasting for the Grand Est region (France), built on RTE
eCO2mix open data: ingestion, storage, gradient-boosting model, HTTP API and dashboard.

> **Work in progress.** This README is a stopgap while the project is being reworked; a full
> version (live app, architecture diagram, screenshots) comes later. Every figure below comes
> from a dated run.

## Results

Measured on 2026-12-04 with `wattcast train`. Training: 2013-01-01 → 2025-07-31 (110,269 h).
Test: 2025-08-01 → 2026-12-04 07:00 UTC (11,766 h never seen in training).

| Model | MAE (MW) | RMSE (MW) | MAPE |
|---|---|---|---|
| Persistence, same hour yesterday | 276 | 384 | 5.91 % |
| Persistence, same hour last week | 321 | 446 | 6.48 % |
| Climatology (month × weekday × hour) | 366 | 471 | 7.82 % |
| Mean of the two persistences | 240 | 322 | 4.97 % |
| **Gradient boosting (22 features)** | **161** | **214** | **3.34 %** |

The model cuts the MAE of the best baseline by 33 %.

**What "24 hours ahead" means here.** Each hour T is forecast from consumption known up to
T − 24 h. This is a rolling 24-hour-ahead forecast, not a day-ahead forecast issued once the
day before: issued at noon for the whole next day, inputs are at least 36 h old, and an audit
run on 2026-12-01 measured a MAE of 203 MW (4.12 %) in that setting. The evaluation will move
to the day-ahead setting.

## Known limitations

- No weather data yet: the error is about twice as high in winter (MAE 220 MW in January
  against 102 MW in August, same run).
- A single test split, no rolling-origin backtest, no automatic retraining yet.
- The RTE forecast is not published per region in the open data, so there is no official
  benchmark for Grand Est.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```powershell
uv sync --all-extras
uv run wattcast ingest history    # one-off backfill, 2013 to end of month M-1 (~2 min)
uv run wattcast ingest realtime   # latest months, safe to rerun at any time
uv run wattcast train             # evaluate on the held-out period, save models/model.joblib
uv run uvicorn wattcast.api:app   # API on http://localhost:8000/docs
```

Local stack with Docker Compose (API, dashboard, Prefect server, hourly ingestion), after the
commands above: `docker compose up -d`, then http://localhost:8501 (dashboard) and
http://localhost:4200 (Prefect).

## API

| Endpoint | Purpose |
|---|---|
| `GET /forecast` | Next 24 hours after the last observation, with `stale` and `data_age_hours` |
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
