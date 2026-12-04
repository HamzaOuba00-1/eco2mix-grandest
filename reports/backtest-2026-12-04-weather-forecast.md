# WattCast day-ahead backtest

Run 2026-12-04T11:01:33+00:00 UTC, revision `631fa34-dirty`, command `wattcast evaluate --start 2024-12-01 --every 7 --weather forecast`. Intervals added on 2026-12-04T11:12:03+00:00 UTC (revision `b527b72-dirty`) from the saved predictions, without retraining.

Test period: 2024-11-30T23:00:00+00:00 to 2026-12-04T07:00:00+00:00 (17,599 hours). Retrained every 7 days (105 training runs). Issue rule: D-1 12:00 Europe/Paris, data known up to the hour starting 10:00. Weather: Open-Meteo ECMWF IFS forecasts known at issue time (observed ERA5 to train).

| Forecast | MAE (MW) | RMSE (MW) | MAPE |
|---|---|---|---|
| **WattCast (gradient boosting)** | 147 | 198 | 3.03 % |
| Persistence, same hour 2 days before | 432 | 552 | 9.25 % |
| Persistence, same hour 7 days before | 339 | 465 | 6.82 % |
| Mean of the two persistences | 310 | 405 | 6.48 % |
| Climatology (month x weekday x hour) | 376 | 485 | 8.04 % |

- MAE 95 % interval (day-block bootstrap): 142 to 154 MW.
- Skill against the best baseline (mean of the two persistences): 52.5 % lower MAE; difference -178 to -147 MW (95 % interval).

| Season | WattCast MAE (MW) | Best baseline MAE (MW) |
|---|---|---|
| winter | 195 | 385 |
| spring | 135 | 312 |
| summer | 114 | 237 |
| autumn | 146 | 307 |

- Top 5 % load hours: MAE 207 MW (best baseline 526 MW).
- Daily peak level: MAE 158 MW (best baseline 326 MW); peak timing: 2.7 h off on average.
- MAE by horizon (hours after the last known hour): (0, 18]: 114 MW, (18, 24]: 140 MW, (24, 30]: 170 MW, (30, 40]: 158 MW.

## Prediction intervals

Adaptive split conformal intervals, scored from 2025-02-15T23:00:00+00:00 (15,751 hours; earlier forecasts lack 70 days of known errors to calibrate on).

| Nominal | Coverage | Mean width (MW) | Winter | Summer |
|---|---|---|---|---|
| 80 % | 79.2 % | 430 | 82.2 % | 80.0 % |
| 95 % | 94.6 % | 705 | 96.4 % | 95.0 % |

- 80 % coverage by horizon: (0, 18]: 79.9 %, (18, 24]: 79.5 %, (24, 30]: 78.9 %, (30, 40]: 78.7 %.
- 95 % coverage by horizon: (0, 18]: 95.2 %, (18, 24]: 94.8 %, (24, 30]: 94.9 %, (30, 40]: 93.8 %.
