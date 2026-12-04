# WattCast day-ahead backtest

Run 2026-12-04T11:01:33+00:00 UTC, revision `631fa34-dirty`, command `wattcast evaluate --start 2024-12-01 --every 7 --weather forecast`.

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
