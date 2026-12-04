# WattCast day-ahead backtest

Run 2026-12-04T09:42:48+00:00 UTC, revision `b5df25a-dirty`, command `wattcast evaluate --start 2024-12-01 --every 7`.

Test period: 2024-11-30T23:00:00+00:00 to 2026-12-04T07:00:00+00:00 (17,599 hours). Retrained every 7 days (105 training runs). Issue rule: D-1 12:00 Europe/Paris, data known up to the hour starting 10:00.

| Forecast | MAE (MW) | RMSE (MW) | MAPE |
|---|---|---|---|
| **WattCast (gradient boosting)** | 177 | 238 | 3.61 % |
| Persistence, same hour 2 days before | 432 | 552 | 9.25 % |
| Persistence, same hour 7 days before | 339 | 465 | 6.82 % |
| Mean of the two persistences | 310 | 405 | 6.48 % |
| Climatology (month x weekday x hour) | 376 | 485 | 8.04 % |

- MAE 95 % interval (day-block bootstrap): 169 to 185 MW.
- Skill against the best baseline (mean of the two persistences): 42.9 % lower MAE; difference -148 to -117 MW (95 % interval).

| Season | WattCast MAE (MW) | Best baseline MAE (MW) |
|---|---|---|
| winter | 237 | 385 |
| spring | 168 | 312 |
| summer | 132 | 237 |
| autumn | 171 | 307 |

- Top 5 % load hours: MAE 240 MW (best baseline 526 MW).
- Daily peak level: MAE 190 MW (best baseline 326 MW); peak timing: 2.6 h off on average.
- MAE by horizon (hours after the last known hour): (0, 18]: 130 MW, (18, 24]: 164 MW, (24, 30]: 207 MW, (30, 40]: 196 MW.
