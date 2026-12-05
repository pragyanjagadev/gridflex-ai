# Phase 0 Data Profiling Report — GridFlex AI v1

Written report required by DR §7 before schema freeze. Generated figures are reproduced by
`make data` (`data/reports/profiling_report.md`, `quality_report.json`).

## Sources
| Source | File / endpoint | Checksum / retrieval | Licence |
|---|---|---|---|
| ETA LV main board (TUdatalib `tudatalib/4840`, Zink 2025) | `PTW_TU_Darmstadt_ETA_LVMDB.csv` — **primary v1** | MD5 `6839f4d2…5106` ✔ | CC BY 4.0 |
| ″ | `PTW_TU_Darmstadt_ETA_LVMDB_v2.csv` (to 2025-11-16) | MD5 `07fbf3eb…659a` ✔ | CC BY 4.0 |
| ″ | `…_production_schedule_v2.csv` (13 machines, 2022-08 → 2026-12) | MD5 `4e278459…62a0` ✔ | CC BY 4.0 |
| SMARD DE-LU day-ahead (filter 4169, hourly) | `smard.de/app/chart_data` | 13,129 h, 0 missing | CC BY 4.0 |

## Findings
| # | Finding | Evidence | Decision |
|---|---|---|---|
| F1 | ETA `Time` is **naive Europe/Berlin wall clock** | 2024-10-27 has 25 rows with repeated 02:00; 2025-03-30 has 23 rows without 02:00 | Localise with `ambiguous='infer'` (file order); store UTC interval start |
| F2 | Load is **net of on-site generation** | 1,023 h negative (min −9.6 kW), concentrated on winter nights (Dec: 300 h) → heat-led CHP | Keep sign; optimiser lets base export stand but forbids battery/flex-induced export (D-21) |
| F3 | Small, spiky load | mean 7.7 kW; weekday 10–16 h ≈ 15 kW; weekend ≈ 4–6 kW; daily peak p50 14 / p99 60 / max 71 kW | Scenario re-sized: cap 85 kW, flex 6 kW×3 h + 4 kW×4 h, battery 30 kWh/15 kW |
| F4 | Gaps | 50 missing timestamps (two 25 h gaps: 2024-08-31, 2025-02-27) + 81 null values = 1.48 % | Explicit gap rows with `quality_flag`; gate threshold 2 %; ex-post evaluation withheld on gap days |
| F5 | v1 vs v2 consistency | identical values on all 8,651 overlapping hours after localisation | v1 is primary per DR; v2 extension kept raw only |
| F6 | v2 crosses 1 Oct 2025 15-min MTU | SMARD hourly after that date is an average of 15-min prices | `product_kind='hourly_avg_of_15min_mtu'`, excluded from paired experiment |
| F7 | Prices | 878 negative hours; min −250.32, max 936.28 EUR/MWh | Confirms binary battery exclusivity is required |
| F8 | Production schedule extends to 2026 | Looks like a recurring plan, not as-run telemetry; no DST handling (24 rows on DST days) | **Not a feature** until plan vintages are verified (same rule as weather, DR §3.3). Strong v1.1 candidate |
| F9 | Weather | observed station values | Stored with `forecast_eligible=0` (CHECK constraint) |

## Open questions (do not block v1; must be asked of the dataset author)
- Is each value mean power over the hour or an instantaneous sample? (energy = P·Δt assumes mean)
- Does `Time` label interval start or end? (assumed start; a one-hour shift would move the weekday ramp from 08:00 to 07:00)
- Is the production schedule the plan known in advance or revised afterwards?
- Cause of the two 25-hour gaps.

## Forecasting split (D-23)
Train delivery days 2024-06-01 → 2025-02-27 (272 d, 6,529 rows); test 2025-03-01 → 2025-05-25 (86 d, 2,063 rows).
Last training label ends 2025-02-27 23:00 UTC ≤ first test origin 2025-02-28 09:00 UTC. Caveat: one year of data,
so the test season (spring) is not represented in training — expect optimistic-to-realistic, not conservative, error.

| Target | Model | Train MAE | Test MAE | Test RMSE | Skill vs naive |
|---|---|---|---|---|---|
| Demand (kW) | persistence | 8.32 | 6.92 | 10.16 | −0.49 |
| | seasonal naive (weekly) | 4.82 | 4.65 | 7.34 | 0.00 |
| | **HGB direct (active)** | 1.73 | **3.93** | 6.07 | **+0.15** |
| Price (EUR/MWh) | naive (last published day) | 32.37 | 24.81 | 37.84 | 0.00 |
| | **HGB history+calendar (active)** | 11.86 | **21.18** | 30.05 | **+0.15** |

Rolling-origin backtest (238 days, expanding window): GBM 4.18 kW vs seasonal-naive 4.76 kW (skill 0.12) — consistent with the holdout.
The train/test MAE gap (1.73 → 3.93) shows overfitting; regularisation/feature pruning is a Week 3 task.
