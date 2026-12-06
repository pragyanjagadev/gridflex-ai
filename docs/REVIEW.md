# GridFlex AI v1.1 — Senior AI Engineering Review

Reviewed document: *GridFlex AI v1.1 Consolidated Scope & Architecture Decision Record* (1 Dec 2026).

## Verdict

This is a **strong, unusually disciplined scope**. The four v1.1 corrections
(origin-anchored forecasting, battery exclusivity + cycling cost, fair baseline,
Phase 0 profiling) target exactly the mistakes that make energy-optimisation
demos look good while being wrong. Keeping the LLM outside the maths and making the
optimiser deterministic and independently validated is the right call.

The gaps below are mostly **unspecified edge cases that will surface as bugs or
misleading numbers** during Weeks 3–4. Each one should become a decision-record
entry (D-xx) before the related code is frozen.

---

## What is done well (keep)

| Decision | Why it matters |
|---|---|
| Origin-anchored direct forecasting, with lead times 14–37 h | Eliminates the most common time-series leakage (`shift(1)` on target timestamps). The "changing post-origin data cannot change features" test is an excellent, enforceable acceptance test. |
| Binary charge/discharge exclusivity | Correct: with negative DE-LU prices, a relaxed LP will burn energy through round-trip losses. |
| Fair baseline (same flexible energy, same windows, battery idle) | Prevents the classic "optimised looks worse because we added load" or "optimised looks better because baseline was infeasible" error. |
| Independent validator | Recomputing cost and constraints outside the solver catches unit bugs (kW vs MWh) that otherwise go unnoticed. |
| LLM limited to routing + explanation, plus a claim checker | Right trust boundary for a decision-support tool. |
| Modular monolith, no Kafka/K8s | Appropriate for a POC; avoid premature infrastructure. |
| Phase 0 before schema freeze | Correct order — schemas built on assumed timestamp semantics are the #1 cause of rework. |

---

## Critical gaps (resolve before Week 3/4)

### 1. DST days do not have 24 hours
The doc repeatedly says "24 hourly intervals for the delivery day". In
Europe/Berlin the delivery day has **23 hours** on the last Sunday of March and
**25 hours** on the last Sunday of October. The ETA window contains both
(27 Oct 2024, 30 Mar 2025). SMARD and EPEX publish 23/25 prices on those days.

**Recommendation:** define the horizon as "all hourly intervals whose local start
falls on delivery date D", length 23/24/25. Contracts must use `list[...]` with
length validated against the calendar, not fixed 24-element arrays. Store
intervals as UTC start + duration. *(Implemented in `gridflex/timeutils.py`.)*

### 2. Grid export is not defined
With negative prices and a battery, the optimiser will want to discharge into the
grid or let flexible load "absorb" negative-priced energy. The doc defines an
import cap but never says whether **export is allowed**, at what price, or whether
`grid_import >= 0` is a hard constraint.

**Recommendation:** v1 default = no export (`grid_import[t] >= 0`, battery can only
serve on-site load). Make export an explicit, separately priced scenario option.
*(Default implemented: `allow_export: false`.)*

### 3. Plan-time cost vs. realised cost is not separated
The optimiser runs on *forecast* demand and (pre-publication) *forecast* prices.
Savings computed on those inputs are **planned** savings. Week 6 mentions
"realised-price evaluation" but not realised **load**. Forecast error also means
the import cap can be violated ex-post even though the plan was feasible.

**Recommendation:** report three numbers:
1. *Planned* savings (forecast load, price used at plan time),
2. *Ex-post* savings (actual load, actual published price, same schedule held fixed),
3. *Perfect-information* savings (optimised on actuals) → gives the
   **value-of-forecast regret**, which is the metric that actually matters for
   the price forecast — far more than MAE in €/MWh.

Add a configurable **cap headroom** (e.g. import cap − k·σ of forecast error) so the
plan is robust to demand forecast error.

### 4. Infeasibility handling is unspecified
If forecast base load alone exceeds the import cap in any hour, both baseline and
optimised schedules are infeasible. The doc says "an infeasible baseline cannot be
used", but not what the system returns.

**Recommendation:** pre-check `base_load[t] > cap` and return a typed
`INFEASIBLE_BASE_LOAD_EXCEEDS_CAP` status listing the hours, rather than a solver
failure. Optionally a soft-cap mode with a high penalty slack, clearly labelled.

### 5. Historical publication timestamps don't exist for backtests
§4.2 correctly forbids a hardcoded 12:00 rule and requires *verified* availability
timestamps. But SMARD's historical series do **not** carry per-day publication
timestamps. You cannot verify historical availability.

**Recommendation:** split the rule into (a) **live mode**: availability = data
retrieved and passed completeness checks; (b) **backtest mode**: a configurable,
documented *assumed* publication time (e.g. 12:57 Europe/Berlin, conservative vs
the ~12:42–12:45 typical EPEX publication), recorded as an assumption in every
result. *(Implemented: `price_mode.py`.)*

### 6. Flexible-load model is under-specified
"Power, window, duration/energy, deadline" leaves open: is the load
**interruptible** or a **contiguous block**? Fixed power or modulating? Minimum
run time? These change the MILP structure entirely.

**Recommendation:** v1 = non-interruptible contiguous block at fixed power, modelled
with start binaries (`sum(start)=1`). At 24 intervals this is trivially solvable.
Add an `interruptible: true` option for loads like water heating.
*(Both implemented.)*

### 7. Terminal SOC default
"Explicit terminal SOC policy" — good — but pick a default. If SOC_end can fall
below SOC_init, the optimiser sells stored energy "for free" and inflates savings.

**Recommendation:** default `SOC_end >= SOC_init`, baseline idle battery holds
SOC_init → equivalent boundary conditions. *(Implemented.)*

### 8. Peak penalty in a 24-hour horizon is myopic
German network charges use the billing-period (often annual) peak. A day-ahead
optimiser that penalises the day's peak will mis-value peaks that are already below
the billing peak to date.

**Recommendation:** penalise `max(0, peak_today − billing_peak_to_date)`; pass
`billing_peak_to_date_kw` as a scenario input (default 0 = penalise the daily peak,
documented as a simplification). *(Implemented.)*

---

## Important but non-blocking

9. **Data latency at origin.** Forecast origin 10:00 assumes the 09:00–10:00
   meter reading is available at 10:00. Real metering often lags 15 min–24 h. Add
   `data_latency_hours` to the feature builder. *(Implemented.)*
10. **Interval convention.** State that timestamps are *interval-start* and values
    are *mean power over the interval* (Phase 0 must confirm for ETA). Energy =
    P·Δt only holds for mean power.
11. **Point forecasts into a deterministic MILP.** Fine for v1, but report a price
    sensitivity (e.g. ±σ scenarios) so the analyst sees how fragile the schedule is.
12. **Metrics.** Add skill score vs seasonal-naive (`1 − MAE_model/MAE_naive`) and
    nMAE (% of mean load). Absolute kW MAE is hard to interpret across sites.
13. **Claim checker spec.** Make it concrete: every number in the LLM explanation
    must match a value from tool output within tolerance; unmatched numbers → reject
    and fall back to a templated explanation. *(Implemented.)*
14. **Identity.** For a POC, map an API key header → `(tenant_id, factory_id)`
    server-side. Never read either from request body or chat text. *(Implemented.)*
15. **LLM must be optional.** The system should be fully functional with a
    deterministic templated explainer when Ollama is not running — this also makes
    tests deterministic. *(Implemented.)*
16. **Solver determinism.** Fix solver backend, thread count, time limit and MIP gap;
    record them in the result for reproducibility.
17. **Data versioning.** Record a content hash of input Parquet files with every
    forecast/optimisation run.

## Scope / timeline risk

Six weeks for one engineer covering ingestion, two forecasters, a MILP, a validator,
LangGraph, FastAPI, Streamlit and an LLM is **tight**. Suggested cut order if
slipping: (1) LangGraph → plain function router (same contracts), (2) LightGBM →
HistGradientBoosting only, (3) Streamlit polish. Do **not** cut the leakage tests,
validator or fair baseline — those are the project's credibility.

## A note on "no implementation changes authorised"

§10 says code should follow Phase 0 evidence. The codebase delivered here is
consistent with that: it is the **Week 1 skeleton with provisional contracts**,
runs end-to-end on a clearly-labelled **synthetic development dataset**, and ships
the Phase 0 profiler and ETA/SMARD loaders so the real data can be dropped in. The
schemas in `schemas.py` are marked `PROVISIONAL` and must be reviewed after the
profiling report.

## Proposed decision-record entries

| ID | Decision |
|---|---|
| D-12 | Delivery day = 23/24/25 local hours; contracts are variable-length. |
| D-13 | No grid export by default; export requires explicit price. |
| D-14 | Report planned, ex-post and perfect-information savings. |
| D-15 | Backtest price availability uses a documented assumed publication time. |
| D-16 | Flexible loads: contiguous fixed-power block default; interruptible optional. |
| D-17 | Default terminal SOC policy: SOC_end ≥ SOC_init. |
| D-18 | Peak penalty applies above `billing_peak_to_date_kw`. |
| D-19 | Infeasible base load vs cap returns a typed status, not a solver error. |
| D-20 | LLM optional; deterministic templated explanations are the fallback. |

---

## Addendum (5 Dec 2026): real data + SQLite — decisions D-21 … D-24

| ID | Previous | Change | Evidence / reason | Impact |
|---|---|---|---|---|
| D-21 | No export (`grid ≥ 0`) | Battery/flex may not push net position below `min(0, base_load)`; net position settled at spot | ETA main board is net of CHP: 1,023 negative hours make `grid ≥ 0` infeasible | MILP, validator, ex-post |
| D-22 | DR §6: data in CSV/Parquet/DuckDB, SQLite for app state | **Single SQLite database** for raw, clean, forecasting datasets, predictions, models and runs; raw source files kept immutable on disk with MD5 | Requested by product owner; data volume ≈ 13k h fits SQLite comfortably; one transactional store simplifies provenance | Parquet/DuckDB dependencies removed |
| D-23 | Rolling-origin only | Fixed chronological split materialised as physically separate `*_train` / `*_test` tables + `*_predictions`; SQLite triggers reject leaking rows; rolling-origin kept as a complementary backtest | Reproducible, auditable model evaluation; UI/API serve only out-of-sample (test-window) dates | New tables, registry, in-sample guard |
| D-24 | Scenario sized for synthetic data | Scenario re-sized to measured ETA load (see DATA_PROFILE.md F3) | Old 260 kW cap and 40 kW loads were meaningless against a 7.7 kW mean | configs/scenario.yaml |

Senior-engineer notes on the SQLite choice:
- **Good fit**: single file, ACID, zero-ops, foreign keys + CHECK + triggers give *enforced* data contracts, which Parquet cannot.
- **Watch**: SQLite is single-writer — fine for this monolith, not for concurrent multi-factory ingestion (v1.3 → Postgres; the schema ports unchanged).
- **Don't duplicate observations into train/test**. The split tables hold *materialised feature rows* (origin, target, features, label) keyed by `split_id`, while observations live once in `load_observations`. That keeps a single source of truth and makes each training set reproducible.
- **Model selection**: the active model is fixed by design (`gbm`), not chosen by test score — picking by test MAE would leak the test set into model selection. Add a validation fold inside train before tuning hyper-parameters.
- **Model artefacts** are pickled into SQLite BLOBs written only by the registry; never load BLOBs from an untrusted database.

## Addendum (6 Dec 2026): EDA, error diagnostics, validation fold, D-25

| ID | Decision | Evidence |
|---|---|---|
| D-25 | GBM hyper-parameters are chosen on a chronological validation fold = last 8 weeks of the training window (2025-01-03 → 2025-02-27), with the same label-end embargo as the outer split. The winner is refit on full train and scored on test once. Trials are kept in `tuning_trials`; `tuning.py` never reads `*_test` (enforced by test). | `forecasting/tuning.py`, `tests/test_tuning.py`, `data/reports/tuning_report.json` |

**Findings** (`make analyze` → `data/reports/eda/`):

* **ACF:** lag 1 = 0.85, but it falls to ≈0.02 at lag 36. The minimum inside the 14–37 h lead band is 0.018 at lag 36, and the band maximum is 0.55 at lag 24. Lag 168 = 0.57. The load at the origin carries almost no signal at the delivery leads. Same-hour daily and weekly lags carry the signal, so the `same_hour_recent_day` and `same_hour_prev_week` features are justified.
* **Hour × weekday:** a working-day profile with a 06:00 ramp and a midday plateau of 11–15 kW. Weekends run at 3–5 kW. The 8 holidays look like Sundays, which justifies `is_holiday`.
* **Temperature** (observed, descriptive only): r ≈ 0.49–0.63. Below 0 °C, net load is mostly negative because the CHP runs. Weather forecasts have high potential value in v2.0, but only with vintage (as-issued) forecasts.
* **Prices:** a midday trough in Apr–Aug (≈10–29 €/MWh at 12:00). The evening peak is highest in Nov–Mar. Negative hours by season: Spring 223, Summer 213, Autumn 76, Winter 22. They are concentrated 10:00–17:00.
* **Errors:**
  * The worst leads are 23–28 h, i.e. local 09:00–14:00 on the delivery day, where the working-day ramp is.
  * By month, GBM test MAE is 4.04 / 3.66 / 4.30 for Mar / Apr / May.
  * May bias is −1.8 kW: the model under-forecasts the spring ramp, because no spring is in training (Jun–Aug 2024 is the only warm period).
* **Tuning outcome:** the selected configuration is shallower and more regularised (7 leaves, min_samples_leaf 80, L2 10).
  * Fit/validation MAE moved from 1.58/4.04 to 2.54/3.92, so overfitting shrank.
  * Test MAE did not improve: 3.98 vs 3.93 for the old defaults (computed post hoc, diagnostic only).
  * The spring gap is distribution shift, not variance; hyper-parameters cannot fix it.
  * Next levers: more history (a second spring), level and trend features (e.g. a 28-day rolling mean), and v2.0 weather.
  * Price GBM: test MAE improved from 21.2 to 20.7 €/MWh.
