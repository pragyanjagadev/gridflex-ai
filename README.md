# GridFlex AI v1

Industrial next-day energy forecasting and scheduling assistant — **decision support only**
(no machine actuation, no market bidding). Implements the *v1.1 Consolidated Scope & Decision Record*.

Runs on **real data**: ETA Research Factory LV main-board load (TU Darmstadt, TUdatalib `tudatalib/4840`, CC BY 4.0)
and SMARD DE-LU day-ahead prices (Bundesnetzagentur | SMARD.de, CC BY 4.0), stored in one SQLite database.

- [docs/REVIEW.md](docs/REVIEW.md) — engineering review of the scope + decisions D-12…D-24
- [docs/DATA_PROFILE.md](docs/DATA_PROFILE.md) — Phase 0 profiling report on the real files

## Quick start
```bash
make install      # uv venv (Python 3.12) + deps
make data         # download (MD5-verified) -> ingest -> profile -> train/test tables -> train models (~15 s)
make test         # 52 tests: leakage triggers, splits, DST, MILP, validator, price mode, agent, API
make backtest     # rolling-origin demand backtest (complements the fixed holdout)
make api          # FastAPI on :8000  (header X-API-Key: dev-key-eta)
make ui           # Streamlit UI
```
Optional LLM: `ollama pull llama3.1` then `export GRIDFLEX_LLM_MODEL=llama3.1`. Without it the
deterministic templated explainer is used (D-20).

## Architecture (modular monolith)
```
src/gridflex/
  config.py            scenario config (all assets = scenario assumptions)
  timeutils.py         UTC interval-start; 23/24/25-hour delivery days (D-12)
  schemas.py           Pydantic contracts (PROVISIONAL until Phase 0)
  db.py                SQLite schema: raw -> clean -> train/test/predictions -> models/evaluations -> runs
  pipeline.py          download -> ingest -> profile/gate -> datasets -> train/evaluate
  data/                eta | smard loaders, ingest, repository, quality, Phase 0 profiler
  forecasting/
    features.py        origin-anchored features; truncate-then-compute => no post-origin leakage
    demand.py          persistence, seasonal-naive, HistGradientBoosting direct model
    datasets.py        chronological split + materialised demand/price train & test tables
    registry.py        fit on *_train, score on *_test, store artefacts/metrics/holdout predictions
    backtest.py        rolling-origin evaluation: MAE/RMSE overall, by lead, by hour, skill score
    price.py           pre-publication price benchmark (history + calendar only)
    price_mode.py      forecast | actual | unavailable; live vs backtest availability (D-15)
  optimisation/
    milp.py            OR-Tools MILP: contiguous/interruptible loads, battery with binary exclusivity,
                       SOC, terminal policy, import cap, no-export default, peak penalty, throughput cost
    costing.py         single cost definition (kW·h/1000·EUR/MWh)
    validator.py       independent re-check of every constraint + cost + fair-baseline equivalence
  agent/               constrained LangGraph: route -> one typed tool -> explain -> claim check
  services.py          orchestration; planned vs ex-post evaluation (D-14)
  api/main.py          FastAPI; identity from X-API-Key only
  ui/app.py            Streamlit
  state.py             SQLite run store
```

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/forecast/demand?delivery_date=YYYY-MM-DD[&origin=ISO+tz]` | origin-anchored demand forecast |
| GET | `/v1/prices?delivery_date=…[&decided_at=ISO+tz]` | price series with mode + basis |
| POST | `/v1/optimise?delivery_date=…[&decided_at=…&base_load=forecast\|actual]` | baseline vs optimised + validation |
| GET | `/v1/runs`, `/v1/runs/{id}/ex-post` | run history; re-cost with actual load & prices |
| POST | `/v1/chat` `{"message": "..."}` | constrained analyst |

## SQLite layout (`data/gridflex.sqlite`)
| Layer | Tables |
|---|---|
| Raw (as received) | `source_files` (MD5, licence), `raw_eta_load`, `raw_smard_price`, `raw_production_schedule` |
| Clean | `load_observations` (explicit gap rows + `quality_flag`), `price_observations` (`product_kind`), `weather_observations` (`forecast_eligible=0`), view `aligned_hourly` |
| Forecasting | `split_definitions`, `demand_train`, `demand_test`, `price_train`, `price_test` (leakage triggers), `demand_predictions`, `price_predictions` (`holdout`/`backtest`/`live`) |
| Models | `models` (artefact BLOB, `is_active`), `evaluations` (overall / by lead / by local hour, train vs test) |
| App | `optimisation_runs` |

Example: `sqlite3 data/gridflex.sqlite "select m.kind, e.partition, round(e.mae,2) from evaluations e join models m using(model_id) where grouping='overall'"`

The UI/API only serve **test-window** delivery dates (2025-03-01 → 2025-05-25); training-period dates are rejected as in-sample.

All savings are **scenario-estimated** against the defined baseline, not realised customer savings.
