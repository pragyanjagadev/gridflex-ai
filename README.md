# GridFlex AI v1

Industrial next-day energy forecasting and scheduling assistant — **decision support only**
(no machine actuation, no market bidding). Implements the *v1.1 Consolidated Scope & Decision Record*.

> ⚠️ Ships with a clearly-labelled **synthetic development dataset** so everything runs today.
> Per DR §7, run Phase 0 on the real ETA + SMARD files before freezing `schemas.py` (marked PROVISIONAL).

See **[docs/REVIEW.md](docs/REVIEW.md)** for the engineering review of the scope document and proposed decisions D-12…D-20.

## Quick start
```bash
make install      # uv venv (Python 3.12) + deps
make test         # 37 tests: leakage, DST, MILP, validator, price mode, agent, API
make profile      # Phase 0 profiling report -> data/reports/
make backtest     # rolling-origin demand backtest vs naive baselines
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
  data/                synthetic | eta | smard loaders, quality, Phase 0 profiler, Parquet+DuckDB store
  forecasting/
    features.py        origin-anchored features; truncate-then-compute => no post-origin leakage
    demand.py          persistence, seasonal-naive, HistGradientBoosting direct model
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

## Plugging in real data (Phase 0)
1. Download the ETA main-board dataset (TU Darmstadt, CC BY 4.0) and edit `DEFAULT_COLUMNS` in `data/eta.py`.
2. `python scripts/phase0_profile.py --eta eta.csv --eta-tz <tz> --fetch-smard` (or `--smard smard.csv`).
3. Resolve every open question in `data/reports/profiling_report.md`.
4. Re-run with `--write-clean`; the service picks up the real data automatically.
5. Review/freeze `schemas.py`, record decisions in the DR change log.

All savings are **scenario-estimated** against the defined baseline, not realised customer savings.
