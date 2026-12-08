PY=.venv/bin/python
.PHONY: install data data-offline backtest analyze stationarity benchmark test api ui
install:
	uv venv -p 3.12 .venv && uv pip install -p $(PY) -e ".[ui,agent,dev]"
data:          ## download (checksum-verified) -> ingest -> profile -> tune -> train/test tables -> train models
	$(PY) scripts/build_data.py
data-offline:
	$(PY) scripts/build_data.py --offline
backtest:      ## rolling-origin backtest (complements the fixed holdout)
	$(PY) scripts/backtest_demand.py
analyze:       ## EDA + error diagnostics -> data/reports/eda/ (run after data + backtest)
	$(PY) scripts/analyze.py
stationarity:  ## ADF/KPSS tests + STL trend -> data/reports/eda/stationarity_*
	$(PY) scripts/stationarity.py
benchmark:     ## ridge / RF / GBM / Holt-Winters vs seasonal naive -> data/reports/model_benchmark.*
	$(PY) scripts/benchmark_models.py
test:
	$(PY) -m pytest -q
api:
	$(PY) -m uvicorn gridflex.api.main:app --app-dir src --reload --port 8000
ui:
	.venv/bin/streamlit run src/gridflex/ui/app.py
