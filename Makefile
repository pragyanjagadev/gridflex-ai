PY=.venv/bin/python
.PHONY: install data data-offline backtest test api ui
install:
	uv venv -p 3.12 .venv && uv pip install -p $(PY) -e ".[ui,agent,dev]"
data:          ## download (checksum-verified) -> ingest -> profile -> train/test tables -> train models
	$(PY) scripts/build_data.py
data-offline:
	$(PY) scripts/build_data.py --offline
backanalyze:       ## EDA + error diagnostics -> data/reports/eda/ (run after data + backtest)
	$(PY) scripts/analyze.py
test:      ## rolling-origin backtest (complements the fixed holdout)
	$(PY) scripts/backtest_demand.py
test:
	$(PY) -m pytest -q
api:
	$(PY) -m uvicorn gridflex.api.main:app --app-dir src --reload --port 8000
ui:
	.venv/bin/streamlit run src/gridflex/ui/app.py
