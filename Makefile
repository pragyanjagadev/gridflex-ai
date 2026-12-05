PY=.venv/bin/python
.PHONY: install test profile backtest api ui
install:
	uv venv -p 3.12 .venv && uv pip install -p $(PY) -e ".[ui,agent,dev]"
test:
	$(PY) -m pytest -q
profile:
	$(PY) scripts/phase0_profile.py --synthetic --write-clean
backtest:
	$(PY) scripts/backtest_demand.py
api:
	$(PY) -m uvicorn gridflex.api.main:app --app-dir src --reload --port 8000
ui:
	.venv/bin/streamlit run src/gridflex/ui/app.py
