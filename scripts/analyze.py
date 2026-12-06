"""Exploratory analysis + error diagnostics -> data/reports/eda/ (run after build_data / backtest)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridflex.analysis.eda import run_all  # noqa: E402
from gridflex.config import Settings, load_scenario  # noqa: E402
from gridflex.db import Database, to_db_ts  # noqa: E402
import pandas as pd  # noqa: E402

st, sc = Settings.from_env(), load_scenario()
db = Database(st.db_path)
win = tuple(to_db_ts(pd.Timestamp(d, tz="Europe/Berlin").tz_convert("UTC"))
            for d in (str(sc.data.paired_start_local), str(sc.data.paired_end_local)))
split = f"demand:{sc.factory_id}:{sc.forecast.split.test_first_delivery}"
s = run_all(db, sc.factory_id, split, win, st.data_dir / "reports" / "eda")
print(json.dumps(s, indent=2, default=str))
