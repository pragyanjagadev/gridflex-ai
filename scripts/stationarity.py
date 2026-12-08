"""Trend + stationarity diagnostics (ADF, KPSS, STL) -> data/reports/eda/stationarity_* (run after build_data)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from gridflex.analysis.stationarity import run_all  # noqa: E402
from gridflex.config import Settings, load_scenario  # noqa: E402
from gridflex.db import Database, to_db_ts  # noqa: E402

st, sc = Settings.from_env(), load_scenario()
db = Database(st.db_path)
win = tuple(to_db_ts(pd.Timestamp(d, tz="Europe/Berlin").tz_convert("UTC"))
            for d in (str(sc.data.paired_start_local), str(sc.data.paired_end_local)))
s = run_all(db, sc.factory_id, win, st.data_dir / "reports" / "eda")
for t in s["tests"]:
    print(f"{t['series']:<38} ADF {t['adf_stat']:>7} (p={t['adf_p']:<6}) KPSS {t['kpss_stat']:>6} (p={t['kpss_p']:<5}) -> {t['verdict']}")
print("STL:", json.dumps(s["stl_hourly"]))
