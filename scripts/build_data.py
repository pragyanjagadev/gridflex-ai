"""Build the SQLite database from real ETA + SMARD data.

  python scripts/build_data.py            # downloads missing raw files (checksum-verified)
  python scripts/build_data.py --offline  # use files already in data/raw
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridflex import pipeline  # noqa: E402
from gridflex.config import Settings, load_scenario  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--offline", action="store_true")
a = ap.parse_args()
st = Settings.from_env()
out = pipeline.run(st, load_scenario(st.scenario_path), offline=a.offline)
for tgt, unit in (("demand", "kW"), ("price", "EUR/MWh")):
    print(f"\n{tgt} [{unit}]   {'model':<16}{'train MAE':>10}{'test MAE':>10}{'test RMSE':>10}{'skill':>8}")
    for k, v in out["models"][tgt]["models"].items():
        print(f"{'':<14}{k:<16}{v['train']['mae']:>10.2f}{v['test']['mae']:>10.2f}{v['test']['rmse']:>10.2f}"
              f"{v['test'].get('skill_vs_naive', 0):>8.2f}")
print(f"\nDatabase: {st.db_path}")
