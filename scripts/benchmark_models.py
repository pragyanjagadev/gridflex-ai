"""Compare model families for demand on the validation fold (selection) and test (honesty).

Writes data/reports/model_benchmark.{csv,json}. Run after build_data. --no-hw skips Holt-Winters (~30 s).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridflex.analysis.benchmark import run_all  # noqa: E402
from gridflex.config import Settings, load_scenario  # noqa: E402
from gridflex.db import Database  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--no-hw", action="store_true", help="skip Holt-Winters")
args = ap.parse_args()

st, sc = Settings.from_env(), load_scenario()
db = Database(st.db_path)
split = f"demand:{sc.factory_id}:{sc.forecast.split.test_first_delivery}"
s = run_all(db, sc.factory_id, split, st.data_dir / "reports", sc.forecast.split.validation_weeks, not args.no_hw)
print(f"{'model':<34}{'val MAE':>9}{'test MAE':>10}")
res = {(r["fold"], r["model"]): r for r in s["results"]}
for (fold, model), r in res.items():
    if fold == "validation":
        print(f"{model:<34}{r['mae']:>9.3f}{res[('test', model)]['mae']:>10.3f}")
print("selected on validation:", s["selected_on_validation"])
