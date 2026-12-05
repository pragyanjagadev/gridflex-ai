"""Rolling-origin (expanding window) demand backtest over the whole series (DR §4.3).
Complements the fixed train/test holdout; predictions stored in demand_predictions (mode='backtest')."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridflex.config import Settings, load_scenario  # noqa: E402
from gridflex.data.repository import Repository  # noqa: E402
from gridflex.db import Database, to_db_ts  # noqa: E402
from gridflex.forecasting.backtest import rolling_origin_backtest  # noqa: E402
from gridflex.forecasting.features import FEATURE_VERSION  # noqa: E402

st, sc = Settings.from_env(), load_scenario()
db = Database(st.db_path)
load = Repository(db).load_series(sc.tenant_id, sc.factory_id)
sp = sc.forecast.split
days = [sp.first_delivery + __import__("datetime").timedelta(days=i) for i in range((sp.last_delivery - sp.first_delivery).days + 1)]
res = rolling_origin_backtest(load, days, initial_train_days=120, retrain_every=14, origin_local=sc.forecast.origin_local_time)
preds = res.pop("predictions").dropna(subset=["y"])
with db.connect() as c:
    c.execute("DELETE FROM demand_predictions WHERE run_id LIKE 'rolling-%'")
import pandas as pd  # noqa: E402
for name, g in preds.groupby("model"):
    db.insert_df("demand_predictions", pd.DataFrame({
        "run_id": f"rolling-{name}", "mode": "backtest", "tenant_id": sc.tenant_id, "factory_id": sc.factory_id,
        "model_version": name, "feature_version": FEATURE_VERSION, "delivery_date": g["delivery_date"].astype(str),
        "origin_utc": [to_db_ts(t - pd.Timedelta(hours=lh)) for t, lh in zip(g.index, g["lead_hours"])],
        "target_utc": [to_db_ts(t) for t in g.index], "target_local": g.index.tz_convert("Europe/Berlin").map(lambda t: t.isoformat()),
        "lead_hours": g["lead_hours"], "yhat": g["yhat"], "y_actual": g["y"]}).reset_index(drop=True))
(st.data_dir / "reports").mkdir(parents=True, exist_ok=True)
(st.data_dir / "reports" / "demand_rolling_backtest.json").write_text(json.dumps(res, indent=2))
print(f"Rolling-origin test days: {res['test_days']}")
for name, m in res["models"].items():
    print(f"{name:<16} MAE {m['mae']:6.2f}  RMSE {m['rmse']:6.2f}  skill {m.get('skill_vs_seasonal_naive', 0):5.2f}")
