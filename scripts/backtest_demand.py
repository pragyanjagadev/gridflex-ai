"""Rolling-origin demand backtest with naive baselines (DR §4.3)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridflex.forecasting.backtest import rolling_origin_backtest  # noqa: E402
from gridflex.services import GridFlexService  # noqa: E402

svc = GridFlexService()
days = svc.available_delivery_dates()
res = rolling_origin_backtest(svc.load, days, initial_train_days=120, retrain_every=14,
                              origin_local=svc.scenario.forecast.origin_local_time)
preds = res.pop("predictions")
out = svc.settings.data_dir / "reports"
out.mkdir(parents=True, exist_ok=True)
preds.to_parquet(out / "demand_backtest_predictions.parquet")
(out / "demand_backtest.json").write_text(json.dumps(res, indent=2))
print(f"Test days: {res['test_days']}  (data: {svc.load_prov.dataset_kind})")
print(f"{'model':<16}{'MAE kW':>10}{'RMSE kW':>10}{'nMAE %':>9}{'skill':>8}")
for name, m in res["models"].items():
    print(f"{name:<16}{m['mae']:>10.2f}{m['rmse']:>10.2f}{m['nmae_pct']:>9.1f}{m.get('skill_vs_seasonal_naive', 0):>8.2f}")
gbm = res["models"].get("gbm", {})
if gbm:
    leads = sorted(gbm["by_lead"])
    print(f"GBM MAE by lead: {leads[0]:.0f}h={gbm['by_lead'][leads[0]]:.2f}  {leads[-1]:.0f}h={gbm['by_lead'][leads[-1]]:.2f}")
