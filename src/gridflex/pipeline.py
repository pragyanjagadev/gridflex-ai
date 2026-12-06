"""Data pipeline: download -> ingest -> Phase 0 profile/gate -> train/test datasets -> train/evaluate."""
from __future__ import annotations

import json

import pandas as pd

from gridflex.config import ScenarioConfig, Settings
from gridflex.data import ingest
from gridflex.data.profiling import profile
from gridflex.data.repository import Repository
from gridflex.db import Database
from gridflex.forecasting.datasets import build_demand_datasets, build_price_datasets, plan_split
from gridflex.forecasting.registry import train_and_evaluate
from gridflex.forecasting.tuning import tune

SMARD_FILE = "smard_4169_DE-LU_hour.csv"
SCHEDULE_FILE = "PTW_TU_Darmstadt_ETA_LVMDB_production_schedule_v2.csv"


class QualityGateError(RuntimeError):
    pass


def run(st: Settings, sc: ScenarioConfig, offline: bool = False, dataset_kind: str = "real", log=print) -> dict:
    eta_dir, smard_dir = st.raw_dir / "eta", st.raw_dir / "smard"
    if not offline:
        ingest.download_eta(eta_dir)
        if not (smard_dir / SMARD_FILE).exists():
            s = pd.Timestamp(sc.data.paired_start_local, tz="Europe/Berlin").tz_convert("UTC") - pd.Timedelta(days=3)
            ingest.download_smard(smard_dir, s, pd.Timestamp("2025-11-18", tz="Europe/Berlin").tz_convert("UTC"))

    db = Database(st.db_path)
    log("1/5 ingest raw + clean layers")
    out = {"eta": ingest.ingest_eta_load(db, eta_dir / sc.data.eta_file, sc.tenant_id, sc.factory_id,
                                         str(sc.data.paired_start_local), str(sc.data.paired_end_local), dataset_kind),
           "smard": ingest.ingest_smard_prices(db, smard_dir / SMARD_FILE, sc.data.bidding_zone, dataset_kind)}
    if (eta_dir / SCHEDULE_FILE).exists():
        out["schedule_rows"] = ingest.ingest_production_schedule(db, eta_dir / SCHEDULE_FILE)["rows"]
    log(f"    {out}")

    log("2/5 Phase 0 profile + quality gate")
    repo = Repository(db)
    load = repo.load_series(sc.tenant_id, sc.factory_id)
    prices = repo.price_series(sc.data.bidding_zone)
    out["profile"] = profile(load.to_frame(), prices.to_frame(), st.data_dir / "reports")
    if out["profile"]["gate_failures"]:
        raise QualityGateError(out["profile"]["gate_failures"])
    log("    gate PASS")

    log("3/5 chronological train/test datasets")
    sp = sc.forecast.split
    plan = plan_split(sp.first_delivery, sp.test_first_delivery, sp.last_delivery, sc.forecast.origin_local_time)
    log(f"    train {plan.train_days[0]}..{plan.train_days[-1]} ({len(plan.train_days)} d) | test "
        f"{plan.test_days[0]}..{plan.test_days[-1]} ({len(plan.test_days)} d) | label cutoff "
        f"{plan.train_target_end} <= first test origin {plan.test_origin_start}")
    out["demand_datasets"] = build_demand_datasets(db, load, plan, sc.tenant_id, sc.factory_id,
                                                   sc.forecast.origin_local_time, sc.forecast.data_latency_hours)
    out["price_datasets"] = build_price_datasets(db, prices, plan, sc.tenant_id, sc.factory_id,
                                                 sc.forecast.origin_local_time, sc.price.assumed_publication_local_time)
    log(f"    {out['demand_datasets']}\n    {out['price_datasets']}")

    log("4/5 tune GBM on a validation fold inside the training window (test untouched)")
    sp = sc.forecast.split
    dsid, psid = out["demand_datasets"]["split_id"], out["price_datasets"]["split_id"]
    out["tuning"] = {t: tune(db, t, sid, sp.validation_weeks, sc.forecast.origin_local_time)
                     for t, sid in (("demand", dsid), ("price", psid))}
    log("5/5 refit on full *_train with selected params, evaluate once on *_test")
    out["models"] = {
        "demand": train_and_evaluate(db, "demand", dsid, repo.load_provenance(sc.tenant_id, sc.factory_id).data_hash,
                                     params={"gbm": out["tuning"]["demand"]["selected"]}),
        "price": train_and_evaluate(db, "price", psid, repo.price_provenance(sc.data.bidding_zone).data_hash,
                                    params={"gbm": out["tuning"]["price"]["selected"]})}
    (st.data_dir / "reports").mkdir(parents=True, exist_ok=True)
    (st.data_dir / "reports" / "model_report.json").write_text(json.dumps(out["models"], indent=2, default=str))
    (st.data_dir / "reports" / "tuning_report.json").write_text(json.dumps(out["tuning"], indent=2, default=str))
    return out
