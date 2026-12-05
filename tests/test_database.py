"""SQLite layers, chronological split integrity and leakage triggers (D-22, D-23)."""
import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from gridflex.db import Database


def test_dst_days_in_clean_layer(svc):
    q = svc.db.query("SELECT substr(ts_local,1,10) d, COUNT(*) n FROM load_observations "
                     "WHERE substr(ts_local,1,10) IN ('2024-10-27','2025-03-30') GROUP BY d")
    assert dict(zip(q.d, q.n)) == {"2024-10-27": 25, "2025-03-30": 23}


def test_gaps_are_explicit_rows_with_flags(svc):
    flags = svc.db.query("SELECT quality_flag, COUNT(*) n FROM load_observations GROUP BY quality_flag")
    assert "null_value" in set(flags.quality_flag)
    hours = svc.db.query("SELECT ts_utc FROM load_observations ORDER BY ts_utc")["ts_utc"]
    idx = pd.to_datetime(hours, utc=True)
    assert (idx.diff().dropna() == pd.Timedelta(hours=1)).all()  # continuous hourly grid


def test_weather_never_forecast_eligible(svc):
    assert svc.db.scalar("SELECT COUNT(*) FROM weather_observations WHERE forecast_eligible != 0") == 0


@pytest.mark.parametrize("target", ["demand", "price"])
def test_train_labels_end_before_first_test_origin(svc, target):
    sp = svc.db.query("SELECT * FROM split_definitions WHERE target=?", (target,)).iloc[0]
    max_train = svc.db.scalar(f"SELECT MAX(datetime(target_utc, '+1 hour')) FROM {target}_train")
    min_test_origin = svc.db.scalar(f"SELECT MIN(origin_utc) FROM {target}_test")
    assert max_train <= sp.train_target_end_utc <= sp.test_origin_start_utc <= min_test_origin
    overlap = svc.db.scalar(f"SELECT COUNT(*) FROM {target}_train a JOIN {target}_test b USING(delivery_date)")
    assert overlap == 0


def test_trigger_rejects_leaking_training_row(svc):
    sp = svc.db.query("SELECT * FROM split_definitions WHERE target='demand'").iloc[0]
    with pytest.raises(sqlite3.IntegrityError, match="leakage guard"):
        with svc.db.connect() as c:
            c.execute("INSERT INTO demand_train (split_id, tenant_id, factory_id, delivery_date, origin_utc, target_utc, y) "
                      "VALUES (?, 't', 'f', '2099-01-01', ?, ?, 1.0)",
                      (sp.split_id, sp.test_origin_start_utc, sp.test_origin_start_utc))


def test_trigger_rejects_test_row_before_boundary(svc):
    sp = svc.db.query("SELECT * FROM split_definitions WHERE target='price'").iloc[0]
    with pytest.raises(sqlite3.IntegrityError, match="leakage guard"):
        with svc.db.connect() as c:
            c.execute("INSERT INTO price_test (split_id, tenant_id, factory_id, delivery_date, origin_utc, target_utc) "
                      "VALUES (?, 't', 'f', '2024-06-02', '2024-06-01 08:00:00', '2024-06-01 22:00:00')", (sp.split_id,))


def test_models_registered_and_holdout_predictions_persisted(svc):
    m = svc.db.query("SELECT target, kind, is_active FROM models")
    assert set(m[m.is_active == 1].kind) == {"gbm"} and set(m.target) == {"demand", "price"}
    n_test = svc.db.scalar("SELECT COUNT(*) FROM demand_test")
    n_pred = svc.db.scalar("SELECT COUNT(*) FROM demand_predictions p JOIN models m USING(model_id) "
                           "WHERE p.mode='holdout' AND m.is_active=1")
    assert n_pred == n_test
    assert svc.db.scalar("SELECT COUNT(*) FROM evaluations WHERE partition='test' AND grouping='lead_hours'") > 0


def test_live_forecast_persisted(svc, ctx, test_day):
    before = svc.db.scalar("SELECT COUNT(*) FROM demand_predictions WHERE mode='backtest'")
    f = svc.demand_forecast(ctx, test_day)
    after = svc.db.scalar("SELECT COUNT(*) FROM demand_predictions WHERE mode='backtest'")
    assert after - before == len(f.points)


def test_in_sample_dates_rejected(svc, ctx):
    with pytest.raises(ValueError, match="training period"):
        svc.demand_forecast(ctx, date(2024, 11, 12))


def test_no_synthetic_fallback(tmp_path, scenario):
    from gridflex.config import Settings
    from gridflex.data.repository import DataNotLoadedError
    from gridflex.services import GridFlexService
    with pytest.raises(DataNotLoadedError):
        GridFlexService(Settings(data_dir=tmp_path, raw_dir=tmp_path, db_path=tmp_path / "empty.sqlite"), scenario)


REAL = Path(__file__).resolve().parents[1] / "data" / "raw" / "eta" / "PTW_TU_Darmstadt_ETA_LVMDB.csv"


@pytest.mark.skipif(not REAL.exists(), reason="real ETA file not downloaded (run `make data`)")
def test_real_eta_ingestion_matches_phase0(tmp_path):
    from gridflex.data.ingest import ingest_eta_load, md5
    from gridflex.data.eta import ETA_FILES, PRIMARY_FILE
    assert md5(REAL) == ETA_FILES[PRIMARY_FILE][1]
    db = Database(tmp_path / "real.sqlite")
    r = ingest_eta_load(db, REAL, "demo", "eta", "2024-05-22", "2025-05-27")
    assert r["rows"] == 8860 and r["flag_missing_timestamp"] == 50 and r["flag_null_value"] == 81
    assert db.scalar("SELECT COUNT(*) FROM load_observations WHERE load_kw < 0") == 1023
