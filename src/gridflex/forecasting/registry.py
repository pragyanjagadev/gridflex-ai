"""Model registry: train on *_train, evaluate on *_test, persist artefacts/metrics/predictions."""
from __future__ import annotations

import pickle
import uuid

import numpy as np
import pandas as pd

from gridflex.db import Database, to_db_ts
from gridflex.forecasting.datasets import PRICE_FEATURE_VERSION, read_partition
from gridflex.forecasting.demand import MODELS as DEMAND_MODELS
from gridflex.forecasting.features import FEATURE_VERSION
from gridflex.forecasting.price import PRICE_MODELS

ACTIVE_KIND = "gbm"  # fixed by design; choosing the active model by test score would leak selection


def _metrics(err: pd.Series) -> tuple[float, float, int]:
    e = err.dropna()
    return float(e.abs().mean()), float(np.sqrt((e ** 2).mean())), int(len(e))


def _evaluate(db: Database, model_id: str, split_id: str, part: str, df: pd.DataFrame, yhat: np.ndarray) -> dict:
    err = pd.Series(yhat - df["y"].to_numpy(), index=df.index)
    local_hour = df["target_utc"].dt.tz_convert("Europe/Berlin").dt.hour.to_numpy()
    rows = [("overall", "all", *_metrics(err))]
    rows += [("lead_hours", f"{k:g}", *_metrics(g)) for k, g in err.groupby(df["lead_hours"].to_numpy())]
    rows += [("local_hour", str(int(k)), *_metrics(g)) for k, g in err.groupby(local_hour)]
    db.insert_df("evaluations", pd.DataFrame(
        [{"model_id": model_id, "split_id": split_id, "partition": part, "grouping": g, "group_key": k,
          "mae": mae, "rmse": rmse, "n": n} for g, k, mae, rmse, n in rows]), replace=True)
    return {"mae": rows[0][2], "rmse": rows[0][3], "n": rows[0][4]}


def train_and_evaluate(db: Database, target: str, split_id: str, fingerprint: str | None = None,
                       params: dict[str, dict] | None = None) -> dict:
    """`params` maps model kind -> hyper-parameters chosen on the validation fold (tuning.py), never on test."""
    models = DEMAND_MODELS if target == "demand" else PRICE_MODELS
    fver = FEATURE_VERSION if target == "demand" else PRICE_FEATURE_VERSION
    train = read_partition(db, target, "train", split_id)
    test = read_partition(db, target, "test", split_id)
    if train.empty or test.empty:
        raise ValueError(f"empty partitions for {split_id}; build datasets first")
    with db.connect() as con:
        con.execute(f"DELETE FROM {target}_predictions WHERE split_id=? AND mode='holdout'", (split_id,))
        con.execute("DELETE FROM evaluations WHERE split_id=?", (split_id,))
        con.execute("DELETE FROM models WHERE split_id=?", (split_id,))
    report = {"split_id": split_id, "train_rows": len(train), "test_rows": len(test), "models": {},
              "params": params or {}}
    for kind, cls in models.items():
        p = (params or {}).get(kind)
        model = (cls(params=p) if p else cls()).fit(train)
        model_id = f"{target}-{kind}-{uuid.uuid4().hex[:8]}"
        db.insert_df("models", pd.DataFrame([{
            "model_id": model_id, "target": target, "kind": kind, "model_version": model.version,
            "feature_version": fver, "split_id": split_id, "train_rows": int(train["y"].notna().sum()),
            "data_fingerprint": fingerprint, "is_active": int(kind == ACTIVE_KIND), "artefact": pickle.dumps(model)}]))
        m_train = _evaluate(db, model_id, split_id, "train", train, model.predict(train))
        yhat = model.predict(test)
        m_test = _evaluate(db, model_id, split_id, "test", test, yhat)
        run_id = f"holdout-{model_id}"
        db.insert_df(f"{target}_predictions", pd.DataFrame({
            "run_id": run_id, "mode": "holdout", "tenant_id": test["tenant_id"], "factory_id": test["factory_id"],
            "model_id": model_id, "model_version": model.version, "feature_version": fver, "split_id": split_id,
            "delivery_date": test["delivery_date"], "origin_utc": [to_db_ts(t) for t in test["origin_utc"]],
            "target_utc": [to_db_ts(t) for t in test["target_utc"]],
            "target_local": test["target_utc"].dt.tz_convert("Europe/Berlin").map(lambda t: t.isoformat()),
            "lead_hours": test["lead_hours"], "yhat": yhat, "y_actual": test["y"]}).reset_index(drop=True))
        report["models"][kind] = {"model_id": model_id, "version": model.version, "train": m_train, "test": m_test}
    ref = next((v["test"]["mae"] for k, v in report["models"].items() if k in ("seasonal_naive", "naive")), None)
    if ref:
        for v in report["models"].values():
            v["test"]["skill_vs_naive"] = 1 - v["test"]["mae"] / ref
    return report


def load_active_model(db: Database, target: str, factory_id: str):
    row = db.query("SELECT m.model_id, m.model_version, m.split_id, m.artefact, s.test_first_delivery, s.test_last_delivery "
                   "FROM models m JOIN split_definitions s ON s.split_id = m.split_id "
                   "WHERE m.target=? AND m.is_active=1 AND s.factory_id=? ORDER BY m.trained_at_utc DESC LIMIT 1",
                   (target, factory_id))
    if row.empty:
        return None
    r = row.iloc[0]
    # artefacts are written only by this registry from this database; never load untrusted BLOBs
    return {"model": pickle.loads(r["artefact"]), "model_id": r["model_id"], "version": r["model_version"],
            "split_id": r["split_id"], "test_first": r["test_first_delivery"], "test_last": r["test_last_delivery"]}
