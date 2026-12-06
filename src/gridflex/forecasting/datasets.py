"""Chronological train/test split definition and materialisation into SQLite (D-23).

Split rule (no shuffling, DR §4.3):
* test origins start at the forecast origin for `test_first_delivery`;
* the last training delivery day is the latest day whose target intervals END no later than
  that first test origin, so no training label is unobserved at test time (automatic embargo);
* the boundary is stored in split_definitions and enforced by INSERT triggers on every table.
Features look back into history (including the training period) - that is allowed; labels never cross.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from gridflex.db import Database, to_db_ts
from gridflex.forecasting.features import FEATURE_COLUMNS, FEATURE_VERSION, build_features
from gridflex.forecasting.price import PRICE_FEATURES, price_features
from gridflex.timeutils import default_origin_for, delivery_day_intervals

PRICE_FEATURE_VERSION = "price-history-calendar-v1"


@dataclass(frozen=True)
class SplitPlan:
    train_days: list[date]
    test_days: list[date]
    train_target_end: pd.Timestamp
    test_origin_start: pd.Timestamp


def plan_split(first_delivery: date, test_first_delivery: date, last_delivery: date,
               origin_local: str = "10:00") -> SplitPlan:
    test_origin = default_origin_for(test_first_delivery, origin_local)
    train_last = test_first_delivery - timedelta(days=1)
    while delivery_day_intervals(train_last)[-1] + pd.Timedelta(hours=1) > test_origin:
        train_last -= timedelta(days=1)
    days = lambda a, b: [a + timedelta(days=i) for i in range((b - a).days + 1)]  # noqa: E731
    train = days(first_delivery, train_last)
    return SplitPlan(train, days(test_first_delivery, last_delivery),
                     delivery_day_intervals(train_last)[-1] + pd.Timedelta(hours=1), test_origin)


def _register_split(db: Database, split_id: str, target: str, tenant_id: str, factory_id: str,
                    feature_version: str, plan: SplitPlan, notes: str) -> None:
    with db.connect() as con:
        for t in (f"{target}_train", f"{target}_test"):
            con.execute(f"DELETE FROM {t} WHERE split_id=?", (split_id,))
        con.execute(f"DELETE FROM {target}_predictions WHERE split_id=?", (split_id,))
        con.execute("DELETE FROM evaluations WHERE split_id=?", (split_id,))
        con.execute("DELETE FROM models WHERE split_id=?", (split_id,))
        con.execute("DELETE FROM tuning_trials WHERE split_id=?", (split_id,))
        con.execute("DELETE FROM split_definitions WHERE split_id=?", (split_id,))
        con.execute("INSERT INTO split_definitions (split_id, target, tenant_id, factory_id, feature_version, "
                    "train_first_delivery, train_last_delivery, test_first_delivery, test_last_delivery, "
                    "train_target_end_utc, test_origin_start_utc, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (split_id, target, tenant_id, factory_id, feature_version, str(plan.train_days[0]),
                     str(plan.train_days[-1]), str(plan.test_days[0]), str(plan.test_days[-1]),
                     to_db_ts(plan.train_target_end), to_db_ts(plan.test_origin_start), notes))


def _rows(X: pd.DataFrame, y: pd.Series, d: date, origin: pd.Timestamp, split_id: str,
          tenant_id: str, factory_id: str, cols: list[str]) -> pd.DataFrame:
    out = X[cols].copy()
    out.insert(0, "target_utc", [to_db_ts(t) for t in X.index])
    out.insert(0, "origin_utc", to_db_ts(origin))
    out.insert(0, "delivery_date", str(d))
    out.insert(0, "factory_id", factory_id)
    out.insert(0, "tenant_id", tenant_id)
    out.insert(0, "split_id", split_id)
    out["y"] = y.reindex(X.index).to_numpy()
    return out.reset_index(drop=True)


def build_demand_datasets(db: Database, load: pd.Series, plan: SplitPlan, tenant_id: str, factory_id: str,
                          origin_local: str = "10:00", latency_hours: float = 0.0,
                          split_id: str | None = None) -> dict:
    split_id = split_id or f"demand:{factory_id}:{plan.test_days[0]}"
    _register_split(db, split_id, "demand", tenant_id, factory_id, FEATURE_VERSION, plan,
                    f"origin {origin_local} Europe/Berlin, latency {latency_hours} h")
    counts = {}
    for part, days in (("train", plan.train_days), ("test", plan.test_days)):
        frames = []
        for d in days:
            origin = default_origin_for(d, origin_local)
            try:
                X = build_features(load, origin, delivery_day_intervals(d), latency_hours)
            except ValueError:
                continue
            frames.append(_rows(X, load, d, origin, split_id, tenant_id, factory_id, FEATURE_COLUMNS))
        counts[part] = db.insert_df(f"demand_{part}", pd.concat(frames)) if frames else 0
    return {"split_id": split_id, **counts}


def build_price_datasets(db: Database, prices: pd.Series, plan: SplitPlan, tenant_id: str, factory_id: str,
                         origin_local: str = "10:00", assumed_publication: str = "12:57",
                         split_id: str | None = None) -> dict:
    split_id = split_id or f"price:{factory_id}:{plan.test_days[0]}"
    _register_split(db, split_id, "price", tenant_id, factory_id, PRICE_FEATURE_VERSION, plan,
                    f"origin {origin_local}, assumed publication {assumed_publication} (D-15)")
    counts = {}
    for part, days in (("train", plan.train_days), ("test", plan.test_days)):
        frames = []
        for d in days:
            origin = default_origin_for(d, origin_local)
            try:
                X = price_features(prices, d, origin, assumed_publication)
            except (ValueError, IndexError, KeyError):
                continue
            frames.append(_rows(X, prices, d, origin, split_id, tenant_id, factory_id, PRICE_FEATURES))
        counts[part] = db.insert_df(f"price_{part}", pd.concat(frames)) if frames else 0
    return {"split_id": split_id, **counts}


def read_partition(db: Database, target: str, part: str, split_id: str) -> pd.DataFrame:
    if target not in ("demand", "price") or part not in ("train", "test"):
        raise ValueError("bad target/partition")
    df = db.query(f"SELECT * FROM {target}_{part} WHERE split_id=? ORDER BY origin_utc, target_utc", (split_id,))
    df["target_utc"] = pd.to_datetime(df["target_utc"], utc=True)
    df["origin_utc"] = pd.to_datetime(df["origin_utc"], utc=True)
    df["lead_hours"] = (df["target_utc"] - df["origin_utc"]) / pd.Timedelta(hours=1)
    return df.set_index("target_utc", drop=False)
