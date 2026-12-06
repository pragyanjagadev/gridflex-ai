"""SQLite database: single source of truth for data, forecasting datasets and app state (D-22).

Layers
------
raw_*            rows exactly as received from source files/APIs (+ source_files registry with md5)
*_observations   cleaned, UTC interval-start, explicit gap rows and quality flags
split_definitions  chronological train/test boundaries per forecasting target
demand_train / demand_test / price_train / price_test
                 materialised origin-anchored feature rows, physically separated by split;
                 SQLite triggers reject rows that would leak across the boundary
demand_predictions / price_predictions
                 every issued forecast (backtest or live) with origin, lead and model version;
                 actuals are attached later for evaluation (DR §4.2: forecasts are preserved)
models, evaluations, optimisation_runs
                 model registry (artefact BLOB + metrics), metric store, optimiser runs

Timestamps are stored as TEXT 'YYYY-MM-DD HH:MM:SS' in UTC (SQLite-native, sortable,
usable with datetime()). Local Europe/Berlin representations are stored alongside where useful.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from gridflex.forecasting.features import FEATURE_COLUMNS
from gridflex.forecasting.price import PRICE_FEATURES

DB_SCHEMA_VERSION = 1
TS_FMT = "%Y-%m-%d %H:%M:%S"


def to_db_ts(ts) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime(TS_FMT)


def from_db_ts(s) -> pd.Timestamp | pd.DatetimeIndex:
    return pd.to_datetime(s, utc=True)


def _feature_cols(cols: list[str]) -> str:
    return ",\n    ".join(f'"{c}" REAL' for c in cols)


def _dataset_ddl(table: str, cols: list[str], partition: str) -> str:
    base = f"""
CREATE TABLE IF NOT EXISTS {table} (
    split_id      TEXT NOT NULL REFERENCES split_definitions(split_id),
    tenant_id     TEXT NOT NULL,
    factory_id    TEXT NOT NULL,
    delivery_date TEXT NOT NULL,
    origin_utc    TEXT NOT NULL,
    target_utc    TEXT NOT NULL,
    {_feature_cols(cols)},
    y             REAL,
    PRIMARY KEY (split_id, factory_id, origin_utc, target_utc)
);
CREATE INDEX IF NOT EXISTS ix_{table}_delivery ON {table}(split_id, delivery_date);
"""
    if partition == "train":
        guard = f"""
CREATE TRIGGER IF NOT EXISTS {table}_no_leak BEFORE INSERT ON {table}
BEGIN
    SELECT RAISE(ABORT, 'leakage guard: training target interval ends after split train_target_end_utc')
    WHERE datetime(NEW.target_utc, '+1 hour') >
          (SELECT train_target_end_utc FROM split_definitions WHERE split_id = NEW.split_id);
    SELECT RAISE(ABORT, 'leakage guard: training row target precedes its origin')
    WHERE NEW.target_utc < NEW.origin_utc;
END;"""
    else:
        guard = f"""
CREATE TRIGGER IF NOT EXISTS {table}_no_leak BEFORE INSERT ON {table}
BEGIN
    SELECT RAISE(ABORT, 'leakage guard: test origin precedes split test_origin_start_utc')
    WHERE NEW.origin_utc <
          (SELECT test_origin_start_utc FROM split_definitions WHERE split_id = NEW.split_id);
END;"""
    return base + guard


def _predictions_ddl(table: str) -> str:
    return f"""
CREATE TABLE IF NOT EXISTS {table} (
    prediction_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         TEXT NOT NULL,
    mode           TEXT NOT NULL CHECK (mode IN ('holdout', 'backtest', 'live')),
    tenant_id      TEXT NOT NULL,
    factory_id     TEXT NOT NULL,
    model_id       TEXT,
    model_version  TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    split_id       TEXT,
    delivery_date  TEXT NOT NULL,
    origin_utc     TEXT NOT NULL,
    target_utc     TEXT NOT NULL,
    target_local   TEXT NOT NULL,
    lead_hours     REAL NOT NULL,
    yhat           REAL NOT NULL,
    y_actual       REAL,
    created_at_utc TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (run_id, target_utc)
);
CREATE INDEX IF NOT EXISTS ix_{table}_lookup ON {table}(factory_id, delivery_date, origin_utc);
"""


SCHEMA = f"""
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

-- ---------- raw layer ----------
CREATE TABLE IF NOT EXISTS source_files (
    file_id        TEXT PRIMARY KEY,
    source         TEXT NOT NULL,
    name           TEXT NOT NULL,
    url            TEXT,
    md5            TEXT,
    size_bytes     INTEGER,
    license        TEXT,
    attribution    TEXT,
    retrieved_at_utc TEXT,
    ingested_at_utc TEXT NOT NULL DEFAULT (datetime('now')),
    notes          TEXT
);

CREATE TABLE IF NOT EXISTS raw_eta_load (
    file_id        TEXT NOT NULL REFERENCES source_files(file_id),
    row_num        INTEGER NOT NULL,
    time_local_naive TEXT NOT NULL,
    load_kw        REAL,
    humidity_percent REAL,
    precipitation_height_mm REAL,
    temperature_air_mean_c REAL,
    wind_speed_m_per_s REAL,
    PRIMARY KEY (file_id, row_num)
);

CREATE TABLE IF NOT EXISTS raw_smard_price (
    file_id        TEXT NOT NULL REFERENCES source_files(file_id),
    ts_utc         TEXT NOT NULL,
    price_eur_mwh  REAL,
    PRIMARY KEY (file_id, ts_utc)
);

CREATE TABLE IF NOT EXISTS raw_production_schedule (
    file_id        TEXT NOT NULL REFERENCES source_files(file_id),
    row_num        INTEGER NOT NULL,
    time_naive     TEXT NOT NULL,
    connected_load_kw REAL,
    machine_states_json TEXT NOT NULL,
    PRIMARY KEY (file_id, row_num)
);

-- ---------- clean layer ----------
CREATE TABLE IF NOT EXISTS load_observations (
    tenant_id      TEXT NOT NULL,
    factory_id     TEXT NOT NULL,
    ts_utc         TEXT NOT NULL,
    ts_local       TEXT NOT NULL,
    load_kw        REAL,              -- NULL = missing; net of on-site generation (can be < 0)
    quality_flag   TEXT NOT NULL CHECK (quality_flag IN ('ok', 'missing_timestamp', 'null_value')),
    file_id        TEXT REFERENCES source_files(file_id),
    PRIMARY KEY (tenant_id, factory_id, ts_utc)
);

CREATE TABLE IF NOT EXISTS weather_observations (
    factory_id     TEXT NOT NULL,
    ts_utc         TEXT NOT NULL,
    humidity_percent REAL,
    precipitation_height_mm REAL,
    temperature_air_mean_c REAL,
    wind_speed_m_per_s REAL,
    forecast_eligible INTEGER NOT NULL DEFAULT 0 CHECK (forecast_eligible = 0),  -- observed, not vintage forecasts (DR §3.3)
    PRIMARY KEY (factory_id, ts_utc)
);

CREATE TABLE IF NOT EXISTS price_observations (
    bidding_zone   TEXT NOT NULL,
    ts_utc         TEXT NOT NULL,
    ts_local       TEXT NOT NULL,
    price_eur_mwh  REAL NOT NULL,
    product_duration_min INTEGER NOT NULL,
    product_kind   TEXT NOT NULL CHECK (product_kind IN ('hourly_auction', 'hourly_avg_of_15min_mtu')),
    file_id        TEXT REFERENCES source_files(file_id),
    PRIMARY KEY (bidding_zone, ts_utc)
);

CREATE VIEW IF NOT EXISTS aligned_hourly AS
SELECT l.tenant_id, l.factory_id, l.ts_utc, l.ts_local, l.load_kw, l.quality_flag,
       p.price_eur_mwh, p.bidding_zone
FROM load_observations l
JOIN price_observations p ON p.ts_utc = l.ts_utc AND p.product_kind = 'hourly_auction';

-- ---------- forecasting datasets ----------
CREATE TABLE IF NOT EXISTS split_definitions (
    split_id       TEXT PRIMARY KEY,
    target         TEXT NOT NULL CHECK (target IN ('demand', 'price')),
    tenant_id      TEXT NOT NULL,
    factory_id     TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    train_first_delivery TEXT NOT NULL,
    train_last_delivery  TEXT NOT NULL,
    test_first_delivery  TEXT NOT NULL,
    test_last_delivery   TEXT NOT NULL,
    train_target_end_utc TEXT NOT NULL,   -- exclusive end of last training target interval
    test_origin_start_utc TEXT NOT NULL,  -- first test forecast origin
    created_at_utc TEXT NOT NULL DEFAULT (datetime('now')),
    notes          TEXT,
    CHECK (train_target_end_utc <= test_origin_start_utc)
);
{_dataset_ddl("demand_train", FEATURE_COLUMNS, "train")}
{_dataset_ddl("demand_test", FEATURE_COLUMNS, "test")}
{_dataset_ddl("price_train", PRICE_FEATURES, "train")}
{_dataset_ddl("price_test", PRICE_FEATURES, "test")}
{_predictions_ddl("demand_predictions")}
{_predictions_ddl("price_predictions")}

CREATE TABLE IF NOT EXISTS models (
    model_id       TEXT PRIMARY KEY,
    target         TEXT NOT NULL CHECK (target IN ('demand', 'price')),
    kind           TEXT NOT NULL,
    model_version  TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    split_id       TEXT NOT NULL REFERENCES split_definitions(split_id),
    trained_at_utc TEXT NOT NULL DEFAULT (datetime('now')),
    train_rows     INTEGER NOT NULL,
    data_fingerprint TEXT,
    is_active      INTEGER NOT NULL DEFAULT 0,
    artefact       BLOB
);

CREATE TABLE IF NOT EXISTS evaluations (
    model_id       TEXT NOT NULL REFERENCES models(model_id),
    split_id       TEXT NOT NULL,
    partition      TEXT NOT NULL CHECK (partition IN ('train', 'test')),
    grouping       TEXT NOT NULL CHECK (grouping IN ('overall', 'lead_hours', 'local_hour')),
    group_key      TEXT NOT NULL,
    mae            REAL, rmse REAL, n INTEGER,
    PRIMARY KEY (model_id, partition, grouping, group_key)
);

-- Hyper-parameter search on a validation fold carved from the END of the training window (D-25).
-- The test partition is never read while these rows are produced.
CREATE TABLE IF NOT EXISTS tuning_trials (
    split_id         TEXT NOT NULL REFERENCES split_definitions(split_id),
    target           TEXT NOT NULL,
    kind             TEXT NOT NULL,
    trial_id         TEXT NOT NULL,
    params_json      TEXT NOT NULL,
    fit_first_delivery TEXT NOT NULL, fit_last_delivery TEXT NOT NULL,
    val_first_delivery TEXT NOT NULL, val_last_delivery TEXT NOT NULL,
    fit_mae          REAL, val_mae REAL, val_rmse REAL, val_n INTEGER,
    selected         INTEGER NOT NULL DEFAULT 0,
    created_at_utc   TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (split_id, kind, trial_id)
);

-- ---------- application state ----------
CREATE TABLE IF NOT EXISTS optimisation_runs (
    run_id TEXT PRIMARY KEY, tenant_id TEXT, factory_id TEXT, scenario_id TEXT,
    delivery_date TEXT, created_at TEXT, status TEXT, valid INTEGER,
    savings_eur REAL, payload TEXT
);
"""


class Database:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.executescript(SCHEMA)
            con.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', ?)", (str(DB_SCHEMA_VERSION),))

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.path)
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA journal_mode = WAL")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def query(self, sql: str, params: tuple | dict = ()) -> pd.DataFrame:
        with self.connect() as con:
            return pd.read_sql_query(sql, con, params=params)

    def scalar(self, sql: str, params: tuple = ()):
        with self.connect() as con:
            row = con.execute(sql, params).fetchone()
        return row[0] if row else None

    def insert_df(self, table: str, df: pd.DataFrame, replace: bool = False) -> int:
        if df.empty:
            return 0
        cols = ", ".join(f'"{c}"' for c in df.columns)
        ph = ", ".join("?" for _ in df.columns)
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        rows = [tuple(None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in r)
                for r in df.itertuples(index=False, name=None)]
        with self.connect() as con:
            con.executemany(f"{verb} INTO {table} ({cols}) VALUES ({ph})", rows)
        return len(rows)
