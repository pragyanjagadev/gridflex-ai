"""Read access to the clean layer (SQLite)."""
from __future__ import annotations

import hashlib

import pandas as pd

from gridflex.db import Database, from_db_ts
from gridflex.schemas import Provenance


class DataNotLoadedError(RuntimeError):
    pass


class Repository:
    def __init__(self, db: Database):
        self.db = db

    def load_series(self, tenant_id: str, factory_id: str) -> pd.Series:
        df = self.db.query("SELECT ts_utc, load_kw FROM load_observations WHERE tenant_id=? AND factory_id=? "
                           "ORDER BY ts_utc", (tenant_id, factory_id))
        if df.empty:
            raise DataNotLoadedError(f"no load observations for {tenant_id}/{factory_id}; run `make data`")
        return pd.Series(df["load_kw"].astype(float).to_numpy(), index=pd.DatetimeIndex(from_db_ts(df["ts_utc"]), name="ts_utc"),
                         name="load_kw")

    def price_series(self, bidding_zone: str = "DE-LU", product_kind: str = "hourly_auction") -> pd.Series:
        df = self.db.query("SELECT ts_utc, price_eur_mwh FROM price_observations WHERE bidding_zone=? AND product_kind=? "
                           "ORDER BY ts_utc", (bidding_zone, product_kind))
        if df.empty:
            raise DataNotLoadedError(f"no {product_kind} prices for {bidding_zone}; run `make data`")
        return pd.Series(df["price_eur_mwh"].to_numpy(), index=pd.DatetimeIndex(from_db_ts(df["ts_utc"]), name="ts_utc"),
                         name="price_eur_mwh")

    def _provenance(self, table: str, where: str, params: tuple) -> Provenance:
        f = self.db.query(f"SELECT s.* FROM source_files s WHERE s.file_id IN (SELECT DISTINCT file_id FROM {table} {where})", params)
        if f.empty:
            raise DataNotLoadedError(f"no source registered for {table}")
        kind = "synthetic" if (f["source"] == "synthetic").any() else "real"
        return Provenance(source="; ".join(f["name"]), dataset_kind=kind, data_hash=hashlib.sha256(
            "".join(sorted(f["md5"])).encode()).hexdigest()[:16], license=f["license"].iloc[0],
            notes="; ".join(a for a in f["attribution"].dropna()))

    def load_provenance(self, tenant_id: str, factory_id: str) -> Provenance:
        return self._provenance("load_observations", "WHERE tenant_id=? AND factory_id=?", (tenant_id, factory_id))

    def price_provenance(self, bidding_zone: str = "DE-LU") -> Provenance:
        return self._provenance("price_observations", "WHERE bidding_zone=?", (bidding_zone,))
