"""Ingestion: source files -> raw tables -> clean observation tables (SQLite)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from gridflex.data import eta, smard
from gridflex.db import Database, to_db_ts

MTU_15MIN_START_UTC = pd.Timestamp("2025-10-01 00:00", tz="Europe/Berlin").tz_convert("UTC")


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def download_eta(raw_dir: Path) -> list[Path]:
    """Download the ETA files from TUdatalib and verify their published MD5 checksums."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = []
    with httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "gridflex-research-client"}) as c:
        for name, (uuid, expected) in eta.ETA_FILES.items():
            p = raw_dir / name
            if not p.exists() or md5(p) != expected:
                p.write_bytes(c.get(eta.BITSTREAM_URL.format(uuid=uuid)).raise_for_status().content)
            if md5(p) != expected:
                raise ValueError(f"checksum mismatch for {name}")
            out.append(p)
    return out


def download_smard(raw_dir: Path, start: pd.Timestamp, end: pd.Timestamp) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=30, headers={"User-Agent": "gridflex-research-client"}) as c:
        df = smard.fetch_smard_prices(start, end, "hour", client=c)
    p = raw_dir / "smard_4169_DE-LU_hour.csv"
    df.to_csv(p)
    (raw_dir / "smard_4169_DE-LU_hour.meta.json").write_text(json.dumps(
        {"retrieved_at_utc": df.attrs.get("retrieved_at_utc"), "filter": smard.FILTER_DAY_AHEAD_PRICE,
         "region": smard.REGION, "resolution": "hour", "source": smard.SMARD_BASE}, indent=2))
    return p


def _register(db: Database, path: Path, source: str, **kw) -> str:
    file_id = f"{source}:{path.name}:{md5(path)[:12]}"
    db.insert_df("source_files", pd.DataFrame([{
        "file_id": file_id, "source": source, "name": path.name, "md5": md5(path),
        "size_bytes": path.stat().st_size, **kw}]), replace=True)
    return file_id


def _clear(db: Database, table: str, where: str = "", params: tuple = ()) -> None:
    with db.connect() as con:
        con.execute(f"DELETE FROM {table} {where}", params)


def ingest_eta_load(db: Database, path: Path, tenant_id: str, factory_id: str,
                    start_local: str | None = None, end_local: str | None = None,
                    dataset_kind: str = "real") -> dict:
    """Raw rows + cleaned hourly observations (explicit rows for missing timestamps)."""
    raw = eta.read_eta_raw(path)
    file_id = _register(db, path, "eta" if dataset_kind == "real" else "synthetic",
                        url=eta.TUDATALIB_ITEM if dataset_kind == "real" else None,
                        license="CC BY 4.0" if dataset_kind == "real" else None,
                        attribution=eta.ETA_ATTRIBUTION if dataset_kind == "real" else "SYNTHETIC test data",
                        notes=f"dataset_kind={dataset_kind}")
    _clear(db, "raw_eta_load", "WHERE file_id = ?", (file_id,))
    db.insert_df("raw_eta_load", raw.assign(file_id=file_id))

    ts = eta.localise(raw["time_local_naive"])
    df = pd.DataFrame({"load_kw": raw["load_kw"].to_numpy(),
                       "humidity_percent": raw["humidity_percent"].to_numpy(),
                       "precipitation_height_mm": raw["precipitation_height_mm"].to_numpy(),
                       "temperature_air_mean_c": raw["temperature_air_mean_c"].to_numpy(),
                       "wind_speed_m_per_s": raw["wind_speed_m_per_s"].to_numpy()},
                      index=pd.DatetimeIndex(ts, name="ts_utc"))
    if df.index.duplicated().any():
        raise ValueError("duplicate UTC timestamps after localisation")
    if start_local:
        df = df[df.index >= pd.Timestamp(start_local, tz="Europe/Berlin").tz_convert("UTC")]
    if end_local:
        df = df[df.index < pd.Timestamp(end_local, tz="Europe/Berlin").tz_convert("UTC")]
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", name="ts_utc")
    df = df.reindex(full)
    present = full.isin(pd.DatetimeIndex(ts))
    flag = np.where(~present, "missing_timestamp", np.where(df["load_kw"].isna(), "null_value", "ok"))

    _clear(db, "load_observations", "WHERE tenant_id=? AND factory_id=?", (tenant_id, factory_id))
    obs = pd.DataFrame({
        "tenant_id": tenant_id, "factory_id": factory_id,
        "ts_utc": [to_db_ts(t) for t in full], "ts_local": full.tz_convert("Europe/Berlin").map(lambda t: t.isoformat()),
        "load_kw": df["load_kw"].to_numpy(), "quality_flag": flag, "file_id": file_id})
    db.insert_df("load_observations", obs)
    _clear(db, "weather_observations", "WHERE factory_id=?", (factory_id,))
    w = df.drop(columns="load_kw").assign(factory_id=factory_id, ts_utc=obs["ts_utc"].to_numpy())
    db.insert_df("weather_observations", w.reset_index(drop=True))
    counts = pd.Series(flag).value_counts().to_dict()
    return {"file_id": file_id, "rows": len(obs), **{f"flag_{k}": int(v) for k, v in counts.items()}}


def ingest_smard_prices(db: Database, path: Path, bidding_zone: str = "DE-LU", dataset_kind: str = "real") -> dict:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    meta_path = path.parent / (path.stem + ".meta.json")
    retrieved = json.loads(meta_path.read_text()).get("retrieved_at_utc") if meta_path.exists() else None
    file_id = _register(db, path, "smard" if dataset_kind == "real" else "synthetic", url=smard.SMARD_BASE,
                        license="CC BY 4.0" if dataset_kind == "real" else None,
                        attribution=smard.ATTRIBUTION if dataset_kind == "real" else "SYNTHETIC test data",
                        retrieved_at_utc=retrieved, notes=f"dataset_kind={dataset_kind}")
    _clear(db, "raw_smard_price", "WHERE file_id=?", (file_id,))
    db.insert_df("raw_smard_price", pd.DataFrame({"file_id": file_id, "ts_utc": [to_db_ts(t) for t in df.index],
                                                  "price_eur_mwh": df["price_eur_mwh"].to_numpy()}))
    clean = df.dropna()
    clean = clean[~clean.index.duplicated()]
    kind = np.where(clean.index >= MTU_15MIN_START_UTC, "hourly_avg_of_15min_mtu", "hourly_auction")
    _clear(db, "price_observations", "WHERE bidding_zone=?", (bidding_zone,))
    db.insert_df("price_observations", pd.DataFrame({
        "bidding_zone": bidding_zone, "ts_utc": [to_db_ts(t) for t in clean.index],
        "ts_local": clean.index.tz_convert("Europe/Berlin").map(lambda t: t.isoformat()),
        "price_eur_mwh": clean["price_eur_mwh"].to_numpy(), "product_duration_min": 60,
        "product_kind": kind, "file_id": file_id}))
    return {"file_id": file_id, "rows": len(clean), "hourly_auction": int((kind == "hourly_auction").sum())}


def ingest_production_schedule(db: Database, path: Path) -> dict:
    """Raw only. NOT a forecast feature until plan-vintage availability is verified (DR §3.3 rule)."""
    raw = pd.read_csv(path)
    file_id = _register(db, path, "eta", url=eta.TUDATALIB_ITEM, license="CC BY 4.0",
                        attribution=eta.ETA_ATTRIBUTION, notes="production schedule; profiled only")
    machines = [c for c in raw.columns if c not in ("Time", "Anschlussleistung_kW")]
    _clear(db, "raw_production_schedule", "WHERE file_id=?", (file_id,))
    db.insert_df("raw_production_schedule", pd.DataFrame({
        "file_id": file_id, "row_num": range(len(raw)), "time_naive": raw["Time"],
        "connected_load_kw": raw["Anschlussleistung_kW"],
        "machine_states_json": [json.dumps(r) for r in raw[machines].to_dict("records")]}))
    return {"file_id": file_id, "rows": len(raw), "machines": machines}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()
