"""ETA Research Factory (TU Darmstadt, PTW) LV main distribution board dataset.

Source: TUdatalib handle tudatalib/4840, licence CC BY 4.0, author R. Zink (2025).
Phase 0 findings (docs/DATA_PROFILE.md):
* `Time` is naive Europe/Berlin local time (25 rows on 2024-10-27 with repeated 02:00,
  23 rows on 2025-03-30 without 02:00) -> localise with ambiguous='infer'.
* `Elec_P_LVMDB_ETA_kW` is NET active power at the main board; 1,023 hours are negative
  (on-site CHP generation exceeding load, mostly winter nights).
* v1 and v2 files agree exactly on their overlap.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TUDATALIB_ITEM = "https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/4840"
BITSTREAM_URL = "https://tudatalib.ulb.tu-darmstadt.de/server/api/core/bitstreams/{uuid}/content"
ETA_ATTRIBUTION = ("Zink, R. (2025): Low Voltage Main Distribution Board (LV MDB) Data of ETA Research "
                   "Factory - PTW, TU Darmstadt. TUdatalib, tudatalib/4840. CC BY 4.0")
ETA_FILES = {
    "PTW_TU_Darmstadt_ETA_LVMDB.csv": ("4307c3d7-0850-4f13-8fb1-3c91908668da", "6839f4d2df0075b573ad18545f835106"),
    "PTW_TU_Darmstadt_ETA_LVMDB_v2.csv": ("a74c9e2b-4f94-42be-b67b-b0e53a00af16", "07fbf3eb9ee058ba329f184e42c8659a"),
    "PTW_TU_Darmstadt_ETA_LVMDB_production_schedule_v2.csv": ("38006dd2-bddc-44ae-ab17-d92c7d15e2e7", "4e278459275ddbcd5f273107e76e62a0"),
}
PRIMARY_FILE = "PTW_TU_Darmstadt_ETA_LVMDB.csv"

COLUMNS = {
    "Time": "time_local_naive",
    "Elec_P_LVMDB_ETA_kW": "load_kw",
    "humidity_percent": "humidity_percent",
    "precipitation_height_mm": "precipitation_height_mm",
    "temperature_air_mean_C": "temperature_air_mean_c",
    "wind_speed_m_per_s": "wind_speed_m_per_s",
}
SOURCE_TZ = "Europe/Berlin"


def read_eta_raw(path: Path | str) -> pd.DataFrame:
    """Rows exactly as in the file, renamed to snake_case, with row numbers."""
    raw = pd.read_csv(path)
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"ETA file schema changed; missing columns {missing}")
    df = raw[list(COLUMNS)].rename(columns=COLUMNS)
    df.insert(0, "row_num", range(len(df)))
    return df


def localise(naive: pd.Series, tz: str = SOURCE_TZ) -> pd.Series:
    """Naive local wall-clock -> UTC. File order resolves the repeated fall-back hour."""
    ts = pd.to_datetime(naive)
    return ts.dt.tz_localize(tz, ambiguous="infer", nonexistent="raise").dt.tz_convert("UTC")


def load_eta_csv(path: Path | str) -> pd.DataFrame:
    """Canonical frame: UTC interval-start index `ts_utc`, column `load_kw` (net, may be negative)."""
    raw = read_eta_raw(path)
    idx = pd.DatetimeIndex(localise(raw["time_local_naive"]), name="ts_utc")
    return pd.DataFrame({"load_kw": raw["load_kw"].to_numpy()}, index=idx).sort_index()
