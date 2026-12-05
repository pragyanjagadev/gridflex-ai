"""SMARD (Bundesnetzagentur) day-ahead price client - DE-LU hourly.

Prices in EUR/MWh; product duration 60 min for the v1 paired experiment (pre 1 Oct 2025
15-min MTU transition). Historical values are never split into 4 quarter-hour prices.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

SMARD_BASE = "https://www.smard.de/app/chart_data"
FILTER_DAY_AHEAD_PRICE = 4169  # "Marktpreis: Deutschland/Luxemburg"
REGION = "DE-LU"
ATTRIBUTION = "Bundesnetzagentur | SMARD.de, licence CC BY 4.0"


def fetch_smard_prices(start: pd.Timestamp, end: pd.Timestamp, resolution: str = "hour",
                       client: httpx.Client | None = None) -> pd.DataFrame:
    """Fetch DE-LU day-ahead prices [start, end) from SMARD chart_data API."""
    own = client is None
    client = client or httpx.Client(timeout=30)
    try:
        base = f"{SMARD_BASE}/{FILTER_DAY_AHEAD_PRICE}/{REGION}"
        index = client.get(f"{base}/index_{resolution}.json").raise_for_status().json()["timestamps"]
        s_ms, e_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
        chunks = [t for t in index if t <= e_ms]
        chunks = [t for i, t in enumerate(chunks) if i + 1 >= len(chunks) or chunks[i + 1] > s_ms]
        rows = []
        for t in chunks:
            url = f"{base}/{FILTER_DAY_AHEAD_PRICE}_{REGION}_{resolution}_{t}.json"
            rows += client.get(url).raise_for_status().json()["series"]
    finally:
        if own:
            client.close()
    df = pd.DataFrame(rows, columns=["ms", "price_eur_mwh"]).dropna()
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("ms"), unit="ms", utc=True), name="ts_utc")
    df = df[~df.index.duplicated()].sort_index()
    df = df[(df.index >= start) & (df.index < end)]
    df.attrs["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
    return df


def load_smard_csv(path: Path | str) -> pd.DataFrame:
    """Load a SMARD manual-download CSV (semicolon, German decimals, local timestamps)."""
    raw = pd.read_csv(path, sep=";", decimal=",", thousands=".", na_values=["-"])
    date_col = next(c for c in raw.columns if c.lower().startswith(("datum", "start")))
    price_col = next(c for c in raw.columns if "Deutschland/Luxemburg" in c)
    ts = pd.to_datetime(raw[date_col], dayfirst=True)
    ts = ts.dt.tz_localize("Europe/Berlin", ambiguous="infer").dt.tz_convert("UTC")
    return pd.DataFrame({"price_eur_mwh": raw[price_col].to_numpy()},
                        index=pd.DatetimeIndex(ts, name="ts_utc")).sort_index()
