"""Synthetic DEVELOPMENT dataset.

Clearly labelled synthetic stand-in for the ETA load + SMARD price pair so the full
pipeline runs before Phase 0 obtains the real files. Never report results from this
data as ETA or market results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ETA_START = "2024-05-22"
ETA_END = "2025-05-27"  # exclusive


def _index(start: str, end: str) -> pd.DatetimeIndex:
    s = pd.Timestamp(start, tz="Europe/Berlin").tz_convert("UTC")
    e = pd.Timestamp(end, tz="Europe/Berlin").tz_convert("UTC")
    return pd.date_range(s, e, freq="h", inclusive="left", name="ts_utc")


def synthetic_load(start: str = ETA_START, end: str = ETA_END, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = _index(start, end)
    loc = idx.tz_convert("Europe/Berlin")
    hour = loc.hour.to_numpy()
    dow = loc.day_of_week.to_numpy()
    doy = loc.day_of_year.to_numpy()
    working = dow < 5
    shift = ((hour >= 6) & (hour < 18)).astype(float)
    shape = 0.35 + 0.65 * shift * (1 - 0.15 * ((hour == 12)))  # lunch dip
    base = 70 + 85 * shape * np.where(working, 1.0, 0.25)
    seasonal = 12 * np.cos(2 * np.pi * (doy - 15) / 365.25)  # winter heating
    ar = np.zeros(len(idx))
    eps = rng.normal(0, 4.0, len(idx))
    for i in range(1, len(idx)):
        ar[i] = 0.8 * ar[i - 1] + eps[i]
    load = np.clip(base + seasonal + ar, 30, None)
    df = pd.DataFrame({"load_kw": load.round(2)}, index=idx)
    # a few realistic gaps for the quality checks to find
    df.iloc[[1000, 1001, 5000]] = np.nan
    return df


def synthetic_prices(start: str = ETA_START, end: str = ETA_END, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = _index(start, end)
    loc = idx.tz_convert("Europe/Berlin")
    hour = loc.hour.to_numpy()
    dow = loc.day_of_week.to_numpy()
    doy = loc.day_of_year.to_numpy()
    summer = np.clip(np.cos(2 * np.pi * (doy - 172) / 365.25), 0, None)
    solar_dip = summer * 70 * np.exp(-((hour - 13) ** 2) / 8)
    evening = 35 * np.exp(-((hour - 19) ** 2) / 4) + 20 * np.exp(-((hour - 8) ** 2) / 3)
    weekend = np.where(dow >= 5, -18, 0)
    level = 85 + 15 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    daily_shock = np.repeat(rng.normal(0, 15, len(idx) // 24 + 2), 24)[: len(idx)]
    price = level + evening - solar_dip + weekend + daily_shock + rng.normal(0, 6, len(idx))
    return pd.DataFrame({"price_eur_mwh": price.round(2)}, index=idx)


def eta_format_csv(path, scale: float = 0.12, offset: float = -6.0) -> None:
    """Write a synthetic file in the exact ETA CSV schema (naive Europe/Berlin), scaled to ETA magnitude
    with some negative (net-export) night hours. TEST FIXTURE ONLY."""
    df = synthetic_load()
    loc = df.index.tz_convert("Europe/Berlin").tz_localize(None)
    out = pd.DataFrame({"Time": loc.strftime("%Y-%m-%d %H:%M:%S"), "Elec_P_LVMDB_ETA_kW": df["load_kw"] * scale + offset,
                        "humidity_percent": 70.0, "precipitation_height_mm": 0.0, "temperature_air_mean_C": 10.0,
                        "wind_speed_m_per_s": 3.0})
    out.to_csv(path, index=False)


def smard_format_csv(path) -> None:
    synthetic_prices().to_csv(path)
