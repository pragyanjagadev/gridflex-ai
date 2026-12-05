"""Origin-anchored feature construction (DR §4.1).

Leakage guarantee BY CONSTRUCTION: the load history is truncated to observations available
at the forecast origin *before* any feature is computed. Nothing below ever indexes the
series relative to a target timestamp beyond that truncation point.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

FEATURE_VERSION = "origin-anchored-v1"
TZ = "Europe/Berlin"

# Nationwide German holidays + Hesse (Corpus Christi) for the ETA window. Calendar is known in advance.
_HOLIDAYS = {date.fromisoformat(d) for d in [
    "2024-05-30", "2024-10-03", "2024-12-25", "2024-12-26", "2025-01-01", "2025-04-18",
    "2025-04-21", "2025-05-01", "2025-05-29", "2025-06-09", "2025-06-19", "2025-10-03",
    "2025-12-25", "2025-12-26", "2024-05-20", "2024-05-09",
]}


def last_available_start(origin: pd.Timestamp, interval_hours: float = 1.0,
                         latency_hours: float = 0.0) -> pd.Timestamp:
    """Latest interval *start* whose value is usable at `origin`.

    An hourly mean-power value for [t, t+1h) exists only after t+1h, plus metering latency.
    """
    cutoff = origin - pd.Timedelta(hours=interval_hours + latency_hours)
    return cutoff.floor(f"{int(interval_hours * 60)}min")


def history_at_origin(load: pd.Series, origin: pd.Timestamp, interval_hours: float = 1.0,
                      latency_hours: float = 0.0) -> pd.Series:
    return load.loc[: last_available_start(origin, interval_hours, latency_hours)]


def build_features(load: pd.Series, origin: pd.Timestamp, targets: pd.DatetimeIndex,
                   latency_hours: float = 0.0) -> pd.DataFrame:
    """One feature row per target timestamp, using only information available at origin."""
    hist = history_at_origin(load, origin, latency_hours=latency_hours)
    if hist.dropna().empty:
        raise ValueError("no load history available at origin")
    h = hist.dropna()
    t0 = h.index[-1]

    def at(ts: pd.Timestamp) -> float:
        return float(hist.get(ts, np.nan)) if ts <= t0 else np.nan

    tail24 = h.loc[t0 - pd.Timedelta(hours=23):]
    origin_feats = {
        "load_at_origin": float(h.iloc[-1]),
        "load_origin_m1": at(t0 - pd.Timedelta(hours=1)),
        "load_origin_m2": at(t0 - pd.Timedelta(hours=2)),
        "roll3_mean": float(h.loc[t0 - pd.Timedelta(hours=2):].mean()),
        "roll6_mean": float(h.loc[t0 - pd.Timedelta(hours=5):].mean()),
        "roll24_mean": float(tail24.mean()),
        "roll24_std": float(tail24.std()) if len(tail24) > 1 else 0.0,
        "staleness_h": float((origin - t0) / pd.Timedelta(hours=1)),
    }
    rows = []
    loc_targets = targets.tz_convert(TZ)
    for ts, lt in zip(targets, loc_targets):
        # same local hour on the most recent day fully available at origin
        k = 1
        while ts - pd.Timedelta(days=k) > t0:
            k += 1
        same_hour_recent = at(ts - pd.Timedelta(days=k))
        w = 1
        while ts - pd.Timedelta(days=7 * w) > t0:
            w += 1
        same_hour_week = at(ts - pd.Timedelta(days=7 * w))
        rows.append({
            **origin_feats,
            "same_hour_recent_day": same_hour_recent,
            "same_hour_prev_week": same_hour_week,
            "lead_hours": float((ts - origin) / pd.Timedelta(hours=1)),
            "hour": lt.hour,
            "dow": lt.day_of_week,
            "is_weekend": int(lt.day_of_week >= 5),
            "is_holiday": int(lt.date() in _HOLIDAYS),
            "month": lt.month,
        })
    return pd.DataFrame(rows, index=targets)


FEATURE_COLUMNS = [
    "load_at_origin", "load_origin_m1", "load_origin_m2", "roll3_mean", "roll6_mean",
    "roll24_mean", "roll24_std", "staleness_h", "same_hour_recent_day", "same_hour_prev_week",
    "lead_hours", "hour", "dow", "is_weekend", "is_holiday", "month",
]
