"""Time conventions (D-12).

* All timestamps are stored as tz-aware UTC and mark the *start* of an interval.
* A delivery day D is every hourly interval whose Europe/Berlin local start falls on D:
  23 intervals on spring-forward day, 25 on fall-back day, otherwise 24.
"""
from __future__ import annotations

from datetime import date, datetime, time

import pandas as pd

TZ = "Europe/Berlin"


def delivery_day_intervals(day: date, tz: str = TZ) -> pd.DatetimeIndex:
    """UTC interval-start timestamps for all local hours on `day`."""
    start = pd.Timestamp(datetime.combine(day, time(0)), tz=tz)
    end = pd.Timestamp(datetime.combine(day + pd.Timedelta(days=1), time(0)), tz=tz)
    return pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"), freq="h", inclusive="left")


def local_time_on(day: date, hhmm: str, tz: str = TZ) -> pd.Timestamp:
    h, m = (int(x) for x in hhmm.split(":"))
    return pd.Timestamp(datetime.combine(day, time(h, m)), tz=tz).tz_convert("UTC")


def default_origin_for(delivery: date, origin_local: str = "10:00", tz: str = TZ) -> pd.Timestamp:
    """Forecast origin on the day before delivery at `origin_local` (Europe/Berlin)."""
    return local_time_on(delivery - pd.Timedelta(days=1), origin_local, tz)


def local_hours(index: pd.DatetimeIndex, tz: str = TZ) -> list[int]:
    """Hour-of-day *position* within the local delivery day (0..22/23/24).

    Used for window constraints: position, not wall-clock hour, so the duplicated
    02:00 on fall-back day still maps to distinct positions.
    """
    loc = index.tz_convert(tz)
    day_start = pd.Timestamp(datetime.combine(loc[0].date(), time(0)), tz=tz).tz_convert("UTC")
    return [int((t - day_start) / pd.Timedelta(hours=1)) for t in index]


def ensure_utc(ts: pd.Timestamp | str | datetime) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        raise ValueError("naive timestamps are not allowed; provide a timezone")
    return ts.tz_convert("UTC")
