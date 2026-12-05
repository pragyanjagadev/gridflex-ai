"""Pre-publication day-ahead price benchmark (DR §4.2, §4.4).

Transparent price-history/calendar model. No future fundamentals (load, renewables,
weather) are used because their historical forecast vintages are not available.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from gridflex.timeutils import delivery_day_intervals, local_time_on

PRICE_FEATURES = ["p_last_day_same_hour", "p_week_same_hour", "p_last_day_mean", "p_last_day_min",
                  "p_last_day_max", "hour", "dow", "is_weekend", "month"]
TZ = "Europe/Berlin"


def publication_time(delivery: date, assumed_local: str = "12:57") -> pd.Timestamp:
    """Assumed publication of delivery-day prices: day before at `assumed_local` (D-15)."""
    return local_time_on(delivery - pd.Timedelta(days=1), assumed_local)


def latest_published_day(origin: pd.Timestamp, assumed_local: str = "12:57") -> date:
    d = origin.tz_convert(TZ).date() + pd.Timedelta(days=1)
    while publication_time(d, assumed_local) > origin:
        d -= pd.Timedelta(days=1)
    return d


def price_features(prices: pd.Series, delivery: date, origin: pd.Timestamp,
                   assumed_local: str = "12:57") -> pd.DataFrame:
    last = latest_published_day(origin, assumed_local)
    if last >= delivery:
        raise ValueError("delivery-day prices are already published at origin; use actual prices")
    known = prices.loc[: delivery_day_intervals(last)[-1]]  # truncate to published history
    last_day = known.reindex(delivery_day_intervals(last))
    targets = delivery_day_intervals(delivery)
    loc = targets.tz_convert(TZ)
    by_hour_last = dict(zip(last_day.index.tz_convert(TZ).hour, last_day.to_numpy()))
    rows = []
    for ts, lt in zip(targets, loc):
        w = 1
        while ts - pd.Timedelta(days=7 * w) > known.index[-1]:
            w += 1
        rows.append({
            "p_last_day_same_hour": by_hour_last.get(lt.hour, np.nan),
            "p_week_same_hour": float(known.get(ts - pd.Timedelta(days=7 * w), np.nan)),
            "p_last_day_mean": float(last_day.mean()), "p_last_day_min": float(last_day.min()),
            "p_last_day_max": float(last_day.max()),
            "hour": lt.hour, "dow": lt.day_of_week, "is_weekend": int(lt.day_of_week >= 5), "month": lt.month,
        })
    return pd.DataFrame(rows, index=targets)


class PriceForecaster:
    version = "price-hgb-history-calendar-v1"

    def __init__(self, assumed_local: str = "12:57", origin_local: str = "10:00"):
        self.assumed_local = assumed_local
        self.origin_local = origin_local
        self.model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)
        self.fitted = False

    def fit(self, prices: pd.Series, days: list[date]) -> "PriceForecaster":
        frames = []
        for d in days:
            origin = local_time_on(d - pd.Timedelta(days=1), self.origin_local)
            try:
                X = price_features(prices, d, origin, self.assumed_local)
            except (ValueError, IndexError, KeyError):
                continue
            X["y"] = prices.reindex(X.index).to_numpy()
            frames.append(X)
        rows = pd.concat(frames).dropna(subset=["y"])
        self.model.fit(rows[PRICE_FEATURES], rows["y"])
        self.fitted = True
        return self

    def predict(self, prices: pd.Series, delivery: date, origin: pd.Timestamp) -> pd.Series:
        X = price_features(prices, delivery, origin, self.assumed_local)
        if not self.fitted:  # naive fallback: last published day same hour
            return X["p_last_day_same_hour"].fillna(X["p_last_day_mean"])
        return pd.Series(self.model.predict(X[PRICE_FEATURES]), index=X.index)
