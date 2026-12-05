"""Deterministic price-mode selection (DR §4.2, D-15)."""
from __future__ import annotations

from datetime import date
from typing import Literal

import pandas as pd

from gridflex.forecasting.price import publication_time
from gridflex.schemas import PriceMode
from gridflex.timeutils import delivery_day_intervals


def actual_prices_complete(prices: pd.Series, delivery: date) -> bool:
    idx = delivery_day_intervals(delivery)
    s = prices.reindex(idx)
    return len(s) == len(idx) and bool(s.notna().all())


def select_price_mode(delivery: date, decided_at: pd.Timestamp, actual: pd.Series | None,
                      context: Literal["live", "backtest"] = "backtest",
                      assumed_publication_local: str = "12:57") -> tuple[PriceMode, str]:
    """Return (mode, availability_basis).

    live:     actual iff retrieved and complete - no clock rule at all.
    backtest: SMARD history has no publication timestamps, so availability is an explicit,
              recorded assumption (assumed publication time), and data must also be complete.
    """
    complete = actual is not None and actual_prices_complete(actual, delivery)
    if context == "live":
        if complete:
            return PriceMode.ACTUAL, "live: published prices retrieved and passed completeness check"
        if actual is not None and actual.reindex(delivery_day_intervals(delivery)).notna().any():
            return PriceMode.UNAVAILABLE, "live: retrieved prices incomplete - recommendation withheld"
        return PriceMode.FORECAST, "live: delivery-day prices not yet retrieved"
    pub = publication_time(delivery, assumed_publication_local)
    if decided_at < pub:
        return PriceMode.FORECAST, f"backtest: decision before assumed publication {pub.isoformat()} (assumption D-15)"
    if complete:
        return PriceMode.ACTUAL, f"backtest: after assumed publication {pub.isoformat()} and data complete (assumption D-15)"
    return PriceMode.UNAVAILABLE, "backtest: after assumed publication but data incomplete"
