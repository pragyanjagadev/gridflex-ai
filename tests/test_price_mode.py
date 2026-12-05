from datetime import date

import pandas as pd

from gridflex.data.synthetic import synthetic_prices
from gridflex.forecasting.price import price_features
from gridflex.forecasting.price_mode import select_price_mode
from gridflex.schemas import PriceMode
from gridflex.timeutils import delivery_day_intervals

P = synthetic_prices()["price_eur_mwh"]
D = date(2024, 9, 10)


def t(s):
    return pd.Timestamp(s, tz="Europe/Berlin").tz_convert("UTC")


def test_forecast_before_publication():
    assert select_price_mode(D, t("2024-09-09 10:00"), P)[0] == PriceMode.FORECAST


def test_not_hardcoded_noon():
    # 12:30 is after gate closure but before assumed publication -> still forecast
    assert select_price_mode(D, t("2024-09-09 12:30"), P)[0] == PriceMode.FORECAST


def test_actual_after_publication_when_complete():
    assert select_price_mode(D, t("2024-09-09 14:00"), P)[0] == PriceMode.ACTUAL


def test_incomplete_after_publication_is_unavailable():
    broken = P.drop(delivery_day_intervals(D)[5])
    assert select_price_mode(D, t("2024-09-09 14:00"), broken)[0] == PriceMode.UNAVAILABLE


def test_live_mode_uses_retrieval_not_clock():
    assert select_price_mode(D, t("2024-09-09 09:00"), P, "live")[0] == PriceMode.ACTUAL
    assert select_price_mode(D, t("2024-09-09 15:00"), None, "live")[0] == PriceMode.FORECAST


def test_price_features_ignore_unpublished_prices():
    origin = t("2024-09-09 10:00")
    X1 = price_features(P, D, origin)
    p2 = P.copy()
    p2[p2.index >= delivery_day_intervals(D)[0]] = 9999.0  # delivery day and later: unpublished at origin
    pd.testing.assert_frame_equal(X1, price_features(p2, D, origin))
