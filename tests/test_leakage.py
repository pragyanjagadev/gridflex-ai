"""DR §4.1: changing or removing post-origin observations must not change features."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from gridflex.data.synthetic import synthetic_load
from gridflex.forecasting.features import build_features, last_available_start
from gridflex.timeutils import default_origin_for, delivery_day_intervals


@pytest.fixture(scope="module")
def load():
    return synthetic_load()["load_kw"]


@pytest.mark.parametrize("d", [date(2024, 9, 10), date(2024, 10, 27), date(2025, 3, 30)])
@pytest.mark.parametrize("latency", [0, 3])
def test_post_origin_perturbation_does_not_change_features(load, d, latency):
    origin = default_origin_for(d)
    targets = delivery_day_intervals(d)
    X1 = build_features(load, origin, targets, latency)
    cutoff = last_available_start(origin, latency_hours=latency)
    perturbed = load.copy()
    after = perturbed.index > cutoff
    perturbed[after] = np.random.default_rng(0).normal(1e6, 1e5, after.sum())
    X2 = build_features(perturbed, origin, targets, latency)
    pd.testing.assert_frame_equal(X1, X2)
    X3 = build_features(load[~after], origin, targets, latency)  # removal
    pd.testing.assert_frame_equal(X1, X3)


def test_value_for_hour_ending_at_origin_is_available_only_after_it_ends(load):
    origin = pd.Timestamp("2024-09-09 10:00", tz="Europe/Berlin").tz_convert("UTC")
    assert last_available_start(origin) == origin - pd.Timedelta(hours=1)
    assert last_available_start(origin + pd.Timedelta(minutes=59)) == origin - pd.Timedelta(hours=1)


def test_lead_times_and_no_target_period_lags(load):
    d = date(2024, 11, 12)
    origin = default_origin_for(d)
    X = build_features(load, origin, delivery_day_intervals(d))
    assert X["lead_hours"].min() == 14 and X["lead_hours"].max() == 37
    # origin-anchored scalars are identical for every target hour
    assert X["load_at_origin"].nunique() == 1
