"""Stationarity diagnostics and the model-family benchmark (descriptive tooling, not the pipeline)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from gridflex.analysis import benchmark, stationarity  # noqa: E402


def _hourly(values):
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=len(values), freq="h", tz="UTC"))


def test_unit_root_tests_tell_noise_from_random_walk():
    rng = np.random.default_rng(0)
    noise = stationarity.unit_root_tests(_hourly(rng.normal(size=2000)), "noise")
    walk = stationarity.unit_root_tests(_hourly(rng.normal(size=2000).cumsum()), "walk")
    assert noise["verdict"] == "stationary"
    assert walk["verdict"] == "non-stationary"


def test_stl_shares_and_weekly_seasonality():
    h = np.arange(24 * 7 * 12)
    s = _hourly(10 + 5 * np.sin(2 * np.pi * h / 168) + np.random.default_rng(1).normal(0, 0.5, h.size))
    _, stats = stationarity.stl_decompose(s)
    assert stats["seasonal_strength"] > 0.9
    assert stats["seasonal_share"] > stats["resid_share"]


def test_benchmark_scores_every_model_on_both_folds(svc):
    sid = svc.db.scalar("SELECT split_id FROM split_definitions WHERE target='demand'")
    res = benchmark.benchmark(svc.db, svc.scenario.factory_id, sid, weeks=4, holt_winters=False)
    assert set(res["fold"]) == {"validation", "test"}
    assert res.groupby("fold")["model"].nunique().eq(5).all()
    assert res["mae"].notna().all() and (res["mae"] > 0).all()
