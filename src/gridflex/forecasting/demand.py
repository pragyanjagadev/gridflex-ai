"""Demand forecasting: naive baselines + direct gradient-boosting model (DR §4.1, §4.3)."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from gridflex.forecasting.features import FEATURE_COLUMNS, build_features
from gridflex.timeutils import default_origin_for, delivery_day_intervals


def training_rows(load: pd.Series, delivery_days: list[date], origin_local: str = "10:00",
                  latency_hours: float = 0.0) -> pd.DataFrame:
    frames = []
    for d in delivery_days:
        origin = default_origin_for(d, origin_local)
        targets = delivery_day_intervals(d)
        try:
            X = build_features(load, origin, targets, latency_hours)
        except ValueError:
            continue
        X["y"] = load.reindex(targets).to_numpy()
        X["origin_utc"] = origin
        X["delivery_date"] = d
        frames.append(X)
    return pd.concat(frames) if frames else pd.DataFrame()


class PersistenceModel:
    version = "persistence-v1"

    def fit(self, rows: pd.DataFrame) -> "PersistenceModel":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["load_at_origin"].to_numpy()


class SeasonalNaiveModel:
    """Same local hour, most recent available week."""
    version = "seasonal-naive-weekly-v1"

    def fit(self, rows: pd.DataFrame) -> "SeasonalNaiveModel":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["same_hour_prev_week"].fillna(X["load_at_origin"]).to_numpy()


class GBMDirectModel:
    """Pooled direct model: one regressor, lead time and target-calendar as features.

    Fitted only on training rows (DR §4.3: encoders/stats fit on training data only).
    """
    version = "hgb-direct-v1"
    DEFAULT_PARAMS = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31,
                      "min_samples_leaf": 20, "l2_regularization": 1.0}

    def __init__(self, random_state: int = 0, params: dict | None = None):
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = HistGradientBoostingRegressor(
            **self.params,
            categorical_features=[FEATURE_COLUMNS.index(c) for c in ("hour", "dow", "month")],
            random_state=random_state)

    def fit(self, rows: pd.DataFrame) -> "GBMDirectModel":
        rows = rows.dropna(subset=["y"])
        self.model.fit(rows[FEATURE_COLUMNS], rows["y"])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[FEATURE_COLUMNS])


MODELS = {"persistence": PersistenceModel, "seasonal_naive": SeasonalNaiveModel, "gbm": GBMDirectModel}
