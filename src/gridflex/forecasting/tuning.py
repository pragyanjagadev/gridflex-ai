"""Validation fold inside the training window + small hyper-parameter search (D-25).

Why: the v1 GBM was fitted with hand-picked settings and showed train MAE 1.73 kW vs test 3.93 kW.
Any tuning that looks at the test partition turns it into a second training set, so tuning uses
an inner chronological fold carved from the *end* of the training window:

    |-------- fit (train minus last N weeks) --------|embargo|-- validation (last N weeks of train) --|  test (untouched)

* the fit rows are those whose target interval ENDS no later than the first validation origin
  (same automatic-embargo rule as the outer split in datasets.plan_split);
* candidates are ranked by validation MAE; the winner is refit on the full training partition by
  registry.train_and_evaluate and scored on test exactly once;
* every trial is persisted to `tuning_trials`, so the selection is auditable.

This module never reads *_test tables.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from gridflex.db import Database
from gridflex.forecasting.datasets import read_partition
from gridflex.forecasting.demand import GBMDirectModel
from gridflex.forecasting.price import PriceGBMModel
from gridflex.timeutils import default_origin_for

# Deliberately small: ~300 validation days of hourly rows cannot support a wide search without
# overfitting the validation fold itself. The grid leans towards MORE regularisation than v1.
DEMAND_GRID = {
    "max_leaf_nodes": [7, 15, 31],
    "min_samples_leaf": [20, 80],
    "l2_regularization": [1.0, 10.0],
    "learning_rate": [0.03, 0.08],
}
PRICE_GRID = {
    "max_leaf_nodes": [15, 31],
    "min_samples_leaf": [20, 80],
    "l2_regularization": [0.0, 10.0],
}
GBM_CLASSES = {"demand": GBMDirectModel, "price": PriceGBMModel}
GRIDS = {"demand": DEMAND_GRID, "price": PRICE_GRID}


@dataclass(frozen=True)
class ValidationFold:
    fit_days: list[date]
    val_days: list[date]
    val_origin_start: pd.Timestamp


def validation_fold(train: pd.DataFrame, weeks: int, origin_local: str = "10:00") -> ValidationFold:
    """Split the TRAIN partition chronologically into fit / validation (validation = last `weeks` weeks)."""
    days = sorted(pd.to_datetime(train["delivery_date"]).dt.date.unique())
    if len(days) < weeks * 7 * 2:
        raise ValueError(f"training window of {len(days)} days is too short for a {weeks}-week validation fold")
    val_first = days[-1] - timedelta(days=weeks * 7 - 1)
    val_days = [d for d in days if d >= val_first]
    val_origin = default_origin_for(val_first, origin_local)
    # a fit day is kept only if its LAST label ends no later than the first validation origin
    last_end = train.groupby(pd.to_datetime(train["delivery_date"]).dt.date)["target_utc"].max() + pd.Timedelta(hours=1)
    fit_days = [d for d, e in last_end.items() if d < val_first and e <= val_origin]
    return ValidationFold(fit_days, val_days, val_origin)


def _mae(y: np.ndarray, yhat: np.ndarray) -> tuple[float, float, int]:
    m = ~np.isnan(y)
    e = yhat[m] - y[m]
    return float(np.abs(e).mean()), float(np.sqrt((e ** 2).mean())), int(m.sum())


def tune(db: Database, target: str, split_id: str, weeks: int = 8, origin_local: str = "10:00",
         grid: dict | None = None, persist: bool = True) -> dict:
    """Grid-search the GBM on the inner fold; persist trials; return the selected params and summary."""
    cls, grid = GBM_CLASSES[target], grid or GRIDS[target]
    train = read_partition(db, target, "train", split_id)       # NOTE: train only, never *_test
    fold = validation_fold(train, weeks, origin_local)
    dd = pd.to_datetime(train["delivery_date"]).dt.date
    fit, val = train[dd.isin(fold.fit_days)], train[dd.isin(fold.val_days)]
    assert (fit["target_utc"] + pd.Timedelta(hours=1)).max() <= fold.val_origin_start, "fit labels leak into validation"

    keys = list(grid)
    candidates = [dict(cls.DEFAULT_PARAMS)] + [{**cls.DEFAULT_PARAMS, **dict(zip(keys, v))}
                                               for v in itertools.product(*grid.values())]
    seen, trials = set(), []
    for i, p in enumerate(candidates):
        sig = json.dumps(p, sort_keys=True)
        if sig in seen:
            continue
        seen.add(sig)
        model = cls(params=p).fit(fit)
        fit_mae = _mae(fit["y"].to_numpy(float), model.predict(fit))[0]
        val_mae, val_rmse, n = _mae(val["y"].to_numpy(float), model.predict(val))
        trials.append({"trial_id": "default" if i == 0 else f"t{i:03d}", "params": p,
                       "fit_mae": fit_mae, "val_mae": val_mae, "val_rmse": val_rmse, "val_n": n})

    best = min(trials, key=lambda t: (round(t["val_mae"], 4), t["params"]["max_leaf_nodes"]))
    if persist:
        _persist(db, target, split_id, fold, trials, best)
    return _summary(target, split_id, fold, trials, best, val)


def _persist(db: Database, target: str, split_id: str, fold: ValidationFold, trials: list, best: dict) -> None:
    with db.connect() as con:
        con.execute("DELETE FROM tuning_trials WHERE split_id=? AND kind='gbm'", (split_id,))
    db.insert_df("tuning_trials", pd.DataFrame([{
        "split_id": split_id, "target": target, "kind": "gbm", "trial_id": t["trial_id"],
        "params_json": json.dumps(t["params"], sort_keys=True),
        "fit_first_delivery": str(fold.fit_days[0]), "fit_last_delivery": str(fold.fit_days[-1]),
        "val_first_delivery": str(fold.val_days[0]), "val_last_delivery": str(fold.val_days[-1]),
        "fit_mae": t["fit_mae"], "val_mae": t["val_mae"], "val_rmse": t["val_rmse"], "val_n": t["val_n"],
        "selected": int(t is best)} for t in trials]))


def _summary(target: str, split_id: str, fold: ValidationFold, trials: list, best: dict, val: pd.DataFrame) -> dict:
    # reference: seasonal-naive-style benchmark on the same validation rows, if the feature exists
    ref = None
    if target == "demand":
        naive = val["same_hour_prev_week"].fillna(val["load_at_origin"]).to_numpy(float)
        ref = _mae(val["y"].to_numpy(float), naive)[0]
    default = next(t for t in trials if t["trial_id"] == "default")
    return {"split_id": split_id, "target": target, "n_trials": len(trials),
            "fit_days": [str(fold.fit_days[0]), str(fold.fit_days[-1]), len(fold.fit_days)],
            "val_days": [str(fold.val_days[0]), str(fold.val_days[-1]), len(fold.val_days)],
            "selected": best["params"], "selected_val_mae": best["val_mae"], "selected_fit_mae": best["fit_mae"],
            "default_val_mae": default["val_mae"], "default_fit_mae": default["fit_mae"],
            "seasonal_naive_val_mae": ref}
