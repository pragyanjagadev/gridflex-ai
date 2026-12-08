"""Model-family benchmark for the demand forecast: why GBM and not something else.

Every model sees the same feature rows (origin 10:00 D-1, leads 14-37 h) and is scored on:
  - "validation": the last N weeks of train (tuning.validation_fold) -> this is what selection uses;
  - "test":       demand_test -> reported for honesty only, never used to choose.
Caveat: GBM params come from tuning on the validation fold; ridge / RF run with defaults.

Holt-Winters (statsmodels) is refit at every origin on the 8 weeks of load before the origin.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from gridflex.db import Database
from gridflex.forecasting.datasets import read_partition
from gridflex.forecasting.features import FEATURE_COLUMNS
from gridflex.forecasting.tuning import validation_fold

CATEGORICAL = ["hour", "dow", "month"]


def _selected_params(db: Database, split_id: str) -> dict:
    raw = db.scalar("SELECT params_json FROM tuning_trials WHERE split_id=? AND selected=1", (split_id,))
    return json.loads(raw) if raw else {}


def _folds(db: Database, split_id: str, weeks: int) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    train = read_partition(db, "demand", "train", split_id)
    fold = validation_fold(train, weeks)
    day = pd.to_datetime(train["delivery_date"]).dt.date
    return {"validation": (train[day.isin(fold.fit_days)].dropna(subset=["y"]), train[day.isin(fold.val_days)]),
            "test": (train.dropna(subset=["y"]), read_partition(db, "demand", "test", split_id))}


def _baseline(df: pd.DataFrame) -> pd.Series:
    return df["same_hour_prev_week"].fillna(df["load_at_origin"])


def _holt_winters(load: pd.Series, ev: pd.DataFrame, history_weeks: int = 8) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    out = pd.Series(np.nan, index=ev.index)
    for origin, grp in ev.groupby("origin_utc"):
        last = origin - pd.Timedelta(hours=1)
        hist = load.loc[last - pd.Timedelta(weeks=history_weeks) + pd.Timedelta(hours=1): last]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(hist.to_numpy(), trend=None, seasonal="add", seasonal_periods=168).fit()
        steps = ((grp["target_utc"] - last) / pd.Timedelta(hours=1)).astype(int)
        out.loc[grp.index] = fit.forecast(int(steps.max()))[steps.to_numpy() - 1]
    return out.to_numpy()


def models(params: dict) -> dict:
    """name -> fit(train_df) returning predict(eval_df) -> ndarray."""
    num = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL]
    cat_idx = [FEATURE_COLUMNS.index(c) for c in CATEGORICAL]

    def sk(est):
        def fit(tr):
            m = est().fit(tr[FEATURE_COLUMNS], tr["y"])
            return lambda ev: m.predict(ev[FEATURE_COLUMNS])
        return fit

    def ridge():
        pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                                 ("n", make_pipeline(SimpleImputer(), StandardScaler()), num)])
        return make_pipeline(pre, Ridge(alpha=1.0))

    def gbm():
        return HistGradientBoostingRegressor(**params, categorical_features=cat_idx, random_state=0)

    def gbm_diff(tr):
        m = gbm().fit(tr[FEATURE_COLUMNS], tr["y"] - _baseline(tr))
        return lambda ev: _baseline(ev).to_numpy() + m.predict(ev[FEATURE_COLUMNS])

    return {
        "Seasonal naive": lambda tr: (lambda ev: _baseline(ev).to_numpy()),
        "Ridge regression": sk(ridge),
        "Random forest": sk(lambda: make_pipeline(SimpleImputer(), RandomForestRegressor(
            n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=0))),
        "GBM (tuned, active)": sk(gbm),
        "GBM on weekly-differenced target": gbm_diff,
    }


def benchmark(db: Database, factory_id: str, split_id: str, weeks: int = 8, holt_winters: bool = True) -> pd.DataFrame:
    params = _selected_params(db, split_id)
    rows = []
    load = None
    if holt_winters:
        lf = db.query("SELECT ts_utc, load_kw FROM load_observations WHERE factory_id=? ORDER BY ts_utc", (factory_id,))
        load = (pd.Series(lf["load_kw"].astype(float).to_numpy(), index=pd.to_datetime(lf["ts_utc"], utc=True))
                .asfreq("h").interpolate(limit_direction="both"))
    for fold, (tr, ev) in _folds(db, split_id, weeks).items():
        mask = ev["y"].notna().to_numpy()
        y = ev["y"].to_numpy()[mask]
        cands = {n: (lambda ev, f=f: f(tr)(ev)) for n, f in models(params).items()}
        if holt_winters:
            cands["Holt-Winters (weekly season)"] = lambda ev: _holt_winters(load, ev)
        for name, run in cands.items():
            t = time.time()
            err = run(ev)[mask] - y
            rows.append({"fold": fold, "model": name, "n": int(mask.sum()),
                         "mae": round(float(np.nanmean(np.abs(err))), 3),
                         "rmse": round(float(np.sqrt(np.nanmean(err ** 2))), 3),
                         "secs": round(time.time() - t, 1)})
    return pd.DataFrame(rows)


def run_all(db: Database, factory_id: str, split_id: str, out: Path, weeks: int = 8, holt_winters: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    res = benchmark(db, factory_id, split_id, weeks, holt_winters)
    res.to_csv(out / "model_benchmark.csv", index=False)
    val = res[res["fold"] == "validation"].sort_values("mae")
    summary = {"split_id": split_id, "validation_weeks": weeks,
               "selected_on_validation": val.iloc[0]["model"],
               "results": res.to_dict("records")}
    (out / "model_benchmark.json").write_text(json.dumps(summary, indent=2))
    return summary
