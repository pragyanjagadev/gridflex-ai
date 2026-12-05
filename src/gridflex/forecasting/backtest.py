"""Chronological rolling-origin backtesting (DR §4.3). Never shuffles rows."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from gridflex.forecasting.demand import MODELS, training_rows


def metrics(err: pd.Series) -> dict:
    return {"mae": float(err.abs().mean()), "rmse": float(np.sqrt((err ** 2).mean())), "n": int(err.notna().sum())}


def rolling_origin_backtest(load: pd.Series, days: list[date], initial_train_days: int = 120,
                            retrain_every: int = 14, models: tuple[str, ...] = ("persistence", "seasonal_naive", "gbm"),
                            origin_local: str = "10:00", latency_hours: float = 0.0) -> dict:
    rows = training_rows(load, days, origin_local, latency_hours).dropna(subset=["y"])
    all_days = sorted(rows["delivery_date"].unique())
    test_days = all_days[initial_train_days:]
    preds = []
    for name in models:
        model = None
        for i, d in enumerate(test_days):
            if model is None or i % retrain_every == 0:
                # training rows must have targets fully observed before this test origin
                origin = rows.loc[rows["delivery_date"] == d, "origin_utc"].iloc[0]
                train = rows[rows.index < origin - pd.Timedelta(hours=1)]
                model = MODELS[name]().fit(train)
            X = rows[rows["delivery_date"] == d]
            p = model.predict(X)
            preds.append(pd.DataFrame({"model": name, "delivery_date": d, "lead_hours": X["lead_hours"],
                                       "hour": X["hour"], "y": X["y"], "yhat": p}, index=X.index))
    df = pd.concat(preds)
    df["err"] = df["yhat"] - df["y"]
    mean_load = float(df["y"].mean())
    out = {"test_days": len(test_days), "mean_load_kw": mean_load, "models": {}}
    for name, g in df.groupby("model"):
        m = metrics(g["err"])
        m["nmae_pct"] = 100 * m["mae"] / mean_load
        m["by_lead"] = {float(k): metrics(v["err"])["mae"] for k, v in g.groupby("lead_hours")}
        m["by_hour"] = {int(k): metrics(v["err"])["mae"] for k, v in g.groupby("hour")}
        out["models"][name] = m
    if "seasonal_naive" in out["models"]:
        ref = out["models"]["seasonal_naive"]["mae"]
        for m in out["models"].values():
            m["skill_vs_seasonal_naive"] = 1 - m["mae"] / ref
    out["predictions"] = df
    return out
