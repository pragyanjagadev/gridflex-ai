"""Trend and stationarity diagnostics for load and price (descriptive only; nothing here feeds a model).

ADF   null: unit root (random-walk-like). Small p -> mean-reverting.
KPSS  null: stationary.                   Small p -> not stationary.
Run together: ADF rejects + KPSS rejects = "stationary around a shifting level".
statsmodels clips KPSS p-values to [0.01, 0.10].

STL (period 168 h, robust) splits hourly load into trend + weekly/daily seasonal + residual;
strengths follow Hyndman & Athanasopoulos (FPP3, §4.3).

Requires statsmodels (dev extra).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from gridflex.db import Database

TZ = "Europe/Berlin"


def _sm():
    try:
        from statsmodels.tsa.seasonal import STL
        from statsmodels.tsa.stattools import adfuller, kpss
    except ImportError as e:  # pragma: no cover
        raise ImportError("statsmodels is needed for stationarity analysis: uv pip install -e '.[dev]'") from e
    return adfuller, kpss, STL


def load_series(db: Database, factory_id: str) -> pd.Series:
    df = db.query("SELECT ts_utc, load_kw FROM load_observations WHERE factory_id=? ORDER BY ts_utc", (factory_id,))
    return pd.Series(df["load_kw"].astype(float).to_numpy(), index=pd.to_datetime(df["ts_utc"], utc=True), name="load_kw")


def price_series(db: Database, start: str, end: str) -> pd.Series:
    df = db.query("SELECT ts_utc, price_eur_mwh FROM price_observations WHERE product_kind='hourly_auction' "
                  "AND ts_utc>=? AND ts_utc<=? ORDER BY ts_utc", (start, end))
    return pd.Series(df["price_eur_mwh"].astype(float).to_numpy(), index=pd.to_datetime(df["ts_utc"], utc=True),
                     name="price_eur_mwh")


def unit_root_tests(s: pd.Series, name: str) -> dict:
    """ADF (AIC lag choice) + KPSS around a constant ('c') and around a linear trend ('ct')."""
    adfuller, kpss, _ = _sm()
    s = s.interpolate(limit_direction="both").dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # KPSS warns when its p-value hits the table bounds
        a = adfuller(s, autolag="AIC")
        k = kpss(s, regression="c", nlags="auto")
        kt = kpss(s, regression="ct", nlags="auto")
    adf_stat_ok, kpss_ok = a[1] < 0.05, k[1] >= 0.05
    verdict = ("stationary" if adf_stat_ok and kpss_ok else
               "non-stationary" if not adf_stat_ok and not kpss_ok else
               "level shifts (mean-reverting around a moving mean)" if adf_stat_ok else "inconclusive")
    return {"series": name, "n": int(len(s)),
            "adf_stat": round(float(a[0]), 2), "adf_p": round(float(a[1]), 4), "adf_crit5": round(float(a[4]["5%"]), 2),
            "kpss_stat": round(float(k[0]), 3), "kpss_p": round(float(k[1]), 3),
            "kpss_trend_stat": round(float(kt[0]), 3), "kpss_trend_p": round(float(kt[1]), 3),
            "verdict": verdict}


def stl_decompose(load: pd.Series, period: int = 168) -> tuple[pd.DataFrame, dict]:
    _, _, STL = _sm()
    s = load.asfreq("h").interpolate(limit_direction="both")
    fit = STL(s, period=period, robust=True).fit()
    comp = pd.DataFrame({"load": s, "trend": fit.trend, "seasonal": fit.seasonal, "resid": fit.resid})
    var = s.var()
    stats = {"period_h": period,
             "trend_share": round(fit.trend.var() / var, 3),
             "seasonal_share": round(fit.seasonal.var() / var, 3),
             "resid_share": round(fit.resid.var() / var, 3),
             "trend_strength": round(max(0.0, 1 - fit.resid.var() / (fit.trend + fit.resid).var()), 3),
             "seasonal_strength": round(max(0.0, 1 - fit.resid.var() / (fit.seasonal + fit.resid).var()), 3)}
    return comp, stats


def monthly_stats(s: pd.Series, decimals: int = 2) -> pd.DataFrame:
    month = s.index.tz_convert(TZ).strftime("%Y-%m")
    return s.groupby(month).agg(["mean", "std"]).round(decimals).rename_axis("month").reset_index()


def run_all(db: Database, factory_id: str, price_window: tuple[str, str], out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    load = load_series(db, factory_id)
    price = price_series(db, *price_window)
    tests = [unit_root_tests(load, "load hourly"),
             unit_root_tests(load.resample("D").mean(), "load daily mean"),
             unit_root_tests(load.asfreq("h").diff(168), "load weekly-differenced (lag 168 h)"),
             unit_root_tests(price, "price hourly"),
             unit_root_tests(price.resample("D").mean(), "price daily mean")]
    comp, stl = stl_decompose(load)
    daily = comp[["load", "trend"]].resample("D").mean().round(2)
    daily.index = daily.index.tz_convert(TZ).date
    lm, pm = monthly_stats(load), monthly_stats(price, 1)

    pd.DataFrame(tests).to_csv(out / "stationarity_tests.csv", index=False)
    daily.rename_axis("date").reset_index().to_csv(out / "load_daily_trend.csv", index=False)
    lm.to_csv(out / "load_monthly_mean_std.csv", index=False)
    pm.to_csv(out / "price_monthly_mean_std.csv", index=False)
    summary = {"tests": tests, "stl_hourly": stl,
               "load_monthly": lm.to_dict("records"), "price_monthly": pm.to_dict("records")}
    (out / "stationarity_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
