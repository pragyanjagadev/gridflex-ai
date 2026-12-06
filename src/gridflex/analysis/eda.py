"""Exploratory analysis and error diagnostics (descriptive only; nothing here feeds a model).

Each function reads from SQLite and returns a tidy DataFrame; `run_all` writes them to
data/reports/eda/*.csv plus a summary.json used by the technical document.

Weather is ETA *observed* weather: it is NOT forecast-eligible (DR §3.3). The load-vs-temperature
view only sizes the potential value of vintage weather forecasts for v2.0.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridflex.db import Database
from gridflex.forecasting.features import _HOLIDAYS

TZ = "Europe/Berlin"
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _local(df: pd.DataFrame, col: str = "ts_utc") -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(df[col], utc=True)).tz_convert(TZ)


def load_frame(db: Database, factory_id: str) -> pd.DataFrame:
    df = db.query("SELECT l.ts_utc, l.load_kw, w.temperature_air_mean_c AS temp_c FROM load_observations l "
                  "LEFT JOIN weather_observations w ON w.factory_id=l.factory_id AND w.ts_utc=l.ts_utc "
                  "WHERE l.factory_id=? ORDER BY l.ts_utc", (factory_id,))
    t = _local(df)
    return df.assign(local=t, hour=t.hour, dow=t.dayofweek, month=t.month, date=t.date,
                     is_holiday=[d in _HOLIDAYS for d in t.date])


def acf(load: pd.Series, max_lag: int = 168) -> pd.DataFrame:
    """Autocorrelation on the regular UTC hourly grid (gaps stay NaN, pairwise-complete)."""
    s = load.astype(float)
    out = [{"lag_h": k, "acf": float(s.corr(s.shift(k)))} for k in range(1, max_lag + 1)]
    df = pd.DataFrame(out)
    df["band"] = np.select([df.lag_h.between(14, 37)], ["forecast_leads_14_37"], "other")
    return df


def hour_weekday(lf: pd.DataFrame) -> pd.DataFrame:
    """Mean load by local hour × weekday (holidays excluded) plus a separate 'Holiday' row."""
    reg = lf[~lf.is_holiday].groupby(["dow", "hour"])["load_kw"].mean().reset_index()
    reg["day"] = reg["dow"].map(dict(enumerate(DOW)))
    hol = lf[lf.is_holiday].groupby("hour")["load_kw"].mean().reset_index().assign(day="Holiday", dow=7)
    return pd.concat([reg, hol])[["day", "dow", "hour", "load_kw"]].round(3)


def load_vs_temperature(lf: pd.DataFrame, bin_c: float = 2.0) -> tuple[pd.DataFrame, dict]:
    d = lf.dropna(subset=["load_kw", "temp_c"]).copy()
    work = (d.dow < 5) & ~d.is_holiday & d.hour.between(7, 16)
    d["regime"] = np.where(work, "working_hours", np.where(d.hour.between(7, 16), "weekend_daytime", "night"))
    d.loc[d.hour.isin(list(range(0, 6)) + [22, 23]), "regime"] = "night"
    d["temp_bin"] = (np.floor(d.temp_c / bin_c) * bin_c).astype(int)
    b = d.groupby(["regime", "temp_bin"]).agg(load_kw=("load_kw", "mean"), n=("load_kw", "size"),
                                              share_negative=("load_kw", lambda x: float((x < 0).mean())))
    corr = {r: float(g.load_kw.corr(g.temp_c)) for r, g in d.groupby("regime")}
    return b.reset_index().round(3), corr


def price_hour_month(db: Database, start: str, end: str, zone: str = "DE-LU") -> pd.DataFrame:
    p = db.query("SELECT ts_utc, price_eur_mwh FROM price_observations WHERE bidding_zone=? AND "
                 "product_kind='hourly_auction' AND ts_utc>=? AND ts_utc<?", (zone, start, end))
    t = _local(p)
    return p.assign(month=t.month, hour=t.hour, season=[SEASON[m] for m in t.month])


def negative_hours(prices: pd.DataFrame) -> pd.DataFrame:
    neg = prices[prices.price_eur_mwh < 0]
    return neg.groupby(["season", "hour"]).size().rename("negative_hours").reset_index()


def holdout_errors(db: Database, split_id: str) -> pd.DataFrame:
    df = db.query("SELECT m.kind, p.delivery_date, p.target_utc, p.lead_hours, p.yhat, p.y_actual "
                  "FROM demand_predictions p JOIN models m USING(model_id) "
                  "WHERE p.mode='holdout' AND p.split_id=? AND p.y_actual IS NOT NULL", (split_id,))
    t = _local(df, "target_utc")
    return df.assign(hour=t.hour, month=t.strftime("%Y-%m"), abs_err=(df.yhat - df.y_actual).abs(),
                     err=df.yhat - df.y_actual)


def rolling_errors(db: Database) -> pd.DataFrame:
    df = db.query("SELECT run_id, target_utc, lead_hours, yhat, y_actual FROM demand_predictions "
                  "WHERE run_id LIKE 'rolling-%' AND y_actual IS NOT NULL")
    if df.empty:
        return df
    t = _local(df, "target_utc")
    return df.assign(kind=df.run_id.str.removeprefix("rolling-"), month=t.strftime("%Y-%m"),
                     abs_err=(df.yhat - df.y_actual).abs())


def run_all(db: Database, factory_id: str, demand_split: str, price_window: tuple[str, str], out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    lf = load_frame(db, factory_id)
    s: dict = {}

    a = acf(lf.set_index(pd.to_datetime(lf.ts_utc, utc=True))["load_kw"])
    a.to_csv(out / "acf.csv", index=False)
    band = a[a.band != "other"]
    s["acf"] = {"lag_1": a.acf.iloc[0], "lag_24": a.acf.iloc[23], "lag_168": a.acf.iloc[167],
                "band_14_37_min": float(band.acf.min()), "band_14_37_min_lag": int(band.loc[band.acf.idxmin(), "lag_h"]),
                "band_14_37_max": float(band.acf.max()), "band_14_37_max_lag": int(band.loc[band.acf.idxmax(), "lag_h"])}

    hw = hour_weekday(lf)
    hw.to_csv(out / "load_hour_weekday.csv", index=False)
    s["holidays_in_data"] = sorted(str(d) for d in set(lf.date[lf.is_holiday]))

    tb, corr = load_vs_temperature(lf)
    tb.to_csv(out / "load_vs_temperature.csv", index=False)
    s["temperature_corr"] = corr

    pr = price_hour_month(db, *price_window)
    pr.groupby(["month", "hour"]).price_eur_mwh.mean().round(2).reset_index().to_csv(out / "price_hour_month.csv", index=False)
    nh = negative_hours(pr)
    nh.to_csv(out / "negative_price_hours.csv", index=False)
    s["negative_hours_by_season"] = nh.groupby("season").negative_hours.sum().to_dict()

    he = holdout_errors(db, demand_split)
    for g in ("lead_hours", "hour", "month"):
        t = he.pivot_table(index=g, columns="kind", values="abs_err", aggfunc="mean").round(3)
        t.to_csv(out / f"holdout_mae_by_{g}.csv")
    bias = he.pivot_table(index="month", columns="kind", values="err", aggfunc="mean").round(3)
    bias.to_csv(out / "holdout_bias_by_month.csv")
    s["holdout_mae_by_month"] = he.pivot_table(index="month", columns="kind", values="abs_err").round(3).to_dict()
    s["holdout_bias_by_month"] = bias.to_dict()

    re = rolling_errors(db)
    if not re.empty:
        r = re.pivot_table(index="month", columns="kind", values="abs_err", aggfunc="mean").round(3)
        r.to_csv(out / "rolling_mae_by_month.csv")
        s["rolling_mae_by_month"] = r.to_dict()

    lf["ym"] = lf.local.dt.strftime("%Y-%m")
    s["monthly_mean_load"] = lf.groupby("ym").load_kw.mean().round(2).to_dict()
    tr = db.query("SELECT trial_id, params_json, fit_mae, val_mae, selected FROM tuning_trials "
                  "WHERE split_id=? ORDER BY val_mae", (demand_split,))
    tr.to_csv(out / "tuning_trials_demand.csv", index=False)
    (out / "summary.json").write_text(json.dumps(s, indent=2, default=str))
    return s
