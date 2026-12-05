"""Application services: the deterministic core the API, UI and agent tools call."""
from __future__ import annotations

import uuid
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

from gridflex.config import ScenarioConfig, Settings, load_scenario
from gridflex.data.repository import DataNotLoadedError, Repository
from gridflex.db import Database, to_db_ts
from gridflex.forecasting.datasets import PRICE_FEATURE_VERSION
from gridflex.forecasting.features import FEATURE_VERSION, build_features
from gridflex.forecasting.price import price_features
from gridflex.forecasting.registry import load_active_model
from gridflex.forecasting.price_mode import select_price_mode
from gridflex.logging_setup import log_event
from gridflex.optimisation.costing import compute_costs
from gridflex.optimisation.milp import ProblemInputs, baseline_schedule, solve
from gridflex.optimisation.validator import validate_comparison, validate_schedule
from gridflex.schemas import (DemandForecast, FactoryContext, ForecastPoint, OptimisationResult, PriceMode,
                              PriceSeries, Provenance, SolveStatus)
from gridflex.state import RunStore
from gridflex.timeutils import TZ, default_origin_for, delivery_day_intervals, ensure_utc


class ModelNotTrainedError(RuntimeError):
    pass


class GridFlexService:
    def __init__(self, settings: Settings | None = None, scenario: ScenarioConfig | None = None):
        self.settings = settings or Settings.from_env()
        self.scenario = scenario or load_scenario(self.settings.scenario_path)
        sc = self.scenario
        self.db = Database(self.settings.db_path)
        self.repo = Repository(self.db)
        self.load = self.repo.load_series(sc.tenant_id, sc.factory_id)       # raises DataNotLoadedError
        self.prices = self.repo.price_series(sc.data.bidding_zone, "hourly_auction")
        self.load_prov = self.repo.load_provenance(sc.tenant_id, sc.factory_id)
        self.price_prov = self.repo.price_provenance(sc.data.bidding_zone)
        self.runs = RunStore(self.db)
        self._active: dict = {}

    # ---------- identity ----------
    def check_context(self, ctx: FactoryContext) -> None:
        if (ctx.tenant_id, ctx.factory_id) != (self.scenario.tenant_id, self.scenario.factory_id):
            raise PermissionError("factory not configured for this tenant")

    # ---------- models ----------
    def _model(self, target: str) -> dict:
        if target not in self._active:
            m = load_active_model(self.db, target, self.scenario.factory_id)
            if m is None:
                raise ModelNotTrainedError(f"no active {target} model; run `make data`")
            self._active[target] = m
        return self._active[target]

    def _check_out_of_sample(self, delivery: date) -> None:
        m = self._model("demand")
        if str(delivery) < m["test_first"]:
            raise ValueError(f"{delivery} is inside the training period (test starts {m['test_first']}); "
                             "forecasts there would be in-sample")

    # ---------- data ----------
    def available_delivery_dates(self) -> list[date]:
        """Out-of-sample delivery days: the test window of the active models."""
        m = self._model("demand")
        a, b = date.fromisoformat(m["test_first"]), date.fromisoformat(m["test_last"])
        return [a + pd.Timedelta(days=i) for i in range((b - a).days + 1)]

    def data_summary(self) -> dict:
        counts = {t: int(self.db.scalar(f"SELECT COUNT(*) FROM {t}")) for t in (
            "load_observations", "price_observations", "demand_train", "demand_test", "demand_predictions",
            "price_train", "price_test", "price_predictions", "optimisation_runs")}
        flags = self.db.query("SELECT quality_flag, COUNT(*) n FROM load_observations GROUP BY quality_flag")
        return {"load_provenance": self.load_prov.model_dump(), "price_provenance": self.price_prov.model_dump(),
                "load_start_utc": self.load.index.min().isoformat(), "load_end_utc": self.load.index.max().isoformat(),
                "load_quality_flags": dict(zip(flags["quality_flag"], flags["n"].astype(int))),
                "negative_load_hours": int((self.load < 0).sum()),
                "negative_price_hours": int((self.prices < 0).sum()), "table_rows": counts,
                "active_models": {t: {k: v for k, v in self._model(t).items() if k != "model"} for t in ("demand", "price")}}

    def _persist_predictions(self, table: str, run_id: str, model: dict, fver: str, ctx: FactoryContext,
                             delivery: date, origin: pd.Timestamp, targets: pd.DatetimeIndex, leads, yhat,
                             actual: pd.Series) -> None:
        self.db.insert_df(table, pd.DataFrame({
            "run_id": run_id, "mode": "backtest", "tenant_id": ctx.tenant_id, "factory_id": ctx.factory_id,
            "model_id": model["model_id"], "model_version": model["version"], "feature_version": fver,
            "split_id": model["split_id"], "delivery_date": str(delivery), "origin_utc": to_db_ts(origin),
            "target_utc": [to_db_ts(t) for t in targets], "target_local": targets.tz_convert(TZ).map(lambda t: t.isoformat()),
            "lead_hours": list(leads), "yhat": list(yhat), "y_actual": actual.reindex(targets).to_numpy()}), replace=True)

    # ---------- demand ----------
    def demand_forecast(self, ctx: FactoryContext, delivery: date, origin: pd.Timestamp | None = None) -> DemandForecast:
        self.check_context(ctx)
        self._check_out_of_sample(delivery)
        origin = ensure_utc(origin) if origin is not None else default_origin_for(delivery, self.scenario.forecast.origin_local_time)
        targets = delivery_day_intervals(delivery)
        if origin >= targets[0]:
            raise ValueError("forecast origin must precede delivery day")
        X = build_features(self.load, origin, targets, self.scenario.forecast.data_latency_hours)
        m = self._model("demand")
        yhat = m["model"].predict(X)  # net load: negative values are legitimate (CHP surplus)
        run_id = f"dem-{uuid.uuid4().hex[:10]}"
        self._persist_predictions("demand_predictions", run_id, m, FEATURE_VERSION, ctx, delivery, origin, targets,
                                  X["lead_hours"], yhat, self.load)
        loc = targets.tz_convert(TZ)
        log_event("demand_forecast", run_id=run_id, tenant=ctx.tenant_id, factory=ctx.factory_id, origin=origin.isoformat(),
                  delivery=str(delivery), model=m["model_id"], data_hash=self.load_prov.data_hash)
        return DemandForecast(
            tenant_id=ctx.tenant_id, factory_id=ctx.factory_id, delivery_date=delivery,
            origin_utc=origin.to_pydatetime(), origin_local=origin.tz_convert(TZ).isoformat(),
            model_version=f"{m['version']} ({m['model_id']})", feature_version=FEATURE_VERSION, provenance=self.load_prov,
            points=[ForecastPoint(target_start_utc=t.to_pydatetime(), target_start_local=l.isoformat(),
                                  lead_hours=float(X.loc[t, "lead_hours"]), value=round(float(v), 3))
                    for t, l, v in zip(targets, loc, yhat)])

    # ---------- price ----------
    def price_series(self, ctx: FactoryContext, delivery: date, decided_at: pd.Timestamp | None = None) -> PriceSeries:
        self.check_context(ctx)
        self._check_out_of_sample(delivery)
        sc = self.scenario
        decided_at = ensure_utc(decided_at) if decided_at is not None else default_origin_for(delivery, sc.forecast.origin_local_time)
        targets = delivery_day_intervals(delivery)
        loc = targets.tz_convert(TZ)
        mode, basis = select_price_mode(delivery, decided_at, self.prices, "backtest", sc.price.assumed_publication_local_time)

        def pts(vals, ref) -> list[ForecastPoint]:
            return [ForecastPoint(target_start_utc=t.to_pydatetime(), target_start_local=l.isoformat(),
                                  lead_hours=float((t - ref) / pd.Timedelta(hours=1)), value=round(float(v), 3))
                    for t, l, v in zip(targets, loc, vals)]

        # forecast always issued from the pre-publication origin, persisted, and preserved after actuals arrive
        fc_origin = min(decided_at, default_origin_for(delivery, sc.forecast.origin_local_time))
        m = self._model("price")
        X = price_features(self.prices, delivery, fc_origin, sc.price.assumed_publication_local_time)
        fc = m["model"].predict(X)
        self._persist_predictions("price_predictions", f"prc-{uuid.uuid4().hex[:10]}", m, PRICE_FEATURE_VERSION, ctx,
                                  delivery, fc_origin, targets, [(t - fc_origin) / pd.Timedelta(hours=1) for t in targets],
                                  fc, self.prices)
        common = dict(delivery_date=delivery, decided_at_utc=decided_at.to_pydatetime(), availability_basis=basis,
                      bidding_zone=sc.price.bidding_zone)
        if mode == PriceMode.ACTUAL:
            return PriceSeries(mode=mode, provenance=self.price_prov, points=pts(self.prices.reindex(targets), decided_at),
                               preserved_forecast=pts(fc, fc_origin), model_version=m["version"], **common)
        if mode == PriceMode.FORECAST:
            return PriceSeries(mode=mode, model_version=f"{m['version']} ({m['model_id']})",
                               provenance=Provenance(source="gridflex.forecasting.price", dataset_kind="scenario",
                                                     notes=f"forecast from origin {fc_origin.isoformat()}"),
                               points=pts(fc, fc_origin), **common)
        return PriceSeries(mode=mode, provenance=self.price_prov, points=[], **common)

    # ---------- optimisation ----------
    def optimise(self, ctx: FactoryContext, delivery: date, decided_at: pd.Timestamp | None = None,
                 base_load: str = "forecast") -> OptimisationResult:
        self.check_context(ctx)
        sc = self.scenario
        price = self.price_series(ctx, delivery, decided_at)
        run_id = uuid.uuid4().hex[:12]
        assumptions = self.assumptions(price, base_load)
        common = dict(run_id=run_id, tenant_id=ctx.tenant_id, factory_id=ctx.factory_id, scenario_id=sc.scenario_id,
                      delivery_date=delivery, price_mode=price.mode, assumptions=assumptions)
        if price.mode == PriceMode.UNAVAILABLE:
            r = OptimisationResult(status=SolveStatus.ERROR, solver={}, message="Prices unavailable/incomplete; "
                                   "recommendation withheld (DR §4.2).", **common)
            self.runs.save(r)
            return r
        targets = delivery_day_intervals(delivery)
        if base_load == "actual":
            bl = self.load.reindex(targets).to_numpy(dtype=float)
        else:
            bl = np.array([p.value for p in self.demand_forecast(ctx, delivery).points])
        inp = ProblemInputs(index=targets, base_load_kw=bl, price_eur_mwh=np.array([p.value for p in price.points]))

        base = baseline_schedule(inp, sc)
        status, opt, meta = solve(inp, sc)
        meta["data_hashes"] = {"load": self.load_prov.data_hash, "prices": self.price_prov.data_hash}
        checks = validate_schedule(base, inp, sc)
        baseline_ok = all(c.passed for c in checks)
        msg = ""
        if opt is not None:
            checks += validate_schedule(opt, inp, sc)
            checks += validate_comparison(base, opt, sc, meta.get("objective_eur"))
        valid = opt is not None and all(c.passed for c in checks)
        if not baseline_ok:
            msg = "Baseline infeasible - cannot serve as a fair comparator (DR §5.4); savings withheld."
        elif opt is None:
            msg = f"Optimiser returned {status.value}."
        elif not valid:
            msg = "Independent validation failed - schedule must not be presented as a recommendation."
        else:
            msg = "Validated scenario recommendation. Requires human review before any action."
        r = OptimisationResult(status=status, solver=meta, objective_eur=meta.get("objective_eur"),
                               baseline=base, optimised=opt, checks=checks, valid=valid, message=msg,
                               savings_eur=round(base.costs.total_eur - opt.costs.total_eur, 4) if valid else None,
                               **common)
        self.runs.save(r)
        log_event("optimise", run_id=run_id, tenant=ctx.tenant_id, factory=ctx.factory_id, delivery=str(delivery),
                  status=status.value, valid=valid, price_mode=price.mode.value, savings=r.savings_eur,
                  solver=meta.get("backend"), wall_ms=meta.get("wall_time_ms"))
        return r

    def ex_post(self, ctx: FactoryContext, r: OptimisationResult) -> dict:
        """D-14: hold decisions fixed, re-cost with ACTUAL load and ACTUAL prices."""
        self.check_context(ctx)
        if not (r.valid and r.baseline and r.optimised):
            return {"available": False, "reason": "no valid run"}
        targets = delivery_day_intervals(r.delivery_date)
        al = self.load.reindex(targets).to_numpy(dtype=float)
        ap = self.prices.reindex(targets).to_numpy(dtype=float)
        if np.isnan(al).any() or np.isnan(ap).any():  # e.g. the 25 h ETA gaps
            return {"available": False, "reason": "actual load or prices incomplete for delivery day"}
        out = {"available": True}
        for sched in (r.baseline, r.optimised):
            flex = np.array([sum(i.flexible_loads_kw.values()) for i in sched.intervals])
            pc = np.array([i.battery_charge_kw for i in sched.intervals])
            pdis = np.array([i.battery_discharge_kw for i in sched.intervals])
            grid = al + flex + pc - pdis
            c = compute_costs(grid, ap, flex, pc, pdis, self.scenario)
            out[sched.label] = c.model_dump() | {
                "cap_violations": int((grid > self.scenario.site.import_cap_kw + 1e-6).sum()),
                "added_export_hours": int((grid < np.minimum(0.0, al) - 1e-6).sum())}
        out["ex_post_savings_eur"] = round(out["baseline"]["total_eur"] - out["optimised"]["total_eur"], 4)
        out["planned_savings_eur"] = r.savings_eur
        return out

    def assumptions(self, price: PriceSeries | None = None, base_load: str = "forecast") -> list[str]:
        sc = self.scenario
        a = [
            f"Base load: {base_load} ETA main-board demand ({self.load_prov.dataset_kind} data).",
            "Flexible loads and battery are SCENARIO ASSUMPTIONS, not measured ETA equipment.",
            *[f"Flexible load '{f.name}': {f.power_kw} kW x {f.duration_hours} h, window "
              f"[{f.window_start_hour}:00, {f.window_end_hour}:00) local, "
              f"{'interruptible' if f.interruptible else 'contiguous'}, baseline start {f.baseline_start_hour}:00."
              for f in sc.flexible_loads],
            f"Grid import cap {sc.site.import_cap_kw} kW (planning headroom {sc.site.cap_headroom_kw} kW); "
            f"battery/flex-induced export {'allowed' if sc.site.allow_export else 'not allowed'}; measured base load is net "
            "of on-site generation and may be negative; net position settled at day-ahead spot price.",
            f"Peak penalty {sc.site.peak_penalty_eur_per_kw} EUR/kW above {sc.site.billing_peak_to_date_kw} kW.",
        ]
        if sc.battery.enabled:
            b = sc.battery
            a.append(f"Battery {b.capacity_kwh} kWh, {b.p_charge_max_kw}/{b.p_discharge_max_kw} kW, "
                     f"eta {b.eta_charge}/{b.eta_discharge}, SOC [{b.soc_min_kwh}, {b.soc_max_kwh}] start "
                     f"{b.soc_initial_kwh} kWh, terminal policy {b.terminal_policy}, throughput cost "
                     f"{b.throughput_cost_eur_per_kwh} EUR/kWh; binary charge/discharge exclusivity enforced.")
        if price is not None:
            a.append(f"Price mode: {price.mode.value} - {price.availability_basis}.")
        a.append("Savings are scenario-estimated against the defined baseline, NOT realised customer savings.")
        return a


@lru_cache(maxsize=1)
def _cached_service() -> GridFlexService:
    return GridFlexService()


def get_service() -> GridFlexService:
    try:
        return _cached_service()
    except (DataNotLoadedError, ModelNotTrainedError) as e:
        from fastapi import HTTPException
        raise HTTPException(503, f"{e}. Run `make data`.")
