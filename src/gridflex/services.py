"""Application services: the deterministic core the API, UI and agent tools call."""
from __future__ import annotations

import uuid
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

from gridflex.config import ScenarioConfig, Settings, load_scenario
from gridflex.data.store import DataStore
from gridflex.data.synthetic import synthetic_load, synthetic_prices
from gridflex.forecasting.demand import GBMDirectModel, training_rows
from gridflex.forecasting.features import FEATURE_VERSION, build_features
from gridflex.forecasting.price import PriceForecaster, latest_published_day
from gridflex.forecasting.price_mode import select_price_mode
from gridflex.logging_setup import log_event
from gridflex.optimisation.costing import compute_costs
from gridflex.optimisation.milp import ProblemInputs, baseline_schedule, solve
from gridflex.optimisation.validator import validate_comparison, validate_schedule
from gridflex.schemas import (DemandForecast, FactoryContext, ForecastPoint, OptimisationResult, PriceMode,
                              PriceSeries, Provenance, SolveStatus)
from gridflex.state import RunStore
from gridflex.timeutils import TZ, default_origin_for, delivery_day_intervals, ensure_utc


def bootstrap_synthetic(store: DataStore) -> None:
    store.write("load", synthetic_load(), Provenance(
        source="gridflex.data.synthetic", dataset_kind="synthetic",
        notes="SYNTHETIC development stand-in for ETA main-board load. Not real data."))
    store.write("prices", synthetic_prices(), Provenance(
        source="gridflex.data.synthetic", dataset_kind="synthetic",
        notes="SYNTHETIC development stand-in for SMARD DE-LU day-ahead prices. Not market data."))


class GridFlexService:
    def __init__(self, settings: Settings | None = None, scenario: ScenarioConfig | None = None):
        self.settings = settings or Settings.from_env()
        self.scenario = scenario or load_scenario(self.settings.scenario_path)
        self.store = DataStore(self.settings.data_dir)
        if not self.store.exists():
            bootstrap_synthetic(self.store)
        self.load = self.store.read("load")["load_kw"]
        self.prices = self.store.read("prices")["price_eur_mwh"]
        self.load_prov = self.store.provenance("load")
        self.price_prov = self.store.provenance("prices")
        self.runs = RunStore(self.settings.state_db)
        self._rows: pd.DataFrame | None = None
        self._models: dict = {}

    # ---------- identity ----------
    def check_context(self, ctx: FactoryContext) -> None:
        if (ctx.tenant_id, ctx.factory_id) != (self.scenario.tenant_id, self.scenario.factory_id):
            raise PermissionError("factory not configured for this tenant")

    # ---------- data ----------
    def available_delivery_dates(self) -> list[date]:
        loc = self.load.dropna().index.tz_convert(TZ)
        days = sorted(set(loc.date))
        return days[8:-1]  # need >=7 days of history; last day may be partial

    def data_summary(self) -> dict:
        return {"load_provenance": self.load_prov.model_dump(), "price_provenance": self.price_prov.model_dump(),
                "load_start_utc": self.load.index.min().isoformat(), "load_end_utc": self.load.index.max().isoformat(),
                "negative_price_hours": int((self.prices < 0).sum())}

    # ---------- demand ----------
    def _training_rows(self) -> pd.DataFrame:
        if self._rows is None:
            days = sorted(set(self.load.index.tz_convert(TZ).date))[8:]
            self._rows = training_rows(self.load, days, self.scenario.forecast.origin_local_time,
                                       self.scenario.forecast.data_latency_hours).dropna(subset=["y"])
        return self._rows

    def _demand_model(self, origin: pd.Timestamp) -> GBMDirectModel:
        key = ("demand", origin.normalize())
        if key not in self._models:
            rows = self._training_rows()
            cutoff = origin - pd.Timedelta(hours=1 + self.scenario.forecast.data_latency_hours)
            train = rows[rows.index < cutoff]
            if len(train) < 24 * 28:
                raise ValueError("insufficient training history before origin (need 28 days)")
            self._models[key] = GBMDirectModel().fit(train)
        return self._models[key]

    def demand_forecast(self, ctx: FactoryContext, delivery: date, origin: pd.Timestamp | None = None) -> DemandForecast:
        self.check_context(ctx)
        origin = ensure_utc(origin) if origin is not None else default_origin_for(delivery, self.scenario.forecast.origin_local_time)
        targets = delivery_day_intervals(delivery)
        if origin >= targets[0]:
            raise ValueError("forecast origin must precede delivery day")
        X = build_features(self.load, origin, targets, self.scenario.forecast.data_latency_hours)
        model = self._demand_model(origin)
        yhat = np.clip(model.predict(X), 0, None)
        loc = targets.tz_convert(TZ)
        log_event("demand_forecast", tenant=ctx.tenant_id, factory=ctx.factory_id, origin=origin.isoformat(),
                  delivery=str(delivery), model=model.version, data_hash=self.load_prov.data_hash)
        return DemandForecast(
            tenant_id=ctx.tenant_id, factory_id=ctx.factory_id, delivery_date=delivery,
            origin_utc=origin.to_pydatetime(), origin_local=origin.tz_convert(TZ).isoformat(),
            model_version=model.version, feature_version=FEATURE_VERSION, provenance=self.load_prov,
            points=[ForecastPoint(target_start_utc=t.to_pydatetime(), target_start_local=l.isoformat(),
                                  lead_hours=float(X.loc[t, "lead_hours"]), value=round(float(v), 3))
                    for t, l, v in zip(targets, loc, yhat)])

    # ---------- price ----------
    def _price_model(self, origin: pd.Timestamp) -> PriceForecaster:
        key = ("price", origin.normalize())
        if key not in self._models:
            last = latest_published_day(origin, self.scenario.price.assumed_publication_local_time)
            days = [d for d in sorted(set(self.prices.index.tz_convert(TZ).date)) if d <= last][8:]
            pf = PriceForecaster(self.scenario.price.assumed_publication_local_time,
                                 self.scenario.forecast.origin_local_time)
            if len(days) >= 28:
                pf.fit(self.prices.loc[: delivery_day_intervals(last)[-1]], days)
            self._models[key] = pf
        return self._models[key]

    def price_series(self, ctx: FactoryContext, delivery: date, decided_at: pd.Timestamp | None = None) -> PriceSeries:
        self.check_context(ctx)
        decided_at = ensure_utc(decided_at) if decided_at is not None else default_origin_for(
            delivery, self.scenario.forecast.origin_local_time)
        targets = delivery_day_intervals(delivery)
        loc = targets.tz_convert(TZ)
        mode, basis = select_price_mode(delivery, decided_at, self.prices, "backtest",
                                        self.scenario.price.assumed_publication_local_time)

        def pts(vals) -> list[ForecastPoint]:
            return [ForecastPoint(target_start_utc=t.to_pydatetime(), target_start_local=l.isoformat(),
                                  lead_hours=float((t - decided_at) / pd.Timedelta(hours=1)), value=round(float(v), 3))
                    for t, l, v in zip(targets, loc, vals)]

        # forecast is always produced from a pre-publication origin so it can be preserved/evaluated
        fc_origin = min(decided_at, default_origin_for(delivery, self.scenario.forecast.origin_local_time))
        pf = self._price_model(fc_origin)
        fc = pf.predict(self.prices, delivery, fc_origin)
        common = dict(delivery_date=delivery, decided_at_utc=decided_at.to_pydatetime(), availability_basis=basis,
                      bidding_zone=self.scenario.price.bidding_zone)
        if mode == PriceMode.ACTUAL:
            return PriceSeries(mode=mode, provenance=self.price_prov, points=pts(self.prices.reindex(targets)),
                               preserved_forecast=pts(fc), model_version=pf.version, **common)
        if mode == PriceMode.FORECAST:
            return PriceSeries(mode=mode, model_version=pf.version if pf.fitted else "naive-last-day",
                               provenance=Provenance(source="gridflex.forecasting.price", dataset_kind="scenario",
                                                     notes=f"forecast from origin {fc_origin.isoformat()}"),
                               points=pts(fc), **common)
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
        if np.isnan(al).any() or np.isnan(ap).any():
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
                "export_hours": int((grid < -1e-6).sum())}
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
            f"export {'allowed' if sc.site.allow_export else 'not allowed'}.",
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
def get_service() -> GridFlexService:
    return GridFlexService()
