"""Typed tools: thin, deterministic wrappers over services returning compact facts.

The LLM never sees solver internals and never produces numbers; it only rephrases these facts.
"""
from __future__ import annotations

from datetime import date

from gridflex.schemas import FactoryContext, Intent
from gridflex.services import GridFlexService


def _r(x, n=2):
    return None if x is None else round(float(x), n)


def tool_demand_forecast(svc: GridFlexService, ctx: FactoryContext, d: date) -> dict:
    f = svc.demand_forecast(ctx, d)
    vals = [p.value for p in f.points]
    peak_i = max(range(len(vals)), key=vals.__getitem__)
    return {"delivery_date": str(d), "origin_local": f.origin_local, "intervals": len(vals),
            "lead_hours_min": _r(f.points[0].lead_hours, 0), "lead_hours_max": _r(f.points[-1].lead_hours, 0),
            "total_energy_kwh": _r(sum(vals) * svc.scenario.interval_hours, 1),
            "mean_kw": _r(sum(vals) / len(vals), 1), "peak_kw": _r(vals[peak_i], 1),
            "peak_local_time": f.points[peak_i].target_start_local[11:16],
            "model_version": f.model_version, "data_kind": f.provenance.dataset_kind}


def tool_price_status(svc: GridFlexService, ctx: FactoryContext, d: date, decided_at=None) -> dict:
    p = svc.price_series(ctx, d, decided_at)
    vals = [x.value for x in p.points]
    out = {"delivery_date": str(d), "mode": p.mode.value, "basis": p.availability_basis,
           "model_version": p.model_version, "intervals": len(vals)}
    if vals:
        lo, hi = min(range(len(vals)), key=vals.__getitem__), max(range(len(vals)), key=vals.__getitem__)
        out |= {"min_eur_mwh": _r(vals[lo]), "min_local_time": p.points[lo].target_start_local[11:16],
                "max_eur_mwh": _r(vals[hi]), "max_local_time": p.points[hi].target_start_local[11:16],
                "mean_eur_mwh": _r(sum(vals) / len(vals)), "negative_hours": sum(v < 0 for v in vals)}
    return out


def tool_optimise(svc: GridFlexService, ctx: FactoryContext, d: date, decided_at=None) -> dict:
    r = svc.optimise(ctx, d, decided_at)
    out = {"run_id": r.run_id, "delivery_date": str(d), "status": r.status.value, "valid": r.valid,
           "price_mode": r.price_mode.value, "message": r.message,
           "failed_checks": [c.name for c in r.checks if not c.passed]}
    if r.valid and r.baseline and r.optimised:
        b, o = r.baseline.costs, r.optimised.costs
        flex_starts = {}
        for name in r.optimised.intervals[0].flexible_loads_kw:
            on = [i.start_local[11:16] for i in r.optimised.intervals if i.flexible_loads_kw[name] > 1e-6]
            flex_starts[name] = on
        charge = [i.start_local[11:16] for i in r.optimised.intervals if i.battery_charge_kw > 1e-6]
        dis = [i.start_local[11:16] for i in r.optimised.intervals if i.battery_discharge_kw > 1e-6]
        out |= {"baseline_total_eur": _r(b.total_eur), "optimised_total_eur": _r(o.total_eur),
                "scenario_estimated_savings_eur": _r(r.savings_eur),
                "baseline_peak_kw": _r(b.peak_import_kw, 1), "optimised_peak_kw": _r(o.peak_import_kw, 1),
                "import_cap_kw": svc.scenario.site.import_cap_kw,
                "degradation_eur": _r(o.degradation_eur), "battery_throughput_kwh": _r(o.battery_throughput_kwh, 1),
                "flexible_load_hours": flex_starts, "battery_charge_hours": charge, "battery_discharge_hours": dis,
                "checks_passed": sum(c.passed for c in r.checks), "checks_total": len(r.checks)}
    return out


def tool_assumptions(svc: GridFlexService, ctx: FactoryContext, d: date | None) -> dict:
    svc.check_context(ctx)
    return {"assumptions": svc.assumptions(), "data": svc.data_summary()["load_provenance"]["notes"]}


TOOLS = {Intent.DEMAND_FORECAST: tool_demand_forecast, Intent.PRICE_STATUS: tool_price_status,
         Intent.OPTIMISE: tool_optimise, Intent.EXPLAIN_ASSUMPTIONS: tool_assumptions}
