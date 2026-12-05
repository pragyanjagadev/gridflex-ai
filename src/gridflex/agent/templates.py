"""Deterministic templated explanations - the default explainer and the LLM fallback (D-20)."""
from __future__ import annotations

from gridflex.schemas import Intent


def render(intent: Intent, f: dict) -> str:
    if intent == Intent.DEMAND_FORECAST:
        return (f"Demand forecast for {f['delivery_date']} ({f['intervals']} hourly intervals), issued at "
                f"{f['origin_local']} with lead times {f['lead_hours_min']}-{f['lead_hours_max']} h: expected "
                f"consumption {f['total_energy_kwh']} kWh, mean {f['mean_kw']} kW, peak {f['peak_kw']} kW at "
                f"{f['peak_local_time']} local. Model {f['model_version']} on {f['data_kind']} data.")
    if intent == Intent.PRICE_STATUS:
        s = f"Prices for {f['delivery_date']} are in **{f['mode']}** mode ({f['basis']})."
        if "mean_eur_mwh" in f:
            s += (f" Range {f['min_eur_mwh']} EUR/MWh at {f['min_local_time']} to {f['max_eur_mwh']} EUR/MWh at "
                  f"{f['max_local_time']}, mean {f['mean_eur_mwh']} EUR/MWh; {f['negative_hours']} negative-price hours.")
        return s
    if intent == Intent.OPTIMISE:
        if not f.get("valid"):
            return f"No recommendation for {f['delivery_date']}: {f['message']} Failed checks: {f['failed_checks'] or 'none'}."
        fl = "; ".join(f"{k}: {', '.join(v)}" for k, v in f["flexible_load_hours"].items())
        return (f"Scenario plan for {f['delivery_date']} (price mode: {f['price_mode']}). Baseline cost "
                f"{f['baseline_total_eur']} EUR vs optimised {f['optimised_total_eur']} EUR -> scenario-estimated "
                f"savings {f['scenario_estimated_savings_eur']} EUR (not realised savings). Peak import "
                f"{f['baseline_peak_kw']} -> {f['optimised_peak_kw']} kW (cap {f['import_cap_kw']} kW). "
                f"Flexible loads run at {fl}. Battery charges at {', '.join(f['battery_charge_hours']) or 'none'}, "
                f"discharges at {', '.join(f['battery_discharge_hours']) or 'none'} "
                f"(throughput {f['battery_throughput_kwh']} kWh, degradation {f['degradation_eur']} EUR). "
                f"Independent validator: {f['checks_passed']}/{f['checks_total']} checks passed. "
                f"Flexible loads and battery are scenario assumptions; human review required before acting.")
    if intent == Intent.EXPLAIN_ASSUMPTIONS:
        return "Key assumptions:\n" + "\n".join(f"- {a}" for a in f["assumptions"])
    return ("I can help with: next-day demand forecast, day-ahead price status, optimised flexible-load and "
            "battery schedule, and the scenario assumptions. Include a delivery date as YYYY-MM-DD.")
