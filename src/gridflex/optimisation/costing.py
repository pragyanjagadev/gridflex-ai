"""Single cost definition shared by baseline, optimiser reporting and validator (DR §5.1)."""
from __future__ import annotations

import numpy as np

from gridflex.config import ScenarioConfig
from gridflex.schemas import CostBreakdown


def compute_costs(grid_kw: np.ndarray, price_eur_mwh: np.ndarray, flex_kw_total: np.ndarray,
                  charge_kw: np.ndarray, discharge_kw: np.ndarray, sc: ScenarioConfig) -> CostBreakdown:
    dt = sc.interval_hours
    # kW * h = kWh ; /1000 -> MWh ; * EUR/MWh -> EUR
    energy = float(np.sum(grid_kw * dt / 1000.0 * price_eur_mwh))
    peak = float(np.max(grid_kw)) if len(grid_kw) else 0.0
    peak_cost = sc.site.peak_penalty_eur_per_kw * max(0.0, peak - sc.site.billing_peak_to_date_kw)
    throughput = float(np.sum((charge_kw + discharge_kw) * dt))
    deg = sc.battery.throughput_cost_eur_per_kwh * throughput if sc.battery.enabled else 0.0
    return CostBreakdown(energy_eur=round(energy, 6), peak_eur=round(peak_cost, 6),
                         degradation_eur=round(deg, 6), total_eur=round(energy + peak_cost + deg, 6),
                         peak_import_kw=round(peak, 6), flexible_energy_kwh=round(float(np.sum(flex_kw_total * dt)), 6),
                         battery_throughput_kwh=round(throughput, 6))
