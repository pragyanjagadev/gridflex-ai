"""Independent validator (DR §5.6). Recomputes everything from the returned schedule.

Deliberately does NOT reuse solver variables - only the published ScheduleResult, the
inputs and the scenario config.
"""
from __future__ import annotations

import numpy as np

from gridflex.config import ScenarioConfig
from gridflex.optimisation.costing import compute_costs
from gridflex.optimisation.milp import ProblemInputs, window_positions
from gridflex.schemas import ConstraintCheck, ScheduleResult

TOL = 1e-4


def _arrays(r: ScheduleResult, names: list[str]):
    iv = r.intervals
    return {
        "base": np.array([i.base_load_kw for i in iv]),
        "price": np.array([i.price_eur_per_mwh for i in iv]),
        "flex": {k: np.array([i.flexible_loads_kw.get(k, 0.0) for i in iv]) for k in names},
        "pc": np.array([i.battery_charge_kw for i in iv]),
        "pd": np.array([i.battery_discharge_kw for i in iv]),
        "soc": np.array([np.nan if i.soc_end_kwh is None else i.soc_end_kwh for i in iv]),
        "grid": np.array([i.grid_import_kw for i in iv]),
    }


def validate_schedule(r: ScheduleResult, inp: ProblemInputs, sc: ScenarioConfig) -> list[ConstraintCheck]:
    names = [f.name for f in sc.flexible_loads]
    a = _arrays(r, names)
    n, dt, b = len(inp.index), sc.interval_hours, sc.battery
    p = f"{r.label}:"
    checks: list[ConstraintCheck] = []

    def add(name, ok, detail=""):
        checks.append(ConstraintCheck(name=f"{p}{name}", passed=bool(ok), detail=detail))

    add("horizon_length", len(r.intervals) == n, f"{len(r.intervals)} vs {n}")
    add("inputs_unchanged", np.allclose(a["base"], inp.base_load_kw) and np.allclose(a["price"], inp.price_eur_mwh))
    total_flex = sum(a["flex"].values(), np.zeros(n))
    balance = a["base"] + total_flex + a["pc"] - a["pd"]
    add("grid_balance", np.allclose(a["grid"], balance, atol=1e-3), f"max dev {np.max(np.abs(a['grid'] - balance)):.2e}")
    add("import_cap", np.all(a["grid"] <= sc.site.import_cap_kw + TOL),
        f"peak {a['grid'].max():.2f} kW vs cap {sc.site.import_cap_kw} kW")
    if not sc.site.allow_export:
        floor = np.minimum(0.0, a["base"])
        add("no_added_export", np.all(a["grid"] >= floor - TOL),
            f"net grid never below measured base export (min margin {np.min(a['grid'] - floor):.3f} kW)")

    for fl in sc.flexible_loads:
        f = a["flex"][fl.name]
        win = set(window_positions(fl, n))
        on = [t for t in range(n) if f[t] > TOL]
        add(f"{fl.name}.window_and_deadline", all(t in win for t in on),
            f"on positions {on}, window [{fl.window_start_hour},{fl.window_end_hour})")
        add(f"{fl.name}.energy", abs(f.sum() * dt - fl.energy_kwh) < 1e-3, f"{f.sum() * dt:.3f} vs {fl.energy_kwh} kWh")
        add(f"{fl.name}.fixed_power", all(abs(f[t] - fl.power_kw) < 1e-3 for t in on))
        if not fl.interruptible:
            add(f"{fl.name}.contiguous", on == list(range(on[0], on[0] + len(on))) if on else False)

    if b.enabled:
        add("battery.power_limits", np.all(a["pc"] <= b.p_charge_max_kw + TOL) and np.all(a["pd"] <= b.p_discharge_max_kw + TOL)
            and np.all(a["pc"] >= -TOL) and np.all(a["pd"] >= -TOL))
        both = [t for t in range(n) if a["pc"][t] > TOL and a["pd"][t] > TOL]
        add("battery.exclusivity", not both, f"simultaneous at {both}" if both else "")
        soc = a["soc"]
        add("battery.soc_bounds", np.all(soc >= b.soc_min_kwh - TOL) and np.all(soc <= b.soc_max_kwh + TOL),
            f"range [{np.nanmin(soc):.2f}, {np.nanmax(soc):.2f}]")
        prev = np.concatenate([[b.soc_initial_kwh], soc[:-1]])
        expected = prev + b.eta_charge * a["pc"] * dt - a["pd"] * dt / b.eta_discharge
        add("battery.soc_transitions", np.allclose(soc, expected, atol=1e-3),
            f"max dev {np.max(np.abs(soc - expected)):.2e}")
        if b.terminal_policy == "at_least_initial":
            add("battery.terminal_soc", soc[-1] >= b.soc_initial_kwh - TOL, f"{soc[-1]:.2f} >= {b.soc_initial_kwh}")
        elif b.terminal_policy == "equal_initial":
            add("battery.terminal_soc", abs(soc[-1] - b.soc_initial_kwh) < 1e-3)

    recomputed = compute_costs(a["grid"], inp.price_eur_mwh, total_flex, a["pc"], a["pd"], sc)
    add("cost_recomputed", abs(recomputed.total_eur - r.costs.total_eur) < 1e-3,
        f"recomputed {recomputed.total_eur:.4f} vs reported {r.costs.total_eur:.4f} EUR")
    return checks


def validate_comparison(base: ScheduleResult, opt: ScheduleResult, sc: ScenarioConfig,
                        objective_eur: float | None) -> list[ConstraintCheck]:
    """Fair-accounting checks between baseline and optimised (DR §5.4)."""
    names = [f.name for f in sc.flexible_loads]
    a, o = _arrays(base, names), _arrays(opt, names)
    checks = [
        ConstraintCheck(name="compare:same_base_load", passed=bool(np.allclose(a["base"], o["base"]))),
        ConstraintCheck(name="compare:same_prices", passed=bool(np.allclose(a["price"], o["price"]))),
        ConstraintCheck(name="compare:same_flexible_energy",
                        passed=abs(base.costs.flexible_energy_kwh - opt.costs.flexible_energy_kwh) < 1e-3,
                        detail=f"{base.costs.flexible_energy_kwh:.3f} vs {opt.costs.flexible_energy_kwh:.3f} kWh"),
    ]
    if sc.battery.enabled:
        checks.append(ConstraintCheck(
            name="compare:battery_boundary_equivalent",
            passed=bool(o["soc"][-1] >= sc.battery.soc_initial_kwh - TOL and abs(a["soc"][-1] - sc.battery.soc_initial_kwh) < TOL)
            if sc.battery.terminal_policy != "free" else False,
            detail="baseline idle at initial SOC; optimised ends >= initial SOC"))
    if objective_eur is not None:
        checks.append(ConstraintCheck(name="compare:objective_matches_recomputed_cost",
                                      passed=abs(objective_eur - opt.costs.total_eur) < 1e-2,
                                      detail=f"solver {objective_eur:.4f} vs recomputed {opt.costs.total_eur:.4f}"))
    return checks
