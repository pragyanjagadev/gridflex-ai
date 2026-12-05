"""Deterministic MILP scheduler: flexible loads + battery (DR §5). OR-Tools pywraplp."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp

from gridflex.config import FlexibleLoadConfig, ScenarioConfig
from gridflex.optimisation.costing import compute_costs
from gridflex.schemas import ScheduleInterval, ScheduleResult, SolveStatus
from gridflex.timeutils import local_hours

TZ = "Europe/Berlin"


@dataclass
class ProblemInputs:
    index: pd.DatetimeIndex          # UTC interval starts for the delivery day (23/24/25)
    base_load_kw: np.ndarray         # measured or forecast ETA main-board load
    price_eur_mwh: np.ndarray

    def __post_init__(self):
        n = len(self.index)
        if len(self.base_load_kw) != n or len(self.price_eur_mwh) != n:
            raise ValueError("inputs must be aligned to the delivery-day index")
        if np.isnan(self.base_load_kw).any() or np.isnan(self.price_eur_mwh).any():
            raise ValueError("NaN in optimiser inputs")

    @property
    def positions(self) -> list[int]:
        return local_hours(self.index, TZ)


def window_positions(fl: FlexibleLoadConfig, n: int) -> list[int]:
    return [t for t in range(n) if fl.window_start_hour <= t < min(fl.window_end_hour, n)]


def build_intervals(inp: ProblemInputs, flex: dict[str, np.ndarray], pc: np.ndarray, pdis: np.ndarray,
                    soc_end: np.ndarray | None, grid: np.ndarray) -> list[ScheduleInterval]:
    loc = inp.index.tz_convert(TZ)
    return [ScheduleInterval(
        start_utc=inp.index[t].to_pydatetime(), start_local=loc[t].isoformat(),
        price_eur_per_mwh=float(inp.price_eur_mwh[t]), base_load_kw=float(inp.base_load_kw[t]),
        flexible_loads_kw={k: float(v[t]) for k, v in flex.items()},
        battery_charge_kw=float(pc[t]), battery_discharge_kw=float(pdis[t]),
        soc_end_kwh=None if soc_end is None else float(soc_end[t]), grid_import_kw=float(grid[t]),
    ) for t in range(len(inp.index))]


def baseline_schedule(inp: ProblemInputs, sc: ScenarioConfig) -> ScheduleResult:
    """Fair baseline (DR §5.4): same loads at default fixed start, battery idle at initial SOC."""
    n = len(inp.index)
    flex = {}
    for fl in sc.flexible_loads:
        a = np.zeros(n)
        a[fl.baseline_start_hour: fl.baseline_start_hour + fl.duration_hours] = fl.power_kw
        flex[fl.name] = a
    total = sum(flex.values(), np.zeros(n))
    zeros = np.zeros(n)
    grid = inp.base_load_kw + total
    soc = np.full(n, sc.battery.soc_initial_kwh) if sc.battery.enabled else None
    costs = compute_costs(grid, inp.price_eur_mwh, total, zeros, zeros, sc)
    return ScheduleResult(label="baseline", intervals=build_intervals(inp, flex, zeros, zeros, soc, grid), costs=costs)


def solve(inp: ProblemInputs, sc: ScenarioConfig) -> tuple[SolveStatus, ScheduleResult | None, dict]:
    n, dt = len(inp.index), sc.interval_hours
    cap = sc.site.effective_cap_kw
    meta = {"backend": sc.solver.backend, "time_limit_s": sc.solver.time_limit_s,
            "relative_mip_gap": sc.solver.relative_mip_gap, "num_threads": sc.solver.num_threads}

    over = [t for t in range(n) if inp.base_load_kw[t] > cap + 1e-9]
    if over:  # D-19: typed status, not a solver failure
        meta["hours_over_cap"] = [inp.index[t].isoformat() for t in over]
        return SolveStatus.INFEASIBLE_BASE_LOAD_EXCEEDS_CAP, None, meta

    s = pywraplp.Solver.CreateSolver(sc.solver.backend)
    if s is None:
        meta["error"] = f"solver backend {sc.solver.backend} unavailable"
        return SolveStatus.ERROR, None, meta
    s.SetTimeLimit(int(sc.solver.time_limit_s * 1000))
    s.SetNumThreads(sc.solver.num_threads)
    inf = s.infinity()

    # ---- flexible loads ----
    flex_expr: dict[str, list] = {}
    for fl in sc.flexible_loads:
        win = window_positions(fl, n)
        if fl.interruptible:
            on = {t: s.BoolVar(f"on_{fl.name}_{t}") for t in win}
            s.Add(sum(on.values()) == fl.duration_hours)
            run = [on.get(t, 0) for t in range(n)]
        else:
            starts = [st for st in win if st + fl.duration_hours - 1 in win]
            if not starts:
                return SolveStatus.INFEASIBLE, None, meta | {"error": f"{fl.name}: no feasible start"}
            y = {st: s.BoolVar(f"start_{fl.name}_{st}") for st in starts}
            s.Add(sum(y.values()) == 1)
            run = [sum(y[st] for st in starts if st <= t < st + fl.duration_hours) for t in range(n)]
        flex_expr[fl.name] = [fl.power_kw * r for r in run]

    # ---- battery with mandatory binary exclusivity (DR §5.3) ----
    b = sc.battery
    if b.enabled:
        pc = [s.NumVar(0, b.p_charge_max_kw, f"pc_{t}") for t in range(n)]
        pd_ = [s.NumVar(0, b.p_discharge_max_kw, f"pd_{t}") for t in range(n)]
        zc = [s.BoolVar(f"zc_{t}") for t in range(n)]
        zd = [s.BoolVar(f"zd_{t}") for t in range(n)]
        soc = [s.NumVar(b.soc_min_kwh, b.soc_max_kwh, f"soc_{t}") for t in range(n)]  # SOC at END of t
        for t in range(n):
            s.Add(zc[t] + zd[t] <= 1)
            s.Add(pc[t] <= b.p_charge_max_kw * zc[t])
            s.Add(pd_[t] <= b.p_discharge_max_kw * zd[t])
            prev = b.soc_initial_kwh if t == 0 else soc[t - 1]
            s.Add(soc[t] == prev + b.eta_charge * pc[t] * dt - pd_[t] * dt / b.eta_discharge)
        if b.terminal_policy == "at_least_initial":
            s.Add(soc[n - 1] >= b.soc_initial_kwh)
        elif b.terminal_policy == "equal_initial":
            s.Add(soc[n - 1] == b.soc_initial_kwh)
    else:
        pc = pd_ = [0.0] * n
        soc = None

    # ---- grid balance, cap, export (D-21) ----
    # Base load is NET of on-site generation and can be negative (measured export). Without
    # export permission, battery/flex may not push net export below the measured base export.
    grid = []
    for t in range(n):
        lb = -inf if sc.site.allow_export else min(0.0, float(inp.base_load_kw[t]))
        g = s.NumVar(lb, cap, f"grid_{t}")
        s.Add(g == float(inp.base_load_kw[t]) + sum(flex_expr[k][t] for k in flex_expr) + pc[t] - pd_[t])
        grid.append(g)

    # ---- objective ----
    energy = sum(float(inp.price_eur_mwh[t]) * dt / 1000.0 * grid[t] for t in range(n))  # spot net settlement
    obj = energy
    if sc.site.peak_penalty_eur_per_kw > 0:
        peak = s.NumVar(0, inf, "peak")
        excess = s.NumVar(0, inf, "peak_excess")
        for t in range(n):
            s.Add(peak >= grid[t])
        s.Add(excess >= peak - sc.site.billing_peak_to_date_kw)
        obj += sc.site.peak_penalty_eur_per_kw * excess
    if b.enabled:
        obj += b.throughput_cost_eur_per_kwh * dt * sum(pc[t] + pd_[t] for t in range(n))
    s.Minimize(obj)

    params = pywraplp.MPSolverParameters()
    params.SetDoubleParam(params.RELATIVE_MIP_GAP, sc.solver.relative_mip_gap)
    code = s.Solve(params)
    status = {pywraplp.Solver.OPTIMAL: SolveStatus.OPTIMAL, pywraplp.Solver.FEASIBLE: SolveStatus.FEASIBLE,
              pywraplp.Solver.INFEASIBLE: SolveStatus.INFEASIBLE}.get(code, SolveStatus.ERROR)
    meta |= {"solver_code": int(code), "wall_time_ms": int(s.wall_time()),
             "num_variables": s.NumVariables(), "num_constraints": s.NumConstraints()}
    if status not in (SolveStatus.OPTIMAL, SolveStatus.FEASIBLE):
        return status, None, meta
    meta["objective_eur"] = s.Objective().Value()

    def val(x):
        return x.solution_value() if hasattr(x, "solution_value") else float(x)

    def lin(expr):  # evaluate linear expression / constant
        return expr.solution_value() if hasattr(expr, "solution_value") else float(expr)

    flex_v = {k: np.array([round(lin(e), 9) for e in v]) for k, v in flex_expr.items()}
    pc_v = np.array([max(0.0, val(x)) for x in pc])
    pd_v = np.array([max(0.0, val(x)) for x in pd_])
    pc_v[pc_v < 1e-7] = 0.0
    pd_v[pd_v < 1e-7] = 0.0
    soc_v = np.array([val(x) for x in soc]) if soc is not None else None
    grid_v = np.array([val(g) for g in grid])
    total_flex = sum(flex_v.values(), np.zeros(n))
    costs = compute_costs(grid_v, inp.price_eur_mwh, total_flex, pc_v, pd_v, sc)
    return status, ScheduleResult(label="optimised", intervals=build_intervals(inp, flex_v, pc_v, pd_v, soc_v, grid_v),
                                  costs=costs), meta
