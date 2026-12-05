from datetime import date

import numpy as np
import pytest

from gridflex.config import load_scenario
from gridflex.optimisation.milp import ProblemInputs, baseline_schedule, solve
from gridflex.optimisation.validator import validate_comparison, validate_schedule
from gridflex.schemas import SolveStatus
from gridflex.timeutils import delivery_day_intervals


def _inputs(d=date(2024, 7, 14), price=None, load=10.0):
    idx = delivery_day_intervals(d)
    n = len(idx)
    p = np.array(price if price is not None else [80 + 40 * np.sin(i / 3) for i in range(n)], dtype=float)
    return ProblemInputs(index=idx, base_load_kw=np.full(n, load), price_eur_mwh=p)


@pytest.fixture
def sc():
    return load_scenario()


def test_optimal_validated_and_cheaper_than_baseline(sc):
    inp = _inputs()
    base = baseline_schedule(inp, sc)
    status, opt, meta = solve(inp, sc)
    assert status == SolveStatus.OPTIMAL
    checks = validate_schedule(base, inp, sc) + validate_schedule(opt, inp, sc) + \
        validate_comparison(base, opt, sc, meta["objective_eur"])
    assert all(c.passed for c in checks), [c for c in checks if not c.passed]
    assert opt.costs.total_eur <= base.costs.total_eur + 1e-6


def test_negative_prices_never_simultaneous_charge_discharge(sc):
    n = 24
    price = [-150.0 if 10 <= i < 16 else 60.0 for i in range(n)]
    inp = _inputs(price=price)
    sc = sc.model_copy(deep=True)
    sc.battery.throughput_cost_eur_per_kwh = 0.0
    status, opt, _ = solve(inp, sc)
    assert status == SolveStatus.OPTIMAL
    for i in opt.intervals:
        assert not (i.battery_charge_kw > 1e-6 and i.battery_discharge_kw > 1e-6)
    assert all(c.passed for c in validate_schedule(opt, inp, sc))


def test_dst_days_solve(sc):
    for d in (date(2024, 10, 27), date(2025, 3, 30)):
        inp = _inputs(d)
        status, opt, _ = solve(inp, sc)
        assert status == SolveStatus.OPTIMAL
        assert len(opt.intervals) == len(inp.index)
        assert all(c.passed for c in validate_schedule(opt, inp, sc))


def test_base_load_over_cap_returns_typed_status(sc):
    inp = _inputs(load=sc.site.import_cap_kw + 1)
    status, opt, meta = solve(inp, sc)
    assert status == SolveStatus.INFEASIBLE_BASE_LOAD_EXCEEDS_CAP
    assert opt is None and meta["hours_over_cap"]


def test_same_flexible_energy_baseline_vs_optimised(sc):
    inp = _inputs()
    base = baseline_schedule(inp, sc)
    _, opt, _ = solve(inp, sc)
    assert abs(base.costs.flexible_energy_kwh - opt.costs.flexible_energy_kwh) < 1e-6
    assert base.costs.flexible_energy_kwh == sum(f.energy_kwh for f in sc.flexible_loads)


def test_terminal_soc_at_least_initial(sc):
    _, opt, _ = solve(_inputs(), sc)
    assert opt.intervals[-1].soc_end_kwh >= sc.battery.soc_initial_kwh - 1e-6


def test_degradation_cost_reduces_cycling(sc):
    inp = _inputs()
    lo, hi = sc.model_copy(deep=True), sc.model_copy(deep=True)
    lo.battery.throughput_cost_eur_per_kwh, hi.battery.throughput_cost_eur_per_kwh = 0.0, 0.05
    _, o_lo, _ = solve(inp, lo)
    _, o_hi, _ = solve(inp, hi)
    assert o_hi.costs.battery_throughput_kwh <= o_lo.costs.battery_throughput_kwh + 1e-6


def test_validator_catches_tampered_schedule(sc):
    inp = _inputs()
    _, opt, _ = solve(inp, sc)
    bad = opt.model_copy(deep=True)
    bad.intervals[5].battery_charge_kw = 50.0
    bad.intervals[5].battery_discharge_kw = 50.0
    failed = {c.name for c in validate_schedule(bad, inp, sc) if not c.passed}
    assert "optimised:battery.exclusivity" in failed
    assert "optimised:grid_balance" in failed or "optimised:battery.soc_transitions" in failed


def test_unit_conversion_energy_cost(sc):
    idx = delivery_day_intervals(date(2024, 7, 1))
    inp = ProblemInputs(index=idx, base_load_kw=np.full(24, 1000.0), price_eur_mwh=np.full(24, 100.0))
    s2 = sc.model_copy(deep=True)
    s2.flexible_loads, s2.battery.enabled, s2.site.import_cap_kw = [], False, 5000
    base = baseline_schedule(inp, s2)
    # 1000 kW * 24 h = 24 MWh * 100 EUR/MWh = 2400 EUR
    assert abs(base.costs.energy_eur - 2400.0) < 1e-9


def test_negative_base_load_feasible_and_no_battery_export(sc):
    """ETA base load is net of CHP and can be negative (D-21)."""
    idx = delivery_day_intervals(date(2025, 1, 15))
    base = np.array([-5.0 if h < 6 else 12.0 for h in range(24)])
    price = np.array([200.0 if h < 6 else 50.0 for h in range(24)])  # tempting to discharge into export
    inp = ProblemInputs(index=idx, base_load_kw=base, price_eur_mwh=price)
    status, opt, _ = solve(inp, sc)
    assert status == SolveStatus.OPTIMAL
    for i, b in zip(opt.intervals, base):
        assert i.grid_import_kw >= min(0.0, b) - 1e-6
    checks = validate_schedule(opt, inp, sc)
    assert all(c.passed for c in checks), [c for c in checks if not c.passed]
