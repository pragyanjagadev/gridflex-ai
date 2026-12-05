"""Typed contracts.

PROVISIONAL - DR §7 requires these to be frozen only after the Phase 0 profiling report.
Every payload carries tenant_id/factory_id, UTC timestamps and version metadata (DR §6.2).
"""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "0.1.0-provisional"


class FactoryContext(BaseModel):
    """Resolved server-side from authenticated credentials, never from request text."""
    tenant_id: str
    factory_id: str


class Provenance(BaseModel):
    source: str
    dataset_kind: Literal["real", "synthetic", "scenario"]
    data_hash: str | None = None
    license: str | None = None
    notes: str | None = None


# ---------- forecasts ----------
class ForecastPoint(BaseModel):
    target_start_utc: datetime
    target_start_local: str
    lead_hours: float
    value: float


class DemandForecast(BaseModel):
    schema_version: str = SCHEMA_VERSION
    tenant_id: str
    factory_id: str
    delivery_date: date
    origin_utc: datetime
    origin_local: str
    unit: Literal["kW"] = "kW"
    interval_hours: float = 1.0
    model_version: str
    feature_version: str
    provenance: Provenance
    points: list[ForecastPoint]


class PriceMode(str, Enum):
    FORECAST = "forecast"
    ACTUAL = "actual"
    UNAVAILABLE = "unavailable"


class PriceSeries(BaseModel):
    schema_version: str = SCHEMA_VERSION
    delivery_date: date
    mode: PriceMode
    unit: Literal["EUR/MWh"] = "EUR/MWh"
    bidding_zone: str = "DE-LU"
    product_duration_minutes: int = 60
    decided_at_utc: datetime
    availability_basis: str = Field(description="why this mode was selected (verified retrieval or backtest assumption)")
    model_version: str | None = None
    provenance: Provenance
    points: list[ForecastPoint]
    preserved_forecast: list[ForecastPoint] | None = Field(
        default=None, description="original forecast kept after actuals arrive (DR §4.2)")


# ---------- optimisation ----------
class SolveStatus(str, Enum):
    OPTIMAL = "optimal"
    FEASIBLE = "feasible"
    INFEASIBLE = "infeasible"
    INFEASIBLE_BASE_LOAD_EXCEEDS_CAP = "infeasible_base_load_exceeds_cap"
    ERROR = "error"


class ScheduleInterval(BaseModel):
    start_utc: datetime
    start_local: str
    price_eur_per_mwh: float
    base_load_kw: float = Field(description="measured/forecast ETA main-board NET load (negative = on-site generation surplus)")
    flexible_loads_kw: dict[str, float] = Field(description="scenario overlay loads (assumed)")
    battery_charge_kw: float
    battery_discharge_kw: float
    soc_end_kwh: float | None
    grid_import_kw: float = Field(description="net grid position kW; negative = export")


class CostBreakdown(BaseModel):
    energy_eur: float
    peak_eur: float
    degradation_eur: float
    total_eur: float
    peak_import_kw: float
    flexible_energy_kwh: float
    battery_throughput_kwh: float


class ConstraintCheck(BaseModel):
    name: str
    passed: bool
    detail: str = ""


class ScheduleResult(BaseModel):
    label: Literal["baseline", "optimised"]
    intervals: list[ScheduleInterval]
    costs: CostBreakdown


class OptimisationResult(BaseModel):
    schema_version: str = SCHEMA_VERSION
    run_id: str
    tenant_id: str
    factory_id: str
    scenario_id: str
    delivery_date: date
    price_mode: PriceMode
    status: SolveStatus
    solver: dict
    objective_eur: float | None = None
    baseline: ScheduleResult | None = None
    optimised: ScheduleResult | None = None
    savings_eur: float | None = Field(default=None, description="scenario-estimated, NOT realised savings")
    checks: list[ConstraintCheck] = []
    valid: bool = False
    assumptions: list[str] = []
    message: str = ""


# ---------- agent ----------
class Intent(str, Enum):
    DEMAND_FORECAST = "demand_forecast"
    PRICE_STATUS = "price_status"
    OPTIMISE = "optimise"
    EXPLAIN_ASSUMPTIONS = "explain_assumptions"
    UNSUPPORTED = "unsupported"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    delivery_date: date | None = None


class ClaimCheckResult(BaseModel):
    passed: bool
    unmatched_numbers: list[str] = []


class ChatResponse(BaseModel):
    intent: Intent
    delivery_date: date | None
    answer: str
    explainer: Literal["llm", "template"]
    claim_check: ClaimCheckResult
    tool_output: dict | None = None
    requires_human_approval: bool = True
