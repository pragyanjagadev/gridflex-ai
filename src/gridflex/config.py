"""Scenario and runtime configuration (all asset values are scenario assumptions, DR §3.5)."""
from __future__ import annotations

import os
from pathlib import Path
from datetime import date
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class SiteConfig(BaseModel):
    import_cap_kw: float = Field(gt=0)
    cap_headroom_kw: float = Field(default=0.0, ge=0)
    allow_export: bool = False  # False: battery/flex may not INCREASE net export beyond measured base-load export (D-21)
    export_settlement: Literal["spot"] = "spot"  # net position settled at day-ahead price (scenario assumption)
    peak_penalty_eur_per_kw: float = Field(default=0.0, ge=0)
    billing_peak_to_date_kw: float = Field(default=0.0, ge=0)

    @property
    def effective_cap_kw(self) -> float:
        return self.import_cap_kw - self.cap_headroom_kw


class FlexibleLoadConfig(BaseModel):
    name: str
    power_kw: float = Field(gt=0)
    duration_hours: int = Field(gt=0)
    window_start_hour: int = Field(ge=0, le=24)
    window_end_hour: int = Field(ge=0, le=25)
    interruptible: bool = False
    baseline_start_hour: int = Field(ge=0, le=24)

    @model_validator(mode="after")
    def _check(self) -> "FlexibleLoadConfig":
        if self.window_end_hour - self.window_start_hour < self.duration_hours:
            raise ValueError(f"{self.name}: window shorter than duration")
        if not (self.window_start_hour <= self.baseline_start_hour
                and self.baseline_start_hour + self.duration_hours <= self.window_end_hour):
            raise ValueError(f"{self.name}: baseline schedule outside permitted window")
        return self

    @property
    def energy_kwh(self) -> float:
        return self.power_kw * self.duration_hours


class BatteryConfig(BaseModel):
    enabled: bool = True
    capacity_kwh: float = Field(gt=0)
    p_charge_max_kw: float = Field(gt=0)
    p_discharge_max_kw: float = Field(gt=0)
    eta_charge: float = Field(gt=0, le=1)
    eta_discharge: float = Field(gt=0, le=1)
    soc_min_kwh: float = Field(ge=0)
    soc_max_kwh: float = Field(gt=0)
    soc_initial_kwh: float = Field(ge=0)
    terminal_policy: Literal["at_least_initial", "equal_initial", "free"] = "at_least_initial"
    throughput_cost_eur_per_kwh: float = Field(default=0.02, ge=0)

    @model_validator(mode="after")
    def _check(self) -> "BatteryConfig":
        if not (0 <= self.soc_min_kwh <= self.soc_initial_kwh <= self.soc_max_kwh <= self.capacity_kwh):
            raise ValueError("battery SOC bounds must satisfy 0<=min<=initial<=max<=capacity")
        return self


class PriceConfig(BaseModel):
    assumed_publication_local_time: str = "12:57"
    bidding_zone: str = "DE-LU"


class SplitConfig(BaseModel):
    first_delivery: date
    test_first_delivery: date
    last_delivery: date
    validation_weeks: int = Field(default=8, ge=2)  # inner fold at the end of train, for tuning only

    @model_validator(mode="after")
    def _order(self) -> "SplitConfig":
        if not self.first_delivery < self.test_first_delivery <= self.last_delivery:
            raise ValueError("split dates must satisfy first < test_first <= last")
        return self


class ForecastConfig(BaseModel):
    origin_local_time: str = "10:00"
    data_latency_hours: int = Field(default=0, ge=0)
    split: SplitConfig


class DataConfig(BaseModel):
    eta_file: str = "PTW_TU_Darmstadt_ETA_LVMDB.csv"
    paired_start_local: date
    paired_end_local: date  # exclusive
    bidding_zone: str = "DE-LU"


class SolverConfig(BaseModel):
    backend: str = "SCIP"
    time_limit_s: float = 30
    relative_mip_gap: float = 1e-6
    num_threads: int = 1


class ScenarioConfig(BaseModel):
    scenario_id: str
    tenant_id: str
    factory_id: str
    timezone: str = "Europe/Berlin"
    interval_hours: float = 1.0
    site: SiteConfig
    flexible_loads: list[FlexibleLoadConfig] = []
    battery: BatteryConfig
    data: DataConfig
    price: PriceConfig = PriceConfig()
    forecast: ForecastConfig
    solver: SolverConfig = SolverConfig()


class Settings(BaseModel):
    data_dir: Path = PROJECT_ROOT / "data"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    db_path: Path = PROJECT_ROOT / "data" / "gridflex.sqlite"
    scenario_path: Path = PROJECT_ROOT / "configs" / "scenario.yaml"
    api_keys_path: Path = PROJECT_ROOT / "configs" / "api_keys.yaml"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = ""
    llm_api_key: str = "ollama"

    @classmethod
    def from_env(cls) -> "Settings":
        def p(name: str, default: Path) -> Path:
            v = os.getenv(name)
            return (PROJECT_ROOT / v) if v and not os.path.isabs(v) else Path(v) if v else default

        base = cls()
        return cls(
            data_dir=p("GRIDFLEX_DATA_DIR", base.data_dir),
            raw_dir=p("GRIDFLEX_RAW_DIR", base.raw_dir),
            db_path=p("GRIDFLEX_DB", base.db_path),
            scenario_path=p("GRIDFLEX_SCENARIO", base.scenario_path),
            api_keys_path=p("GRIDFLEX_API_KEYS", base.api_keys_path),
            llm_base_url=os.getenv("GRIDFLEX_LLM_BASE_URL", base.llm_base_url),
            llm_model=os.getenv("GRIDFLEX_LLM_MODEL", base.llm_model),
            llm_api_key=os.getenv("GRIDFLEX_LLM_API_KEY", base.llm_api_key),
        )


def load_scenario(path: Path | str | None = None) -> ScenarioConfig:
    path = Path(path) if path else Settings.from_env().scenario_path
    with open(path) as f:
        return ScenarioConfig.model_validate(yaml.safe_load(f))
