"""FastAPI app (DR §6). Identity resolved from X-API-Key server-side only (DR §6.1)."""
from __future__ import annotations

from datetime import date, datetime
from functools import lru_cache

import pandas as pd
import yaml
from fastapi import Depends, FastAPI, Header, HTTPException

from gridflex import __version__
from gridflex.agent.graph import run_agent
from gridflex.config import Settings
from gridflex.schemas import (ChatRequest, ChatResponse, DemandForecast, FactoryContext, OptimisationResult,
                              PriceSeries)
from gridflex.data.repository import DataNotLoadedError
from gridflex.services import GridFlexService, ModelNotTrainedError, get_service

app = FastAPI(title="GridFlex AI", version=__version__,
              description="Decision support only - no machine actuation, no market bidding.")


@lru_cache(maxsize=1)
def _api_keys() -> dict:
    with open(Settings.from_env().api_keys_path) as f:
        return yaml.safe_load(f) or {}


def resolve_context(x_api_key: str = Header(...)) -> FactoryContext:
    entry = _api_keys().get(x_api_key)
    if not entry:
        raise HTTPException(401, "invalid API key")
    return FactoryContext(**entry)


def _ts(v: datetime | None) -> pd.Timestamp | None:
    if v is None:
        return None
    if v.tzinfo is None:
        raise HTTPException(422, "timestamps must include a timezone offset")
    return pd.Timestamp(v)


def _guard(fn):
    try:
        return fn()
    except (DataNotLoadedError, ModelNotTrainedError) as e:
        raise HTTPException(503, f"{e}")
    except PermissionError as e:
        raise HTTPException(403, str(e))
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/v1/data/summary")
def data_summary(ctx: FactoryContext = Depends(resolve_context), svc: GridFlexService = Depends(get_service)) -> dict:
    return _guard(lambda: (svc.check_context(ctx), svc.data_summary())[1])


@app.get("/v1/forecast/demand", response_model=DemandForecast)
def demand(delivery_date: date, origin: datetime | None = None, ctx: FactoryContext = Depends(resolve_context),
           svc: GridFlexService = Depends(get_service)):
    return _guard(lambda: svc.demand_forecast(ctx, delivery_date, _ts(origin)))


@app.get("/v1/prices", response_model=PriceSeries)
def prices(delivery_date: date, decided_at: datetime | None = None, ctx: FactoryContext = Depends(resolve_context),
           svc: GridFlexService = Depends(get_service)):
    return _guard(lambda: svc.price_series(ctx, delivery_date, _ts(decided_at)))


@app.post("/v1/optimise", response_model=OptimisationResult)
def optimise(delivery_date: date, decided_at: datetime | None = None, base_load: str = "forecast",
             ctx: FactoryContext = Depends(resolve_context), svc: GridFlexService = Depends(get_service)):
    if base_load not in ("forecast", "actual"):
        raise HTTPException(422, "base_load must be 'forecast' or 'actual'")
    return _guard(lambda: svc.optimise(ctx, delivery_date, _ts(decided_at), base_load))


@app.get("/v1/forecast/splits")
def splits(ctx: FactoryContext = Depends(resolve_context), svc: GridFlexService = Depends(get_service)) -> list[dict]:
    return svc.db.query("SELECT * FROM split_definitions WHERE tenant_id=? AND factory_id=?",
                        (ctx.tenant_id, ctx.factory_id)).to_dict("records")


@app.get("/v1/forecast/evaluations")
def evaluations(grouping: str = "overall", ctx: FactoryContext = Depends(resolve_context),
                svc: GridFlexService = Depends(get_service)) -> list[dict]:
    if grouping not in ("overall", "lead_hours", "local_hour"):
        raise HTTPException(422, "grouping must be overall|lead_hours|local_hour")
    return svc.db.query("SELECT m.target, m.kind, m.model_id, m.is_active, e.partition, e.group_key, e.mae, e.rmse, e.n "
                        "FROM evaluations e JOIN models m USING(model_id) JOIN split_definitions s ON s.split_id=m.split_id "
                        "WHERE e.grouping=? AND s.tenant_id=? AND s.factory_id=?",
                        (grouping, ctx.tenant_id, ctx.factory_id)).to_dict("records")


@app.get("/v1/runs")
def runs(ctx: FactoryContext = Depends(resolve_context), svc: GridFlexService = Depends(get_service)) -> list[dict]:
    return svc.runs.list(ctx.tenant_id, ctx.factory_id)


@app.get("/v1/runs/{run_id}/ex-post")
def ex_post(run_id: str, ctx: FactoryContext = Depends(resolve_context), svc: GridFlexService = Depends(get_service)):
    r = svc.runs.get(run_id, ctx.tenant_id, ctx.factory_id)
    if r is None:
        raise HTTPException(404, "run not found")
    return _guard(lambda: svc.ex_post(ctx, r))


@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest, ctx: FactoryContext = Depends(resolve_context), svc: GridFlexService = Depends(get_service)):
    return _guard(lambda: run_agent(svc, ctx, req))
