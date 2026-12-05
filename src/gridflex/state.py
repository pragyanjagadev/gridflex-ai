"""Optimisation run store (SQLite table optimisation_runs in the main database)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from gridflex.db import Database
from gridflex.schemas import OptimisationResult


class RunStore:
    def __init__(self, db: Database):
        self.db = db

    def save(self, r: OptimisationResult) -> None:
        with self.db.connect() as c:
            c.execute("INSERT OR REPLACE INTO optimisation_runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (r.run_id, r.tenant_id, r.factory_id, r.scenario_id, str(r.delivery_date),
                       datetime.now(timezone.utc).isoformat(), r.status.value, int(r.valid),
                       r.savings_eur, r.model_dump_json()))

    def get(self, run_id: str, tenant_id: str, factory_id: str) -> OptimisationResult | None:
        with self.db.connect() as c:
            row = c.execute("SELECT payload FROM optimisation_runs WHERE run_id=? AND tenant_id=? AND factory_id=?",
                            (run_id, tenant_id, factory_id)).fetchone()
        return OptimisationResult.model_validate(json.loads(row[0])) if row else None

    def list(self, tenant_id: str, factory_id: str, limit: int = 20) -> list[dict]:
        df = self.db.query("SELECT run_id, delivery_date, created_at, status, valid, savings_eur FROM optimisation_runs "
                           "WHERE tenant_id=? AND factory_id=? ORDER BY created_at DESC LIMIT ?",
                           (tenant_id, factory_id, limit))
        return df.to_dict("records")
