"""SQLite application state: lightweight run metadata (DR §6)."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from gridflex.schemas import OptimisationResult


class RunStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._con() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, tenant_id TEXT, factory_id TEXT, scenario_id TEXT,
                delivery_date TEXT, created_at TEXT, status TEXT, valid INTEGER,
                savings_eur REAL, payload TEXT)""")

    def _con(self):
        return sqlite3.connect(self.path)

    def save(self, r: OptimisationResult) -> None:
        with self._con() as c:
            c.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (r.run_id, r.tenant_id, r.factory_id, r.scenario_id, str(r.delivery_date),
                       datetime.now(timezone.utc).isoformat(), r.status.value, int(r.valid),
                       r.savings_eur, r.model_dump_json()))

    def get(self, run_id: str, tenant_id: str, factory_id: str) -> OptimisationResult | None:
        with self._con() as c:
            row = c.execute("SELECT payload FROM runs WHERE run_id=? AND tenant_id=? AND factory_id=?",
                            (run_id, tenant_id, factory_id)).fetchone()
        return OptimisationResult.model_validate(json.loads(row[0])) if row else None

    def list(self, tenant_id: str, factory_id: str, limit: int = 20) -> list[dict]:
        with self._con() as c:
            rows = c.execute("SELECT run_id, delivery_date, created_at, status, valid, savings_eur FROM runs "
                             "WHERE tenant_id=? AND factory_id=? ORDER BY created_at DESC LIMIT ?",
                             (tenant_id, factory_id, limit)).fetchall()
        keys = ["run_id", "delivery_date", "created_at", "status", "valid", "savings_eur"]
        return [dict(zip(keys, r)) for r in rows]
