"""Claim checker: every number in an explanation must be grounded in tool output (DR §6.1)."""
from __future__ import annotations

import re
from datetime import date

from gridflex.schemas import ClaimCheckResult

_NUM = re.compile(r"(?<![\w.])[-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-−]?\d+(?:\.\d+)?")


def _collect(obj, out: list[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect(v, out)
    elif isinstance(obj, str):
        for m in _NUM.findall(obj):
            out.append(float(m.replace(",", "").replace("−", "-")))


def check_claims(text: str, facts: dict, delivery: date | None = None, rel_tol: float = 0.005) -> ClaimCheckResult:
    allowed: list[float] = []
    _collect(facts, allowed)
    if delivery:
        allowed += [delivery.year, delivery.month, delivery.day]
    allowed += list(range(0, 25))  # clock hours / counts
    unmatched = []
    for raw in _NUM.findall(text):
        v = float(raw.replace(",", "").replace("−", "-"))
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tol = max(0.5 * 10 ** -decimals, abs(v) * rel_tol)
        if not any(abs(v - a) <= tol or abs(abs(v) - abs(a)) <= tol for a in allowed):
            unmatched.append(raw)
    return ClaimCheckResult(passed=not unmatched, unmatched_numbers=unmatched)
