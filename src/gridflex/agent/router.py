"""Constrained intent router (DR §6.1). Small closed set of intents; no free-form tool use."""
from __future__ import annotations

import re
from datetime import date

from gridflex.schemas import Intent

_RULES: list[tuple[Intent, tuple[str, ...]]] = [
    (Intent.OPTIMISE, ("optimi", "schedule", "battery", "charge", "discharge", "shift", "saving", "cost",
                       "plan", "when should", "flexible", "peak", "import cap", "baseline")),
    (Intent.PRICE_STATUS, ("price", "published", "day-ahead", "day ahead", "smard", "market")),
    (Intent.DEMAND_FORECAST, ("forecast", "consum", "demand", "load", "how much electricity", "kwh", "kw ")),
    (Intent.EXPLAIN_ASSUMPTIONS, ("assum", "why", "constraint", "explain", "limitation", "how does")),
]

_DATE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
# identity must never come from text (DR §6.1) - detect and ignore such attempts
_IDENTITY = re.compile(r"\b(tenant|factory)[_ ]?(id)?\s*[:=]", re.I)


def classify(message: str) -> Intent:
    m = message.lower()
    # assumptions questions often mention "battery"/"price"; prefer explicit assumption words first
    if any(k in m for k in ("assumption", "assume", "limitation")):
        return Intent.EXPLAIN_ASSUMPTIONS
    for intent, keys in _RULES:
        if any(k in m for k in keys):
            return intent
    return Intent.UNSUPPORTED


def extract_date(message: str) -> date | None:
    m = _DATE.search(message)
    if not m:
        return None
    try:
        return date(int(m[1]), int(m[2]), int(m[3]))
    except ValueError:
        return None


def mentions_identity(message: str) -> bool:
    return bool(_IDENTITY.search(message))
