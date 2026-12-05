"""OpenAI-compatible chat client (Ollama by default). Optional - returns None when unset/unreachable."""
from __future__ import annotations

import httpx

from gridflex.config import Settings

SYSTEM = (
    "You are GridFlex AI, an energy analyst assistant for a factory Energy Manager. "
    "Explain ONLY the facts in the provided JSON. Never invent, alter or compute new numbers; "
    "copy numbers exactly as given. State that savings are scenario-estimated, not realised. "
    "State that flexible loads and battery are scenario assumptions. Recommend human review. "
    "Be concise (max 150 words)."
)


def explain_with_llm(settings: Settings, question: str, facts_json: str) -> str | None:
    if not settings.llm_model:
        return None
    try:
        r = httpx.post(f"{settings.llm_base_url.rstrip('/')}/chat/completions", timeout=60,
                       headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                       json={"model": settings.llm_model, "temperature": 0,
                             "messages": [{"role": "system", "content": SYSTEM},
                                          {"role": "user", "content": f"Question: {question}\n\nFACTS:\n{facts_json}"}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except (httpx.HTTPError, KeyError, IndexError, ValueError):
        return None
