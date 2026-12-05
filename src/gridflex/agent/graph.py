"""Constrained agent workflow: route -> tool -> explain -> claim-check (DR §6, §6.1).

Uses LangGraph when installed; otherwise runs the identical fixed node sequence.
No ReAct loop: exactly one typed tool call per request.
"""
from __future__ import annotations

import json
from datetime import date
from typing import Any, TypedDict

from gridflex.agent import router
from gridflex.agent.claim_checker import check_claims
from gridflex.agent.llm import explain_with_llm
from gridflex.agent.templates import render
from gridflex.agent.tools import TOOLS
from gridflex.schemas import ChatRequest, ChatResponse, ClaimCheckResult, FactoryContext, Intent
from gridflex.services import GridFlexService


class AgentState(TypedDict, total=False):
    request: ChatRequest
    ctx: FactoryContext
    intent: Intent
    delivery_date: date | None
    facts: dict | None
    answer: str
    explainer: str
    claim: ClaimCheckResult
    error: str


def make_nodes(svc: GridFlexService):
    def route(s: AgentState) -> AgentState:
        msg = s["request"].message
        d = s["request"].delivery_date or router.extract_date(msg)
        if d is None:
            days = svc.available_delivery_dates()
            d = days[len(days) // 2]  # demo default within data coverage
        return {"intent": router.classify(msg), "delivery_date": d}

    def call_tool(s: AgentState) -> AgentState:
        if s["intent"] == Intent.UNSUPPORTED:
            return {"facts": None}
        try:
            return {"facts": TOOLS[s["intent"]](svc, s["ctx"], s["delivery_date"])}
        except (ValueError, KeyError) as e:
            return {"facts": None, "error": str(e)}

    def explain(s: AgentState) -> AgentState:
        if s.get("error"):
            return {"answer": f"Request could not be completed: {s['error']}", "explainer": "template"}
        template = render(s["intent"], s["facts"] or {})
        if s["facts"] is None:
            return {"answer": template, "explainer": "template"}
        llm = explain_with_llm(svc.settings, s["request"].message, json.dumps(s["facts"], default=str))
        return {"answer": llm or template, "explainer": "llm" if llm else "template"}

    def claim_check(s: AgentState) -> AgentState:
        res = check_claims(s["answer"], s.get("facts") or {}, s.get("delivery_date"))
        if not res.passed and s["explainer"] == "llm":
            # ungrounded numbers -> reject LLM text, fall back to deterministic template
            tmpl = render(s["intent"], s["facts"] or {})
            return {"answer": tmpl, "explainer": "template",
                    "claim": ClaimCheckResult(passed=check_claims(tmpl, s["facts"] or {}, s.get("delivery_date")).passed,
                                              unmatched_numbers=res.unmatched_numbers)}
        return {"claim": res}

    return route, call_tool, explain, claim_check


def build_runner(svc: GridFlexService):
    route, call_tool, explain, claim_check = make_nodes(svc)
    try:
        from langgraph.graph import END, StateGraph

        g = StateGraph(AgentState)
        g.add_node("route", route)
        g.add_node("tool", call_tool)
        g.add_node("explain", explain)
        g.add_node("claim_check", claim_check)
        g.set_entry_point("route")
        g.add_edge("route", "tool")
        g.add_edge("tool", "explain")
        g.add_edge("explain", "claim_check")
        g.add_edge("claim_check", END)
        app = g.compile()
        return lambda state: app.invoke(state)
    except ImportError:
        def run(state: dict[str, Any]) -> dict[str, Any]:
            for node in (route, call_tool, explain, claim_check):
                state = {**state, **node(state)}
            return state
        return run


def run_agent(svc: GridFlexService, ctx: FactoryContext, req: ChatRequest) -> ChatResponse:
    """ctx comes from authenticated backend context, never from message text."""
    out = build_runner(svc)({"request": req, "ctx": ctx})
    return ChatResponse(intent=out["intent"], delivery_date=out.get("delivery_date"), answer=out["answer"],
                        explainer=out["explainer"], claim_check=out["claim"], tool_output=out.get("facts"))
