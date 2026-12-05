"""Streamlit UI (DR §6, §9-UI). Run: streamlit run src/gridflex/ui/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from gridflex.agent.graph import run_agent
from gridflex.schemas import ChatRequest, FactoryContext
from gridflex.data.repository import DataNotLoadedError
from gridflex.services import GridFlexService, ModelNotTrainedError
from gridflex.timeutils import local_time_on

st.set_page_config(page_title="GridFlex AI", layout="wide")


@st.cache_resource
def service() -> GridFlexService:
    return GridFlexService()


try:
    svc = service()
    _ = svc.available_delivery_dates()
except (DataNotLoadedError, ModelNotTrainedError) as e:
    st.error(f"{e}. Run `make data` to download, ingest, build train/test datasets and train models.")
    st.stop()
# POC: identity comes from server-side config, not from user input (DR §6.1)
ctx = FactoryContext(tenant_id=svc.scenario.tenant_id, factory_id=svc.scenario.factory_id)

st.title("GridFlex AI — next-day energy planning")
st.caption("Decision support only. No machine actuation or market bidding. "
           "Savings are scenario-estimated against a defined baseline, not realised savings.")
if svc.load_prov.dataset_kind == "synthetic":
    st.error("SYNTHETIC test data loaded - results are not ETA/market results.")
else:
    st.caption("Data: ETA Research Factory LV main board (TU Darmstadt, CC BY 4.0) · SMARD DE-LU day-ahead "
               "(Bundesnetzagentur | SMARD.de, CC BY 4.0). Base load is net of on-site CHP and can be negative.")

days = svc.available_delivery_dates()
with st.sidebar:
    st.header("Run")
    delivery = st.date_input("Delivery date (out-of-sample test window)", value=days[len(days) // 2],
                             min_value=days[0], max_value=days[-1])
    timing = st.radio("Decision time", ["D-1 10:00 (before price publication)", "D-1 14:00 (after publication)"])
    base_load = st.radio("Base load", ["forecast", "actual"], help="'actual' = perfect-information benchmark")
    run = st.button("Run plan", type="primary")
    st.markdown(f"**Factory:** `{ctx.factory_id}`  \n**Scenario:** `{svc.scenario.scenario_id}`")

decided_at = local_time_on(delivery - pd.Timedelta(days=1), "10:00" if timing.startswith("D-1 10") else "14:00")

if run:
    with st.spinner("Forecasting, optimising, validating..."):
        st.session_state["result"] = svc.optimise(ctx, delivery, decided_at, base_load)
        st.session_state["fc"] = svc.demand_forecast(ctx, delivery)

tab_plan, tab_fc, tab_chat, tab_assume = st.tabs(["Plan", "Forecast models", "Analyst chat", "Assumptions & data"])

with tab_plan:
    r = st.session_state.get("result")
    if r is None:
        st.info("Pick a delivery date and press **Run plan**.")
    else:
        fc = st.session_state["fc"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Price mode", r.price_mode.value)
        c2.metric("Solver", r.status.value)
        c3.metric("Validated", "yes" if r.valid else "NO")
        c4.metric("Scenario-estimated savings", f"€{r.savings_eur:.2f}" if r.savings_eur is not None else "—")
        st.caption(f"Forecast origin {fc.origin_local} · {len(fc.points)} intervals · lead "
                   f"{fc.points[0].lead_hours:.0f}–{fc.points[-1].lead_hours:.0f} h · {r.message}")
        if r.optimised:
            rows = []
            for lab, sched in (("baseline", r.baseline), ("optimised", r.optimised)):
                for i in sched.intervals:
                    rows.append({"schedule": lab, "time": pd.Timestamp(i.start_local).strftime("%H:%M"),
                                 "base": i.base_load_kw, "flex": sum(i.flexible_loads_kw.values()),
                                 "batt": i.battery_charge_kw - i.battery_discharge_kw, "grid": i.grid_import_kw,
                                 "price": i.price_eur_per_mwh, "soc": i.soc_end_kwh})
            df = pd.DataFrame(rows)
            o = df[df.schedule == "optimised"]
            b = df[df.schedule == "baseline"]
            x = list(range(len(o)))
            fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.5, 0.25, 0.25], vertical_spacing=0.05,
                                subplot_titles=("Grid import (kW): measured base + assumed overlay", "Price (EUR/MWh)", "Battery SOC (kWh)"))
            fig.add_bar(x=x, y=o.base, name="Base load (ETA, measured/forecast)", marker_color="#8c8c8c", row=1, col=1)
            fig.add_bar(x=x, y=o.flex, name="Flexible loads (assumed)", marker_color="#e3a21a", row=1, col=1)
            fig.add_bar(x=x, y=o.batt, name="Battery (+charge/−discharge)", marker_color="#2b7bba", row=1, col=1)
            fig.add_scatter(x=x, y=b.grid, name="Baseline grid import", line=dict(dash="dot", color="#c0392b"), row=1, col=1)
            fig.add_hline(y=svc.scenario.site.import_cap_kw, line_dash="dash", annotation_text="import cap", row=1, col=1)
            fig.add_scatter(x=x, y=o.price, name="Price", line=dict(color="#16a085"), row=2, col=1)
            fig.add_scatter(x=x, y=o.soc, name="SOC", line=dict(color="#2b7bba"), row=3, col=1)
            fig.update_layout(barmode="relative", height=720, legend=dict(orientation="h", y=-0.08))
            fig.update_xaxes(tickvals=x, ticktext=list(o.time), row=3, col=1)
            st.plotly_chart(fig, width="stretch")
            costs = pd.DataFrame({"baseline": r.baseline.costs.model_dump(), "optimised": r.optimised.costs.model_dump()})
            st.subheader("Cost breakdown")
            st.dataframe(costs.style.format("{:.2f}"), width="stretch")
        st.subheader("Independent validation")
        st.dataframe(pd.DataFrame([c.model_dump() for c in r.checks]), width="stretch", hide_index=True)
        if r.valid:
            ep = svc.ex_post(ctx, r)
            if ep.get("available"):
                st.subheader("Ex-post evaluation (decisions fixed, actual load & prices)")
                e1, e2, e3 = st.columns(3)
                e1.metric("Planned savings", f"€{ep['planned_savings_eur']:.2f}")
                e2.metric("Ex-post savings", f"€{ep['ex_post_savings_eur']:.2f}")
                e3.metric("Ex-post cap violations (optimised)", ep["optimised"]["cap_violations"])
        st.warning("Human review and approval required. This tool does not actuate equipment.")

with tab_fc:
    st.caption("Models are fitted on the *_train tables only and scored on the physically separate *_test tables.")
    st.dataframe(svc.db.query("SELECT split_id, target, train_first_delivery, train_last_delivery, test_first_delivery, "
                              "test_last_delivery, train_target_end_utc, test_origin_start_utc FROM split_definitions"),
                 hide_index=True, width="stretch")
    ev = svc.db.query("SELECT m.target, m.kind, m.model_version, m.is_active, e.partition, e.mae, e.rmse, e.n "
                      "FROM evaluations e JOIN models m USING(model_id) WHERE e.grouping='overall' "
                      "ORDER BY m.target, e.partition DESC, e.mae")
    st.dataframe(ev.style.format({"mae": "{:.2f}", "rmse": "{:.2f}"}), hide_index=True, width="stretch")
    tgt = st.radio("Target", ["demand", "price"], horizontal=True)
    lead = svc.db.query("SELECT m.kind, CAST(e.group_key AS REAL) lead, e.mae FROM evaluations e JOIN models m USING(model_id) "
                        "WHERE m.target=? AND e.partition='test' AND e.grouping='lead_hours' ORDER BY lead", (tgt,))
    st.plotly_chart(go.Figure([go.Scatter(x=g["lead"], y=g["mae"], name=k) for k, g in lead.groupby("kind")])
                    .update_layout(title=f"Test MAE by lead time ({tgt})", xaxis_title="lead (h)", height=320), width="stretch")
    hp = svc.db.query("SELECT p.target_local, p.yhat, p.y_actual FROM " + tgt + "_predictions p JOIN models m USING(model_id) "
                      "WHERE p.mode='holdout' AND m.is_active=1 AND p.delivery_date=? ORDER BY p.target_utc", (str(delivery),))
    if not hp.empty:
        st.plotly_chart(go.Figure([go.Scatter(x=hp["target_local"], y=hp["y_actual"], name="actual"),
                                   go.Scatter(x=hp["target_local"], y=hp["yhat"], name="holdout forecast")])
                        .update_layout(title=f"Holdout forecast vs actual, {delivery}", height=320), width="stretch")

with tab_chat:
    st.caption("Constrained analyst: one typed tool per question; numbers checked against tool output.")
    q = st.text_input("Ask", value=f"What is the optimised schedule for {delivery}?")
    if st.button("Ask"):
        resp = run_agent(svc, ctx, ChatRequest(message=q, delivery_date=delivery))
        st.markdown(resp.answer)
        st.caption(f"intent={resp.intent.value} · explainer={resp.explainer} · claim check "
                   f"{'passed' if resp.claim_check.passed else 'FAILED ' + str(resp.claim_check.unmatched_numbers)}")
        with st.expander("Tool output (facts)"):
            st.json(resp.tool_output or {})

with tab_assume:
    for a in svc.assumptions():
        st.markdown(f"- {a}")
    st.json(svc.data_summary())
