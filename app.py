"""TalentScout AI Streamlit workspace — server-side credentials and durable graph state."""

from __future__ import annotations

from uuid import uuid4

import streamlit as st

from talent_scout.config import Settings
from talent_scout.frontend.components import brand, dashboard, download_reports, empty_state, evidence_explorer, workflow
from talent_scout.frontend.controller import WorkflowSnapshot, continue_run, snapshot, start
from talent_scout.frontend.styles import neo_tactile_css
from talent_scout.graph import build_graph
from talent_scout.history import ResearchHistory
from talent_scout.preferences import PreferenceMemory
from talent_scout.schemas import MarketReport

st.set_page_config(page_title="TalentScout AI", page_icon="◈", layout="wide")
st.markdown(neo_tactile_css(), unsafe_allow_html=True)

@st.cache_resource
def resources():
    settings = Settings.from_env()
    preferences = PreferenceMemory(settings.preference_db)
    history = ResearchHistory(settings.history_db)
    return settings, build_graph(settings, preference_memory=preferences, history=history), preferences, history


settings, graph, preferences, history = resources()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid4())
if "view" not in st.session_state:
    st.session_state.view = None

with st.sidebar:
    brand()
    user_id = st.text_input("Researcher ID", value=st.session_state.get("user_id", "local-user"), help="Used only to isolate your confirmed preferences and research history.")
    st.session_state.user_id = user_id.strip() or "local-user"
    st.caption(f"Thread: `{st.session_state.thread_id[:8]}` · Live mode: {'enabled' if settings.live_mode else 'disabled'}")
    with st.expander("Preference settings"):
        current = preferences.review(st.session_state.user_id)
        currency = st.text_input("Currency", value=current.currency or "", max_chars=3)
        seniority = st.text_input("Seniority", value=current.seniority or "")
        arrangement = st.selectbox("Work arrangement", ["", "remote", "hybrid", "onsite"], index=["", "remote", "hybrid", "onsite"].index(current.work_arrangement.value if current.work_arrangement else ""))
        location = st.text_input("Preferred location", value=(current.preferred_locations or [""])[0])
        if st.button("Save confirmed preferences"):
            preferences.update(st.session_state.user_id, {"currency": currency.upper() or None, "seniority": seniority or None, "work_arrangement": arrangement or None, "preferred_locations": [location] if location else []})
            st.success("Confirmed preferences saved.")
        if st.button("Clear preferences"):
            preferences.clear(st.session_state.user_id)
            st.success("Preferences cleared.")
    with st.expander("Research history"):
        entries = history.list_for_user(st.session_state.user_id)
        if not entries:
            st.caption("No completed reports for this user.")
        for entry in entries:
            st.caption(f"{entry.created_at[:16]} · {entry.research_id[:8]}")
            try:
                st.download_button("Download JSON", data=open(entry.json_path, "rb").read(), file_name=entry.json_path.split("\\")[-1], key=f"history-{entry.research_id}")
            except OSError:
                st.caption("Export file is no longer available.")

st.markdown('<div class="hero tactile-elevated"><div class="hero-kicker">Evidence-backed talent research</div><h1>Scout the market with a human in the loop.</h1><p>Plan, approve, inspect evidence, and export a transparent market brief. Provider and model activity occurs only after explicit workflow actions.</p></div>', unsafe_allow_html=True)
workflow(st.session_state.view)

with st.form("request_form", clear_on_submit=False):
    st.markdown("### Start research")
    natural = st.text_area("Natural-language request", placeholder="Example: Find senior data analysts in Bangalore with hybrid preference.")
    left, middle, right = st.columns(3)
    role = left.text_input("Role", placeholder="Data Analyst")
    location = middle.text_input("Location", placeholder="Bangalore")
    seniority = right.text_input("Seniority", placeholder="Senior")
    c1, c2 = st.columns(2)
    currency = c1.text_input("Preferred currency", placeholder="INR", max_chars=3)
    arrangement = c2.selectbox("Work arrangement", ["unspecified", "remote", "hybrid", "onsite"])
    submitted = st.form_submit_button("Understand request")
    if submitted:
        if not role:
            st.error("Role is required before starting research.")
        else:
            request = {"role": role, "location": location or None, "seniority": seniority or None, "currency": currency.upper() or None, "work_arrangement": arrangement, "details": natural or None}
            st.session_state.view = start(graph, st.session_state.thread_id, st.session_state.user_id, request)
            st.rerun()

view: WorkflowSnapshot | None = st.session_state.view
if view:
    if view.interrupt and view.interrupt.get("kind") == "clarification":
        st.markdown('<div class="section-card tactile-elevated"><div class="section-title">Clarification required</div></div>', unsafe_allow_html=True)
        with st.form("clarification_form"):
            answers = {question["key"]: st.text_input(question["question"], key=f"clarify-{question['key']}") for question in view.interrupt["questions"]}
            if st.form_submit_button("Continue with answers"):
                st.session_state.view = continue_run(graph, st.session_state.thread_id, answers)
                st.rerun()
    elif view.interrupt and view.interrupt.get("kind") == "plan_approval":
        plan = view.interrupt["plan"]
        st.markdown('<div class="section-card tactile-elevated"><div class="section-title">Approve or edit the research plan</div></div>', unsafe_allow_html=True)
        with st.form("plan_form"):
            titles = st.text_input("Title variants (comma separated)", value=", ".join(plan["title_variants"]))
            p1, p2, p3 = st.columns(3)
            plan_location = p1.text_input("Search location", value=plan["location"])
            days = p2.number_input("Days back", min_value=1, max_value=90, value=plan["date_posted_days"])
            target = p3.number_input("Target postings", min_value=1, max_value=100, value=plan["target_posting_count"])
            save_preferences = st.checkbox("Save these hiring preferences for future requests", value=False)
            if st.form_submit_button("Approve and collect evidence"):
                edited = dict(plan, title_variants=[title.strip() for title in titles.split(",") if title.strip()], location=plan_location, date_posted_days=int(days), target_posting_count=int(target))
                st.session_state.view = continue_run(graph, st.session_state.thread_id, {"approved": True, "plan": edited, "save_preferences": save_preferences})
                st.rerun()
    else:
        st.markdown('<div class="toast">Research state restored from the durable graph checkpoint.</div>', unsafe_allow_html=True)
    events = view.values.get("events", [])
    if events:
        with st.expander("Agent activity and recovery details", expanded=False):
            st.write(events)
            st.json(view.values.get("provider_telemetry", {}))

if view and view.values.get("final_report"):
    report = MarketReport.model_validate(view.values["final_report"])
    dashboard(report)
    download_reports(view.values.get("report_paths", {}))
    evidence_explorer(view.values.get("deduplicated_postings", []))
else:
    empty_state("No completed market brief.", "Start a request, answer clarification when needed, then approve the plan to collect source-backed evidence.")
