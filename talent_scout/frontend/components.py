"""Reusable Streamlit widgets for the Neo-Tactile workspace."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from talent_scout.frontend.controller import STAGES, WorkflowSnapshot, active_stage
from talent_scout.schemas import MarketReport

PALETTE = {"sage": "#91AD99", "sage_dark": "#708C79", "taupe": "#A69A8C", "clay": "#B79587", "stone": "#E5E0D6", "charcoal": "#494843"}


def brand() -> None:
    st.sidebar.markdown('<div class="brand"><div class="brand-mark">T</div><div class="brand-copy"><b>TalentScout AI</b><span>Talent Market Scout</span></div></div>', unsafe_allow_html=True)


def workflow(view: WorkflowSnapshot | None) -> None:
    active = active_stage(view) if view else 0
    waiting = bool(view and view.interrupt)
    html = '<div class="workflow tactile-base">'
    for index, stage in enumerate(STAGES):
        state = "complete" if index < active else "active" if index == active else "pending"
        if waiting and index == active:
            state += " waiting"
        icon = "✓" if index < active else str(index + 1)
        html += f'<div class="step {state}"><div class="step-dot">{icon}</div><div class="step-name">{escape(stage)}</div></div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)


def metric(label: str, value: str, sub: str = "") -> None:
    st.markdown(f'<div class="metric tactile-raised"><div class="label">{escape(label)}</div><div class="value">{escape(value)}</div><div class="sub">{escape(sub)}</div></div>', unsafe_allow_html=True)


def chart_layout(title: str) -> dict[str, Any]:
    return {"title": {"text": title, "font": {"color": PALETTE["charcoal"], "size": 14}}, "paper_bgcolor": "#EDE9E1", "plot_bgcolor": "#EDE9E1", "font": {"color": PALETTE["charcoal"]}, "margin": {"l": 38, "r": 18, "t": 45, "b": 35}}


def dashboard(report: MarketReport) -> None:
    st.markdown('<div class="section-card tactile-elevated reveal"><div class="section-title">Market intelligence</div></div>', unsafe_allow_html=True)
    cols = st.columns(4)
    comp = report.compensation.currency_statistics[0] if report.compensation.currency_statistics else None
    with cols[0]: metric("Sampled postings", str(report.demand.relevant_unique_posting_count), "unique evidence")
    with cols[1]: metric("Median annual salary", f"{comp.currency} {comp.annualized_median:,.0f}" if comp and comp.annualized_median else "Unavailable", "parseable salaries only")
    with cols[2]: metric("Salary disclosure", f"{report.compensation.salary_disclosure_percentage:.1f}%", f"{report.compensation.employer_disclosed_posting_count} employer-disclosed")
    with cols[3]: metric("Hiring outlook", report.hiring_outlook.value, report.analysis_status.value.replace("_", " "))
    st.markdown(f'<div class="section-card tactile-raised reveal"><div class="section-title">Executive summary</div>{escape(report.executive_summary)}</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        recency = report.demand.recency_distribution
        fig = go.Figure(go.Bar(x=list(recency), y=list(recency.values()), marker_color=PALETTE["sage"], hovertemplate="%{x}: %{y} postings<extra></extra>"))
        fig.update_layout(**chart_layout("Posting recency"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        employers = report.demand.top_hiring_employers
        fig = go.Figure(go.Bar(x=[item.posting_count for item in employers], y=[item.employer for item in employers], orientation="h", marker_color=PALETTE["clay"], hovertemplate="%{y}: %{x}<extra></extra>"))
        fig.update_layout(**chart_layout("Top hiring employers"), yaxis={"autorange": "reversed"})
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown('<div class="section-card tactile-raised"><div class="section-title">Priority skills</div></div>', unsafe_allow_html=True)
    if report.priority_skills:
        st.dataframe(pd.DataFrame([{"Skill": item.skill, "Postings": item.posting_count, "Evidence IDs": ", ".join(item.supporting_posting_ids)} for item in report.priority_skills]), hide_index=True, use_container_width=True)
    else:
        empty_state("No validated skill evidence yet.", "Collect evidence or enable structured extraction for a completed run.")
    with st.expander("Insights, assumptions and limitations", expanded=True):
        for insight in report.insights:
            st.markdown(f"**{insight.confidence.value} confidence** · {insight.supporting_posting_count} supporting posting(s) — {insight.statement}")
        st.markdown("**Assumptions**")
        st.write(report.assumptions)
        st.markdown("**Limitations**")
        st.write(report.limitations or ["None recorded."])


def evidence_explorer(postings: list[dict[str, Any]]) -> None:
    st.markdown('<div class="section-card tactile-raised"><div class="section-title">Evidence explorer</div></div>', unsafe_allow_html=True)
    if not postings:
        empty_state("No evidence collected.", "Approve a plan and complete a provider search to inspect source-backed postings.")
        return
    query = st.text_input("Search titles, employers, locations or descriptions", key="evidence_query")
    provider = st.selectbox("Provider", ["All"] + sorted({str(item.get("source", "")) for item in postings}), key="evidence_provider")
    filtered = [item for item in postings if (provider == "All" or item.get("source") == provider) and (not query or query.casefold() in " ".join(str(item.get(key, "")) for key in ("title", "company", "location", "description")).casefold())]
    rows = []
    for item in filtered:
        salary = "—" if item.get("salary_min") is None and item.get("salary_max") is None else f"{item.get('salary_min', '—')} – {item.get('salary_max', '—')}"
        rows.append({"Title": item.get("title"), "Employer": item.get("company") or "—", "Location": item.get("location") or "—", "Salary": salary, "Date": item.get("created_at") or "—", "Provider": item.get("source"), "Source": item.get("redirect_url")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    for item in filtered[:20]:
        with st.expander(f"{item.get('title')} · {item.get('company') or 'Unknown employer'}"):
            st.write(item.get("description") or "No source description supplied.")
            st.link_button("Open original posting", str(item["redirect_url"]))


def empty_state(title: str, body: str) -> None:
    st.markdown(f'<div class="empty tactile-base"><span class="cube">◇</span><b>{escape(title)}</b><br>{escape(body)}</div>', unsafe_allow_html=True)


def download_reports(paths: dict[str, str]) -> None:
    for label, key, mime in [("Download JSON", "json", "application/json"), ("Download Markdown", "markdown", "text/markdown")]:
        path = Path(paths.get(key, ""))
        if path.exists():
            st.download_button(label, data=path.read_bytes(), file_name=path.name, mime=mime)
