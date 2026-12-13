"""Thin, rerun-safe adapter between Streamlit controls and the durable graph."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from talent_scout.graph import build_graph, resume

STAGES = ["Understanding request", "Clarifying requirements", "Planning research", "Awaiting approval", "Collecting evidence", "Validating postings", "Analysing demand and compensation", "Extracting skills", "Synthesising evidence-backed brief", "Generating report", "Complete"]


@dataclass
class WorkflowSnapshot:
    values: dict[str, Any]
    next_nodes: tuple[str, ...]
    interrupt: dict[str, Any] | None


def snapshot(graph: Any, thread_id: str, result: dict[str, Any] | None = None) -> WorkflowSnapshot:
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    interrupt = None
    for item in (result or {}).get("__interrupt__", []):
        value = getattr(item, "value", None)
        if isinstance(value, dict):
            interrupt = value
    return WorkflowSnapshot(values=dict(state.values), next_nodes=tuple(state.next), interrupt=interrupt)


def start(graph: Any, thread_id: str, user_id: str, request: dict[str, Any]) -> WorkflowSnapshot:
    result = graph.invoke({"user_id": user_id, "research_id": thread_id, "request": request, "broaden_attempts": 0}, {"configurable": {"thread_id": thread_id}})
    return snapshot(graph, thread_id, result)


def continue_run(graph: Any, thread_id: str, payload: dict[str, Any]) -> WorkflowSnapshot:
    result = resume(graph, thread_id, payload)
    return snapshot(graph, thread_id, result)


def active_stage(view: WorkflowSnapshot) -> int:
    if view.values.get("final_report"):
        return 10
    if "clarify" in view.next_nodes:
        return 1
    if "approve_plan" in view.next_nodes:
        return 3
    events = " ".join(view.values.get("events", [])).casefold()
    if "exported" in events or "built structured" in events:
        return 9
    if "synthesis" in events:
        return 8
    if "analyzed skill" in events:
        return 7
    if "demand and compensation" in events:
        return 6
    if "deduplicated" in events:
        return 5
    if "processed" in events:
        return 4
    return 0
