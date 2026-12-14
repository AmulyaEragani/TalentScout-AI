"""Typed LangGraph state for the evidence collection workflow."""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages


class TalentScoutState(TypedDict, total=False):
    request: dict[str, Any]
    clarification_questions: list[dict[str, str]]
    clarification_history: list[dict[str, str]]
    clarification_answers: dict[str, str]
    search_plan: dict[str, Any]
    plan_approved: bool
    collected_postings: list[dict[str, Any]]
    deduplicated_postings: list[dict[str, Any]]
    broaden_attempts: int
    max_broaden_attempts: int
    min_postings: int
    limitations: Annotated[list[str], add]
    errors: Annotated[list[str], add]
    events: Annotated[list[str], add]
    demand_analysis: dict[str, Any]
    compensation_analysis: dict[str, Any]
    skill_batch: list[dict[str, Any]]
    skill_batch_index: int
    skill_batch_results: Annotated[list[dict[str, Any]], add]
    priority_skills: list[dict[str, Any]]
    skill_analysis: dict[str, Any]
    synthesis_draft: dict[str, Any]
    market_synthesis: dict[str, Any]
    final_report: dict[str, Any]
    report_paths: dict[str, str]
    user_id: str
    applied_preferences: dict[str, Any]
    save_preferences: bool
    provider_telemetry: dict[str, float | int]
    llm_request_count: Annotated[int, add]
    research_id: str
    messages: Annotated[list[Any], add_messages]
