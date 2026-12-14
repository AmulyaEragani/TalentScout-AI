"""FastAPI service integration coverage; live providers and Groq stay disabled."""

from __future__ import annotations

import time

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from talent_scout.preferences import PreferenceMemory
from talent_scout.schemas import SearchPlan
from talent_scout.web import ResearchInput, TalentScoutService, _request_values, _stage, create_app


def service_for(settings) -> TalentScoutService:
    return TalentScoutService(settings)


def test_invalid_currency_six_is_rejected_before_graph_execution(settings) -> None:
    with pytest.raises(ValidationError) as error:
        ResearchInput(role="Data Analyst", location="Bangalore", currency="6")
    assert "currency" in str(error.value)
    assert "traceback" not in str(error.value).casefold()


def test_conflicting_composer_and_structured_locations_are_rejected(settings) -> None:
    with pytest.raises(ValueError, match="Bangalore"):
        _request_values(ResearchInput(prompt="Data Analyst in Bangalore", role="Data Analyst", location="Hyderabad"))


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("Data Analyst in Bangalore", {"role": "Data Analyst", "location": "Bangalore"}),
        ("Engineer in Texas", {"role": "Engineer", "location": "Texas"}),
        ("Find senior Python developers in Hyderabad", {"role": "Python developers", "location": "Hyderabad", "seniority": "Senior"}),
        ("Find software engineers", {"role": "software engineers"}),
    ],
)
def test_natural_language_composer_extracts_filters_before_required_role_validation(settings, prompt, expected) -> None:
    values = _request_values(ResearchInput(prompt=prompt))
    for field, value in expected.items():
        assert values[field] == value
    assert values["details"] == prompt
    assert values["work_arrangement"] == "unspecified"


def test_empty_advanced_filters_do_not_replace_composer_extraction(settings) -> None:
    values = _request_values(ResearchInput(prompt="Data Analyst in Bangalore", role=None, location=None, seniority=None, currency=None))
    assert values["role"] == "Data Analyst"
    assert values["location"] == "Bangalore"
    assert "currency" not in values


def test_invalid_legacy_preference_is_repaired_before_request_merge(settings) -> None:
    memory = PreferenceMemory(settings.preference_db)
    memory.store.put(memory.namespace("legacy-user"), "confirmed", {"currency": "6", "preferred_locations": ["Bangalore"]}, index=False)
    repaired = memory.review("legacy-user")
    assert repaired.currency is None
    assert repaired.preferred_locations == ["Bangalore"]


def test_service_owns_threads_and_preserves_real_interrupt_resume(settings) -> None:
    service = service_for(settings)
    owner = service.owner_for("a" * 32)
    session = service.start(owner, ResearchInput(role="Engineer", location="Texas"))
    assert session["interrupt"]["kind"] == "clarification"
    thread_id = session["thread_id"]
    with pytest.raises(HTTPException) as forbidden:
        service.require_owner(thread_id, service.owner_for("b" * 32))
    assert forbidden.value.status_code == 404
    service.resume(thread_id, {"specialization": "Software"})
    for _ in range(20):
        current = service.state(thread_id)
        if current["interrupt"] and current["interrupt"]["kind"] == "plan_approval" and not current["running"]:
            break
        time.sleep(0.02)
    assert current["interrupt"]["kind"] == "plan_approval"
    service.resume(thread_id, {"approved": True, "plan": current["interrupt"]["plan"], "save_preferences": True})
    for _ in range(50):
        current = service.state(thread_id)
        if not current["running"]:
            break
        time.sleep(0.02)
    assert current["values"]["final_report"]["analysis_status"] == "no_evidence"
    assert service.preferences.review(owner).preferred_locations == ["Texas"]


def test_fastapi_routes_and_preference_isolation(settings) -> None:
    service = service_for(settings)
    app = create_app(settings=settings, service=service)
    paths = {route.path for route in app.routes}
    assert {"/api/research", "/api/research/{thread_id}/clarification", "/api/research/{thread_id}/approval", "/api/research/{thread_id}/events", "/api/preferences", "/api/history"}.issubset(paths)
    first = service.owner_for("c" * 32)
    second = service.owner_for("d" * 32)
    service.preferences.update(first, {"currency": "inr", "preferred_locations": ["Bangalore"]})
    assert service.preferences.review(first).currency == "INR"
    assert service.preferences.review(second).currency is None


def test_invalid_plan_is_rejected_before_resume_and_leaves_the_approval_interrupt(settings) -> None:
    """The UI can retain a bad edit for correction without advancing the graph."""
    service = service_for(settings)
    owner = service.owner_for("e" * 32)
    started = service.start(owner, ResearchInput(role="Data Analyst", location="Bangalore"))
    thread_id = started["thread_id"]
    plan = started["interrupt"]["plan"]
    plan["date_posted_days"] = 100

    with pytest.raises(ValidationError, match="date_posted_days"):
        SearchPlan.model_validate(plan)
    assert service.state(thread_id)["interrupt"]["kind"] == "plan_approval"


def test_cached_skill_retry_requires_cached_postings(settings) -> None:
    service = service_for(settings)
    with pytest.raises(HTTPException) as blocked:
        service.retry_skills("nonexistent-thread")
    assert blocked.value.status_code == 409
    assert "cached postings" in blocked.value.detail


def test_assessment_samples_are_curated_separately_from_private_history() -> None:
    from talent_scout.web import ASSESSMENT_SAMPLES, _report_summary, _sample_path

    assert {"data-analyst-bangalore", "software-engineer-texas"}.issubset(ASSESSMENT_SAMPLES)
    report = __import__("json").loads(_sample_path("data-analyst-bangalore").read_text(encoding="utf-8"))
    summary = _report_summary(report)
    assert summary["role"] == "Data Analyst"
    assert summary["location"] == "Bangalore"
    assert summary["posting_count"] > 0
    assert summary["analysis_status"] == "complete"
    assert summary["generated_at"]


def test_partial_skill_analysis_reports_a_completed_workflow_with_partial_analysis() -> None:
    assert _stage({"final_report": {"analysis_status": "partial"}}, ()) == 10


def test_no_evidence_history_summary_uses_the_approved_role_not_recommendation_sentinel() -> None:
    from talent_scout.web import _report_summary

    summary = _report_summary({
        "demand": {"relevant_unique_posting_count": 0},
        "recommended_role": {"job_title": "Insufficient evidence"},
        "approved_search_plan": {"title_variants": ["Data Analyst"], "location": "Bangalore"},
    })
    assert summary["role"] == "Data Analyst"
    assert summary["location"] == "Bangalore"
    assert summary["posting_count"] == 0
    assert summary["analysis_status"] == "no_evidence"
