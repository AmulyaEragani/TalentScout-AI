"""Offline tests for guarded structured market synthesis; fixtures are synthetic only."""

from __future__ import annotations

from talent_scout.analysis import analyze_compensation, analyze_demand
from talent_scout.graph import make_market_synthesis_node
from talent_scout.reporting import build_market_report
from talent_scout.schemas import HiringRequest, JobPosting, SearchPlan, SkillFrequency
from talent_scout.synthesis import STRICT_PROPOSAL_SCHEMA, compact_synthesis_evidence, synthesize_market


def posting(identifier: str) -> JobPosting:
    return JobPosting(
        source="synthetic-test", source_id=identifier, title="Data Analyst", company="Acme",
        location="Bangalore", description="Python and SQL are required.",
        redirect_url=f"https://example.test/{identifier}", created_at="2026-12-10", raw={},
    )


def inputs():
    postings = [posting("p1"), posting("p2")]
    return (
        HiringRequest(role="Data Analyst", location="Bangalore"),
        SearchPlan(title_variants=["Data Analyst"], location="Bangalore", rationale="Synthetic test search plan."),
        postings, analyze_demand(postings), analyze_compensation(postings),
        [SkillFrequency(skill="python", posting_count=2, supporting_posting_ids=["p1", "p2"])],
    )


def draft(**overrides):
    value = {
        "executive_summary": "The sampled postings show a recent data-analysis signal across the visible employers. Python appears repeatedly in the validated skill evidence.",
        "insights": [{"statement": "Python appears in the cited postings.", "evidence_posting_ids": ["p1", "p2"]}],
        "suggested_job_title": "Data Analyst",
        "priority_skills": ["python"],
        "priority_skills_rationale": "Python is explicitly supported by the cited posting descriptions.",
        "salary_recommendation": "unavailable",
        "hiring_outlook": "Competitive",
        "hiring_outlook_justification": "The validated posting sample shows active advertised demand.",
        "limitations": ["This is a sampled-posting view."],
    }
    value.update(overrides)
    return value


class StructuredModel:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.calls += 1
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class StrictResponse:
    def __init__(self, content: str, usage: dict[str, int] | None = None) -> None:
        self.content = content
        self.usage_metadata = usage or {}
        self.response_metadata = {"finish_reason": "stop"}


class StrictSchemaModel:
    def __init__(self, response: StrictResponse) -> None:
        self.response = response
        self.response_format = None

    def bind(self, **kwargs):
        self.response_format = kwargs["response_format"]
        return self

    def invoke(self, messages):
        return self.response


class ProviderError(RuntimeError):
    status_code = 400


class FailingStrictSchemaModel(StrictSchemaModel):
    def invoke(self, messages):
        raise ProviderError("Invalid JSON schema; key sk-sensitive-not-for-logs")


def synthesize(model, **overrides):
    request, plan, postings, demand, compensation, skills = inputs()
    return synthesize_market(model, request, plan, postings, demand, compensation, skills, {}, [], token_budget=1_800, **overrides)


def test_successful_structured_synthesis_is_preserved() -> None:
    result, provenance = synthesize(StructuredModel(draft()))
    assert result is not None
    assert result.suggested_job_title == "Data Analyst"
    assert provenance.method == "llm"
    assert provenance.attempts == 1


def test_strict_groq_binding_uses_flat_schema_and_preserves_usage() -> None:
    import json

    model = StrictSchemaModel(StrictResponse(json.dumps(draft()), {"input_tokens": 123, "output_tokens": 45}))
    result, provenance = synthesize(model, response_mode="strict_schema")
    assert result is not None and provenance.method == "llm"
    assert model.response_format["json_schema"]["strict"] is True
    assert model.response_format["json_schema"]["schema"] == STRICT_PROPOSAL_SCHEMA
    assert provenance.provider_token_usage == {"input_tokens": 123, "output_tokens": 45}
    assert "structured_method=groq_strict_json_schema" in provenance.diagnostics


def test_json_object_mode_uses_pydantic_json_parsing_and_low_reasoning() -> None:
    import json

    model = StrictSchemaModel(StrictResponse(json.dumps(draft())))
    result, provenance = synthesize(model, response_mode="json_object")
    assert result is not None and provenance.method == "llm"
    assert model.response_format == {"type": "json_object"}
    assert "structured_method=groq_json_object" in provenance.diagnostics


def test_parse_diagnostics_are_redacted_and_never_include_raw_content() -> None:
    model = StrictSchemaModel(StrictResponse('{"secret":"sk-sensitive-not-for-logs"}'))
    result, provenance = synthesize(model, max_attempts=1)
    assert result is None and provenance.fallback_used
    assert all("sk-sensitive" not in item for item in provenance.diagnostics + provenance.limitations)
    assert "raw_response_present=true" in provenance.diagnostics


def test_provider_rejection_is_safe_and_distinct_from_model_output_failure() -> None:
    result, provenance = synthesize(FailingStrictSchemaModel(StrictResponse("")), max_attempts=1)
    assert result is None and provenance.fallback_used
    assert "http_status=400" in provenance.diagnostics
    assert "provider_error_category=schema_or_response_format" in provenance.diagnostics
    assert "Groq rejected the structured synthesis request before model output." in provenance.limitations
    assert all("sk-sensitive" not in item for item in provenance.diagnostics + provenance.limitations)


def test_hallucinated_numeric_summary_falls_back() -> None:
    result, provenance = synthesize(StructuredModel(draft(executive_summary="The sample contains 99 postings across employers. Python is widely requested in the validated evidence.")))
    assert result is None
    assert provenance.fallback_used is True
    assert any("Executive summary" in item for item in provenance.limitations)


def test_hallucinated_numeric_insight_falls_back() -> None:
    result, provenance = synthesize(StructuredModel(draft(insights=[{"statement": "99 postings show Python.", "evidence_posting_ids": ["p1", "p2"]}])) )
    assert result is None
    assert any("authoritative numeric claims" in item for item in provenance.limitations)


def test_invalid_evidence_ids_fall_back() -> None:
    result, provenance = synthesize(StructuredModel(draft(insights=[{"statement": "Unsupported.", "evidence_posting_ids": ["missing"]}])))
    assert result is None
    assert any("invalid evidence ID" in item for item in provenance.limitations)


def test_unsupported_salary_recommendation_falls_back() -> None:
    result, provenance = synthesize(StructuredModel(draft(salary_recommendation="supported")))
    assert result is None
    assert any("salary recommendation availability" in item for item in provenance.limitations)


def test_malformed_or_timeout_output_has_bounded_retries() -> None:
    model = StructuredModel(ValueError("timeout"))
    result, provenance = synthesize(model)
    assert result is None
    assert model.calls == 2
    assert provenance.attempts == 2
    assert provenance.fallback_used is True


def test_rate_limit_gate_falls_back_without_invoking_model() -> None:
    model = StructuredModel(draft())
    result, provenance = synthesize(model, attempt_gate=lambda _: False)
    assert result is None
    assert model.calls == 0
    assert provenance.attempts == 0
    assert any("token-per-minute" in item for item in provenance.limitations)


def test_synthesis_reserves_output_tokens_inside_default_two_attempt_budget() -> None:
    seen: list[int] = []
    result, provenance = synthesize(StructuredModel(draft()), attempt_gate=lambda estimate: seen.append(estimate) is None)
    assert result is not None and provenance.method == "llm"
    assert seen and seen[0] <= 2_000


def test_compact_synthesis_payload_hard_caps_the_input_budget() -> None:
    request, plan, postings, demand, compensation, skills = inputs()
    payload = compact_synthesis_evidence(request, plan, postings * 20, demand, compensation, skills * 8, {}, ["long limitation"] * 20, token_budget=1_200)
    assert len(str(payload)) // 4 <= 1_200


def test_zero_evidence_bypasses_synthesis() -> None:
    request, plan, _, _, _, skills = inputs()
    model = StructuredModel(draft())
    result, provenance = synthesize_market(model, request, plan, [], analyze_demand([]), analyze_compensation([]), skills, {}, [], token_budget=1_800)
    assert result is None
    assert model.calls == 0
    assert provenance.method == "skipped_no_evidence"


def test_graph_synthesis_node_emits_guarded_draft(settings) -> None:
    request, plan, postings, demand, compensation, skills = inputs()
    live_settings = settings.__class__(**{**settings.__dict__, "live_mode": True})
    node = make_market_synthesis_node(live_settings, lambda _: StructuredModel(draft()))
    result = node({
        "request": request.model_dump(mode="json"), "search_plan": plan.model_dump(mode="json"),
        "deduplicated_postings": [item.model_dump(mode="json") for item in postings],
        "demand_analysis": demand.model_dump(mode="json"), "compensation_analysis": compensation.model_dump(mode="json"),
        "priority_skills": [item.model_dump(mode="json") for item in skills], "clarification_answers": {},
        "limitations": [], "errors": [],
    })
    assert result["market_synthesis"]["method"] == "llm"
    assert result["synthesis_draft"]["suggested_job_title"] == "Data Analyst"


def test_accepted_synthesis_is_used_by_the_final_pydantic_report() -> None:
    request, plan, postings, demand, compensation, skills = inputs()
    synthesis, provenance = synthesize(StructuredModel(draft()))
    assert synthesis is not None
    report = build_market_report(
        request.role, plan, postings, demand, compensation, skills, {}, [], [],
        synthesis_draft=synthesis, market_synthesis=provenance,
    )
    assert report.market_synthesis.method == "llm"
    assert report.executive_summary == synthesis.executive_summary
    assert report.recommended_role.priority_skills_rationale == synthesis.priority_skills_rationale
