"""Synthetic fixture report/export tests only."""

from pathlib import Path

from talent_scout.analysis import analyze_compensation, analyze_demand
from talent_scout.reporting import build_market_report, export_report, normalize_report_for_display, render_markdown
from talent_scout.schemas import ConfidenceLevel, Insight, JobPosting, SearchPlan, SkillFrequency


def test_builds_and_exports_structured_report(tmp_path: Path) -> None:
    posting = JobPosting(source="synthetic-test", source_id="p1", title="Niche Analyst", company="Acme", location="Bangalore", description="Python", redirect_url="https://example.test/p1", raw={})
    plan = SearchPlan(title_variants=["Niche Analyst"], location="Bangalore", rationale="Synthetic test plan.")
    questions = [{"key": "specialization", "question": "Which specialization should we research?", "rationale": "Synthetic ambiguity."}]
    report = build_market_report("Niche Analyst", plan, [posting], analyze_demand([posting]), analyze_compensation([posting]), [SkillFrequency(skill="python", posting_count=1, supporting_posting_ids=["p1"])], {"specialization": "Data"}, ["Synthetic test run."], ["Synthetic fixture only."], clarification_questions=questions)
    json_path, markdown_path = export_report(report, tmp_path)
    assert json_path.exists() and markdown_path.exists()
    assert "candidate supply cannot be inferred" in report.executive_summary.casefold()
    assert report.analysis_status == "limited_evidence"
    assert report.hiring_outlook.value == "Competitive"
    markdown = render_markdown(report)
    assert report.clarification_questions[0].key == "specialization"
    assert "Which specialization should we research? **Answer:** Data" in markdown
    assert "# TalentScout AI Market Brief" in markdown
    for section in ("## Insights and confidence", "## Recommendations", "## Clarification questions and answers", "## Approved search plan", "## Run notes", "## Limitations"):
        assert section in markdown


def test_insight_count_must_match_evidence_ids() -> None:
    from pydantic import ValidationError

    try:
        Insight(statement="Synthetic", confidence=ConfidenceLevel.LOW, supporting_posting_count=2, evidence_posting_ids=["p1"])
    except ValidationError as error:
        assert "supporting_posting_count" in str(error)
    else:
        raise AssertionError("Insight evidence count mismatch was accepted")


def test_zero_evidence_report_does_not_assign_hiring_outlook() -> None:
    plan = SearchPlan(title_variants=["Niche Analyst"], location="Bangalore", rationale="Synthetic test plan.")
    report = build_market_report("Niche Analyst", plan, [], analyze_demand([]), analyze_compensation([]), [], {}, [], ["Synthetic fixture only."])
    assert report.analysis_status == "no_evidence"
    assert report.hiring_outlook is None
    assert report.priority_skills == []
    assert report.insights == []
    assert report.recommended_role.job_title == "Insufficient evidence"
    assert report.market_synthesis.method == "skipped_no_evidence"
    assert "Not assessed (no evidence)" in render_markdown(report)


def test_zero_evidence_report_discards_stale_analysis_inputs() -> None:
    plan = SearchPlan(title_variants=["Data Analyst"], location="Texas", rationale="Synthetic zero-evidence test.")
    report = build_market_report(
        "Data Analyst", plan, [], analyze_demand([]), analyze_compensation([]),
        [SkillFrequency(skill="python", posting_count=1, supporting_posting_ids=["stale"])], {}, [], [],
        skill_analysis={"methods": ["llm"], "analyzed_posting_count": 1, "description_coverage_percentage": 100},
        synthesis_draft={"executive_summary": "x" * 50},
        market_synthesis={"method": "llm"},
    )
    assert report.analysis_status == "no_evidence"
    assert report.priority_skills == []
    assert report.market_synthesis.method == "skipped_no_evidence"
    assert report.hiring_outlook is None


def test_legacy_zero_evidence_payload_is_normalized_for_display_and_export() -> None:
    plan = SearchPlan(title_variants=["Data Analyst"], location="Texas", rationale="Synthetic legacy test.")
    valid = build_market_report("Data Analyst", plan, [], analyze_demand([]), analyze_compensation([]), [], {}, [], [])
    legacy = valid.model_dump(mode="json")
    legacy.update({"analysis_status": "complete", "hiring_outlook": "Favourable", "priority_skills": [{"skill": "python", "posting_count": 1}], "insights": [{"statement": "Unsupported", "confidence": "High", "supporting_posting_count": 1, "evidence_posting_ids": ["ghost"]}]})
    normalized = normalize_report_for_display(legacy)
    assert normalized["analysis_status"] == "no_evidence"
    assert normalized["hiring_outlook"] is None
    assert normalized["priority_skills"] == []
    assert normalized["insights"] == []
