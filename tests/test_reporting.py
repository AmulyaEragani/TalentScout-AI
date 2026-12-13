"""Synthetic fixture report/export tests only."""

from pathlib import Path

from talent_scout.analysis import analyze_compensation, analyze_demand
from talent_scout.reporting import build_market_report, export_report, render_markdown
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
    assert "Not assessed (no evidence)" in render_markdown(report)
