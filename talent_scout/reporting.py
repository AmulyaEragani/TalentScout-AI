"""Pydantic market report assembly and portable JSON/Markdown exports."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from uuid import uuid4

from talent_scout.analysis import CONFIDENCE_THRESHOLDS, normalize_employer_name
from talent_scout.schemas import (
    CompensationAnalysis,
    AnalysisStatus,
    ClarificationQuestion,
    ConfidenceLevel,
    DemandAnalysis,
    HiringOutlook,
    Insight,
    JobPosting,
    MarketSynthesisDraft,
    MarketReport,
    Recommendation,
    SalaryBandRecommendation,
    SearchPlan,
    SkillFrequency,
    SkillAnalysis,
    SynthesisProvenance,
)
from talent_scout.synthesis import supported_salary_band


def _confidence(posting_count: int, completeness: float) -> ConfidenceLevel:
    if posting_count >= 20 and completeness >= 70:
        return ConfidenceLevel.HIGH
    if posting_count >= 8:
        return ConfidenceLevel.MEDIUM
    return ConfidenceLevel.LOW


def build_market_report(
    request_role: str,
    plan: SearchPlan,
    postings: list[JobPosting],
    demand: DemandAnalysis,
    compensation: CompensationAnalysis,
    skills: list[SkillFrequency],
    clarification_answers: dict[str, str],
    run_notes: list[str],
    limitations: list[str],
    skill_analysis: dict | SkillAnalysis | None = None,
    clarification_questions: list[dict] | list[ClarificationQuestion] | None = None,
    synthesis_draft: dict | MarketSynthesisDraft | None = None,
    market_synthesis: dict | SynthesisProvenance | None = None,
) -> MarketReport:
    confidence = _confidence(demand.relevant_unique_posting_count, demand.data_completeness.description_percentage)
    recent = demand.recency_distribution.get("0-7 days", 0)
    summary = f"This report summarizes {demand.relevant_unique_posting_count} unique sampled job posting(s) for {request_role} in {plan.location}, including {recent} posted in the last seven days; it is not a measure of total market demand. "
    if demand.top_hiring_employers:
        summary += f"{demand.top_hiring_employers[0].employer} appears most often in this sample ({demand.top_hiring_employers[0].posting_count} posting(s)). "
    if compensation.currency_statistics:
        summary += (
            f"Salary values appear in {compensation.salary_disclosure_percentage:.0f}% of the sample; "
            f"{compensation.employer_disclosed_posting_count} value(s) are confirmed employer-disclosed and "
            f"{compensation.provider_reported_salary_posting_count} are provider-reported. "
        )
    else:
        summary += f"Salary was shown for {compensation.salary_disclosure_percentage:.0f}% of the sample, but no usable annualized salary statistic is available. "
    summary += "Candidate supply cannot be inferred from postings, so the hiring outlook is a qualified demand-side estimate."
    deterministic_insights = [
        Insight(statement=f"The sample contains {demand.relevant_unique_posting_count} relevant unique posting(s).", confidence=confidence, supporting_posting_count=len(postings), evidence_posting_ids=[p.source_id for p in postings]),
    ]
    if demand.top_hiring_employers:
        employer = demand.top_hiring_employers[0]
        employer_confidence = _confidence(employer.posting_count, demand.data_completeness.employer_percentage)
        employer_ids = [p.source_id for p in postings if normalize_employer_name(p.company) == normalize_employer_name(employer.employer)]
        deterministic_insights.append(Insight(statement=f"{employer.employer} appears most often in this sample ({len(employer_ids)} posting(s)).", confidence=employer_confidence, supporting_posting_count=len(employer_ids), evidence_posting_ids=employer_ids))
    salary_band = supported_salary_band(compensation)
    outlook = None if not postings else HiringOutlook.COMPETITIVE if demand.relevant_unique_posting_count >= 20 else HiringOutlook.FAVOURABLE
    outlook_justification = (
        "No hiring outlook is assessed because no validated postings were collected."
        if outlook is None
        else "Qualified estimate from sampled posting demand only; postings cannot directly measure candidate supply, candidate quality, or fill difficulty."
    )
    metadata = SkillAnalysis.model_validate(skill_analysis or {"methods": ["llm"], "analyzed_posting_count": len(postings), "description_coverage_percentage": demand.data_completeness.description_percentage})
    synthesis = SynthesisProvenance.model_validate(market_synthesis or {})
    draft = MarketSynthesisDraft.model_validate(synthesis_draft) if synthesis.method == "llm" and synthesis_draft else None
    if draft:
        summary = draft.executive_summary
        insights = draft.insights
        salary_band = draft.salary_band
        outlook = draft.hiring_outlook
        outlook_justification = draft.hiring_outlook_justification + " Qualified from sampled postings only; candidate supply is not inferred."
        recommendation = Recommendation(job_title=draft.suggested_job_title, salary_band=salary_band, priority_skills=draft.priority_skills, priority_skills_rationale=draft.priority_skills_rationale)
    else:
        insights = deterministic_insights
        recommendation = Recommendation(job_title=request_role, salary_band=salary_band, priority_skills=[skill.skill for skill in skills[:5]])
    skill_incomplete = not skills or metadata.description_coverage_percentage < 70
    status = AnalysisStatus.NO_EVIDENCE if not postings else AnalysisStatus.PARTIAL if skill_incomplete else AnalysisStatus.LIMITED_EVIDENCE if demand.relevant_unique_posting_count < plan.target_posting_count else AnalysisStatus.COMPLETE
    report_limitations = list(dict.fromkeys(limitations + compensation.limitations + metadata.limitations + synthesis.limitations + (draft.limitations if draft else [])))
    if demand.relevant_unique_posting_count != plan.target_posting_count:
        run_notes = run_notes + [
            f"The approved target was {plan.target_posting_count} posting(s); {demand.relevant_unique_posting_count} unique validated posting(s) were retrieved. "
            "The target is a collection goal, not a guarantee: provider availability, relevance validation, and deduplication determine the final sample size."
        ]
    return MarketReport(
        generated_at=date.today(),
        analysis_status=status,
        executive_summary=summary,
        demand=demand,
        compensation=compensation,
        priority_skills=skills,
        skill_analysis=metadata,
        market_synthesis=synthesis,
        insights=insights,
        recommended_role=recommendation,
        hiring_outlook=outlook,
        hiring_outlook_justification=outlook_justification,
        confidence_thresholds=CONFIDENCE_THRESHOLDS,
        run_notes=list(dict.fromkeys(run_notes)),
        clarification_questions=[ClarificationQuestion.model_validate(item) for item in clarification_questions or []],
        clarification_answers=clarification_answers,
        approved_search_plan=plan,
        assumptions=["Posting samples represent advertised demand, not total demand or candidate supply.", "No exchange rates are assumed or applied."],
        limitations=report_limitations,
        evidence_links=[posting.redirect_url for posting in postings],
    )


def render_markdown(report: MarketReport) -> str:
    lines = [
        f"# TalentScout AI Market Brief: {report.recommended_role.job_title}", "", report.executive_summary, "",
        "## Analysis status", f"- Status: {report.analysis_status.value}", "",
        "## Market synthesis provenance", f"- Method: {report.market_synthesis.method}", f"- Attempts: {report.market_synthesis.attempts}", f"- Deterministic fallback used: {'yes' if report.market_synthesis.fallback_used else 'no'}", "",
        "## Demand", f"- Sampled unique postings: {report.demand.relevant_unique_posting_count}",
        f"- Recency: {json.dumps(report.demand.recency_distribution)}", "- Top employers:",
    ]
    lines.extend(f"  - {item.employer}: {item.posting_count}" for item in report.demand.top_hiring_employers)
    lines.extend(["", "## Priority skills", f"- Extraction methods: {', '.join(report.skill_analysis.methods) or 'none'}", f"- Description coverage: {report.skill_analysis.description_coverage_percentage:.1f}%", f"- Taxonomy fallback used: {'yes' if report.skill_analysis.fallback_used else 'no'}"])
    if report.priority_skills:
        lines.extend(f"- {item.skill}: {item.posting_count} posting(s) ({', '.join(item.extraction_provenance)}); evidence IDs: {', '.join(item.supporting_posting_ids)}" for item in report.priority_skills)
    else:
        lines.append("- No validated skill evidence available.")
    lines.extend(["", "## Compensation", f"- Salary availability: {report.compensation.salary_disclosure_percentage:.1f}% of sampled postings contain a salary value.", f"- Confirmed employer-disclosed salaries: {report.compensation.employer_disclosed_posting_count}", f"- Estimated salaries: {report.compensation.estimated_salary_posting_count}", f"- Provider-reported salaries: {report.compensation.provider_reported_salary_posting_count}"])
    if report.compensation.currency_statistics:
        for stat in report.compensation.currency_statistics:
            lines.append(
                f"- {stat.currency}: median annualized {stat.annualized_median}; middle 50% "
                f"{stat.annualized_p25}–{stat.annualized_p75} from {stat.disclosed_posting_count} "
                f"confirmed employer-disclosed, {stat.estimated_posting_count} estimated, and "
                f"{stat.provider_reported_posting_count} provider-reported usable salary value(s)."
            )
    else:
        lines.append("- Insufficient parseable salary evidence.")
    lines.extend(["", "## Recommendations", f"- Recommended job title: {report.recommended_role.job_title}", f"- Priority skills: {', '.join(report.recommended_role.priority_skills) or 'Insufficient evidence'}"])
    if report.recommended_role.priority_skills_rationale:
        lines.append(f"- Priority-skill rationale: {report.recommended_role.priority_skills_rationale}")
    if report.recommended_role.salary_band:
        band = report.recommended_role.salary_band
        lines.append(f"- Recommended salary band: {band.currency} {band.annualized_low}–{band.annualized_high} from {band.evidence_posting_count} employer-disclosed posting(s).")
    else:
        lines.append("- Recommended salary band: Insufficient confirmed employer-disclosed evidence.")
    lines.extend(["", "## Insights and confidence"])
    lines.extend(f"- **{item.confidence.value}** — {item.statement} ({item.supporting_posting_count} supporting posting(s); evidence IDs: {', '.join(item.evidence_posting_ids)})" for item in report.insights)
    lines.extend(["", "## Confidence thresholds"])
    lines.extend(f"- {level}: {threshold}" for level, threshold in report.confidence_thresholds.items())
    outlook_label = report.hiring_outlook.value if report.hiring_outlook else "Not assessed (no evidence)"
    lines.extend(["", "## Hiring outlook", f"**{outlook_label}** — {report.hiring_outlook_justification}", "", "## Clarification questions and answers"])
    if report.clarification_questions:
        for question in report.clarification_questions:
            answer = report.clarification_answers.get(question.key, "No answer recorded.")
            lines.append(f"- {question.question} **Answer:** {answer}")
    else:
        lines.append("- No clarification was required.")
    lines.extend(["", "## Approved search plan", f"- Title variants: {', '.join(report.approved_search_plan.title_variants)}", f"- Location: {report.approved_search_plan.location}", f"- Date range: last {report.approved_search_plan.date_posted_days} days", f"- Target postings: {report.approved_search_plan.target_posting_count}", f"- Work arrangement: {report.approved_search_plan.work_arrangement.value}", "", "## Run notes"])
    lines.extend(f"- {item}" for item in report.run_notes)
    lines.extend(["", "## Assumptions"])
    lines.extend(f"- {item}" for item in report.assumptions)
    lines.extend(["", "## Evidence links"])
    lines.extend(f"- {link}" for link in report.evidence_links)
    lines.extend(["", "## Limitations"])
    lines.extend(f"- {item}" for item in report.limitations)
    return "\n".join(lines) + "\n"


def export_report(report: MarketReport, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"talentscout-{report.generated_at.isoformat()}-{uuid4().hex[:8]}"
    json_path, markdown_path = directory / f"{stem}.json", directory / f"{stem}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path
