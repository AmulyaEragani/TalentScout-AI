"""Validated domain models. No model may represent invented job data."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from html import unescape
from html.parser import HTMLParser
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator, model_validator


class _PlainTextHTMLParser(HTMLParser):
    """Small dependency-free HTML-to-text adapter for untrusted provider copy."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def provider_plain_text(value: str | None) -> str | None:
    if not value:
        return value
    parser = _PlainTextHTMLParser()
    try:
        parser.feed(unescape(value))
        parser.close()
        text = " ".join(parser.parts)
    except Exception:
        text = unescape(value)
    return " ".join(text.split())


class WorkArrangement(StrEnum):
    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"
    UNSPECIFIED = "unspecified"


class HiringRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    role: str = Field(min_length=2, max_length=160)
    location: str | None = Field(default=None, max_length=160)
    seniority: str | None = Field(default=None, max_length=80)
    currency: str | None = Field(default=None, pattern=r"^[A-Za-z]{3}$")
    work_arrangement: WorkArrangement = WorkArrangement.UNSPECIFIED
    details: str | None = Field(default=None, max_length=1_500)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str | None) -> str | None:
        return value.upper() if value else value


class ClarificationQuestion(BaseModel):
    key: str = Field(pattern=r"^[a-z_]+$")
    question: str = Field(min_length=5, max_length=300)
    rationale: str = Field(min_length=5, max_length=300)


class SearchPlan(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    title_variants: list[str] = Field(min_length=1, max_length=6)
    location: str = Field(min_length=2, max_length=160)
    date_posted_days: int = Field(default=30, ge=1, le=90)
    target_posting_count: int = Field(default=10, ge=1, le=100)
    work_arrangement: WorkArrangement = WorkArrangement.UNSPECIFIED
    rationale: str = Field(min_length=10, max_length=600)


class JobPosting(BaseModel):
    """A normalized, source-attributed job posting from a real provider."""

    model_config = ConfigDict(extra="ignore")

    source: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    company: str | None = None
    location: str | None = None
    description: str | None = None
    redirect_url: HttpUrl
    created_at: str | None = None
    salary_min: float | None = Field(default=None, ge=0)
    salary_max: float | None = Field(default=None, ge=0)
    salary_is_estimated: bool = False
    # Source payload is retained in graph state for honest provider-specific parsing.
    # It is deliberately excluded from the final report schema.
    raw: dict[str, Any] = Field(default_factory=dict, repr=False)

    @field_validator("description", mode="before")
    @classmethod
    def normalize_provider_description(cls, value: Any) -> str | None:
        return provider_plain_text(str(value)) if value is not None else None


class SearchToolResult(BaseModel):
    query: str
    location: str
    postings: list[JobPosting] = Field(default_factory=list)
    total_available: int | None = Field(default=None, ge=0)
    limited: bool = False
    warning: str | None = None


class ConfidenceLevel(StrEnum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class HiringOutlook(StrEnum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class AnalysisStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    LIMITED_EVIDENCE = "limited_evidence"
    NO_EVIDENCE = "no_evidence"


class EmployerCount(BaseModel):
    employer: str
    posting_count: int = Field(ge=1)


class SourceCoverage(BaseModel):
    source: str
    posting_count: int = Field(ge=1)


class DataCompleteness(BaseModel):
    employer_percentage: float = Field(ge=0, le=100)
    description_percentage: float = Field(ge=0, le=100)
    date_percentage: float = Field(ge=0, le=100)
    salary_percentage: float = Field(ge=0, le=100)


class DemandAnalysis(BaseModel):
    relevant_unique_posting_count: int = Field(ge=0)
    recency_distribution: dict[str, int]
    top_hiring_employers: list[EmployerCount]
    source_coverage: list[SourceCoverage]
    data_completeness: DataCompleteness


class CurrencyCompensationStats(BaseModel):
    currency: str
    disclosed_posting_count: int = Field(ge=0)
    estimated_posting_count: int = Field(ge=0)
    provider_reported_posting_count: int = Field(default=0, ge=0)
    annualized_median: float | None = Field(default=None, ge=0)
    annualized_p25: float | None = Field(default=None, ge=0)
    annualized_p75: float | None = Field(default=None, ge=0)


class CompensationAnalysis(BaseModel):
    salary_disclosure_percentage: float = Field(ge=0, le=100)
    employer_disclosed_posting_count: int = Field(ge=0)
    estimated_salary_posting_count: int = Field(ge=0)
    provider_reported_salary_posting_count: int = Field(default=0, ge=0)
    missing_salary_posting_count: int = Field(default=0, ge=0)
    unsupported_or_unparseable_salary_count: int = Field(ge=0)
    currency_statistics: list[CurrencyCompensationStats]
    limitations: list[str] = Field(default_factory=list)


class SkillEvidence(BaseModel):
    skill: str
    posting_ids: list[str] = Field(default_factory=list)
    evidence_snippets: list[str] = Field(default_factory=list)


class SkillFrequency(BaseModel):
    skill: str
    posting_count: int = Field(ge=1)
    supporting_posting_ids: list[str] = Field(default_factory=list)
    evidence_snippets: list[str] = Field(default_factory=list)
    extraction_provenance: list[str] = Field(default_factory=list)


class SkillBatchResult(BaseModel):
    # Graph assigns this internal index after validated LLM extraction.
    batch_index: int = Field(default=0, ge=0)
    skills: list[SkillEvidence] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    provenance: str = "llm"


class SkillAnalysis(BaseModel):
    methods: list[str] = Field(default_factory=list)
    analyzed_posting_count: int = Field(default=0, ge=0)
    description_coverage_percentage: float = Field(default=0, ge=0, le=100)
    fallback_used: bool = False
    limitations: list[str] = Field(default_factory=list)


class Insight(BaseModel):
    statement: str
    confidence: ConfidenceLevel
    supporting_posting_count: int = Field(ge=0)
    evidence_posting_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def count_matches_evidence(self) -> "Insight":
        if self.supporting_posting_count != len(self.evidence_posting_ids):
            raise ValueError("supporting_posting_count must match the number of evidence_posting_ids")
        return self


class SalaryBandRecommendation(BaseModel):
    currency: str
    annualized_low: float = Field(ge=0)
    annualized_high: float = Field(ge=0)
    evidence_posting_count: int = Field(ge=1)


class Recommendation(BaseModel):
    job_title: str
    salary_band: SalaryBandRecommendation | None = None
    priority_skills: list[str] = Field(default_factory=list)
    priority_skills_rationale: str | None = None


class MarketSynthesisDraft(BaseModel):
    """Untrusted structured LLM proposal, validated against Python evidence."""

    model_config = ConfigDict(extra="forbid")

    executive_summary: str = Field(min_length=40, max_length=900)
    insights: list[Insight] = Field(default_factory=list, max_length=5)
    suggested_job_title: str = Field(min_length=2, max_length=160)
    priority_skills: list[str] = Field(default_factory=list, max_length=8)
    priority_skills_rationale: str = Field(min_length=10, max_length=500)
    salary_band: SalaryBandRecommendation | None = None
    hiring_outlook: HiringOutlook
    hiring_outlook_justification: str = Field(min_length=10, max_length=500)
    limitations: list[str] = Field(default_factory=list, max_length=8)


class SynthesisInsightProposal(BaseModel):
    """Small, strict-schema-safe proposal from the LLM.

    Python derives the final supporting count and confidence from these IDs.
    Keeping those calculated fields out of the model response prevents the LLM
    from becoming an authority for numeric evidence.
    """

    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=5, max_length=500)
    evidence_posting_ids: list[str] = Field(min_length=1, max_length=8)


class MarketSynthesisProposal(BaseModel):
    """Strict intermediate shape used for Groq JSON-schema decoding only."""

    model_config = ConfigDict(extra="forbid")

    executive_summary: str = Field(min_length=40, max_length=900)
    insights: list[SynthesisInsightProposal] = Field(max_length=5)
    suggested_job_title: str = Field(min_length=2, max_length=160)
    priority_skills: list[str] = Field(max_length=8)
    priority_skills_rationale: str = Field(min_length=10, max_length=500)
    salary_recommendation: Literal["supported", "unavailable"]
    hiring_outlook: HiringOutlook
    hiring_outlook_justification: str = Field(min_length=10, max_length=500)
    limitations: list[str] = Field(max_length=8)


class SynthesisProvenance(BaseModel):
    """Separate from skill provenance so reports never misstate LLM involvement."""

    method: Literal["llm", "deterministic_fallback", "skipped_no_evidence", "not_run"] = "not_run"
    attempts: int = Field(default=0, ge=0, le=2)
    fallback_used: bool = False
    input_token_estimate: int = Field(default=0, ge=0)
    provider_token_usage: dict[str, int] = Field(default_factory=dict)
    diagnostics: list[str] = Field(default_factory=list, max_length=8)
    limitations: list[str] = Field(default_factory=list)


class MarketReport(BaseModel):
    generated_at: date
    analysis_status: AnalysisStatus
    executive_summary: str = Field(min_length=1)
    demand: DemandAnalysis
    compensation: CompensationAnalysis
    priority_skills: list[SkillFrequency]
    skill_analysis: SkillAnalysis = Field(default_factory=SkillAnalysis)
    market_synthesis: SynthesisProvenance = Field(default_factory=SynthesisProvenance)
    insights: list[Insight]
    recommended_role: Recommendation
    # An outlook is a qualified estimate from posting evidence. It must remain
    # absent for a zero-evidence run rather than presenting a fabricated signal.
    hiring_outlook: HiringOutlook | None = None
    hiring_outlook_justification: str
    confidence_thresholds: dict[str, str]
    run_notes: list[str] = Field(default_factory=list)
    clarification_questions: list[ClarificationQuestion] = Field(default_factory=list)
    clarification_answers: dict[str, str] = Field(default_factory=dict)
    approved_search_plan: SearchPlan
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    evidence_links: list[HttpUrl] = Field(default_factory=list)
