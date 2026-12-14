"""Offline-safe market analysis and LLM skill extraction primitives."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import date, datetime
from math import floor
from statistics import median
from collections.abc import Callable
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage

from talent_scout.schemas import (
    CompensationAnalysis,
    CurrencyCompensationStats,
    DataCompleteness,
    DemandAnalysis,
    EmployerCount,
    JobPosting,
    SkillBatchResult,
    SkillEvidence,
    SkillAnalysis,
    SkillFrequency,
    SourceCoverage,
)

SKILL_SYNONYMS = {
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "postgre sql": "postgresql",
    "js": "javascript",
    "node": "node.js",
    "nodejs": "node.js",
    "py": "python",
    "ml": "machine learning",
    "react.js": "react",
    "reactjs": "react",
    "ts": "typescript",
    "k8s": "kubernetes",
    "powerbi": "power bi",
}
SKILL_TAXONOMY: dict[str, tuple[str, ...]] = {
    "python": ("python",), "sql": ("sql",), "excel": ("excel", "microsoft excel"),
    "postgresql": ("postgresql", "postgre sql", "postgres"),
    "tableau": ("tableau",), "power bi": ("power bi", "powerbi"), "pandas": ("pandas",),
    "numpy": ("numpy",), "statistics": ("statistics", "statistical analysis"),
    "machine learning": ("machine learning", "ml"), "data visualization": ("data visualization", "data visualisation"),
    "java": ("java",), "javascript": ("javascript", "java script", "js"), "typescript": ("typescript", "type script", "ts"),
    "react": ("react", "react.js", "reactjs"), "angular": ("angular",), "node.js": ("node.js", "nodejs", "node js"),
    "fastapi": ("fastapi", "fast api"), "django": ("django",), "flask": ("flask",),
    "spring": ("spring", "spring boot"), ".net": (".net", "dotnet", ".net core"),
    "html": ("html", "html5"), "css": ("css", "css3"), "git": ("git",), "docker": ("docker",),
    "kubernetes": ("kubernetes", "k8s"), "aws": ("aws", "amazon web services"), "azure": ("azure",),
    "gcp": ("gcp", "google cloud platform"), "linux": ("linux",), "terraform": ("terraform",),
    "jenkins": ("jenkins",), "ci/cd": ("ci/cd", "continuous integration", "continuous delivery"),
    "rest api": ("rest api", "rest apis", "restful api", "restful apis"), "graphql": ("graphql",), "microservices": ("microservices", "microservice"),
    "agile": ("agile",), "scrum": ("scrum",), "jira": ("jira",), "project management": ("project management",),
    "stakeholder management": ("stakeholder management",), "communication": ("communication skills", "written communication", "verbal communication"),
}
CONFIDENCE_THRESHOLDS = {
    "High": "At least 20 unique postings with at least 70% of the relevant evidence field present.",
    "Medium": "At least 8 unique postings, but the high-confidence threshold is not met.",
    "Low": "Fewer than 8 unique postings or materially incomplete evidence.",
}
SALARY_PATTERN = re.compile(
    r"(?P<currency>USD|INR|GBP|EUR|\$|₹|£|€)?\s*(?P<low>[\d,]+(?:\.\d+)?)"
    r"\s*(?:-|–|to)\s*(?P<high_currency>USD|INR|GBP|EUR|\$|₹|£|€)?\s*(?P<high>[\d,]+(?:\.\d+)?)\s*(?P<currency_tail>USD|INR|GBP|EUR|\$|₹|£|€)?"
    r"(?:\s*(?:/|per\s+)(?P<period>hour|hr|month|year|annual|annum))?",
    re.IGNORECASE,
)
INDIAN_LAKH_PATTERN = re.compile(
    r"(?:rs\.?|inr|₹)\s*(?P<low>[\d.]+)\s*(?:-|–|to)\s*(?P<high>[\d.]+)\s*lakhs?\s*(?:p\.?a\.?|per\s+annum|lpa)",
    re.IGNORECASE,
)
LEGAL_SUFFIX_PATTERN = re.compile(r"(?:,?\s+(?:private\s+limited|pvt\.?\s*ltd\.?|limited|ltd\.?|llc|inc\.?|corp(?:oration)?\.?))+$", re.IGNORECASE)


class StructuredSkillModel(Protocol):
    def with_structured_output(self, schema: type[SkillBatchResult]) -> Any: ...


def _percent(numerator: int, denominator: int) -> float:
    return round(100 * numerator / denominator, 1) if denominator else 0.0


def unique_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Defensive deduplication for standalone analysis as well as graph input."""
    unique: dict[str, JobPosting] = {}
    for posting in postings:
        unique.setdefault(f"{posting.source}:{posting.source_id}", posting)
    return list(unique.values())


def analyze_demand(postings: list[JobPosting], today: date | None = None) -> DemandAnalysis:
    """Compute evidence-only demand metrics; total market demand is never inferred."""
    postings = unique_postings(postings)
    today = today or date.today()
    buckets = Counter({"0-7 days": 0, "8-30 days": 0, "31-90 days": 0, "90+ days": 0, "unknown": 0})
    employers: Counter[str] = Counter()
    employer_labels: dict[str, Counter[str]] = defaultdict(Counter)
    sources: Counter[str] = Counter()
    for posting in postings:
        sources[posting.source] += 1
        if posting.company:
            key = normalize_employer_name(posting.company)
            if key:
                employers[key] += 1
                employer_labels[key][posting.company.strip()] += 1
        parsed = _parse_date(posting.created_at)
        if not parsed:
            buckets["unknown"] += 1
        else:
            days_old = max(0, (today - parsed).days)
            buckets["0-7 days" if days_old <= 7 else "8-30 days" if days_old <= 30 else "31-90 days" if days_old <= 90 else "90+ days"] += 1
    total = len(postings)
    return DemandAnalysis(
        relevant_unique_posting_count=total,
        recency_distribution=dict(buckets),
        top_hiring_employers=[EmployerCount(employer=_employer_label(key, employer_labels[key]), posting_count=count) for key, count in employers.most_common(10)],
        source_coverage=[SourceCoverage(source=name, posting_count=count) for name, count in sources.most_common()],
        data_completeness=DataCompleteness(
            employer_percentage=_percent(sum(bool(item.company) for item in postings), total),
            description_percentage=_percent(sum(bool(item.description) for item in postings), total),
            date_percentage=_percent(sum(bool(item.created_at) for item in postings), total),
            salary_percentage=_percent(sum(_salary_present(item) for item in postings), total),
        ),
    )


def normalize_employer_name(value: str | None) -> str:
    """Conservatively remove only terminal legal suffixes for aggregation."""
    if not value:
        return ""
    normalized = re.sub(r"\s+", " ", value).strip()
    normalized = LEGAL_SUFFIX_PATTERN.sub("", normalized).strip(" ,.-")
    return normalized.casefold()


def _employer_label(key: str, labels: Counter[str]) -> str:
    # Prefer the shortest real provider spelling (e.g. Infosys over Infosys Limited),
    # rather than inventing a display name or altering acronyms/capitalization.
    return min(labels, key=lambda item: (len(item), item.casefold())) if labels else key


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None


def _salary_present(posting: JobPosting) -> bool:
    return posting.salary_min is not None or posting.salary_max is not None or bool(posting.raw.get("salary"))


def _currency(value: str | None) -> str | None:
    mapping = {"$": "USD", "₹": "INR", "£": "GBP", "€": "EUR"}
    return mapping.get(value or "", (value or "").upper() or None)


def _currency_for_adzuna_country(posting: JobPosting) -> str | None:
    """Adzuna documents salary values as local-currency values for its country endpoint."""
    country = str(posting.raw.get("salary_country") or "").casefold()
    if not country:
        area = (posting.raw.get("location") or {}).get("area") if isinstance(posting.raw.get("location"), dict) else []
        country = str(area[0]).casefold() if area else ""
    return {"in": "INR", "india": "INR", "us": "USD", "usa": "USD", "united states": "USD", "gb": "GBP", "uk": "GBP", "united kingdom": "GBP"}.get(country)


def _annualize(value: float, period: str | None) -> float | None:
    factor = {"hour": 2080, "hr": 2080, "month": 12, "year": 1, "annual": 1, "annum": 1}.get((period or "").casefold())
    return value * factor if factor else None


def _parse_salary(posting: JobPosting) -> tuple[str | None, float | None, float | None, bool] | None:
    """Return currency, annual low/high and estimated flag; never currency-convert."""
    if posting.salary_min is not None or posting.salary_max is not None:
        currency = _currency(str(posting.raw.get("salary_currency") or posting.raw.get("currency") or "")) or (_currency_for_adzuna_country(posting) if posting.source == "adzuna" else None)
        low, high = posting.salary_min, posting.salary_max
        if low is None:
            low = high
        if high is None:
            high = low
        if not currency or low is None or high is None:
            return None
        # The public Adzuna schema documents local currency, but not a period for
        # salary_min/max. Never silently label those values annual.
        period = str(posting.raw.get("salary_period") or "")
        annual_low, annual_high = _annualize(low, period), _annualize(high, period)
        if annual_low is not None and annual_high is not None:
            return currency, annual_low, annual_high, posting.salary_is_estimated
        # A posting description can still provide an explicit rate and period.
        # Do not reuse salary_min/max when the API response omits that period.
    text = posting.raw.get("salary") or posting.raw.get("description")
    if not isinstance(text, str):
        return None
    indian = INDIAN_LAKH_PATTERN.search(text)
    if indian:
        return "INR", float(indian.group("low")) * 100_000, float(indian.group("high")) * 100_000, posting.salary_is_estimated
    match = SALARY_PATTERN.search(text)
    if not match:
        return None
    currency = _currency(match.group("currency") or match.group("high_currency") or match.group("currency_tail"))
    if not currency:
        return None
    low = float(match.group("low").replace(",", ""))
    high = float(match.group("high").replace(",", ""))
    return currency, _annualize(low, match.group("period")), _annualize(high, match.group("period")), posting.salary_is_estimated


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower, upper = floor(position), min(floor(position) + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def analyze_compensation(postings: list[JobPosting]) -> CompensationAnalysis:
    postings = unique_postings(postings)
    values: dict[str, list[float]] = defaultdict(list)
    disclosed: Counter[str] = Counter()
    estimated: Counter[str] = Counter()
    provider_reported: Counter[str] = Counter()
    unsupported = 0
    for posting in postings:
        if not _salary_present(posting):
            continue
        parsed = _parse_salary(posting)
        if not parsed or parsed[1] is None or parsed[2] is None:
            unsupported += 1
            continue
        currency, low, high, is_estimated = parsed
        assert currency and low is not None and high is not None
        values[currency].append((low + high) / 2)
        if is_estimated:
            estimated[currency] += 1
        elif posting.raw.get("salary_source") == "employer_disclosed":
            disclosed[currency] += 1
        else:
            provider_reported[currency] += 1
    statistics = [
        CurrencyCompensationStats(
            currency=currency,
            disclosed_posting_count=disclosed[currency],
            estimated_posting_count=estimated[currency],
            provider_reported_posting_count=provider_reported[currency],
            annualized_median=round(median(amounts), 2),
            annualized_p25=round(_percentile(amounts, 0.25), 2),
            annualized_p75=round(_percentile(amounts, 0.75), 2),
        )
        for currency, amounts in sorted(values.items())
    ]
    limitations: list[str] = []
    if not statistics:
        limitations.append("Insufficient parseable salary evidence; no salary band is recommended.")
    if len(statistics) > 1:
        limitations.append("Currencies are reported separately; no exchange-rate conversion was performed.")
    if unsupported:
        limitations.append(f"{unsupported} provider salary value(s) lacked a supported currency or period.")
    return CompensationAnalysis(
        salary_disclosure_percentage=_percent(sum(_salary_present(item) for item in postings), len(postings)),
        employer_disclosed_posting_count=sum(disclosed.values()),
        estimated_salary_posting_count=sum(estimated.values()),
        provider_reported_salary_posting_count=sum(provider_reported.values()),
        missing_salary_posting_count=len(postings) - sum(_salary_present(item) for item in postings),
        unsupported_or_unparseable_salary_count=unsupported,
        currency_statistics=statistics,
        limitations=limitations,
    )


def normalize_skill(skill: str) -> str:
    normalized = re.sub(r"\s+", " ", skill.casefold().strip())
    return SKILL_SYNONYMS.get(normalized, normalized)


def _skill_pattern(alias: str) -> re.Pattern[str]:
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(alias) + r"(?![A-Za-z0-9])", re.IGNORECASE)


def extract_taxonomy_skills(postings: list[JobPosting]) -> SkillBatchResult:
    """Offline, evidence-only fallback over full provider descriptions.

    The taxonomy is deliberately finite and matching is boundary-aware, avoiding
    false positives such as matching ``java`` inside an unrelated identifier.
    """
    skills: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for posting in unique_postings(postings):
        text = " ".join(part for part in (posting.title, posting.description or "") if part)
        for canonical, aliases in SKILL_TAXONOMY.items():
            for alias in aliases:
                match = _skill_pattern(alias).search(text)
                if not match:
                    continue
                snippet = re.sub(r"\s+", " ", text[max(0, match.start() - 70):match.end() + 110]).strip()
                if snippet and snippet not in skills[canonical][posting.source_id]:
                    skills[canonical][posting.source_id].append(snippet)
                break
    return SkillBatchResult(
        batch_index=0,
        provenance="taxonomy_fallback",
        skills=[SkillEvidence(skill=skill, posting_ids=sorted(evidence), evidence_snippets=[snippet for posting_id in sorted(evidence) for snippet in evidence[posting_id][:1]]) for skill, evidence in skills.items()],
        limitations=["Groq returned no validated skill evidence; full-description taxonomy matching was used as an offline fallback."],
    )


def skill_prompt_tokens(posting: JobPosting) -> int:
    """Conservative estimate matching the compact, evidence-only prompt below."""
    return 35 + max(30, len((posting.title + " " + (posting.description or ""))[:360]) // 4)


def build_skill_batches(postings: list[JobPosting], token_budget: int = 12_000, max_postings_per_batch: int = 200) -> list[list[JobPosting]]:
    """Batch by conservative character-to-token estimate; >200 always creates multiple batches."""
    batches: list[list[JobPosting]] = []
    current: list[JobPosting] = []
    current_tokens = 0
    for posting in postings:
        estimated_tokens = skill_prompt_tokens(posting)
        if current and (len(current) >= max_postings_per_batch or current_tokens + estimated_tokens > token_budget):
            batches.append(current)
            current, current_tokens = [], 0
        current.append(posting)
        current_tokens += estimated_tokens
    if current:
        batches.append(current)
    return batches


def free_tier_skill_batch_budget(tokens_per_minute: int, configured_budget: int) -> int:
    """Leave room for one bounded retry in the same rolling token window.

    The 200-token prompt envelope is included outside ``build_skill_batches``.
    For the default 4,000 TPM setting this caps a batch's posting content at
    1,800 tokens, so two attempts remain within the declared local limiter.
    """
    return max(1, min(3_600, configured_budget, tokens_per_minute // 2 - 200))


def extract_skill_batch(model: StructuredSkillModel | None, postings: list[JobPosting], batch_index: int, max_attempts: int = 2, attempt_gate: Callable[[], bool] | None = None, on_attempt: Callable[[], None] | None = None) -> SkillBatchResult:
    if model is None:
        return SkillBatchResult(batch_index=batch_index, limitations=["LLM skill extraction skipped because live model use is disabled."])
    compact = [{"posting_id": p.source_id, "title": p.title, "description": (p.description or "")[:360]} for p in postings]
    prompt = "Extract explicit technical/professional skills only. Return each skill with only posting_ids where it is explicitly supported. Do not infer skills.\n" + str(compact)
    for _ in range(max_attempts):
        if attempt_gate is not None and not attempt_gate():
            return SkillBatchResult(batch_index=batch_index, limitations=["LLM token-per-minute budget reached; skill extraction was skipped for this batch."])
        try:
            # Groq documents json_schema support for gpt-oss. It is more reliable
            # than tool/function output for an extraction-only response. Lightweight
            # test doubles still use the legacy no-keyword signature.
            try:
                structured_model = model.with_structured_output(SkillBatchResult, method="json_schema")
            except TypeError:
                structured_model = model.with_structured_output(SkillBatchResult)
            if on_attempt is not None:
                on_attempt()
            result = structured_model.invoke([SystemMessage(content="You are a precise job-posting skill extractor."), HumanMessage(content=prompt)])
            parsed = SkillBatchResult.model_validate(result)
            return parsed.model_copy(update={"batch_index": batch_index})
        except Exception:
            continue
    return SkillBatchResult(batch_index=batch_index, limitations=["Skill extraction returned malformed structured output after bounded retries."])


def merge_skill_batches(results: list[SkillBatchResult]) -> list[SkillFrequency]:
    merged: dict[str, set[str]] = defaultdict(set)
    snippets: dict[str, list[str]] = defaultdict(list)
    provenance: dict[str, set[str]] = defaultdict(set)
    for result in results:
        for evidence in result.skills:
            skill = normalize_skill(evidence.skill)
            if skill:
                merged[skill].update(evidence.posting_ids)
                provenance[skill].add(result.provenance)
                for snippet in evidence.evidence_snippets:
                    if snippet not in snippets[skill]:
                        snippets[skill].append(snippet)
    return [SkillFrequency(skill=skill, posting_count=len(ids), supporting_posting_ids=sorted(ids), evidence_snippets=snippets[skill][:5], extraction_provenance=sorted(provenance[skill])) for skill, ids in sorted(merged.items(), key=lambda item: (-len(item[1]), item[0])) if ids]


def resolve_skill_analysis(postings: list[JobPosting], results: list[SkillBatchResult]) -> tuple[list[SkillFrequency], SkillAnalysis, list[SkillBatchResult]]:
    skills = merge_skill_batches(results)
    coverage = _percent(sum(bool(posting.description) for posting in postings), len(postings))
    fallback_used = False
    if not skills and postings:
        fallback = extract_taxonomy_skills(postings)
        results = results + [fallback]
        skills = merge_skill_batches([fallback])
        fallback_used = True
    methods = sorted({result.provenance for result in results if result.skills}) or (["taxonomy_fallback"] if fallback_used else ["llm"])
    limitations = list(dict.fromkeys(item for result in results for item in result.limitations))
    return skills, SkillAnalysis(methods=methods, analyzed_posting_count=len(postings), description_coverage_percentage=coverage, fallback_used=fallback_used, limitations=limitations), results
