"""Synthetic fixtures only: no assertion represents genuine market evidence."""

from datetime import date

from langgraph.types import Send

from talent_scout.analysis import analyze_compensation, analyze_demand, build_skill_batches, extract_skill_batch, extract_taxonomy_skills, free_tier_skill_batch_budget, merge_skill_batches, resolve_skill_analysis, skill_prompt_tokens
from talent_scout.reporting import build_market_report
from talent_scout.schemas import SearchPlan
from talent_scout.graph import skill_batch_router
from talent_scout.schemas import JobPosting, SkillBatchResult, SkillEvidence


def posting(identifier: str, **overrides) -> JobPosting:
    values = {
        "source": "synthetic-test",
        "source_id": identifier,
        "title": "Data Analyst",
        "company": "Acme",
        "location": "Bangalore",
        "description": "Use Python, SQL and PostgreSQL.",
        "redirect_url": f"https://example.test/{identifier}",
        "created_at": "2026-12-10",
        "raw": {},
    }
    values.update(overrides)
    return JobPosting(**values)


def test_demand_uses_sampled_unique_postings_and_completeness() -> None:
    items = [posting("a", created_at="2026-12-12"), posting("b", company=None, description=None, created_at=None, source="jooble")]
    result = analyze_demand(items, today=date(2026, 12, 13))
    assert result.relevant_unique_posting_count == 2
    assert result.recency_distribution["0-7 days"] == 1
    assert result.recency_distribution["unknown"] == 1
    assert result.data_completeness.employer_percentage == 50.0
    assert {source.source for source in result.source_coverage} == {"synthetic-test", "jooble"}


def test_demand_defensively_deduplicates_repeated_postings() -> None:
    item = posting("same")
    assert analyze_demand([item, item]).relevant_unique_posting_count == 1


def test_compensation_normalizes_periods_without_currency_conversion() -> None:
    items = [
        posting("monthly", raw={"salary": "₹ 50,000 - ₹ 70,000 per month"}),
        posting("hourly", raw={"salary": "USD 25 - 30 per hour"}),
        posting("annual", source="adzuna", salary_min=100000, salary_max=120000, raw={"salary_currency": "USD", "salary_period": "year"}),
        posting("unknown", raw={"salary": "competitive"}),
    ]
    result = analyze_compensation(items)
    stats = {item.currency: item for item in result.currency_statistics}
    assert stats["INR"].annualized_median == 720000.0
    assert stats["USD"].provider_reported_posting_count == 2
    assert result.salary_disclosure_percentage == 100.0
    assert result.unsupported_or_unparseable_salary_count == 1
    assert any("no exchange-rate conversion" in item for item in result.limitations)


def test_missing_salary_evidence_is_graceful() -> None:
    result = analyze_compensation([posting("none", raw={})])
    assert result.currency_statistics == []
    assert "Insufficient parseable salary evidence" in result.limitations[0]


def test_conservatively_merges_terminal_employer_legal_suffixes() -> None:
    result = analyze_demand([posting("one", company="Infosys Limited"), posting("two", company="Infosys"), posting("three", company="Infosys Consulting")])
    counts = {item.employer: item.posting_count for item in result.top_hiring_employers}
    assert counts["Infosys"] == 2
    assert counts["Infosys Consulting"] == 1


def test_indian_lakh_salary_is_annualized_but_not_claimed_employer_disclosed() -> None:
    result = analyze_compensation([posting("lakh", raw={"salary": "Rs 2 - 4 lakhs p.a."})])
    stat = result.currency_statistics[0]
    assert stat.currency == "INR"
    assert stat.annualized_median == 300000.0
    assert stat.disclosed_posting_count == 0
    assert stat.provider_reported_posting_count == 1
    assert result.missing_salary_posting_count == 0


def test_skill_limitation_marks_report_partial_and_withholds_salary_band() -> None:
    items = [posting("a", raw={"salary": "Rs 2 - 4 lakhs p.a."}), posting("b", raw={"salary": "Rs 3 - 5 lakhs p.a."}), posting("c", raw={"salary": "Rs 4 - 6 lakhs p.a."})]
    demand, compensation = analyze_demand(items), analyze_compensation(items)
    report = build_market_report("Data Analyst", SearchPlan(title_variants=["Data Analyst"], location="Hyderabad", rationale="Synthetic test plan rationale."), items, demand, compensation, [], {}, [], ["LLM token-per-minute budget reached; skill extraction was skipped for this batch."])
    assert report.analysis_status.value == "partial"
    assert report.recommended_role.salary_band is None


def test_skill_synonyms_and_duplicate_evidence_count_once() -> None:
    merged = merge_skill_batches([
        SkillBatchResult(batch_index=0, skills=[SkillEvidence(skill="Postgres", posting_ids=["a", "a"]), SkillEvidence(skill="Python", posting_ids=["a"])]),
        SkillBatchResult(batch_index=1, skills=[SkillEvidence(skill="PostgreSQL", posting_ids=["a", "b"])]),
    ])
    postgres = next(item for item in merged if item.skill == "postgresql")
    assert postgres.posting_count == 2
    assert postgres.supporting_posting_ids == ["a", "b"]


def test_over_200_postings_are_mandatorily_batched() -> None:
    batches = build_skill_batches([posting(str(index), description="x") for index in range(201)], token_budget=100_000)
    assert [len(batch) for batch in batches] == [200, 1]


def test_250_synthetic_postings_are_batched_and_merged_without_duplicate_skill_evidence() -> None:
    """Regression coverage for the assessment-scale 250–500 posting range."""
    items = [posting(str(index), description="Python and Postgres") for index in range(250)]
    batches = build_skill_batches(items, token_budget=100_000)
    assert [len(batch) for batch in batches] == [200, 50]
    first = extract_taxonomy_skills(batches[0])
    first.batch_index = 0
    second = extract_taxonomy_skills(batches[1])
    second.batch_index = 1
    skills = merge_skill_batches([first, second])
    assert next(item for item in skills if item.skill == "python").posting_count == 250
    assert next(item for item in skills if item.skill == "postgresql").posting_count == 250


def test_compact_skill_batches_fit_the_free_tier_token_gate() -> None:
    batches = build_skill_batches([posting(str(index), description="x" * 1_200) for index in range(30)], token_budget=3_600)
    assert all(200 + sum(skill_prompt_tokens(item) for item in batch) <= 4_000 for batch in batches)


def test_free_tier_batch_budget_leaves_room_for_a_bounded_retry() -> None:
    content_budget = free_tier_skill_batch_budget(4_000, 12_000)
    assert content_budget == 1_800
    assert 2 * (200 + content_budget) == 4_000


def test_taxonomy_fallback_matches_multiword_aliases_once_per_posting_with_evidence() -> None:
    items = [
        posting("one", description="Build RESTful APIs with React.js and PostgreSQL. React.js appears twice: React.js."),
        posting("two", description="Strong experience with REST API design and Postgres is required."),
    ]
    result = extract_taxonomy_skills(items)
    skills = merge_skill_batches([result])
    rest = next(item for item in skills if item.skill == "rest api")
    postgres = next(item for item in skills if item.skill == "postgresql")
    assert rest.posting_count == 2
    assert postgres.posting_count == 2
    assert rest.extraction_provenance == ["taxonomy_fallback"]
    assert rest.evidence_snippets


def test_taxonomy_fallback_uses_word_boundaries_to_prevent_false_positives() -> None:
    result = extract_taxonomy_skills([posting("false", description="A javascripted workflow and excelled communication are not technical requirements.")])
    assert result.skills == []


def test_fallback_is_recorded_when_llm_has_no_validated_skills() -> None:
    items = [posting("a", description="Python and SQL are required.")]
    skills, metadata, _ = resolve_skill_analysis(items, [SkillBatchResult(batch_index=0, limitations=["LLM rate limited."])])
    assert {skill.skill for skill in skills} == {"python", "sql"}
    assert metadata.fallback_used is True
    assert metadata.methods == ["taxonomy_fallback"]


def test_adzuna_values_without_documented_period_are_not_annualized() -> None:
    result = analyze_compensation([posting("salary", source="adzuna", salary_min=100000, salary_max=120000, raw={"salary_country": "us"})])
    assert result.currency_statistics == []
    assert result.unsupported_or_unparseable_salary_count == 1


def test_explicit_salary_in_adzuna_description_is_normalized_with_provider_provenance() -> None:
    item = posting("explicit", source="adzuna", salary_min=100000, salary_max=120000, raw={"salary_country": "us", "description": "Salary: $120,000 - $150,000 per year"})
    result = analyze_compensation([item])
    assert result.currency_statistics[0].currency == "USD"
    assert result.currency_statistics[0].annualized_median == 135000.0
    assert result.currency_statistics[0].provider_reported_posting_count == 1


def test_large_dataset_graph_router_emits_parallel_send_tasks() -> None:
    routes = skill_batch_router({"deduplicated_postings": [posting(str(index), description="x").model_dump(mode="json") for index in range(201)]})
    assert len(routes) >= 2
    assert all(isinstance(route, Send) for route in routes)


def test_malformed_structured_skill_output_has_bounded_retries() -> None:
    class BrokenStructured:
        calls = 0

        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            self.calls += 1
            raise ValueError("malformed")

    model = BrokenStructured()
    result = extract_skill_batch(model, [posting("a")], batch_index=0, max_attempts=2)
    assert model.calls == 2
    assert result.skills == []
    assert "malformed structured output" in result.limitations[0]


def test_provider_description_is_decoded_and_safely_converted_to_plain_text() -> None:
    item = posting("html", description="<p>Python &amp; SQL<br/>experience</p>")
    assert item.description == "Python & SQL experience"
