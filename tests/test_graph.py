from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from talent_scout.graph import _is_relevant_posting, _request_from_state, build_graph, create_sqlite_checkpointer, detect_ambiguity
from talent_scout.schemas import HiringRequest, JobPosting, SearchPlan


class FakeBoundModel:
    def invoke(self, messages: list[Any]) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"query": "Data Analyst", "location": "Bangalore"}, "id": "mock-call", "type": "tool_call"}])


class FakeModel:
    def bind_tools(self, tools: list[Any]) -> FakeBoundModel:
        return FakeBoundModel()


class WrongCountryBoundModel:
    def invoke(self, messages: list[Any]) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"query": "Data Analyst", "location": "Bangalore", "country": "gb"}, "id": "wrong-country", "type": "tool_call"}])


class WrongCountryModel:
    def bind_tools(self, tools: list[Any]) -> WrongCountryBoundModel:
        return WrongCountryBoundModel()


def test_detects_targeted_ambiguity() -> None:
    questions = detect_ambiguity(HiringRequest(role="Engineer", location="Texas"))
    assert questions[0].key == "specialization"
    assert len(questions) == 1


def test_clear_request_skips_clarification_and_pauses_for_plan(settings) -> None:
    graph = build_graph(settings, InMemorySaver(), lambda _: FakeModel())
    config = {"configurable": {"thread_id": "clear-request"}}
    graph.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}, "min_postings": 2}, config)
    snapshot = graph.get_state(config)
    assert snapshot.next == ("approve_plan",)
    assert snapshot.values["search_plan"]["location"] == "Bangalore"


def test_search_forces_country_derived_from_request_over_model_tool_argument(settings) -> None:
    graph = build_graph(settings, InMemorySaver(), lambda _: WrongCountryModel())
    config = {"configurable": {"thread_id": "country-is-graph-controlled"}}
    graph.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}, "min_postings": 1}, config)
    graph.invoke(__import__("langgraph.types", fromlist=["Command"]).Command(resume={"approved": True}), config)
    events = graph.get_state(config).values["events"]
    assert "country 'in'" in " ".join(events)


def test_ambiguous_request_pauses_then_resumes_to_plan_approval(settings) -> None:
    graph = build_graph(settings, InMemorySaver(), lambda _: FakeModel())
    config = {"configurable": {"thread_id": "ambiguous-request"}}
    graph.invoke({"request": {"role": "Engineer", "location": "Texas"}, "min_postings": 2}, config)
    assert graph.get_state(config).next == ("clarify",)
    graph.invoke(__import__("langgraph.types", fromlist=["Command"]).Command(resume={"specialization": "backend", "work_arrangement": "hybrid"}), config)
    snapshot = graph.get_state(config)
    assert snapshot.next == ("approve_plan",)
    assert snapshot.values["search_plan"]["title_variants"][0] == "backend Engineer"


def test_vague_clarification_repeats_the_same_human_pause_until_specific(settings) -> None:
    graph = build_graph(settings, InMemorySaver(), lambda _: FakeModel())
    config = {"configurable": {"thread_id": "vague-clarification"}}
    graph.invoke({"request": {"role": "Engineer", "location": "Texas"}}, config)
    graph.invoke(__import__("langgraph.types", fromlist=["Command"]).Command(resume={"specialization": "not sure"}), config)
    snapshot = graph.get_state(config)
    assert snapshot.next == ("clarify",)
    assert snapshot.values["clarification_questions"][0]["key"] == "specialization"
    graph.invoke(__import__("langgraph.types", fromlist=["Command"]).Command(resume={"specialization": "Software Engineer"}), config)
    assert graph.get_state(config).next == ("approve_plan",)


def test_full_specialization_replaces_generic_role_without_duplication(settings) -> None:
    graph = build_graph(settings, InMemorySaver(), lambda _: FakeModel())
    config = {"configurable": {"thread_id": "full-specialization"}}
    graph.invoke({"request": {"role": "Engineer", "location": "Texas"}}, config)
    graph.invoke(__import__("langgraph.types", fromlist=["Command"]).Command(resume={"specialization": "Software Engineer"}), config)
    assert graph.get_state(config).values["search_plan"]["title_variants"][0] == "Software Engineer"


def test_resolved_request_uses_full_clarified_role_for_reporting() -> None:
    request = _request_from_state({"request": {"role": "Engineer", "location": "Texas"}, "clarification_answers": {"specialization": "Software Engineer"}})
    assert request.role == "Software Engineer"


def test_broadening_is_bounded_when_live_search_disabled(settings) -> None:
    graph = build_graph(settings, InMemorySaver(), lambda _: FakeModel())
    config = {"configurable": {"thread_id": "bounded-broaden"}}
    graph.invoke({"request": {"role": "Data Analyst", "location": "Bangalore", "work_arrangement": "remote"}, "min_postings": 2}, config)
    graph.invoke(__import__("langgraph.types", fromlist=["Command"]).Command(resume={"approved": True}), config)
    result = graph.get_state(config).values
    assert result["broaden_attempts"] == 2
    assert result["deduplicated_postings"] == []
    assert any("fewer postings" in item for item in result["limitations"])
    assert result["final_report"]["demand"]["relevant_unique_posting_count"] == 0
    assert result["final_report"]["analysis_status"] == "no_evidence"
    assert result["final_report"]["hiring_outlook"] is None
    assert result["final_report"]["market_synthesis"]["method"] == "skipped_no_evidence"
    assert "No hiring outlook is assessed" in result["final_report"]["hiring_outlook_justification"]
    assert result["final_report"]["priority_skills"] == []
    assert result["final_report"]["recommended_role"]["job_title"] == "Insufficient evidence"
    assert not any("skill-analysis batches" in item.casefold() or "synthesis" in item.casefold() for item in result["events"])
    assert result["report_paths"]["json"].endswith(".json")


def test_controlled_run_can_disable_search_broadening(settings) -> None:
    from dataclasses import replace

    graph = build_graph(replace(settings, max_broaden_attempts=0), InMemorySaver(), lambda _: FakeModel())
    config = {"configurable": {"thread_id": "no-broadening"}}
    graph.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}, "min_postings": 2}, config)
    graph.invoke(__import__("langgraph.types", fromlist=["Command"]).Command(resume={"approved": True}), config)
    result = graph.get_state(config).values
    assert result.get("broaden_attempts", 0) == 0
    assert "Completed with limited evidence." in result["events"]
    assert any("broadening was disabled" in limitation for limitation in result["limitations"])


def test_relevance_validation_rejects_wrong_location_and_explicit_junior_mismatch() -> None:
    request = HiringRequest(role="Software Engineer", location="Texas", seniority="Senior")
    plan = SearchPlan(title_variants=["Software Engineer"], location="Texas", rationale="Synthetic relevance test.")
    matching = JobPosting(source="synthetic", source_id="good", title="Senior Software Engineer", company="Acme", location="Austin, Texas", redirect_url="https://example.test/good")
    wrong_location = matching.model_copy(update={"source_id": "wrong-location", "location": "Bangalore"})
    junior = matching.model_copy(update={"source_id": "junior", "title": "Junior Software Engineer"})
    assert _is_relevant_posting(matching, request, plan)
    assert not _is_relevant_posting(wrong_location, request, plan)
    assert not _is_relevant_posting(junior, request, plan)


def test_relevance_validation_normalizes_provider_location_punctuation() -> None:
    request = HiringRequest(role="Data Analyst", location="Bangalore")
    plan = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", rationale="Synthetic punctuation test.")
    posting = JobPosting(source="synthetic", source_id="comma-location", title="Data Analyst", company="Acme", location="Bangalore, Karnataka", redirect_url="https://example.test/comma-location")
    assert _is_relevant_posting(posting, request, plan)


def test_sqlite_checkpointer_preserves_interrupt_for_thread(settings, tmp_path) -> None:
    checkpointer = create_sqlite_checkpointer(tmp_path / "durable.sqlite")
    graph = build_graph(settings, checkpointer, lambda _: FakeModel())
    config = {"configurable": {"thread_id": "persistent-thread"}}
    graph.invoke({"request": {"role": "Data Analyst", "location": "Bangalore", "work_arrangement": "remote"}}, config)
    assert graph.get_state(config).next == ("approve_plan",)
