"""Offline UI integration tests using synthetic state only; no real API results."""

from langgraph.checkpoint.memory import InMemorySaver

from talent_scout.frontend.controller import continue_run, snapshot, start
from talent_scout.frontend.styles import neo_tactile_css
from talent_scout.graph import build_graph
from talent_scout.history import ResearchHistory
from talent_scout.preferences import PreferenceMemory


def test_neo_tactile_styles_include_reference_surface_and_motion_tokens() -> None:
    css = neo_tactile_css()
    for token in ("#F3F1ED", "#91AD99", "#80BEDD", "tactile-base", "inset", "prefers-reduced-motion", "pulse"):
        assert token in css


def test_controller_preserves_interrupt_resume_and_explicit_preference_save(settings, tmp_path) -> None:
    memory = PreferenceMemory(tmp_path / "preferences.sqlite")
    graph = build_graph(settings, InMemorySaver(), preference_memory=memory, history=ResearchHistory(tmp_path / "history.sqlite"))
    initial = start(graph, "ui-thread", "ui-user", {"role": "Data Analyst", "location": "Bangalore", "currency": "INR", "work_arrangement": "hybrid"})
    assert initial.next_nodes == ("approve_plan",)
    plan = initial.values["search_plan"]
    completed = continue_run(graph, "ui-thread", {"approved": True, "plan": plan, "save_preferences": True})
    assert completed.values["final_report"]["analysis_status"] == "no_evidence"
    assert memory.review("ui-user").currency == "INR"
    assert snapshot(graph, "ui-thread").values["report_paths"]["json"].endswith(".json")


def test_history_is_user_isolated(tmp_path) -> None:
    history = ResearchHistory(tmp_path / "history.sqlite")
    history.record("a", "report-a", "a.json", "a.md")
    history.record("b", "report-b", "b.json", "b.md")
    assert [entry.research_id for entry in history.list_for_user("a")] == ["report-a"]
