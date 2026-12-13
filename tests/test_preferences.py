from langgraph.checkpoint.memory import InMemorySaver

from talent_scout.graph import build_graph
from talent_scout.preferences import PreferenceMemory


def test_preferences_survive_restart_and_are_user_isolated(tmp_path) -> None:
    path = tmp_path / "preferences.sqlite"
    first = PreferenceMemory(path)
    first.update("user-a", {"currency": "inr", "seniority": "senior", "preferred_locations": ["Bangalore"]})
    restarted = PreferenceMemory(path)
    assert restarted.review("user-a").currency == "INR"
    assert restarted.review("user-b").currency is None


def test_current_request_overrides_confirmed_preferences(tmp_path) -> None:
    memory = PreferenceMemory(tmp_path / "preferences.sqlite")
    memory.update("user-a", {"currency": "INR", "work_arrangement": "hybrid", "preferred_locations": ["Bangalore"]})
    applied, fields = memory.apply_to_request("user-a", {"role": "Data Analyst", "location": "Austin", "currency": "USD", "work_arrangement": "remote"})
    assert applied.currency == "USD"
    assert applied.location == "Austin"
    assert applied.work_arrangement == "remote"
    assert fields == {}


def test_review_update_clear_and_graph_application_event(settings, tmp_path) -> None:
    memory = PreferenceMemory(tmp_path / "preferences.sqlite")
    memory.update("user-a", {"preferred_locations": ["Bangalore"], "seniority": "mid"})
    graph = build_graph(settings, InMemorySaver(), preference_memory=memory)
    config = {"configurable": {"thread_id": "new-thread"}}
    graph.invoke({"user_id": "user-a", "request": {"role": "Data Analyst"}}, config)
    state = graph.get_state(config).values
    assert state["search_plan"]["location"] == "Bangalore"
    assert state["applied_preferences"]["location"] == "Bangalore"
    assert any("Applied confirmed preferences" in event for event in state["events"])
    memory.clear("user-a")
    assert memory.review("user-a").preferred_locations == []
