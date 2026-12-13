import httpx

from talent_scout.adzuna import AdzunaClient, create_adzuna_search_tool, parse_tool_result
from talent_scout.config import Settings
from talent_scout.persistence import PersistentJobCache


def test_disabled_client_never_calls_network(settings: Settings) -> None:
    result = AdzunaClient(settings).search("Data Analyst", "Bangalore")
    assert result.postings == []
    assert result.limited is True
    assert result.warning == "Live API use is disabled."


def test_normalizes_and_caches_explicit_mock_data(tmp_path) -> None:
    settings = Settings("not-used", "model", "id", "key", "gb", True, tmp_path / "db.sqlite", 2, 3)
    requests = 0
    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, json={"count": 1, "results": [{"id": "a1", "title": "Data Analyst", "redirect_url": "https://example.test/a1", "company": {"display_name": "Acme"}, "location": {"display_name": "Bangalore"}}]})
    client = AdzunaClient(settings, transport=httpx.MockTransport(handler), sleep=lambda _: None, cache=PersistentJobCache(tmp_path / "cache.sqlite", 3600))
    first = client.search("Data Analyst", "Bangalore")
    second = client.search("Data Analyst", "Bangalore")
    assert first.postings[0].source_id == "a1"
    assert second.postings[0].title == "Data Analyst"
    assert requests == 1


def test_langchain_tool_returns_validated_json(settings: Settings) -> None:
    tool = create_adzuna_search_tool(AdzunaClient(settings))
    result = parse_tool_result(tool.invoke({"query": "Data Analyst", "location": "Bangalore"}))
    assert result.limited
