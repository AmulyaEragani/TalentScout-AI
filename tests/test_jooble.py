import httpx

from talent_scout.config import Settings
from talent_scout.jooble import JoobleClient
from talent_scout.providers import create_jobs_provider, create_jobs_search_tool, parse_tool_result


def live_jooble_settings(tmp_path, **overrides) -> Settings:
    values = {
        "groq_api_key": None,
        "groq_model": "model",
        "adzuna_app_id": None,
        "adzuna_app_key": None,
        "adzuna_country": "gb",
        "live_mode": True,
        "checkpoint_db": tmp_path / "db.sqlite",
        "min_postings": 2,
        "max_concurrency": 3,
        "jobs_provider": "jooble",
        "jobs_country": "in",
        "jooble_api_key_in": "in-test-key",
        "max_provider_requests": 2,
        "cache_db": tmp_path / "jooble-cache.sqlite",
        "preference_db": tmp_path / "preferences.sqlite",
    }
    values.update(overrides)
    return Settings(**values)


def test_disabled_jooble_never_calls_network(settings: Settings) -> None:
    result = JoobleClient(settings).search("Data Analyst", "Bangalore")
    assert result.postings == []
    assert result.warning == "Live API use is disabled."


def test_jooble_normalizes_available_fields_and_preserves_missing_ones(tmp_path) -> None:
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        assert request.method == "POST"
        assert request.url.path.endswith("in-test-key")
        return httpx.Response(200, json={"totalCount": 1, "jobs": [{"id": "job-7", "title": "Data Analyst", "link": "https://example.test/jobs/7", "location": "Bangalore", "updated": "2026-12-13", "snippet": "SQL and Python"}]})

    client = JoobleClient(live_jooble_settings(tmp_path), transport=httpx.MockTransport(handler), sleep=lambda _: None)
    first = client.search("Data Analyst", "Bangalore", country="in")
    second = client.search("Data Analyst", "Bangalore", country="in")
    posting = first.postings[0]
    assert posting.source == "jooble"
    assert posting.company is None
    assert posting.salary_min is None and posting.salary_max is None
    assert posting.description == "SQL and Python"
    assert second.postings[0].source_id == "job-7"
    assert requests == 1


def test_indian_key_is_not_used_for_us_search(tmp_path) -> None:
    client = JoobleClient(live_jooble_settings(tmp_path))
    result = client.search("Data Analyst", "Austin", country="us")
    assert result.postings == []
    assert "country 'us'" in (result.warning or "")


def test_jooble_request_budget_is_enforced(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"totalCount": 0, "jobs": []})

    settings = live_jooble_settings(tmp_path, max_provider_requests=1)
    client = JoobleClient(settings, transport=httpx.MockTransport(handler), sleep=lambda _: None)
    client.search("Data Analyst", "Bangalore")
    result = client.search("Analytics Analyst", "Bangalore")
    assert result.warning == "Jooble request budget is exhausted."


def test_jooble_returns_redacted_warning_for_non_retryable_http_error(tmp_path) -> None:
    client = JoobleClient(
        live_jooble_settings(tmp_path),
        transport=httpx.MockTransport(lambda request: httpx.Response(403)),
        max_attempts=1,
    )
    result = client.search("Data Analyst", "Bangalore")
    assert result.warning == "Jooble returned HTTP 403."


def test_india_uses_documented_regional_default_endpoint(tmp_path) -> None:
    settings = live_jooble_settings(tmp_path)
    assert settings.jooble_endpoint_for("in") == "https://in.jooble.org/api/{api_key}"


def test_default_provider_and_generic_tool_are_jooble(settings: Settings) -> None:
    provider = create_jobs_provider(settings)
    assert isinstance(provider, JoobleClient)
    result = parse_tool_result(create_jobs_search_tool(provider).invoke({"query": "Data Analyst", "location": "Bangalore"}))
    assert result.warning == "Live API use is disabled."


def test_adzuna_remains_explicit_backup(tmp_path) -> None:
    provider = create_jobs_provider(live_jooble_settings(tmp_path, jobs_provider="adzuna"))
    assert provider.name == "Adzuna"
