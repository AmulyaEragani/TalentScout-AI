import httpx
from dataclasses import replace

from talent_scout.adzuna import AdzunaClient
from talent_scout.graph import derive_country_from_location
from talent_scout.persistence import PersistentJobCache, RequestQuota, TokenRateLimiter
from talent_scout.schemas import SearchToolResult


def test_request_quota_counts_retries_and_rate_limit() -> None:
    quota = RequestQuota(max_requests=2, requests_per_minute=1)
    assert quota.consume_attempt() is None
    assert quota.consume_attempt() == "requests-per-minute limit reached"


def test_adzuna_retry_consumes_graph_wide_quota(settings, tmp_path) -> None:
    settings = replace(settings, live_mode=True, adzuna_app_id="test-id", adzuna_app_key="test-key")
    quota = RequestQuota(max_requests=1, requests_per_minute=10)
    client = AdzunaClient(settings, transport=httpx.MockTransport(lambda request: httpx.Response(500)), sleep=lambda _: None, max_attempts=2, quota=quota, cache=PersistentJobCache(tmp_path / "cache.sqlite", 3600))
    result = client.search("Data Analyst", "Bangalore", country="in")
    assert result.warning == "Adzuna request budget is exhausted."
    assert client.telemetry.api_requests == 1
    assert client.telemetry.retry_count == 1


def test_adzuna_can_disable_automatic_retries_for_a_controlled_run(settings, tmp_path) -> None:
    settings = replace(settings, live_mode=True, adzuna_app_id="test-id", adzuna_app_key="test-key", provider_max_attempts=1)
    client = AdzunaClient(settings, transport=httpx.MockTransport(lambda request: httpx.Response(500)), sleep=lambda _: None, cache=PersistentJobCache(tmp_path / "cache.sqlite", 3600))
    result = client.search("Software Engineer", "Texas", country="us")
    assert result.warning == "Adzuna rate limited or unavailable after retries."
    assert client.telemetry.api_requests == 1
    assert client.telemetry.retry_count == 0


def test_adzuna_success_cache_persists_across_clients(settings, tmp_path) -> None:
    settings = replace(settings, live_mode=True, adzuna_app_id="test-id", adzuna_app_key="test-key")
    calls = 0
    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"count": 1, "results": [{"id": "a", "title": "Data Analyst", "redirect_url": "https://example.test/a"}]})
    cache = PersistentJobCache(tmp_path / "cache.sqlite", 3600)
    first = AdzunaClient(settings, transport=httpx.MockTransport(handler), cache=cache).search("Data Analyst", "Bangalore", country="in")
    second_client = AdzunaClient(settings, transport=httpx.MockTransport(handler), cache=PersistentJobCache(tmp_path / "cache.sqlite", 3600))
    second = second_client.search("Data Analyst", "Bangalore", country="in")
    assert first.postings and second.postings
    assert calls == 1
    assert second_client.telemetry.cache_hits == 1


def test_adzuna_controlled_run_can_bypass_existing_cache(settings, tmp_path) -> None:
    settings = replace(settings, live_mode=True, adzuna_app_id="test-id", adzuna_app_key="test-key", bypass_job_cache=True)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"count": 1, "results": [{"id": "fresh", "title": "Data Analyst", "redirect_url": "https://example.test/fresh"}]})

    cache = PersistentJobCache(tmp_path / "cache.sqlite", 3600)
    cache.put("adzuna:data analyst|bangalore|30|20|in", SearchToolResult(query="Data Analyst", location="Bangalore"))
    result = AdzunaClient(settings, transport=httpx.MockTransport(handler), cache=cache).search("Data Analyst", "Bangalore", country="in")
    assert result.postings[0].source_id == "fresh"
    assert calls == 1


def test_country_derivation_uses_hiring_location() -> None:
    assert derive_country_from_location("Bangalore, India", "gb") == "in"
    assert derive_country_from_location("Austin, Texas", "in") == "us"


def test_token_rate_limiter_enforces_rolling_budget() -> None:
    limiter = TokenRateLimiter(max_tokens_per_minute=100)
    assert limiter.consume(60)
    assert not limiter.consume(50)
