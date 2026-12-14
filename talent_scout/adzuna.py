"""Adzuna client and the real LangChain tool used by the graph."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

import httpx
from talent_scout.config import Settings
from talent_scout.persistence import PersistentJobCache, ProviderTelemetry, RequestQuota
from talent_scout.providers import create_jobs_search_tool, parse_tool_result
from talent_scout.schemas import JobPosting, SearchToolResult

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/1"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass
class AdzunaClient:
    settings: Settings
    name: str = "Adzuna"
    transport: httpx.BaseTransport | None = None
    sleep: Callable[[float], None] = time.sleep
    max_attempts: int = 3
    cache: PersistentJobCache | None = None
    quota: RequestQuota | None = None
    telemetry: ProviderTelemetry = field(default_factory=ProviderTelemetry)
    _cache: dict[tuple[str, str, int, int, str], SearchToolResult] = field(default_factory=dict)
    _cache_lock: Lock = field(default_factory=Lock)

    _requests_made: int = 0

    def __post_init__(self) -> None:
        self.cache = self.cache or PersistentJobCache(self.settings.cache_db, self.settings.cache_ttl_seconds)
        self.quota = self.quota or RequestQuota(self.settings.max_provider_requests, self.settings.provider_requests_per_minute)
        self.max_attempts = min(self.max_attempts, self.settings.provider_max_attempts)

    def search(self, query: str, location: str, days: int = 30, results_per_page: int = 20, country: str | None = None) -> SearchToolResult:
        selected_country = (country or self.settings.adzuna_country).casefold().strip()
        key = (query.casefold().strip(), location.casefold().strip(), days, results_per_page, selected_country)
        cache_key = "adzuna:" + "|".join(map(str, key))
        if not self.settings.bypass_job_cache:
            with self._cache_lock:
                if key in self._cache:
                    self.telemetry.cache_hits += 1
                    return self._cache[key]
        assert self.cache is not None and self.quota is not None
        if not self.settings.bypass_job_cache:
            persisted = self.cache.get(cache_key)
            if persisted:
                self.telemetry.cache_hits += 1
                with self._cache_lock:
                    self._cache[key] = persisted
                return persisted
        if not self.settings.live_mode:
            return SearchToolResult(query=query, location=location, limited=True, warning="Live API use is disabled.")
        if not self.settings.adzuna_app_id or not self.settings.adzuna_app_key:
            return SearchToolResult(query=query, location=location, limited=True, warning="Adzuna credentials are not configured.")
        params = {
            "app_id": self.settings.adzuna_app_id,
            "app_key": self.settings.adzuna_app_key,
            "what": query,
            "where": location,
            "max_days_old": days,
            "results_per_page": min(max(results_per_page, 1), 50),
            "content-type": "application/json",
        }
        response: httpx.Response | None = None
        started = time.perf_counter()
        for attempt in range(self.max_attempts):
            try:
                quota_error = self.quota.consume_attempt()
                if quota_error:
                    return SearchToolResult(query=query, location=location, limited=True, warning=f"Adzuna {quota_error}.")
                self.telemetry.api_requests += 1
                with httpx.Client(timeout=20, transport=self.transport) as client:
                    response = client.get(ADZUNA_URL.format(country=selected_country), params=params)
                if response.is_success:
                    break
                if response.status_code not in RETRYABLE_STATUS_CODES:
                    return SearchToolResult(query=query, location=location, limited=True, warning=f"Adzuna returned HTTP {response.status_code}.")
                if attempt < self.max_attempts - 1:
                    self.telemetry.retry_count += 1
                    self.sleep(0.5 * (2**attempt))
            except httpx.TransportError:
                if attempt == self.max_attempts - 1:
                    return SearchToolResult(query=query, location=location, limited=True, warning="Adzuna connection failed after retries.")
                self.telemetry.retry_count += 1
                self.sleep(0.5 * (2**attempt))
            finally:
                self.telemetry.execution_duration_ms += (time.perf_counter() - started) * 1000
                started = time.perf_counter()
        if response is None or response.status_code >= 400:
            return SearchToolResult(query=query, location=location, limited=True, warning="Adzuna rate limited or unavailable after retries.")

        body = response.json()
        postings = [posting for item in body.get("results", []) if (posting := self._normalize(item, selected_country)) is not None]
        result = SearchToolResult(query=query, location=location, postings=postings, total_available=body.get("count"))
        with self._cache_lock:
            self._cache[key] = result
        self.cache.put(cache_key, result)
        return result

    @staticmethod
    def _normalize(item: dict[str, Any], country: str | None = None) -> JobPosting | None:
        redirect_url = item.get("redirect_url")
        source_id = item.get("id")
        title = item.get("title")
        if not (redirect_url and source_id and title):
            return None
        raw = dict(item)
        if country:
            raw["salary_country"] = country
        return JobPosting(
            source="adzuna",
            source_id=str(source_id),
            title=title,
            company=(item.get("company") or {}).get("display_name"),
            location=(item.get("location") or {}).get("display_name"),
            description=item.get("description"),
            redirect_url=redirect_url,
            created_at=item.get("created"),
            salary_min=item.get("salary_min"),
            salary_max=item.get("salary_max"),
            salary_is_estimated=item.get("salary_is_predicted", "0") in {"1", 1, True},
            raw=raw,
        )


def create_adzuna_search_tool(client: AdzunaClient):
    """Backward-compatible alias for the provider-neutral search tool."""
    return create_jobs_search_tool(client)
