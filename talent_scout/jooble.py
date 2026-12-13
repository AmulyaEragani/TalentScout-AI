"""Jooble provider adapter. It does not make calls until live mode is enabled."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

import httpx

from talent_scout.config import Settings
from talent_scout.persistence import PersistentJobCache, ProviderTelemetry, RequestQuota
from talent_scout.schemas import JobPosting, SearchToolResult

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass
class JoobleClient:
    """HTTP adapter for Jooble's POST search endpoint with conservative normalization."""

    settings: Settings
    transport: httpx.BaseTransport | None = None
    sleep: Callable[[float], None] = time.sleep
    name: str = "Jooble"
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

    def search(
        self,
        query: str,
        location: str,
        days: int = 30,
        results_per_page: int = 20,
        country: str | None = None,
    ) -> SearchToolResult:
        selected_country = (country or self.settings.jobs_country).casefold().strip()
        key = (query.casefold().strip(), location.casefold().strip(), days, results_per_page, selected_country)
        with self._cache_lock:
            if key in self._cache:
                self.telemetry.cache_hits += 1
                return self._cache[key]
        assert self.cache is not None and self.quota is not None
        cache_key = "jooble:" + "|".join(map(str, key))
        persisted = self.cache.get(cache_key)
        if persisted:
            self.telemetry.cache_hits += 1
            with self._cache_lock:
                self._cache[key] = persisted
            return persisted
        if not self.settings.live_mode:
            return SearchToolResult(query=query, location=location, limited=True, warning="Live API use is disabled.")
        api_key = self.settings.jooble_api_key_for(selected_country)
        if not api_key:
            return SearchToolResult(query=query, location=location, limited=True, warning=f"Jooble credentials are not configured for country '{selected_country}'.")
        endpoint = self.settings.jooble_endpoint_for(selected_country).format(api_key=api_key, country=selected_country)
        # Jooble's public API accepts keyword and location strings. Date/salary fields
        # are provider-dependent; they are never invented by this adapter.
        payload = {"keywords": query, "location": location, "page": 1}
        response: httpx.Response | None = None
        started = time.perf_counter()
        for attempt in range(self.max_attempts):
            try:
                quota_error = self.quota.consume_attempt()
                if quota_error:
                    return SearchToolResult(query=query, location=location, limited=True, warning=f"Jooble {quota_error}.")
                self.telemetry.api_requests += 1
                with httpx.Client(timeout=20, transport=self.transport) as client:
                    response = client.post(endpoint, json=payload)
                if response.is_success:
                    break
                if response.status_code not in RETRYABLE_STATUS_CODES:
                    return SearchToolResult(query=query, location=location, limited=True, warning=f"Jooble returned HTTP {response.status_code}.")
                if attempt < self.max_attempts - 1:
                    self.telemetry.retry_count += 1
                    self.sleep(0.5 * (2**attempt))
            except httpx.TransportError:
                if attempt == self.max_attempts - 1:
                    return SearchToolResult(query=query, location=location, limited=True, warning="Jooble connection failed after retries.")
                self.telemetry.retry_count += 1
                self.sleep(0.5 * (2**attempt))
            finally:
                self.telemetry.execution_duration_ms += (time.perf_counter() - started) * 1000
                started = time.perf_counter()
        if response is None or response.status_code >= 400:
            return SearchToolResult(query=query, location=location, limited=True, warning="Jooble rate limited or unavailable after retries.")

        body = response.json()
        postings = [posting for item in body.get("jobs", []) if isinstance(item, dict) and (posting := self._normalize(item)) is not None]
        result = SearchToolResult(
            query=query,
            location=location,
            postings=postings,
            total_available=body.get("totalCount"),
            warning="Jooble does not guarantee date filtering through this endpoint; returned dates are preserved when supplied.",
        )
        with self._cache_lock:
            self._cache[key] = result
        self.cache.put(cache_key, result)
        return result

    @staticmethod
    def _normalize(item: dict[str, Any]) -> JobPosting | None:
        title = item.get("title")
        redirect_url = item.get("link")
        if not (title and redirect_url):
            return None
        source_id = str(item.get("id") or hashlib.sha256(redirect_url.encode("utf-8")).hexdigest())
        company = item.get("company")
        if isinstance(company, dict):
            company = company.get("name") or company.get("display_name")
        # Jooble salary values are unstructured text; Phase 1.5 deliberately leaves
        # normalized numeric salary blank rather than guessing a currency or period.
        return JobPosting(
            source="jooble",
            source_id=source_id,
            title=str(title),
            company=str(company) if company else None,
            location=str(item["location"]) if item.get("location") else None,
            description=str(item["snippet"]) if item.get("snippet") else None,
            redirect_url=redirect_url,
            created_at=str(item["updated"]) if item.get("updated") else None,
            salary_min=None,
            salary_max=None,
            salary_is_estimated=False,
            raw=item,
        )
