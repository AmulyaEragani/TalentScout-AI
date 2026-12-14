"""Configuration deliberately defaults to no external API usage."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None
    groq_model: str
    adzuna_app_id: str | None
    adzuna_app_key: str | None
    adzuna_country: str
    live_mode: bool
    checkpoint_db: Path
    min_postings: int
    max_concurrency: int
    jobs_provider: str = "jooble"
    jobs_country: str = "in"
    jooble_api_key_in: str | None = None
    jooble_api_key_us: str | None = None
    jooble_endpoint: str = "https://jooble.org/api/{api_key}"
    jooble_endpoint_in: str | None = None
    jooble_endpoint_us: str | None = None
    max_provider_requests: int = 12
    analysis_max_concurrency: int = 2
    analysis_token_budget: int = 12_000
    report_directory: Path = Path("reports")
    cache_db: Path = Path("data/talentscout_job_cache.sqlite")
    preference_db: Path = Path("data/talentscout_preferences.sqlite")
    cache_ttl_seconds: int = 86_400
    provider_requests_per_minute: int = 10
    analysis_tokens_per_minute: int = 4_000
    history_db: Path = Path("data/talentscout_history.sqlite")
    provider_max_attempts: int = 3
    analysis_max_attempts: int = 2
    synthesis_max_attempts: int = 2
    max_broaden_attempts: int = 2
    bypass_job_cache: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            adzuna_app_id=os.getenv("ADZUNA_APP_ID"),
            adzuna_app_key=os.getenv("ADZUNA_APP_KEY"),
            adzuna_country=os.getenv("ADZUNA_COUNTRY", "gb"),
            live_mode=_truthy(os.getenv("TALENT_SCOUT_LIVE_MODE")),
            checkpoint_db=Path(os.getenv("TALENT_SCOUT_CHECKPOINT_DB", "data/talentscout_checkpoints.sqlite")),
            min_postings=max(1, int(os.getenv("TALENT_SCOUT_MIN_POSTINGS", "10"))),
            max_concurrency=max(1, min(5, int(os.getenv("TALENT_SCOUT_MAX_CONCURRENCY", "3")))),
            jobs_provider=os.getenv("JOBS_PROVIDER", "jooble").strip().lower(),
            jobs_country=os.getenv("JOBS_COUNTRY", "in").strip().lower(),
            jooble_api_key_in=os.getenv("JOOBLE_API_KEY_IN"),
            jooble_api_key_us=os.getenv("JOOBLE_API_KEY_US"),
            jooble_endpoint=os.getenv("JOOBLE_ENDPOINT", "https://jooble.org/api/{api_key}"),
            jooble_endpoint_in=os.getenv("JOOBLE_ENDPOINT_IN") or None,
            jooble_endpoint_us=os.getenv("JOOBLE_ENDPOINT_US") or None,
            max_provider_requests=max(1, int(os.getenv("TALENT_SCOUT_MAX_PROVIDER_REQUESTS", "12"))),
            analysis_max_concurrency=max(1, min(2, int(os.getenv("TALENT_SCOUT_ANALYSIS_MAX_CONCURRENCY", "2")))),
            analysis_token_budget=max(1_000, int(os.getenv("TALENT_SCOUT_ANALYSIS_TOKEN_BUDGET", "12000"))),
            report_directory=Path(os.getenv("TALENT_SCOUT_REPORT_DIRECTORY", "reports")),
            cache_db=Path(os.getenv("TALENT_SCOUT_CACHE_DB", "data/talentscout_job_cache.sqlite")),
            preference_db=Path(os.getenv("TALENT_SCOUT_PREFERENCE_DB", "data/talentscout_preferences.sqlite")),
            cache_ttl_seconds=max(60, int(os.getenv("TALENT_SCOUT_CACHE_TTL_SECONDS", "86400"))),
            provider_requests_per_minute=max(1, int(os.getenv("TALENT_SCOUT_PROVIDER_REQUESTS_PER_MINUTE", "10"))),
            analysis_tokens_per_minute=max(500, int(os.getenv("TALENT_SCOUT_ANALYSIS_TOKENS_PER_MINUTE", "4000"))),
            history_db=Path(os.getenv("TALENT_SCOUT_HISTORY_DB", "data/talentscout_history.sqlite")),
            provider_max_attempts=max(1, min(3, int(os.getenv("TALENT_SCOUT_PROVIDER_MAX_ATTEMPTS", "3")))),
            analysis_max_attempts=max(1, min(2, int(os.getenv("TALENT_SCOUT_ANALYSIS_MAX_ATTEMPTS", "2")))),
            synthesis_max_attempts=max(1, min(2, int(os.getenv("TALENT_SCOUT_SYNTHESIS_MAX_ATTEMPTS", "2")))),
            max_broaden_attempts=max(0, min(2, int(os.getenv("TALENT_SCOUT_MAX_BROADEN_ATTEMPTS", "2")))),
            bypass_job_cache=_truthy(os.getenv("TALENT_SCOUT_BYPASS_JOB_CACHE")),
        )

    def jooble_api_key_for(self, country: str) -> str | None:
        """Return a country-specific key only; never assume an IN key works abroad."""
        keys = {"in": self.jooble_api_key_in, "us": self.jooble_api_key_us}
        return keys.get(country.casefold().strip())

    def jooble_endpoint_for(self, country: str) -> str:
        # Jooble's US domain is jooble.org; India uses its regional domain.
        defaults = {"in": "https://in.jooble.org/api/{api_key}", "us": "https://jooble.org/api/{api_key}"}
        endpoints = {"in": self.jooble_endpoint_in, "us": self.jooble_endpoint_us}
        normalized_country = country.casefold().strip()
        return endpoints.get(normalized_country) or defaults.get(normalized_country) or self.jooble_endpoint
