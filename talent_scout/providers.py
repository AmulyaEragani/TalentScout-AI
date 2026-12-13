"""Provider-neutral job search contract, factory, and LangChain tool."""

from __future__ import annotations

from typing import Protocol

from langchain_core.tools import tool

from talent_scout.config import Settings
from talent_scout.schemas import SearchToolResult


class JobsProvider(Protocol):
    """The narrow provider contract used by the LangGraph workflow."""

    name: str

    def search(
        self,
        query: str,
        location: str,
        days: int = 30,
        results_per_page: int = 20,
        country: str | None = None,
    ) -> SearchToolResult: ...


def create_jobs_provider(settings: Settings) -> JobsProvider:
    """Create only the explicitly selected provider; Jooble is the safe default."""
    if settings.jobs_provider == "jooble":
        from talent_scout.jooble import JoobleClient

        return JoobleClient(settings)
    if settings.jobs_provider == "adzuna":
        from talent_scout.adzuna import AdzunaClient

        return AdzunaClient(settings)
    raise ValueError(f"Unsupported JOBS_PROVIDER: {settings.jobs_provider!r}. Use 'jooble' or 'adzuna'.")


def create_jobs_search_tool(provider: JobsProvider):
    """Bind a real provider search as the one LLM-visible LangChain tool."""

    @tool("search_jobs", description=f"Search real {provider.name} job postings for an approved role and location.")
    def search_jobs(
        query: str,
        location: str,
        days: int = 30,
        results_per_page: int = 20,
        country: str | None = None,
    ) -> str:
        result = provider.search(query, location, days, results_per_page, country)
        return result.model_dump_json()

    return search_jobs


def parse_tool_result(payload: str | dict[str, object]) -> SearchToolResult:
    return SearchToolResult.model_validate_json(payload) if isinstance(payload, str) else SearchToolResult.model_validate(payload)
