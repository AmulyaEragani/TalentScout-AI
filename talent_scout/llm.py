"""Groq model factory with safe defaults and compact prompts."""

from __future__ import annotations

from langchain_groq import ChatGroq

from talent_scout.config import Settings


class LLMConfigurationError(RuntimeError):
    pass


SEARCH_DECISION_PROMPT = """You are a hiring-market research planner. Use search_jobs for the approved title variants.
Call it once per useful variant, preserve the approved location/days/count, and never invent a result.
Return tool calls only. Keep requests narrow to conserve tokens."""


def get_chat_model(settings: Settings) -> ChatGroq:
    """Return ChatGroq only after explicit live-mode opt in.

    The default prevents accidental billable activity; a valid key is never logged.
    """
    if not settings.live_mode:
        raise LLMConfigurationError("Live LLM use is disabled; set TALENT_SCOUT_LIVE_MODE=true explicitly.")
    if not settings.groq_api_key:
        raise LLMConfigurationError("GROQ_API_KEY is required when live mode is enabled.")
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0,
        max_retries=2,
        timeout=30,
        max_tokens=500,
    )
