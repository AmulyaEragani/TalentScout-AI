"""Explicit, user-scoped, SQLite-backed LangGraph Store preference memory."""

from __future__ import annotations

import sqlite3
import re
from pathlib import Path
from typing import Any

from langgraph.store.sqlite import SqliteStore
from pydantic import BaseModel, Field, ValidationError, field_validator

from talent_scout.schemas import HiringRequest, WorkArrangement

PREFERENCE_NAMESPACE = ("talentscout", "preferences")
ALLOWED_PREFERENCE_FIELDS = {"currency", "seniority", "work_arrangement", "preferred_locations"}


class UserPreferences(BaseModel):
    currency: str | None = Field(default=None, pattern=r"^[A-Za-z]{3}$")
    seniority: str | None = None
    work_arrangement: WorkArrangement | None = None
    preferred_locations: list[str] = Field(default_factory=list)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str | None) -> str | None:
        return value.upper() if value else value


class PreferenceMemory:
    """A narrow safety boundary: only explicit hiring preferences may persist."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # SqliteStore opens explicit transactions itself; autocommit prevents a
        # setup migration transaction from leaking into subsequent store calls.
        self.connection = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.store = SqliteStore(self.connection)
        self.store.setup()

    @staticmethod
    def namespace(user_id: str) -> tuple[str, ...]:
        if not user_id.strip():
            raise ValueError("user_id is required for preference memory.")
        return (*PREFERENCE_NAMESPACE, user_id.strip())

    def review(self, user_id: str) -> UserPreferences:
        item = self.store.get(self.namespace(user_id), "confirmed")
        if not item:
            return UserPreferences()
        try:
            return UserPreferences.model_validate(item.value)
        except ValidationError:
            # Preferences are long-lived data. A malformed legacy value must never
            # crash a new research request or silently leak into graph state.
            raw = item.value if isinstance(item.value, dict) else {}
            repaired: dict[str, Any] = {}
            currency = raw.get("currency")
            if isinstance(currency, str) and re.fullmatch(r"[A-Za-z]{3}", currency.strip()):
                repaired["currency"] = currency.strip().upper()
            seniority = raw.get("seniority")
            if isinstance(seniority, str) and seniority.strip():
                repaired["seniority"] = seniority.strip()
            arrangement = raw.get("work_arrangement")
            if isinstance(arrangement, str) and arrangement.casefold() in {item.value for item in WorkArrangement}:
                repaired["work_arrangement"] = arrangement.casefold()
            locations = raw.get("preferred_locations")
            if isinstance(locations, list):
                repaired["preferred_locations"] = [location.strip() for location in locations if isinstance(location, str) and location.strip()]
            preferences = UserPreferences.model_validate(repaired)
            self.store.put(self.namespace(user_id), "confirmed", preferences.model_dump(mode="json"), index=False)
            return preferences

    def update(self, user_id: str, updates: dict[str, Any]) -> UserPreferences:
        disallowed = set(updates) - ALLOWED_PREFERENCE_FIELDS
        if disallowed:
            raise ValueError(f"Only explicit hiring preferences may be saved: {sorted(disallowed)}")
        current = self.review(user_id).model_dump()
        current.update({key: value for key, value in updates.items() if value is not None})
        preferences = UserPreferences.model_validate(current)
        self.store.put(self.namespace(user_id), "confirmed", preferences.model_dump(mode="json"), index=False)
        return preferences

    def clear(self, user_id: str) -> None:
        self.store.delete(self.namespace(user_id), "confirmed")

    def apply_to_request(self, user_id: str, raw_request: dict[str, Any]) -> tuple[HiringRequest, dict[str, Any]]:
        preferences = self.review(user_id)
        values = dict(raw_request)
        applied: dict[str, Any] = {}
        # A key explicitly provided by the current request always wins, including
        # intentionally unspecified work arrangement.
        if not values.get("currency") and preferences.currency and "currency" not in raw_request:
            values["currency"] = preferences.currency
            applied["currency"] = preferences.currency
        if not values.get("seniority") and preferences.seniority and "seniority" not in raw_request:
            values["seniority"] = preferences.seniority
            applied["seniority"] = preferences.seniority
        if "work_arrangement" not in raw_request and preferences.work_arrangement:
            values["work_arrangement"] = preferences.work_arrangement.value
            applied["work_arrangement"] = preferences.work_arrangement.value
        if not values.get("location") and preferences.preferred_locations and "location" not in raw_request:
            values["location"] = preferences.preferred_locations[0]
            applied["location"] = preferences.preferred_locations[0]
        return HiringRequest.model_validate(values), applied
