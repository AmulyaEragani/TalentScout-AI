"""User-isolated, persistent index for completed report exports."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class HistoryEntry:
    research_id: str
    created_at: str
    json_path: str
    markdown_path: str


class ResearchHistory:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False)
        with self.connection:
            self.connection.execute("CREATE TABLE IF NOT EXISTS research_history (user_id TEXT NOT NULL, research_id TEXT NOT NULL, created_at TEXT NOT NULL, json_path TEXT NOT NULL, markdown_path TEXT NOT NULL, PRIMARY KEY(user_id, research_id))")

    def record(self, user_id: str, research_id: str, json_path: str, markdown_path: str) -> None:
        if not user_id:
            return
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO research_history VALUES (?, ?, ?, ?, ?)", (user_id, research_id, datetime.now(timezone.utc).isoformat(), json_path, markdown_path))

    def list_for_user(self, user_id: str, limit: int = 20) -> list[HistoryEntry]:
        rows = self.connection.execute("SELECT research_id, created_at, json_path, markdown_path FROM research_history WHERE user_id = ? ORDER BY created_at DESC LIMIT ?", (user_id, limit)).fetchall()
        return [HistoryEntry(*row) for row in rows]
