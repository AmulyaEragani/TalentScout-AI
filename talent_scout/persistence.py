"""Durable cache plus provider-wide quota and telemetry primitives."""

from __future__ import annotations

import json
import sqlite3
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

from talent_scout.schemas import SearchToolResult


class PersistentJobCache:
    """SQLite TTL cache that stores only successful normalized search results."""

    def __init__(self, path: Path, ttl_seconds: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._ttl_seconds = ttl_seconds
        self._lock = Lock()
        with self._connection:
            self._connection.execute("CREATE TABLE IF NOT EXISTS job_cache (cache_key TEXT PRIMARY KEY, expires_at REAL NOT NULL, payload TEXT NOT NULL)")

    def get(self, cache_key: str) -> SearchToolResult | None:
        with self._lock:
            row = self._connection.execute("SELECT expires_at, payload FROM job_cache WHERE cache_key = ?", (cache_key,)).fetchone()
            if not row:
                return None
            if row[0] <= time.time():
                with self._connection:
                    self._connection.execute("DELETE FROM job_cache WHERE cache_key = ?", (cache_key,))
                return None
        return SearchToolResult.model_validate_json(row[1])

    def put(self, cache_key: str, result: SearchToolResult) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT OR REPLACE INTO job_cache(cache_key, expires_at, payload) VALUES (?, ?, ?)",
                (cache_key, time.time() + self._ttl_seconds, result.model_dump_json()),
            )


@dataclass
class ProviderTelemetry:
    api_requests: int = 0
    cache_hits: int = 0
    retry_count: int = 0
    execution_duration_ms: float = 0.0

    def snapshot(self) -> dict[str, float | int]:
        return {"api_requests": self.api_requests, "cache_hits": self.cache_hits, "retry_count": self.retry_count, "execution_duration_ms": round(self.execution_duration_ms, 2)}


@dataclass
class RequestQuota:
    """Thread-safe graph-run budget; every physical API attempt consumes quota."""

    max_requests: int
    requests_per_minute: int
    _attempt_times: deque[float] = field(default_factory=deque)
    _total_requests: int = 0
    _lock: Lock = field(default_factory=Lock)

    def consume_attempt(self) -> str | None:
        now = time.monotonic()
        with self._lock:
            while self._attempt_times and now - self._attempt_times[0] >= 60:
                self._attempt_times.popleft()
            if self._total_requests >= self.max_requests:
                return "request budget is exhausted"
            if len(self._attempt_times) >= self.requests_per_minute:
                return "requests-per-minute limit reached"
            self._total_requests += 1
            self._attempt_times.append(now)
        return None


@dataclass
class TokenRateLimiter:
    """Rolling token-per-minute limiter for free-tier-safe LLM batch analysis."""

    max_tokens_per_minute: int
    _usage: deque[tuple[float, int]] = field(default_factory=deque)
    _lock: Lock = field(default_factory=Lock)

    def consume(self, estimated_tokens: int) -> bool:
        now = time.monotonic()
        with self._lock:
            while self._usage and now - self._usage[0][0] >= 60:
                self._usage.popleft()
            if estimated_tokens > self.max_tokens_per_minute or sum(tokens for _, tokens in self._usage) + estimated_tokens > self.max_tokens_per_minute:
                return False
            self._usage.append((now, estimated_tokens))
        return True
