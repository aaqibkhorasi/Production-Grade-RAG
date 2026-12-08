"""Request limits: per-client rate limits and a cap on queries running at once.

Both are in-process, like the response cache: with one worker (the supported
setup, see README "State is per process") they are exact; behind several
workers each enforces its own share. A shared store (Redis) or the edge proxy
is the place for limits across replicas.

The client is request.client.host. Uvicorn rewrites it from X-Forwarded-For
only when the connection comes from an address in FORWARDED_ALLOW_IPS, so a
client cannot pick its own key by sending that header directly.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque

from fastapi import HTTPException, Request

WINDOW_SECONDS = 60.0
# Upper bound on tracked clients, so a flood of distinct addresses cannot grow
# memory without limit. Idle clients are dropped first.
MAX_TRACKED_CLIENTS = 10_000

_DEFAULTS = {
    "QUERY_RATE_LIMIT_PER_MINUTE": 20,
    "FEEDBACK_RATE_LIMIT_PER_MINUTE": 60,
    "MAX_CONCURRENT_QUERIES": 4,
}


def _int_setting(name: str) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return _DEFAULTS[name]
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a whole number; got {raw!r}") from None
    if value < 0:
        raise ValueError(f"{name} must be 0 (off) or more; got {value}")
    return value


def validate_settings() -> None:
    """Called at startup so a malformed value fails there, not per request."""
    for name in _DEFAULTS:
        _int_setting(name)


class RateLimiter:
    """Sliding one-minute window per client key."""

    def __init__(self, setting: str, clock=time.monotonic):
        self.setting = setting
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, key: str) -> float | None:
        """Record a hit for key. None if allowed, else seconds until it would be."""
        limit = _int_setting(self.setting)
        if limit == 0:
            return None
        now = self._clock()
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                if len(self._hits) >= MAX_TRACKED_CLIENTS:
                    self._evict(now)
                hits = self._hits[key] = deque()
            while hits and now - hits[0] >= WINDOW_SECONDS:
                hits.popleft()
            if len(hits) >= limit:
                return WINDOW_SECONDS - (now - hits[0])
            hits.append(now)
            return None

    def _evict(self, now: float) -> None:
        idle = [k for k, h in self._hits.items() if not h or now - h[-1] >= WINDOW_SECONDS]
        for k in idle:
            del self._hits[k]
        if len(self._hits) >= MAX_TRACKED_CLIENTS:
            # Everyone is active: drop the client whose last request is oldest.
            oldest = min(self._hits, key=lambda k: self._hits[k][-1])
            del self._hits[oldest]


class QuerySlots:
    """At most MAX_CONCURRENT_QUERIES pipeline runs at once (0 = no cap).

    Each run makes several Bedrock calls; past the account's request rate they
    fail with throttling anyway, so refusing early with 503 is kinder than
    queueing every request behind a slow model."""

    def __init__(self):
        self._lock = threading.Lock()
        self._running = 0

    def try_acquire(self) -> bool:
        cap = _int_setting("MAX_CONCURRENT_QUERIES")
        with self._lock:
            if cap and self._running >= cap:
                return False
            self._running += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._running = max(0, self._running - 1)

    @property
    def running(self) -> int:
        return self._running


class Slot:
    """One acquired query slot, released at most once from whichever path ends
    the request first (response finished, stream closed, client gone)."""

    def __init__(self, slots: QuerySlots):
        self._slots = slots
        self._released = False
        self._lock = threading.Lock()

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._slots.release()


query_limiter = RateLimiter("QUERY_RATE_LIMIT_PER_MINUTE")
feedback_limiter = RateLimiter("FEEDBACK_RATE_LIMIT_PER_MINUTE")
query_slots = QuerySlots()


def client_key(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _enforce(limiter: RateLimiter, request: Request) -> None:
    retry_after = limiter.check(client_key(request))
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Try again shortly.",
            headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
        )


def limit_queries(request: Request) -> None:
    _enforce(query_limiter, request)


def limit_feedback(request: Request) -> None:
    _enforce(feedback_limiter, request)


def acquire_query_slot() -> Slot:
    if not query_slots.try_acquire():
        raise HTTPException(
            status_code=503,
            detail="The service is busy. Try again in a few seconds.",
            headers={"Retry-After": "5"},
        )
    return Slot(query_slots)
