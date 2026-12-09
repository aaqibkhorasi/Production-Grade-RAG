"""In-memory response cache keyed on everything that shapes an answer.

The key covers the normalised question, model ids, prompts, retrieval
tuning constants and a fingerprint of the index, so changing any of them
misses instead of serving a stale answer. Question text is never logged.
"""

import copy
import hashlib
import json
import os
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from config.settings import chat_model_id, embedding_signature, rewrite_mode
from pipeline import grounding_gate, programs, rerank, retrieve

CACHED_FIELDS = (
    "answer",
    "citations",
    "grounded",
    "kept_scores",
    "top_rerank_score",
    "retrieved_chunks",
    "gate_passed",
)

_PROMPTS_PATH = Path(__file__).resolve().parent.parent / "config" / "prompts.yaml"


def normalise_question(question: str) -> str:
    text = unicodedata.normalize("NFKC", question).lower()
    text = " ".join(text.split())
    return text.rstrip("?").strip()


def index_fingerprint(collection) -> str | None:
    try:
        count = collection.count()
        if count == 0:
            # Nothing ingested yet: no fingerprint, so the cache stays off
            # rather than keeping declines made against an empty index.
            return None
        ids = collection.get(include=[])["ids"]
        payload = f"{count}:" + "\n".join(sorted(ids))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    except Exception:
        return None


def cache_key(question: str, fingerprint: str) -> str:
    prompts_hash = hashlib.sha256(_PROMPTS_PATH.read_bytes()).hexdigest()
    parts = [
        normalise_question(question),
        chat_model_id(),
        embedding_signature(),
        rerank.RERANK_MODEL_ID,
        prompts_hash,
        retrieve.TOP_K,
        retrieve.CANDIDATE_K,
        retrieve.RELEVANCE_RATIO,
        retrieve.CROSS_SOURCE_TIE_RATIO,
        programs.PROGRAM_PATTERNS,
        grounding_gate.GROUNDING_GATE_THRESHOLD,
        rewrite_mode(),
        fingerprint,
    ]
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(
        self,
        max_entries: int,
        ttl_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            stored_at, value = entry
            if self._clock() - stored_at >= self.ttl_seconds:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return copy.deepcopy(value)

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self._entries[key] = (self._clock(), copy.deepcopy(value))
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}


def cache_enabled() -> bool:
    raw = os.getenv("CACHE_ENABLED")
    if raw is None or not raw.strip():
        return True
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError("CACHE_ENABLED must be one of true/1/yes/on or false/0/no/off")


_cache: ResponseCache | None = None
_cache_lock = threading.Lock()


def get_response_cache() -> ResponseCache:
    global _cache
    with _cache_lock:
        if _cache is None:
            max_entries = int(os.getenv("CACHE_MAX_ENTRIES", "500"))
            ttl_seconds = float(os.getenv("CACHE_TTL_SECONDS", "86400"))
            if max_entries <= 0:
                raise ValueError("CACHE_MAX_ENTRIES must be greater than 0")
            if not ttl_seconds > 0:
                raise ValueError("CACHE_TTL_SECONDS must be greater than 0")
            _cache = ResponseCache(max_entries=max_entries, ttl_seconds=ttl_seconds)
        return _cache
