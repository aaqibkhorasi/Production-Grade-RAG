"""Langfuse tracing, one trace per query, with personal data kept out.

What reaches Langfuse: the question and answer only after `mask_text` (or the
"[redaction unavailable]" placeholder), structured metadata, per-node timings,
and model IDs with token counts. Never conversation history, never retrieved
chunk text, never prompts. As a second layer, the client's export hook
(`mask_otel_spans`) regex-masks every string attribute before it leaves.

Tracing must never break or slow a user request: every SDK call is wrapped,
and failures are logged by exception type only, never with text.

SDK: langfuse 5.x (see requirements.txt). Trace-level input/output/metadata
live on the root observation in this SDK, so `finish` updates the root span.
`start_observation` takes no start time, so node timings are recorded as
`node_durations_ms` in the root's metadata rather than as child spans.
"""

import json
import logging
import os
import threading
from collections.abc import Callable
from typing import Any, Protocol

from config.settings import chat_model_id
from pipeline.confidence import assess
from pipeline.pii import REDACTION_UNAVAILABLE, mask_text, masking_mode, regex_mask

logger = logging.getLogger(__name__)

GIT_SHA = os.getenv("GIT_SHA", "unknown")


class TraceHandle(Protocol):
    def node_finished(self, name: str, start_ns: int, end_ns: int) -> None: ...

    def finish(self, *, question: str, answer: str, metadata: dict, llm_usage: list[dict]) -> None: ...


class NoopTrace:
    def node_finished(self, name: str, start_ns: int, end_ns: int) -> None:
        pass

    def finish(self, *, question: str, answer: str, metadata: dict, llm_usage: list[dict]) -> None:
        pass


def _log_failure(what: str, exc: BaseException) -> None:
    # Type only: exception messages can carry the text we are protecting.
    logger.warning("Langfuse %s failed: %s", what, type(exc).__name__)


# --- export-stage masking -------------------------------------------------


def _mask_value(value: Any) -> Any:
    if isinstance(value, str):
        return regex_mask(value)
    if isinstance(value, list):
        return [_mask_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _mask_value(v) for k, v in value.items()}
    return value  # numbers, bools, None: a long float is not a card number


def _is_metadata_key(key: str) -> bool:
    return ".metadata." in key or key.endswith(".metadata")


def _regex_mask_raw(value: str) -> str:
    masked = regex_mask(value)
    return value if masked == value else masked


def _mask_attribute(key: str, value: Any) -> Any:
    """Masked attribute value, or the same object when nothing changed.

    The SDK passes str input/output through raw, but JSON-encodes every
    metadata value. Raw strings are always regex-masked, even when they
    look like a number. Metadata is decoded so that real numbers (scores)
    are kept and only the strings inside are masked."""
    if isinstance(value, str):
        if not _is_metadata_key(key):
            return _regex_mask_raw(value)
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            return _regex_mask_raw(value)
        if not isinstance(decoded, (str, list, dict)):
            return value  # a JSON number/bool/null the SDK encoded
        masked = _mask_value(decoded)
        return value if masked == decoded else json.dumps(masked, separators=(",", ":"), ensure_ascii=False)
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        masked = tuple(regex_mask(v) for v in value)
        return value if list(masked) == list(value) else masked
    return value


def _mask_otel_spans(*, params):
    """Langfuse `mask_otel_spans` hook: regex-mask every exported attribute.

    If this raises, the SDK drops the whole batch -- failing closed."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for identifier, span in params.spans.items():
        changed = {}
        for key, value in span.attributes.items():
            masked = _mask_attribute(key, value)
            if masked is not value:
                changed[key] = masked
        if changed:
            patches[identifier] = OtelSpanPatch(set_attributes=changed)
    return MaskOtelSpansResult(span_patches=patches)


# --- client ------------------------------------------------------------------


def _build_client():
    from langfuse import Langfuse

    # Keys, LANGFUSE_HOST and LANGFUSE_TRACING_ENVIRONMENT are read from env by the SDK.
    return Langfuse(
        mask_otel_spans=_mask_otel_spans,
        release=None if GIT_SHA == "unknown" else GIT_SHA,
    )


# Tests replace this with a factory returning a fake client.
client_factory: Callable[[], Any] = _build_client
_client_cache: tuple[Callable[[], Any], Any] | None = None
_client_lock = threading.Lock()


def _get_client():
    """The Langfuse client, or None when LANGFUSE_PUBLIC_KEY is unset."""
    global _client_cache
    if not os.getenv("LANGFUSE_PUBLIC_KEY"):
        return None
    with _client_lock:
        if _client_cache is None or _client_cache[0] is not client_factory:
            _client_cache = (client_factory, client_factory())
        return _client_cache[1]


# --- traces --------------------------------------------------------------------


class LangfuseTrace:
    def __init__(self, root):
        self._root = root
        self._node_durations_ms: dict[str, float] = {}
        self._last_end_ns: int | None = None

    def node_finished(self, name: str, start_ns: int, end_ns: int) -> None:
        try:
            self._node_durations_ms[name] = round((end_ns - start_ns) / 1e6, 1)
            self._last_end_ns = end_ns
        except Exception as exc:
            _log_failure("node timing", exc)

    def finish(self, *, question: str, answer: str, metadata: dict, llm_usage: list[dict]) -> None:
        try:
            for entry in llm_usage:
                usage = {
                    key: entry[field]
                    for key, field in (("input", "input_tokens"), ("output", "output_tokens"))
                    if isinstance(entry.get(field), int)
                }
                # Model and token counts only: the prompt and completion
                # contain history and retrieved text.
                generation = self._root.start_observation(
                    name=entry.get("name", "llm"),
                    as_type="generation",
                    model=entry.get("model"),
                    usage_details=usage or None,
                )
                generation.end()
            self._root.update(
                input=question,
                output=answer,
                metadata={**metadata, "node_durations_ms": dict(self._node_durations_ms)},
            )
            # End at the last node's end, so background masking time is not
            # counted as query time.
            self._root.end(end_time=self._last_end_ns)
        except Exception as exc:
            _log_failure("trace finish", exc)


def start_trace(trace_id: str) -> TraceHandle:
    try:
        client = _get_client()
        if client is None:
            return NoopTrace()
        # Refuse to trace at all under a masking misconfiguration.
        masking_mode()
        root = client.start_observation(trace_context={"trace_id": trace_id}, name="query")
        return LangfuseTrace(root)
    except Exception as exc:
        _log_failure("trace start", exc)
        return NoopTrace()


def _mask(text: str) -> str:
    return mask_text(text) if text else ""


def record_query(run, handle: TraceHandle) -> None:
    """Mask the question and answer, build metadata, and finish the trace.

    Meant to run after the response is sent (masking can take ~3 s)."""
    try:
        if isinstance(handle, NoopTrace):
            return
        state = run.state
        retrieved = state.get("retrieved_chunks") or []
        metadata = {
            "grounded": bool(state.get("grounded")),
            "tier": assess(state)["tier"],
            "top_rerank_score": state.get("top_rerank_score"),
            "kept_scores": list(state.get("kept_scores") or []),
            "chunk_count": len(retrieved),
            "source_docs": list(dict.fromkeys(c.get("source_doc") for c in retrieved)),
            "history_len": len(run.history or []),
            "git_sha": GIT_SHA,
            "chat_model": chat_model_id(),
        }
        handle.finish(
            question=_mask(run.question),
            answer=_mask(state.get("answer") or ""),
            metadata=metadata,
            llm_usage=list(state.get("llm_usage") or []),
        )
    except Exception as exc:
        _log_failure("record_query", exc)


def score_feedback(trace_id: str, value: int, reason: str | None, comment: str | None) -> None:
    try:
        client = _get_client()
        if client is None:
            return
        masked_comment = mask_text(comment) if comment else None
        if masked_comment == REDACTION_UNAVAILABLE:
            masked_comment = None  # fail closed: drop rather than send unmasked
        client.create_score(
            name="user_feedback",
            value=value,
            trace_id=trace_id,
            data_type="NUMERIC",
            comment=masked_comment,
        )
        if reason:
            client.create_score(
                name="feedback_reason",
                value=reason,
                trace_id=trace_id,
                data_type="CATEGORICAL",
            )
    except Exception as exc:
        _log_failure("score_feedback", exc)
