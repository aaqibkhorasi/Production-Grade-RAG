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

import hashlib
import json
import logging
import os
import subprocess
import threading
from collections.abc import Callable
from typing import Any, Protocol
from urllib.parse import quote

from config.settings import chat_model_id, rewrite_mode
from pipeline.confidence import assess
from pipeline.pii import REDACTION_UNAVAILABLE, mask_text, masking_mode, regex_mask

logger = logging.getLogger(__name__)


def git_sha() -> str:
    """Read at call time, so a `.env` loaded after import is honoured."""
    return os.getenv("GIT_SHA") or "unknown"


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


def _mask_value(value: Any, *, mask_ints: bool = False) -> Any:
    """Regex-mask every string (dict keys too) inside a decoded JSON value.

    Floats are kept: a long score like 0.123456789012345 is not a card
    number. With `mask_ints`, an int whose digits look like an identifier
    becomes the masked string, so the result is still valid JSON."""
    if isinstance(value, str):
        return regex_mask(value)
    if isinstance(value, list):
        return [_mask_value(v, mask_ints=mask_ints) for v in value]
    if isinstance(value, dict):
        return {
            (regex_mask(k) if isinstance(k, str) else k): _mask_value(v, mask_ints=mask_ints)
            for k, v in value.items()
        }
    if mask_ints and isinstance(value, int) and not isinstance(value, bool):
        masked = regex_mask(str(value))
        return value if masked == str(value) else masked
    return value  # floats, bools, None


def _is_metadata_key(key: str) -> bool:
    return ".metadata." in key or key.endswith(".metadata")


def _regex_mask_raw(value: str) -> str:
    masked = regex_mask(value)
    return value if masked == value else masked


def _encode(value: Any) -> str:
    # The SDK's own encoding of input/output/metadata values.
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _mask_raw_attribute(value: str) -> str:
    """Input/output: a JSON list/dict is masked structurally; anything else raw.

    Regex over JSON text misses identifiers next to an escape: in
    `{"q":"line\\n123-45-6789"}` the `n` of `\\n` defeats the `\\b` of the
    SSN pattern. Plain strings -- including ones that parse as a bare JSON
    number -- are regex-masked as the raw text they are."""
    try:
        decoded = json.loads(value)
    except (ValueError, TypeError):
        return _regex_mask_raw(value)
    if not isinstance(decoded, (list, dict)):
        return _regex_mask_raw(value)
    masked = _mask_value(decoded, mask_ints=True)
    return value if masked == decoded else _encode(masked)


def _mask_attribute(key: str, value: Any) -> Any:
    """Masked attribute value, or the same object when nothing changed.

    The SDK passes str input/output through raw (and JSON-encodes a
    dict/list one), but JSON-encodes every metadata value. Input/output
    are handled by `_mask_raw_attribute`. Metadata is decoded so that real numbers (scores)
    are kept and only the strings inside are masked."""
    if isinstance(value, str):
        if not _is_metadata_key(key):
            return _mask_raw_attribute(value)
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            return _regex_mask_raw(value)
        if not isinstance(decoded, (str, list, dict)):
            return value  # a JSON number/bool/null the SDK encoded
        masked = _mask_value(decoded)
        return value if masked == decoded else _encode(masked)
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
    sha = git_sha()
    return Langfuse(
        mask_otel_spans=_mask_otel_spans,
        release=None if sha == "unknown" else sha,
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

    Meant to run after the response is sent (masking can take ~3 s). Runs at
    most once per run, however many paths call it."""
    try:
        if not run.claim_finish():
            return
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
            "git_sha": git_sha(),
            "chat_model": chat_model_id(),
            "cache_hit": run.cache_hit,
            "rewritten": bool(state.get("search_query")),
            "rewrite_attempts": state.get("rewrite_attempts", 0),
            "rewrite_mode": rewrite_mode(),
        }
        if state.get("search_query"):
            metadata["search_query"] = _mask(state["search_query"])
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


# --- golden set as a dataset ---------------------------------------------------

GOLDEN_DATASET = "sba-golden"


def eval_run_name() -> str:
    """`<branch>@<sha7>`: CI env vars when present, else the local git checkout."""

    def git(*args: str) -> str:
        try:
            out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=5, check=False)
            return out.stdout.strip()
        except Exception:
            return ""

    branch = os.getenv("GITHUB_HEAD_REF") or os.getenv("GITHUB_REF_NAME") or git("rev-parse", "--abbrev-ref", "HEAD")
    sha = os.getenv("GITHUB_SHA") or git("rev-parse", "HEAD")
    return f"{branch or 'unknown'}@{sha[:7] or 'unknown'}"


def _dataset_metadata(case: dict) -> dict:
    metadata = {"category": case["category"], "expected_source_doc": case["expected_source_doc"]}
    if case.get("history"):
        metadata["history"] = case["history"]
    return metadata


def sync_dataset(cases: list[dict], name: str = GOLDEN_DATASET) -> None:
    """Upsert the golden set: one dataset item per case, keyed by case id."""
    try:
        client = _get_client()
        if client is None:
            return
        client.create_dataset(name=name)
        for case in cases:
            try:
                client.create_dataset_item(
                    dataset_name=name,
                    id=case["id"],
                    input=case["question"],
                    expected_output=case["reference_answer"],
                    metadata=_dataset_metadata(case),
                )
            except Exception as exc:
                _log_failure("dataset item", exc)
    except Exception as exc:
        _log_failure("sync_dataset", exc)


def _link_trace_to_item(client, case_id: str, trace_id: str, run_name: str, dataset_name: str) -> None:
    """Make the trace a run item of dataset item `case_id` under `run_name`.

    langfuse 5.x has no run-item endpoint: the server derives dataset runs
    from `langfuse.experiment.*` span attributes, exactly as run_experiment
    sets them. The query's own root span is already ended by now, so a
    zero-length span carrying the attributes is added to the same trace.
    """
    from langfuse._client.attributes import LangfuseOtelSpanAttributes as A

    dataset_id = client.api.datasets.get(dataset_name=quote(dataset_name, safe="")).id
    project_id = client._get_project_id()
    # Same derivation as the SDK and server, so re-runs of one run name group.
    experiment_id = hashlib.sha256(
        json.dumps(["langfuse-experiment-v1", project_id, dataset_id, run_name], separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()[:16]
    span = client.start_observation(trace_context={"trace_id": trace_id}, name="experiment-item-run")
    span._otel_span.set_attributes(
        {
            A.EXPERIMENT_ID: experiment_id,
            A.EXPERIMENT_NAME: run_name,
            A.EXPERIMENT_DATASET_ID: dataset_id,
            A.EXPERIMENT_ITEM_ID: case_id,
            A.EXPERIMENT_ITEM_ROOT_OBSERVATION_ID: span.id,
        }
    )
    span.end()


def record_eval_case(case_id: str, trace_id: str, run_name: str, scores: dict[str, float | None]) -> None:
    """Link the case's trace to its dataset item and write each non-None score."""
    try:
        client = _get_client()
        if client is None:
            return
        try:
            _link_trace_to_item(client, case_id, trace_id, run_name, GOLDEN_DATASET)
        except Exception as exc:
            _log_failure("dataset run link", exc)
        for name, value in scores.items():
            if value is None:
                continue
            try:
                client.create_score(name=name, value=float(value), trace_id=trace_id, data_type="NUMERIC")
            except Exception as exc:
                _log_failure("eval score", exc)
    except Exception as exc:
        _log_failure("record_eval_case", exc)


# --- reading a dataset back ----------------------------------------------------


def list_dataset_items(name: str) -> list[dict] | None:
    """All items of a dataset as plain dicts, or None when Langfuse is not configured.

    `get_dataset` pages through the items itself. Errors propagate: the
    caller is a manual script that should say what went wrong."""
    client = _get_client()
    if client is None:
        return None
    dataset = client.get_dataset(name)
    return [
        {"id": i.id, "input": i.input, "expected_output": i.expected_output, "metadata": i.metadata}
        for i in dataset.items
    ]
