import hmac
import json
import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTasks as ResponseTasks

from api.limits import Slot, acquire_query_slot, limit_feedback, limit_queries, validate_settings

from api.schemas import (
    CitationResponse,
    ConfidenceResponse,
    FeedbackRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from config.env import load_env
from config.settings import bedrock_client_config, rewrite_mode
from ingestion.embed import get_chroma_collection
from ingestion.manifest import CORPUS_MANIFEST, entry_for
from ingestion.orchestrator import run_ingestion
from pipeline.cache import CACHED_FIELDS, cache_enabled, cache_key, get_response_cache, index_fingerprint
from pipeline.confidence import assess
from pipeline.observability import record_query, score_feedback, start_trace
from pipeline.pii import masking_mode
from pipeline.runner import QueryRun, execute, new_trace_id

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

logger = logging.getLogger(__name__)

# Fingerprint of the current index; None means "unknown", and the cache then
# neither serves nor stores.
_fingerprint: str | None = None


def _refresh_fingerprint() -> None:
    global _fingerprint
    try:
        _fingerprint = index_fingerprint(get_chroma_collection())
    except Exception as exc:
        logger.warning("could not fingerprint the index: %s", type(exc).__name__)
        _fingerprint = None


# Index generation: bumped when an ingest starts and again when it ends, with a
# count of ingests running. A query may only store its answer if the index was
# stable from its lookup to its store; otherwise it may have read a partial or
# old index and the entry would outlive the change.
_index_lock = threading.Lock()
_index_generation = 0
_ingests_running = 0


def _begin_ingest() -> None:
    global _index_generation, _ingests_running
    with _index_lock:
        _index_generation += 1
        _ingests_running += 1


def _end_ingest() -> None:
    global _index_generation, _ingests_running
    with _index_lock:
        _index_generation += 1
        _ingests_running -= 1


def _cacheable(run: QueryRun) -> bool:
    return cache_enabled() and not run.history and _fingerprint is not None


def _cache_lookup_unsafe(run: QueryRun) -> bool:
    if not _cacheable(run):
        return False
    with _index_lock:
        if _ingests_running:
            return False
        key = cache_key(run.question, _fingerprint)
        generation = _index_generation
    cached = get_response_cache().get(key)
    if cached is None:
        run.cache_token = (key, generation)
        return False
    run.state = {"question": run.question, "history": [], **cached}
    run.cache_hit = True
    return True


def _cache_store_unsafe(run: QueryRun) -> None:
    if run.cache_token is None:
        return
    key, generation = run.cache_token
    state = run.state
    # Only stable outcomes: a verified answer, or a decline by the retrieval
    # gate. A judge decline can come from a transient error, and so can a gate
    # decline that followed a failed rewrite (the retry that might have
    # answered never ran), so neither is kept.
    if state.get("rewrite_failed"):
        return
    if not (state.get("grounded") is True or state.get("gate_passed") is False):
        return
    value = {k: state[k] for k in CACHED_FIELDS if k in state}
    with _index_lock:
        if _ingests_running or generation != _index_generation:
            return
        get_response_cache().put(key, value)


def _cache_lookup(run: QueryRun) -> bool:
    # A cache fault must never turn into a failed request: treat it as a miss.
    try:
        return _cache_lookup_unsafe(run)
    except Exception as exc:
        logger.warning("cache lookup failed: %s", type(exc).__name__)
        run.cache_token = None
        return False


def _cache_store(run: QueryRun) -> None:
    try:
        _cache_store_unsafe(run)
    except Exception as exc:
        logger.warning("cache store failed: %s", type(exc).__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load .env here, not on import: tests import this module.
    load_env()
    # Fail fast on a masking misconfiguration instead of on the first trace.
    masking_mode()
    # Same for the cache settings: a malformed value fails here, not per request.
    get_response_cache()
    cache_enabled()
    rewrite_mode()
    validate_settings()
    bedrock_client_config()
    _ingest_token()
    _refresh_fingerprint()
    yield


app = FastAPI(title="Ask My Docs - SBA RAG", lifespan=lifespan)


MAX_HISTORY_MESSAGES = 6


def _bounded_history(request: QueryRequest) -> list[dict]:
    return [turn.model_dump() for turn in request.history[-MAX_HISTORY_MESSAGES:]]


def _citation_response(citation: dict) -> CitationResponse:
    entry = entry_for(citation["source_doc"])
    return CitationResponse(
        source_doc=citation["source_doc"],
        effective_date=citation["effective_date"],
        program=citation["program"],
        chunk_text=citation["chunk_text"],
        title=entry.title if entry else citation["source_doc"],
        url=entry.url if entry else "",
        heading_path=citation.get("heading_path", ""),
    )


def _sse(event: str, data: dict | str) -> str:
    payload = data if isinstance(data, str) else json.dumps(data)
    return f"event: {event}\ndata: {payload}\n\n"


def _split_for_replay(text: str) -> list[str]:
    """Split a fully-generated, already-verified answer into small pieces so
    the client can render it progressively, without re-generating anything."""
    return re.findall(r"\S+\s*", text)


def _new_run(request: QueryRequest) -> QueryRun:
    return QueryRun(trace_id=new_trace_id(), question=request.question, history=_bounded_history(request))


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(limit_queries)])
def query(request: QueryRequest, background: BackgroundTasks) -> QueryResponse:
    slot = acquire_query_slot()
    try:
        return _answer(request, background)
    finally:
        slot.release()


def _answer(request: QueryRequest, background: BackgroundTasks) -> QueryResponse:
    run = _new_run(request)
    handle = start_trace(run.trace_id)
    try:
        if not _cache_lookup(run):
            for _node in execute(run, handle):
                pass
            _cache_store(run)
    except Exception as exc:
        # No background task runs on this path; end the root span now so the
        # tracing SDK does not leak it. Log the type only: provider errors can
        # echo the question text, and the default handler would log the lot.
        record_query(run, handle)
        logger.error("query failed trace_id=%s error=%s", run.trace_id, type(exc).__name__)
        raise HTTPException(status_code=500, detail="Internal server error") from None
    except BaseException:
        record_query(run, handle)
        raise
    # Masking can take seconds: run it after the response has been returned.
    background.add_task(record_query, run, handle)
    result = run.state
    return QueryResponse(
        answer=result["answer"],
        citations=[_citation_response(c) for c in result["citations"]],
        grounded=result["grounded"],
        confidence=ConfidenceResponse(**assess(result)),
        trace_id=run.trace_id,
    )


def _stream_events(run: QueryRun, handle, slot: Slot):
    try:
        yield from _stream_answer(run, handle)
    finally:
        slot.release()


def _stream_answer(run: QueryRun, handle):
    # Correctness-first: run the full graph (retrieve -> grounding_gate ->
    # generate -> grounding_check) before showing any answer text. The
    # answer is only ever "streamed" after it has already been verified --
    # this endpoint never shows text the grounding check hasn't approved.
    try:
        if _cache_lookup(run):
            yield _sse("progress", {"step": "cache"})
        else:
            for node in execute(run, handle):
                yield _sse("progress", {"step": node})
            _cache_store(run)
        result = run.state
    except GeneratorExit:
        # The client left and the generator is being closed -- possibly by
        # the garbage collector on the event-loop thread, where seconds of
        # masking would stall every request. Hand off to a worker; the
        # response's background task usually got there first, and
        # record_query runs at most once per run.
        threading.Thread(target=record_query, args=(run, handle), name="record-query", daemon=True).start()
        raise
    except Exception as exc:
        # The 200 and the headers are already sent, so report the failure as an
        # SSE `error` event and end the stream without `done` (the web client
        # treats a stream that ends before `done` as a failed answer). The
        # response completes normally, so its background task ends the trace.
        # Type only in the log: provider errors can echo the question text.
        logger.error("stream failed trace_id=%s error=%s", run.trace_id, type(exc).__name__)
        yield _sse("error", {"detail": "Internal server error", "trace_id": run.trace_id})
        return
    except BaseException:
        # Cancelled or interrupted: end the root span here (this runs on the
        # threadpool thread driving the generator, not the event loop).
        record_query(run, handle)
        raise

    citations = [_citation_response(c).model_dump() for c in result["citations"]]
    yield _sse("citations", {"citations": citations})

    for piece in _split_for_replay(result["answer"]):
        yield _sse("token", {"text": piece})

    yield _sse("grounded", {"grounded": result["grounded"]})
    yield _sse("confidence", assess(result))
    yield _sse("trace", {"trace_id": run.trace_id})
    yield _sse("done", {})


@app.post("/query/stream", dependencies=[Depends(limit_queries)])
def query_stream(request: QueryRequest) -> StreamingResponse:
    slot = acquire_query_slot()
    try:
        run = _new_run(request)
        handle = start_trace(run.trace_id)
    except BaseException:
        slot.release()
        raise
    # record_query (PII masking) runs after the final `done` event is sent,
    # or after a disconnect; it finishes the trace at most once. The slot is
    # released when the stream ends, and again here in case the client left
    # before the stream started (Slot.release runs once).
    after = ResponseTasks()
    after.add_task(slot.release)
    after.add_task(record_query, run, handle)
    return StreamingResponse(_stream_events(run, handle, slot), media_type="text/event-stream", background=after)


@app.post("/feedback", status_code=204, dependencies=[Depends(limit_feedback)])
def feedback(request: FeedbackRequest, background: BackgroundTasks) -> Response:
    # Never log the comment: it is free text from the user.
    logger.info("feedback trace_id=%s value=%s reason=%s", request.trace_id, request.value, request.reason)
    background.add_task(score_feedback, request.trace_id, request.value, request.reason, request.comment)
    return Response(status_code=204)


MIN_INGEST_TOKEN_LENGTH = 32
_ingest_lock = threading.Lock()


def _ingest_token() -> str:
    """INGEST_TOKEN, or "" when ingest over HTTP is off. Checked at startup."""
    token = os.getenv("INGEST_TOKEN", "").strip()
    if token and len(token) < MIN_INGEST_TOKEN_LENGTH:
        raise ValueError(
            f"INGEST_TOKEN must be at least {MIN_INGEST_TOKEN_LENGTH} characters "
            "(e.g. python -c 'import secrets; print(secrets.token_urlsafe(32))')"
        )
    return token


def _require_ingest_token(authorization: str | None = Header(default=None)) -> None:
    expected = _ingest_token()
    if not expected:
        raise HTTPException(
            status_code=403,
            detail="Ingest over HTTP is off. Set INGEST_TOKEN, or run python -m ingestion.orchestrator and restart the API.",
        )
    scheme, _, supplied = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(supplied.strip().encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or wrong ingest token.", headers={"WWW-Authenticate": "Bearer"})


@app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(_require_ingest_token)])
def ingest() -> IngestResponse:
    # One ingest at a time: a second would rebuild the same index concurrently.
    if not _ingest_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="An ingest is already running.")
    try:
        return _run_ingest()
    finally:
        _ingest_lock.release()


def _run_ingest() -> IngestResponse:
    _begin_ingest()
    try:
        # Clear first so nothing answered from the old index is served mid-ingest.
        get_response_cache().clear()
        return IngestResponse(chunks_ingested=run_ingestion())
    finally:
        try:
            _refresh_fingerprint()
            get_response_cache().clear()
        finally:
            _end_ingest()


@app.get("/health")
def health() -> JSONResponse:
    try:
        chunks = int(get_chroma_collection().count())
    except Exception as exc:
        logger.warning("health check could not read index: %s", type(exc).__name__)
        chunks = 0
    if chunks <= 0:
        return JSONResponse({"status": "no_index", "index_chunks": 0}, status_code=503)
    return JSONResponse({"status": "ok", "index_chunks": chunks})


@app.get("/meta")
def meta() -> dict:
    return {
        "documents": [
            {
                "source_doc": e.filename,
                "title": e.title,
                "effective_date": e.effective_date,
                "url": e.url,
            }
            for e in CORPUS_MANIFEST
        ]
    }


WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"


def _mount_web(target: FastAPI, dist: Path) -> None:
    # Mounted last so every API route above takes precedence over the catch-all.
    if dist.is_dir():
        target.mount("/", StaticFiles(directory=dist, html=True), name="web")
    else:
        logger.info("web/dist not found; serving the API only")


_mount_web(app, WEB_DIST)
