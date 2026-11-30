import json
import logging
import re
from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    CitationResponse,
    ConfidenceResponse,
    FeedbackRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from ingestion.embed import get_chroma_collection
from ingestion.manifest import CORPUS_MANIFEST, entry_for
from ingestion.orchestrator import run_ingestion
from pipeline.confidence import assess
from pipeline.runner import QueryRun, execute, new_trace_id

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

logger = logging.getLogger(__name__)

app = FastAPI(title="Ask My Docs - SBA RAG")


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


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    run = _new_run(request)
    for _node in execute(run):
        pass
    result = run.state
    return QueryResponse(
        answer=result["answer"],
        citations=[_citation_response(c) for c in result["citations"]],
        grounded=result["grounded"],
        confidence=ConfidenceResponse(**assess(result)),
        trace_id=run.trace_id,
    )


@app.post("/query/stream")
def query_stream(request: QueryRequest) -> StreamingResponse:
    run = _new_run(request)

    def event_source():
        # Correctness-first: run the full graph (retrieve -> grounding_gate ->
        # generate -> grounding_check) before showing any answer text. The
        # answer is only ever "streamed" after it has already been verified --
        # this endpoint never shows text the grounding check hasn't approved.
        for node in execute(run):
            yield _sse("progress", {"step": node})
        result = run.state

        citations = [_citation_response(c).model_dump() for c in result["citations"]]
        yield _sse("citations", {"citations": citations})

        for piece in _split_for_replay(result["answer"]):
            yield _sse("token", {"text": piece})

        yield _sse("grounded", {"grounded": result["grounded"]})
        yield _sse("confidence", assess(result))
        yield _sse("trace", {"trace_id": run.trace_id})
        yield _sse("done", {})

    return StreamingResponse(event_source(), media_type="text/event-stream")


@app.post("/feedback", status_code=204)
def feedback(request: FeedbackRequest) -> Response:
    # Never log the comment: it is free text from the user.
    logger.info("feedback trace_id=%s value=%s reason=%s", request.trace_id, request.value, request.reason)
    return Response(status_code=204)


@app.post("/ingest", response_model=IngestResponse)
def ingest() -> IngestResponse:
    return IngestResponse(chunks_ingested=run_ingestion())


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
