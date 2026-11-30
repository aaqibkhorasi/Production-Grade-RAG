import json
import logging
import re

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

from api.schemas import CitationResponse, IngestResponse, QueryRequest, QueryResponse
from ingestion.embed import get_chroma_collection
from ingestion.manifest import CORPUS_MANIFEST, entry_for
from ingestion.orchestrator import run_ingestion
from pipeline.graph import run_query

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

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


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    history = _bounded_history(request)
    result = run_query(request.question, history=history)
    return QueryResponse(
        answer=result["answer"],
        citations=[_citation_response(c) for c in result["citations"]],
        grounded=result["grounded"],
    )


@app.post("/query/stream")
def query_stream(request: QueryRequest) -> StreamingResponse:
    def event_source():
        history = _bounded_history(request)
        # Correctness-first: run the full graph (retrieve -> grounding_gate ->
        # generate -> grounding_check) before showing anything to the client.
        # The answer is only ever "streamed" after it has already been verified --
        # this endpoint never shows text the grounding check hasn't approved.
        result = run_query(request.question, history=history)

        yield _sse("citations", {"citations": result["citations"]})

        for piece in _split_for_replay(result["answer"]):
            yield _sse("token", {"text": piece})

        yield _sse("grounded", {"grounded": result["grounded"]})
        yield _sse("done", {})

    return StreamingResponse(event_source(), media_type="text/event-stream")


@app.post("/ingest", response_model=IngestResponse)
def ingest() -> IngestResponse:
    return IngestResponse(chunks_ingested=run_ingestion())


@app.get("/health")
def health() -> JSONResponse:
    try:
        chunks = int(get_chroma_collection().count())
    except Exception:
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
