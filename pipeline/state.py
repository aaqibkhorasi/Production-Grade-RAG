from typing import TypedDict


class Citation(TypedDict):
    source_doc: str
    effective_date: str
    program: str
    chunk_text: str
    heading_path: str


class QueryState(TypedDict, total=False):
    question: str
    history: list[dict]
    # Standalone retrieval query from rewrite_query; absent when not rewritten or the rewrite failed.
    search_query: str
    rewrite_attempts: int
    # True when rewrite_query errored or returned nothing; such a run must not be cached.
    rewrite_failed: bool
    retrieved_chunks: list[Citation]
    top_rerank_score: float
    kept_scores: list[float]
    gate_passed: bool
    answer: str
    citations: list[Citation]
    grounded: bool
    # One entry per model call: {name, model, input_tokens, output_tokens}. No text.
    llm_usage: list[dict]
