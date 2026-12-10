"""Switch one retrieval feature off for an eval run, to measure what it is worth.

    EVAL_ABLATION=no_bm25 pytest eval/test_golden_qa.py

Production code is untouched: the switches are patches applied for the length
of the eval session only, and with EVAL_ABLATION unset nothing is patched.

- no_bm25      vector search only; the BM25 keyword search returns nothing.
- no_vector    BM25 only; the vector search returns nothing (and is not embedded).
- no_reranker  no Cohere call. Candidates are ordered by reciprocal rank fusion
               of the two searches (k=60) and every one is given score 1.0, so
               the grounding gate, the relative floor and the cross-source
               filter, which all read rerank scores, pass everything through.
               What remains is the top TOP_K by fused rank. This is what the
               pipeline would be without a reranker, not just without its order.
- no_floor     RELEVANCE_RATIO = 0: keep up to TOP_K chunks above the gate
               threshold instead of only those within 85% of the best.
"""

from contextlib import ExitStack
from unittest.mock import patch

import pipeline.retrieve as retrieve_module

ABLATIONS = ("no_bm25", "no_vector", "no_reranker", "no_floor")
RRF_K = 60


class _VectorlessCollection:
    """Delegates everything to the real collection except the vector query."""

    def __init__(self, inner):
        self._inner = inner

    def query(self, *args, **kwargs):
        return {"ids": [[]]}

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _NoEmbedder:
    def embed_query(self, text):
        return [0.0]


class _RankRecorder:
    """Records the last vector and BM25 rankings so a fake rerank can fuse them."""

    def __init__(self):
        self.vector_ids: list[str] = []
        self.bm25_ids: list[str] = []


def _recording_collection(inner, recorder: _RankRecorder):
    class _Recording:
        def query(self, *args, **kwargs):
            result = inner.query(*args, **kwargs)
            recorder.vector_ids = list(result.get("ids", [[]])[0])
            return result

        def __getattr__(self, name):
            return getattr(inner, name)

    return _Recording()


def _rrf_rerank(recorder: _RankRecorder):
    def rerank(question, candidates, top_k, client=None):
        fused: dict[str, float] = {}
        for ranking in (recorder.vector_ids, recorder.bm25_ids):
            for rank, chunk_id in enumerate(ranking):
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
        ordered = sorted(candidates, key=lambda c: fused.get(c["chunk_id"], 0.0), reverse=True)
        return [{**c, "score": 1.0} for c in ordered[:top_k]]

    return rerank


def apply(name: str, stack: ExitStack) -> None:
    if name not in ABLATIONS:
        raise ValueError(f"EVAL_ABLATION must be one of {', '.join(ABLATIONS)}; got {name!r}")

    real_get_collection = retrieve_module.get_chroma_collection
    real_rank_by_bm25 = retrieve_module.rank_by_bm25

    if name == "no_bm25":
        stack.enter_context(patch.object(retrieve_module, "rank_by_bm25", lambda *a, **k: []))
    elif name == "no_vector":
        stack.enter_context(
            patch.object(retrieve_module, "get_chroma_collection", lambda *a, **k: _VectorlessCollection(real_get_collection(*a, **k)))
        )
        stack.enter_context(patch.object(retrieve_module, "get_embedding_model", lambda *a, **k: _NoEmbedder()))
    elif name == "no_reranker":
        recorder = _RankRecorder()

        def recording_bm25(*args, **kwargs):
            ids = real_rank_by_bm25(*args, **kwargs)
            recorder.bm25_ids = list(ids)
            return ids

        stack.enter_context(
            patch.object(retrieve_module, "get_chroma_collection", lambda *a, **k: _recording_collection(real_get_collection(*a, **k), recorder))
        )
        stack.enter_context(patch.object(retrieve_module, "rank_by_bm25", recording_bm25))
        stack.enter_context(patch.object(retrieve_module, "rerank", _rrf_rerank(recorder)))
    elif name == "no_floor":
        stack.enter_context(patch.object(retrieve_module, "RELEVANCE_RATIO", 0.0))
