"""Each EVAL_ABLATION switch removes exactly the feature it names (eval/ablation.py)."""

from contextlib import ExitStack
from unittest.mock import Mock, patch

import pytest

import pipeline.retrieve as retrieve_module
from eval.ablation import apply

VECTOR_IDS = ["v1", "v2", "both"]
BM25_IDS = ["both", "b1", "b2"]


class _FakeCollection:
    def __init__(self):
        self.query_calls = 0

    def query(self, query_embeddings, n_results):
        self.query_calls += 1
        return {"ids": [list(VECTOR_IDS)]}

    def get(self, ids, include):
        return {
            "ids": list(ids),
            "documents": [f"text {i}" for i in ids],
            "metadatas": [
                {"source_doc": "sop.docx", "effective_date": "2026-10-01", "program": "core", "heading_path": ""}
                for _ in ids
            ],
        }


def _run(ablation, scores=None):
    """Run retrieve under one ablation with every external call stubbed.
    `scores` maps chunk id -> rerank score for the stub reranker."""
    collection = _FakeCollection()
    embedder = Mock()
    embedder.embed_query.return_value = [0.1, 0.2]
    scores = scores or {}

    def fake_rerank(question, candidates, top_k, client=None):
        ranked = sorted(candidates, key=lambda c: scores.get(c["chunk_id"], 0.5), reverse=True)
        return [{**c, "score": scores.get(c["chunk_id"], 0.5)} for c in ranked[:top_k]]

    real_rerank = Mock(side_effect=fake_rerank)
    with ExitStack() as stack:
        stack.enter_context(patch.object(retrieve_module, "get_chroma_collection", lambda *a, **k: collection))
        stack.enter_context(patch.object(retrieve_module, "get_embedding_model", lambda *a, **k: embedder))
        stack.enter_context(patch.object(retrieve_module, "rank_by_bm25", lambda *a, **k: list(BM25_IDS)))
        stack.enter_context(patch.object(retrieve_module, "rerank", real_rerank))
        if ablation:
            apply(ablation, stack)
        candidates_seen = []
        original = retrieve_module.rerank

        def spy(question, candidates, top_k, client=None):
            candidates_seen.extend(c["chunk_id"] for c in candidates)
            return original(question, candidates, top_k, client)

        stack.enter_context(patch.object(retrieve_module, "rerank", spy))
        result = retrieve_module.retrieve({"question": "What is required?", "history": []})
    return result, candidates_seen, collection, embedder, real_rerank


def test_no_bm25_searches_vectors_only():
    _, seen, collection, _, _ = _run("no_bm25")
    assert seen == VECTOR_IDS
    assert collection.query_calls == 1


def test_no_vector_searches_bm25_only_and_embeds_nothing():
    _, seen, collection, embedder, _ = _run("no_vector")
    assert seen == BM25_IDS
    assert collection.query_calls == 0
    embedder.embed_query.assert_not_called()


def test_no_reranker_orders_by_fused_rank_without_calling_the_reranker():
    result, _, _, _, real_rerank = _run("no_reranker")
    real_rerank.assert_not_called()
    texts = [c["chunk_text"] for c in result["retrieved_chunks"]]
    # "both" is ranked by both searches, so reciprocal rank fusion puts it first.
    assert texts[0] == "text both"
    assert len(texts) == retrieve_module.TOP_K
    assert result["top_rerank_score"] == 1.0


def test_no_floor_keeps_chunks_far_below_the_best():
    scores = {"v1": 0.9, "v2": 0.5, "both": 0.3, "b1": 0.1, "b2": 0.1}
    full, *_ = _run(None, scores)
    no_floor, *_ = _run("no_floor", scores)
    assert len(full["retrieved_chunks"]) == 1  # only 0.9 is within 85% of the top
    assert len(no_floor["retrieved_chunks"]) == 3  # everything above the 0.2 gate


def test_unset_ablation_changes_nothing():
    _, seen, *_ = _run(None)
    assert seen == ["v1", "v2", "both", "b1", "b2"]


def test_unknown_ablation_is_rejected():
    with pytest.raises(ValueError):
        apply("no_such_thing", ExitStack())
