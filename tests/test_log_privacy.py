import logging
from unittest.mock import Mock, patch

from pipeline.rerank import rerank
from pipeline.retrieve import retrieve

SENSITIVE_QUESTION = "My SSN is 123-45-6789"


def test_retrieve_does_not_log_question_text(caplog):
    fake_collection = Mock()
    fake_collection.query.return_value = {"ids": [["v1"]]}
    fake_collection.get.return_value = {
        "ids": ["v1"],
        "documents": ["doc"],
        "metadatas": [{"source_doc": "a.docx", "effective_date": "2026-01-01", "program": "core"}],
    }
    fake_embedder = Mock()
    fake_embedder.embed_query.return_value = [0.1, 0.2]

    def fake_rerank(question, candidates, top_k, client=None):
        by_id = {c["chunk_id"]: c for c in candidates}
        return [{**by_id["v1"], "score": 0.9}][:top_k]

    caplog.set_level(logging.INFO)
    with (
        patch("pipeline.retrieve.get_embedding_model", return_value=fake_embedder),
        patch("pipeline.retrieve.rank_by_bm25", return_value=[]),
        patch("pipeline.retrieve.rerank", side_effect=fake_rerank),
    ):
        retrieve({"question": SENSITIVE_QUESTION, "history": []}, collection=fake_collection)

    assert "123-45-6789" not in caplog.text
    assert "question_chars=" in caplog.text


def test_rerank_does_not_log_question_text(caplog):
    client = Mock()
    client.meta.region_name = "us-east-1"
    client.rerank.return_value = {"results": [{"index": 0, "relevanceScore": 0.5}]}

    caplog.set_level(logging.INFO)
    rerank(SENSITIVE_QUESTION, [{"chunk_id": "a", "text": "x", "metadata": {}}], top_k=1, client=client)

    assert "123-45-6789" not in caplog.text
    assert "question_chars=" in caplog.text
