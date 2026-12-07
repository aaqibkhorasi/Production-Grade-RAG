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


PLANTED_SECRET = "planted-secret-key-9f8e7d"


def test_failing_rerank_does_not_log_the_exception_message(caplog):
    client = Mock()
    client.meta.region_name = "us-east-1"
    client.rerank.side_effect = RuntimeError(f"ValidationException: {PLANTED_SECRET}")

    caplog.set_level(logging.DEBUG)
    try:
        rerank(SENSITIVE_QUESTION, [{"chunk_id": "a", "text": "x", "metadata": {}}], top_k=1, client=client)
    except RuntimeError:
        pass

    assert PLANTED_SECRET not in caplog.text


def test_failing_generate_does_not_log_the_exception_message(caplog):
    from pipeline.generate import generate

    model = Mock()
    model.invoke.side_effect = RuntimeError(f"ValidationException: {PLANTED_SECRET}")

    caplog.set_level(logging.DEBUG)
    try:
        generate({"question": SENSITIVE_QUESTION, "retrieved_chunks": []}, chat_model=model)
    except RuntimeError:
        pass

    assert PLANTED_SECRET not in caplog.text


def test_failing_generate_through_the_api_never_logs_the_exception_message(caplog):
    from fastapi.testclient import TestClient

    from api.main import app

    chunk = {"source_doc": "sop.docx", "effective_date": "2026-10-01", "program": "core", "chunk_text": "t", "heading_path": ""}
    model = Mock()
    model.invoke.side_effect = RuntimeError(f"ValidationException: {PLANTED_SECRET} {SENSITIVE_QUESTION}")

    def fake_retrieve(state, collection=None):
        return {**state, "retrieved_chunks": [chunk], "top_rerank_score": 0.9, "kept_scores": [0.9]}

    caplog.set_level(logging.DEBUG)
    with (
        patch("pipeline.graph.retrieve", side_effect=fake_retrieve),
        patch("pipeline.grounding_gate.get_chat_model", return_value=model, create=True),
        patch("pipeline.generate.get_chat_model", return_value=model),
        patch("api.main._cacheable", return_value=False),
    ):
        client = TestClient(app)
        for path in ("/query", "/query/stream"):
            response = client.post(path, json={"question": SENSITIVE_QUESTION})
            assert PLANTED_SECRET not in response.text

    assert PLANTED_SECRET not in caplog.text
    assert "123-45-6789" not in caplog.text
