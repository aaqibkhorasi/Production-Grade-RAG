from unittest.mock import Mock, patch

import pytest

import chromadb

from ingestion.chunker import Chunk
from ingestion.embed import upsert_chunks


def _make_chunk(chunk_id: str, index: int) -> Chunk:
    return Chunk(
        chunk_id=chunk_id, text=f"chunk text {index}", source_doc="sop.docx",
        effective_date="2026-10-01", program="core", chunk_index=index,
        heading_path="Section A > Fees",
    )


def test_upsert_chunks_writes_to_collection():
    collection = chromadb.EphemeralClient().get_or_create_collection("test-write")
    chunks = [_make_chunk("a1", 0), _make_chunk("a2", 1)]
    fake_embedder = Mock()
    fake_embedder.embed_documents.return_value = [[0.1, 0.2], [0.3, 0.4]]

    with patch("ingestion.embed.get_embedding_model", return_value=fake_embedder):
        count = upsert_chunks(chunks, collection=collection)

    assert count == 2
    assert collection.count() == 2


def test_upsert_chunks_is_idempotent_on_rerun():
    collection = chromadb.EphemeralClient().get_or_create_collection("test-idempotent")
    chunks = [_make_chunk("b1", 0)]
    fake_embedder = Mock()
    fake_embedder.embed_documents.return_value = [[0.1, 0.2]]

    with patch("ingestion.embed.get_embedding_model", return_value=fake_embedder):
        upsert_chunks(chunks, collection=collection)
        upsert_chunks(chunks, collection=collection)

    assert collection.count() == 1


def test_upsert_chunks_returns_zero_for_empty_list():
    collection = chromadb.EphemeralClient().get_or_create_collection("test-empty")
    assert upsert_chunks([], collection=collection) == 0


def test_delete_chunks_for_source_removes_only_matching_chunks():
    collection = chromadb.EphemeralClient().get_or_create_collection("test-delete")
    old_chunk = _make_chunk("old1", 0)
    other_doc_chunk = Chunk(
        chunk_id="other1", text="unrelated", source_doc="other.docx",
        effective_date="2026-01-01", program="core", chunk_index=0, heading_path="",
    )
    fake_embedder = Mock()
    fake_embedder.embed_documents.return_value = [[0.1, 0.2], [0.3, 0.4]]

    with patch("ingestion.embed.get_embedding_model", return_value=fake_embedder):
        upsert_chunks([old_chunk, other_doc_chunk], collection=collection)

    from ingestion.embed import delete_chunks_for_source
    delete_chunks_for_source("sop.docx", collection=collection)

    assert collection.count() == 1
    remaining = collection.get()
    assert remaining["metadatas"][0]["source_doc"] == "other.docx"


def test_upsert_writes_heading_path_and_embedding_metadata():
    collection = chromadb.EphemeralClient().get_or_create_collection("test-metadata")
    fake_embedder = Mock()
    fake_embedder.embed_documents.return_value = [[0.1, 0.2]]

    with patch("ingestion.embed.get_embedding_model", return_value=fake_embedder), \
         patch("ingestion.embed.embedding_signature", return_value="titan-v2"):
        upsert_chunks([_make_chunk("h1", 0)], collection=collection)

    metadata = collection.get(ids=["h1"], include=["metadatas"])["metadatas"][0]
    assert metadata["heading_path"] == "Section A > Fees"
    assert metadata["embedding_model"] == "titan-v2"
    assert len(metadata["text_sha256"]) == 64


def _chunk(chunk_id: str, text: str, index: int = 0) -> Chunk:
    return Chunk(
        chunk_id=chunk_id, text=text, source_doc="sop.docx",
        effective_date="2026-10-01", program="core", chunk_index=index,
        heading_path="Section A > Fees",
    )


def _embedder(model_vectors):
    fake = Mock()
    fake.embed_documents.side_effect = lambda texts: [model_vectors[t] for t in texts]
    return fake


def test_reingest_embeds_only_new_or_changed_text():
    collection = chromadb.EphemeralClient().get_or_create_collection("test-reuse")
    vectors = {"alpha": [0.1, 0.2], "beta": [0.3, 0.4], "gamma": [0.5, 0.6]}
    first = _embedder(vectors)
    with patch("ingestion.embed.get_embedding_model", return_value=first), \
         patch("ingestion.embed.embedding_signature", return_value="titan-v2"):
        upsert_chunks([_chunk("c0", "alpha", 0), _chunk("c1", "beta", 1)], collection=collection)

    second = _embedder(vectors)
    # "beta" moved to a new position (id c2) and "gamma" is new: only gamma is embedded.
    with patch("ingestion.embed.get_embedding_model", return_value=second), \
         patch("ingestion.embed.embedding_signature", return_value="titan-v2"):
        upsert_chunks([_chunk("c0", "alpha", 0), _chunk("c1", "gamma", 1), _chunk("c2", "beta", 2)],
                      collection=collection)

    second.embed_documents.assert_called_once_with(["gamma"])
    stored = collection.get(ids=["c2"], include=["embeddings"])["embeddings"][0]
    assert list(stored) == pytest.approx([0.3, 0.4])


def test_reingest_reembeds_everything_when_the_embedding_model_changes():
    collection = chromadb.EphemeralClient().get_or_create_collection("test-model-change")
    vectors = {"alpha": [0.1, 0.2]}
    with patch("ingestion.embed.get_embedding_model", return_value=_embedder(vectors)), \
         patch("ingestion.embed.embedding_signature", return_value="titan-v2"):
        upsert_chunks([_chunk("c0", "alpha")], collection=collection)

    second = _embedder(vectors)
    with patch("ingestion.embed.get_embedding_model", return_value=second), \
         patch("ingestion.embed.embedding_signature", return_value="other-model"):
        upsert_chunks([_chunk("c0", "alpha")], collection=collection)

    second.embed_documents.assert_called_once_with(["alpha"])


def test_reingest_with_nothing_changed_makes_no_embedding_call():
    collection = chromadb.EphemeralClient().get_or_create_collection("test-no-change")
    vectors = {"alpha": [0.1, 0.2]}
    with patch("ingestion.embed.get_embedding_model", return_value=_embedder(vectors)), \
         patch("ingestion.embed.embedding_signature", return_value="titan-v2"):
        upsert_chunks([_chunk("c0", "alpha")], collection=collection)

    second = _embedder(vectors)
    with patch("ingestion.embed.get_embedding_model", return_value=second), \
         patch("ingestion.embed.embedding_signature", return_value="titan-v2"):
        assert upsert_chunks([_chunk("c0", "alpha")], collection=collection) == 1

    second.embed_documents.assert_not_called()


def test_reingest_reembeds_when_the_provider_changes_but_the_model_id_does_not(monkeypatch):
    # The same model name from a different provider is not the same vector space.
    collection = chromadb.EphemeralClient().get_or_create_collection("test-provider-change")
    vectors = {"alpha": [0.1, 0.2]}
    monkeypatch.setenv("EMBEDDING_MODEL_ID", "shared-name")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    with patch("ingestion.embed.get_embedding_model", return_value=_embedder(vectors)):
        upsert_chunks([_chunk("c0", "alpha")], collection=collection)
    assert collection.get(ids=["c0"])["metadatas"][0]["embedding_model"] == "openai:shared-name"

    second = _embedder(vectors)
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    with patch("ingestion.embed.get_embedding_model", return_value=second):
        upsert_chunks([_chunk("c0", "alpha")], collection=collection)

    second.embed_documents.assert_called_once_with(["alpha"])
