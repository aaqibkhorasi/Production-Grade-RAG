from unittest.mock import Mock, patch

import chromadb
import pytest

from ingestion.chunker import Chunk
from ingestion.loader import Document
from ingestion.manifest import CORPUS_MANIFEST
from ingestion.orchestrator import run_ingestion


def test_run_ingestion_processes_all_manifest_entries(tmp_path):
    fake_document = Document(text="irrelevant", source_doc="x", effective_date="2026-01-01", program="core")
    fake_chunks = [
        Chunk(chunk_id="c1", text="t", source_doc="x", effective_date="2026-01-01", program="core", chunk_index=0, heading_path="")
    ]

    with (
        patch("ingestion.orchestrator.load_document", return_value=fake_document) as mock_load,
        patch("ingestion.orchestrator.chunk_document", return_value=fake_chunks) as mock_chunk,
        patch("ingestion.orchestrator.delete_stale_chunks_for_source", return_value=None) as mock_delete,
        patch("ingestion.orchestrator.upsert_chunks", return_value=len(fake_chunks)) as mock_upsert,
    ):
        total = run_ingestion(raw_dir=tmp_path)

    assert mock_load.call_count == len(CORPUS_MANIFEST)
    assert mock_chunk.call_count == len(CORPUS_MANIFEST)
    assert mock_delete.call_count == len(CORPUS_MANIFEST)
    assert mock_upsert.call_count == len(CORPUS_MANIFEST)
    assert total == len(fake_chunks) * len(CORPUS_MANIFEST)


def _chunk(chunk_id: str, index: int, source: str) -> Chunk:
    return Chunk(chunk_id=chunk_id, text=f"t{index}", source_doc=source, effective_date="2026-01-01",
                 program="core", chunk_index=index, heading_path="")


def _seeded_collection(name: str, source: str):
    collection = chromadb.EphemeralClient().get_or_create_collection(name)
    collection.add(
        ids=["old-0", "old-1", "old-2"],
        embeddings=[[0.1, 0.2]] * 3,
        documents=["a", "b", "c"],
        metadatas=[{"source_doc": source}] * 3,
    )
    return collection


def _run_one_entry(collection, new_chunks, embedder, tmp_path):
    entry = CORPUS_MANIFEST[0]
    doc = Document(text="x", source_doc=entry.filename, effective_date="2026-01-01", program="core")
    with (
        patch("ingestion.orchestrator.CORPUS_MANIFEST", [entry]),
        patch("ingestion.orchestrator.load_document", return_value=doc),
        patch("ingestion.orchestrator.chunk_document", return_value=new_chunks),
        patch("ingestion.embed.get_chroma_collection", return_value=collection),
        patch("ingestion.embed.get_embedding_model", return_value=embedder),
        patch("ingestion.orchestrator.invalidate_bm25_index") as invalidate,
    ):
        try:
            return run_ingestion(raw_dir=tmp_path)
        finally:
            invalidate.assert_called()


def test_embedding_failure_leaves_existing_chunks_intact(tmp_path):
    source = CORPUS_MANIFEST[0].filename
    collection = _seeded_collection("orch-fail", source)
    embedder = Mock()
    embedder.embed_documents.side_effect = RuntimeError("throttled")

    with pytest.raises(RuntimeError):
        _run_one_entry(collection, [_chunk("new-0", 0, source)], embedder, tmp_path)

    assert sorted(collection.get(include=[])["ids"]) == ["old-0", "old-1", "old-2"]


def test_successful_reingest_removes_only_stale_ids(tmp_path):
    source = CORPUS_MANIFEST[0].filename
    collection = _seeded_collection("orch-ok", source)
    embedder = Mock()
    embedder.embed_documents.return_value = [[0.3, 0.4], [0.5, 0.6]]

    total = _run_one_entry(collection, [_chunk("old-0", 0, source), _chunk("new-1", 1, source)], embedder, tmp_path)

    assert total == 2
    assert sorted(collection.get(include=[])["ids"]) == ["new-1", "old-0"]
