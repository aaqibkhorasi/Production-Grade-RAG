import hashlib
import logging

import chromadb

from config.settings import embedding_signature, get_embedding_model
from ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

COLLECTION_NAME = "sba_corpus"


def get_chroma_collection(persist_dir: str = "chroma_db"):
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection(COLLECTION_NAME)


def delete_chunks_for_source(source_doc: str, collection=None, persist_dir: str = "chroma_db") -> None:
    collection = collection if collection is not None else get_chroma_collection(persist_dir)
    collection.delete(where={"source_doc": source_doc})


def delete_stale_chunks_for_source(
    source_doc: str, keep_ids: list[str], collection=None, persist_dir: str = "chroma_db"
) -> int:
    """Delete this source's chunks whose ids are not in keep_ids; return how many."""
    collection = collection if collection is not None else get_chroma_collection(persist_dir)
    existing = collection.get(where={"source_doc": source_doc}, include=[])["ids"]
    stale = sorted(set(existing) - set(keep_ids))
    if stale:
        collection.delete(ids=stale)
    return len(stale)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _reusable_embeddings(collection, source_docs: set[str], signature: str) -> dict[str, list[float]]:
    """Embeddings already stored for these sources, keyed by text hash.

    Only vectors made by the current provider and model (embedding_signature)
    are reusable. Chunks stored before the signature existed carry no match, so
    they are re-embedded once.
    """
    reusable: dict[str, list[float]] = {}
    for source_doc in source_docs:
        existing = collection.get(where={"source_doc": source_doc}, include=["embeddings", "metadatas"])
        for embedding, metadata in zip(existing["embeddings"], existing["metadatas"]):
            metadata = metadata or {}
            if metadata.get("embedding_model") == signature and metadata.get("text_sha256"):
                reusable[metadata["text_sha256"]] = list(embedding)
    return reusable


def upsert_chunks(chunks: list[Chunk], collection=None, persist_dir: str = "chroma_db") -> int:
    """Write chunks, embedding only text this embedding model has not embedded before.

    Re-ingesting an unchanged document makes no embedding call; a chunk whose
    text moved to a new position (chunk ids are positional) keeps its vector.
    """
    if not chunks:
        return 0
    collection = collection if collection is not None else get_chroma_collection(persist_dir)
    signature = embedding_signature()
    hashes = [_text_hash(c.text) for c in chunks]
    vectors = _reusable_embeddings(collection, {c.source_doc for c in chunks}, signature)

    missing = list(dict.fromkeys(h for h in hashes if h not in vectors))
    if missing:
        text_by_hash = {h: c.text for h, c in zip(hashes, chunks)}
        new_vectors = get_embedding_model().embed_documents([text_by_hash[h] for h in missing])
        vectors.update(zip(missing, new_vectors))
    logger.info("upsert: chunks=%d embedded=%d reused=%d", len(chunks), len(missing), len(chunks) - len(missing))

    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=[vectors[h] for h in hashes],
        documents=[c.text for c in chunks],
        metadatas=[
            {
                "source_doc": c.source_doc,
                "effective_date": c.effective_date,
                "program": c.program,
                "chunk_index": c.chunk_index,
                "heading_path": c.heading_path,
                "embedding_model": signature,
                "text_sha256": h,
            }
            for c, h in zip(chunks, hashes)
        ],
    )
    return len(chunks)
