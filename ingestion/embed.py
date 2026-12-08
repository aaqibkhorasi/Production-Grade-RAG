import chromadb

from config.settings import get_embedding_model
from ingestion.chunker import Chunk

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


def upsert_chunks(chunks: list[Chunk], collection=None, persist_dir: str = "chroma_db") -> int:
    if not chunks:
        return 0
    collection = collection if collection is not None else get_chroma_collection(persist_dir)
    embedder = get_embedding_model()
    embeddings = embedder.embed_documents([c.text for c in chunks])
    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        documents=[c.text for c in chunks],
        metadatas=[
            {
                "source_doc": c.source_doc,
                "effective_date": c.effective_date,
                "program": c.program,
                "chunk_index": c.chunk_index,
                "heading_path": c.heading_path,
            }
            for c in chunks
        ],
    )
    return len(chunks)
