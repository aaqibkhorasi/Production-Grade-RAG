import re
import threading

from rank_bm25 import BM25Okapi

# One (bm25, ids) tuple, swapped as a unit so a reader never pairs a model with
# another build's ids. The lock also stops two threads rebuilding at once.
_cache: dict = {"index": None}
_lock = threading.Lock()


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def build_bm25_index(collection) -> None:
    """(Re)build the in-process BM25 index from every chunk currently in the collection."""
    with _lock:
        _build(collection)


def _build(collection) -> tuple:
    result = collection.get(include=["documents"])
    ids = result["ids"]
    documents = result["documents"]
    tokenized_corpus = [_tokenize(doc) for doc in documents]
    index = (BM25Okapi(tokenized_corpus) if tokenized_corpus else None, ids)
    _cache["index"] = index
    return index


def invalidate_bm25_index() -> None:
    """Force the next call to rank_by_bm25 to rebuild from the collection's current contents.

    Call this after ingestion changes the corpus -- the index is cached in-process
    and does not otherwise notice new or changed chunks.
    """
    with _lock:
        _cache["index"] = None


def rank_by_bm25(question: str, collection, top_k: int) -> list[str]:
    """Return up to top_k chunk ids ranked by BM25 keyword relevance to question."""
    index = _cache["index"]
    if index is None or index[0] is None:  # an empty corpus is retried, as before
        with _lock:
            index = _cache["index"]
            if index is None or index[0] is None:
                index = _build(collection)
    bm25, ids = index
    if not bm25 or not ids:
        return []

    scores = bm25.get_scores(_tokenize(question))
    ranked_indices = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [ids[i] for i in ranked_indices]
