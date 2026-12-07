import logging
from pathlib import Path

from ingestion.chunker import chunk_document
from ingestion.embed import delete_stale_chunks_for_source, upsert_chunks
from ingestion.loader import load_document
from ingestion.manifest import CORPUS_MANIFEST
from pipeline.bm25_index import invalidate_bm25_index

RAW_DIR = Path("data/raw")

logger = logging.getLogger(__name__)


def run_ingestion(raw_dir: Path = RAW_DIR) -> int:
    total = 0
    try:
        for entry in CORPUS_MANIFEST:
            total += _ingest_entry(entry, raw_dir)
    finally:
        # Even a partial run changed the corpus, and chunk ids are positional.
        invalidate_bm25_index()
    logger.info("ingestion complete: sources=%d total_chunks=%d", len(CORPUS_MANIFEST), total)
    return total


def _ingest_entry(entry, raw_dir: Path) -> int:
    document = load_document(entry, raw_dir)
    chunks = chunk_document(document)
    # Embed and write the new chunks first, then drop only what is stale. A
    # failure while embedding leaves the previous chunks for this source intact.
    count = upsert_chunks(chunks)
    delete_stale_chunks_for_source(entry.filename, [c.chunk_id for c in chunks])
    # Per-document counts, not just the total: a source that silently
    # extracts or chunks to far less than expected still lets ingestion
    # "succeed" overall, and only shows up much later as that document
    # never being retrievable.
    logger.info(
        "ingested source_doc=%s text_chars=%d chunks=%d",
        entry.filename,
        len(document.text),
        len(chunks),
    )
    return count


def main() -> None:
    """`python -m ingestion.orchestrator`: build the index from data/raw/."""
    from config.env import load_env

    load_env()
    logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s %(message)s")
    run_ingestion()


if __name__ == "__main__":
    main()
