"""Check whether the published SBA sources differ from the committed snapshot.

    python -m scripts.check_sources                 # report only
    python -m scripts.check_sources --apply         # also replace changed files in data/raw

Each manifest URL is fetched and its *extracted text* is compared with the text
of the committed file. Comparing text rather than bytes matters for the eCFR
page: its HTML carries page furniture that can change without the regulation
changing, and only the text reaches the index.

What this cannot see: a new revision published at a *new* URL (SBA posts a new
SOP under a new link, and the old link keeps serving the old file). That still
needs a person to update ingestion/manifest.py.

Writes a markdown summary (--summary) and, under GitHub Actions, the outputs
`changed` (space-separated filenames) and `failed` (filenames that could not be
fetched) to $GITHUB_OUTPUT.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ingestion.download_corpus import RAW_DIR, fetch_entry
from ingestion.loader import load_document
from ingestion.manifest import CORPUS_MANIFEST, ManifestEntry

logger = logging.getLogger(__name__)

SOURCES_MD = "SOURCES.md"


@dataclass(frozen=True)
class SourceCheck:
    entry: ManifestEntry
    status: str  # "unchanged" | "changed" | "new" | "failed"
    old_chars: int = 0
    new_chars: int = 0
    new_file_sha256: str = ""
    detail: str = ""
    content: bytes = b""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _text_of(entry: ManifestEntry, raw_dir: Path) -> str:
    return load_document(entry, raw_dir).text


def check_entry(entry: ManifestEntry, raw_dir: Path = RAW_DIR, fetch=fetch_entry) -> SourceCheck:
    try:
        content = fetch(entry)
    except Exception as exc:  # report every source, even if one is unreachable
        return SourceCheck(entry, "failed", detail=f"{type(exc).__name__}: {exc}")

    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / entry.filename).write_bytes(content)
        try:
            # The loader rejects text under entry.min_chars: a bot-check page
            # must never be mistaken for a new revision.
            new_text = _text_of(entry, Path(tmp))
        except Exception as exc:
            reason = str(exc).replace(tmp + "/", "")
            return SourceCheck(entry, "failed", detail=f"download is not the document: {reason}")

    file_sha = _sha256(content)
    if not (raw_dir / entry.filename).exists():
        return SourceCheck(entry, "new", new_chars=len(new_text), new_file_sha256=file_sha, content=content)

    old_text = _text_of(entry, raw_dir)
    if _sha256(old_text.encode()) == _sha256(new_text.encode()):
        return SourceCheck(entry, "unchanged", len(old_text), len(new_text), file_sha)
    return SourceCheck(entry, "changed", len(old_text), len(new_text), file_sha, content=content)


def apply_changes(results: list[SourceCheck], raw_dir: Path = RAW_DIR) -> list[str]:
    """Write changed sources into raw_dir and refresh their hashes in SOURCES.md."""
    written = []
    sources_md = raw_dir / SOURCES_MD
    table = sources_md.read_text() if sources_md.exists() else None
    for result in results:
        if result.status not in ("changed", "new"):
            continue
        dest = raw_dir / result.entry.filename
        if table is not None and dest.exists():
            old_prefix = _sha256(dest.read_bytes())[:16]
            table = table.replace(f"`{old_prefix}…`", f"`{result.new_file_sha256[:16]}…`")
        dest.write_bytes(result.content)
        written.append(result.entry.filename)
    if table is not None and written:
        sources_md.write_text(table)
    return written


def summary_markdown(results: list[SourceCheck]) -> str:
    lines = [
        "| Source | Status | Extracted chars (committed → published) | Detail |",
        "| --- | --- | --- | --- |",
    ]
    for r in results:
        chars = f"{r.old_chars:,} → {r.new_chars:,}" if r.status != "failed" else "—"
        detail = re.sub(r"\s+", " ", r.detail).replace("|", "\\|")
        lines.append(f"| `{r.entry.filename}` | {r.status} | {chars} | {detail} |")
    return "\n".join(lines) + "\n"


def _write_github_outputs(results: list[SourceCheck]) -> None:
    path = os.getenv("GITHUB_OUTPUT")
    if not path:
        return
    changed = " ".join(r.entry.filename for r in results if r.status in ("changed", "new"))
    failed = " ".join(r.entry.filename for r in results if r.status == "failed")
    with open(path, "a") as out:
        out.write(f"changed={changed}\nfailed={failed}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="replace changed files in data/raw")
    parser.add_argument("--summary", type=Path, help="write a markdown summary here")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s %(message)s")
    results = [check_entry(entry) for entry in CORPUS_MANIFEST]
    for r in results:
        logger.info("%s: %s %s", r.entry.filename, r.status, r.detail)
    if args.apply:
        apply_changes(results)
    summary = summary_markdown(results)
    if args.summary:
        args.summary.write_text(summary)
    print(summary)
    _write_github_outputs(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
