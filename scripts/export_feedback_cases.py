"""Export reviewed feedback items as candidate golden cases.

Reads the Langfuse dataset `feedback-candidates` and writes eval/candidates.json
in the golden_qa.json format. It never touches eval/golden_qa.json: review the
candidates and merge the good ones by hand.

    python scripts/export_feedback_cases.py [--dataset feedback-candidates] [--out eval/candidates.json]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.env import load_env  # noqa: E402
from pipeline import observability  # noqa: E402

logger = logging.getLogger("export_feedback_cases")

DEFAULT_DATASET = "feedback-candidates"
DEFAULT_OUT = "eval/candidates.json"
CATEGORIES = ("answerable", "should_decline")


def _question(value) -> str | None:
    if isinstance(value, dict):
        value = value.get("question")
    return value if isinstance(value, str) and value.strip() else None


def to_golden_case(item: dict) -> dict | None:
    """Map a dataset item to a golden case, or None (with a warning, ids only)."""
    item_id = str(item.get("id", ""))
    metadata = item.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    question = _question(item.get("input"))
    if question is None:
        logger.warning("Skipping item %s: no question found in input", item_id)
        return None
    category = metadata.get("category", "answerable")
    if category not in CATEGORIES:
        logger.warning("Skipping item %s: unknown category", item_id)
        return None
    expected = item.get("expected_output")
    if category == "answerable" and not (isinstance(expected, str) and expected.strip()):
        logger.warning("Skipping item %s: missing expected_output", item_id)
        return None
    answer = expected if isinstance(expected, str) and expected.strip() else None
    source = metadata.get("expected_source_doc")
    if category == "answerable" and not (isinstance(source, str) and source.strip()):
        logger.warning("Skipping item %s: answerable but no expected_source_doc", item_id)
        return None
    if not isinstance(source, str):
        source = None
    return {
        "id": f"fb-{item_id[:8]}",
        "category": category,
        "question": question,
        "reference_answer": answer,
        "expected_source_doc": source,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    load_env()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    if Path(args.out).name == "golden_qa.json":
        print("Refusing to write golden_qa.json; merge candidates by hand.", file=sys.stderr)
        return 2
    try:
        items = observability.list_dataset_items(args.dataset)
    except Exception as exc:
        print(f"Could not read dataset '{args.dataset}': {type(exc).__name__}", file=sys.stderr)
        return 1
    if items is None:
        print("Langfuse is not configured: set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY.", file=sys.stderr)
        return 1

    cases = [c for c in map(to_golden_case, items) if c is not None]
    Path(args.out).write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(cases)} of {len(items)} items to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
