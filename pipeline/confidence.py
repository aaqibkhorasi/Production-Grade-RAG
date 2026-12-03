from typing import Literal

from ingestion.manifest import entry_for
from pipeline.state import QueryState

# The runner-up must score at or below this fraction of the top passage for the
# top one to count as clearly best.
FLATNESS_RATIO = 0.95
# Off: the golden-set check (docs/evaluation.md, "Confidence labels") found the
# check-sources tier did not hold enough extra weak answers to justify it.
# Read at call time so evals can flip it to collapse to a single "verified" tier.
THREE_TIERS_ENABLED: bool = False

Tier = Literal["strong", "check_sources", "verified", "not_covered"]

_LABELS: dict[str, str] = {
    "strong": "Verified · Strong match",
    "check_sources": "Verified · Check sources",
    "verified": "Verified",
    "not_covered": "Not covered",
}


def assess(state: QueryState, three_tiers: bool | None = None) -> dict:
    """Confidence tier for a finished query.

    `three_tiers` overrides THREE_TIERS_ENABLED for this call only; the eval
    report uses it to keep measuring the three-tier split the app no longer
    shows."""
    if three_tiers is None:
        three_tiers = THREE_TIERS_ENABLED
    if not state.get("grounded"):
        return {
            "tier": "not_covered",
            "label": _LABELS["not_covered"],
            "reasons": ["No passage in these documents answered the question"],
        }

    chunks = state.get("citations") or state.get("retrieved_chunks") or []
    docs = list(dict.fromkeys(c["source_doc"] for c in chunks))
    scores = state.get("kept_scores") or []

    clear_best = len(scores) == 1 or (len(scores) > 1 and scores[1] <= scores[0] * FLATNESS_RATIO)
    tier: Tier = "strong" if len(docs) == 1 and clear_best else "check_sources"

    n = len(chunks)
    reasons = [f"Checked against {n} source passage" + ("" if n == 1 else "s")]
    if len(docs) == 1:
        entry = entry_for(docs[0])
        reasons.append(f"All from {entry.title if entry else docs[0]}")
    elif len(docs) > 1:
        reasons.append(f"Drawn from {len(docs)} documents")
    # Flatness is only meaningful in three-tier mode; two-tier mode exists
    # because it did not predict answer quality.
    if three_tiers:
        reasons.append(
            "One passage clearly matched best"
            if tier == "strong"
            else "Several passages matched about equally — check the sources"
        )

    if not three_tiers:
        tier = "verified"
    return {"tier": tier, "label": _LABELS[tier], "reasons": reasons}
