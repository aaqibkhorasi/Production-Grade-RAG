"""Does the "check sources" tier hold disproportionately more weak answers?

Pure functions over recorded rows, so the pass rule is testable offline.
"""

from pipeline.confidence import assess

FAITHFULNESS = "Faithfulness"
MIN_MARGIN = 3


def raw_tier(state: dict) -> str:
    """The three-tier assessment, whatever the app currently ships.

    In two-tier mode every grounded answer is "verified", which would leave
    nothing in "check_sources" to measure."""
    return assess(state, three_tiers=True)["tier"]


def separation(rows: list[dict], threshold: float = 0.7) -> dict:
    tiers = {r["case_id"]: r.get("label") for r in rows if r["metric"] == "Tier"}
    scored = [
        (tiers.get(r["case_id"]), r["score"])
        for r in rows
        if r["metric"] == FAITHFULNESS and r["score"] is not None and not r["error"]
    ]
    n = len(scored)
    n_check = sum(1 for tier, _ in scored if tier == "check_sources")
    below_total = sum(1 for _, s in scored if s < threshold)
    below_check = sum(1 for tier, s in scored if tier == "check_sources" and s < threshold)
    if n == 0 or n_check == 0:
        return {"n": n, "n_check": n_check, "below_total": below_total, "below_check": below_check,
                "expected_check": 0.0, "margin": 0, "passes": False}
    expected = below_total * n_check / n
    margin = below_check - expected
    return {"n": n, "n_check": n_check, "below_total": below_total, "below_check": below_check,
            "expected_check": expected, "margin": margin, "passes": margin >= MIN_MARGIN}
