from eval.tiers import separation


def _rows(spec):
    """spec: list of (case_id, tier, faithfulness score or None, error)."""
    rows = []
    for case_id, tier, score, error in spec:
        rows.append({"case_id": case_id, "metric": "Tier", "score": None, "threshold": 0, "error": None, "label": tier})
        rows.append({"case_id": case_id, "metric": "Faithfulness", "score": score, "threshold": 0.7, "error": error})
    return rows


def test_separation_passes_when_check_tier_holds_3_more_failures_than_its_share():
    # 10 cases, 4 check_sources; all 4 below threshold plus 0 elsewhere.
    spec = [(f"c{i}", "check_sources", 0.5, None) for i in range(4)]
    spec += [(f"s{i}", "strong", 0.9, None) for i in range(6)]
    result = separation(_rows(spec))
    assert result["n"] == 10 and result["n_check"] == 4
    assert result["below_total"] == 4 and result["below_check"] == 4
    assert result["expected_check"] == 1.6
    assert result["margin"] == 4 - 1.6
    assert result["passes"] is False  # 2.4 < 3


def test_separation_passes_at_margin():
    spec = [(f"c{i}", "check_sources", 0.5, None) for i in range(5)]
    spec += [(f"s{i}", "strong", 0.9, None) for i in range(5)]
    result = separation(_rows(spec))
    assert result["expected_check"] == 2.5
    assert result["margin"] == 2.5
    spec = [(f"c{i}", "check_sources", 0.5, None) for i in range(6)]
    spec += [(f"s{i}", "strong", 0.9, None) for i in range(6)]
    result = separation(_rows(spec))
    assert result["margin"] == 3.0 and result["passes"] is True


def test_separation_fails_below_margin():
    spec = [("c0", "check_sources", 0.5, None), ("c1", "check_sources", 0.9, None)]
    spec += [(f"s{i}", "strong", 0.5, None) for i in range(4)]
    result = separation(_rows(spec))
    assert result["passes"] is False
    assert result["margin"] < 0


def test_separation_excludes_judge_errors():
    spec = [("c0", "check_sources", None, "boom"), ("s0", "strong", 0.9, None), ("s1", "strong", 0.5, None)]
    result = separation(_rows(spec))
    assert result["n"] == 2
    assert result["n_check"] == 0


def test_separation_handles_no_check_tier_cases():
    spec = [(f"s{i}", "strong", 0.5, None) for i in range(3)]
    result = separation(_rows(spec))
    assert result["n_check"] == 0
    assert result["margin"] == 0
    assert result["passes"] is False


def test_importing_tiers_does_not_pull_in_deepeval():
    import subprocess
    import sys

    code = "import sys, eval.tiers; sys.exit('deepeval' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_raw_tier_uses_three_tiers_even_when_the_app_ships_two(monkeypatch):
    from eval.tiers import raw_tier
    from pipeline import confidence

    monkeypatch.setattr(confidence, "THREE_TIERS_ENABLED", False)
    cite = lambda d: {"source_doc": d, "effective_date": "", "program": "", "chunk_text": "", "heading_path": ""}  # noqa: E731
    strong = {"grounded": True, "kept_scores": [0.9, 0.5], "citations": [cite("a.pdf")]}
    flat = {"grounded": True, "kept_scores": [0.9, 0.89], "citations": [cite("a.pdf"), cite("b.pdf")]}

    assert raw_tier(strong) == "strong"
    assert raw_tier(flat) == "check_sources"
    assert raw_tier({"grounded": False}) == "not_covered"
    # What the app shows is unchanged.
    assert confidence.assess(flat)["tier"] == "verified"
    assert confidence.THREE_TIERS_ENABLED is False
