import json
from pathlib import Path

GOLDEN = json.loads((Path(__file__).resolve().parent.parent / "eval" / "golden_qa.json").read_text())


def test_every_case_has_required_fields_and_unique_id():
    for case in GOLDEN:
        assert {"id", "category", "question"} <= case.keys()
    ids = [c["id"] for c in GOLDEN]
    assert len(ids) == len(set(ids))


def test_history_is_well_formed_and_present_on_follow_up_cases():
    with_history = [c for c in GOLDEN if "history" in c]
    assert len(with_history) >= 3
    for case in with_history:
        assert case["history"], case["id"]
        for turn in case["history"]:
            assert turn["role"] in {"human", "ai"}
            assert isinstance(turn["content"], str) and turn["content"].strip()


def test_known_failure_is_a_reason_on_an_answerable_case():
    flagged = [c for c in GOLDEN if "known_failure" in c]
    assert flagged
    for case in flagged:
        assert isinstance(case["known_failure"], str) and case["known_failure"].strip(), case["id"]
        assert case["category"] == "answerable", case["id"]
