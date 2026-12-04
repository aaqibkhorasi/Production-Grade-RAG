import pytest

from pipeline import confidence
from pipeline.confidence import assess


@pytest.fixture(autouse=True)
def _three_tiers(monkeypatch):
    # The shipped default is two tiers (see docs/evaluation.md); these tests
    # cover the three-tier logic, which stays in the code behind the flag.
    monkeypatch.setattr(confidence, "THREE_TIERS_ENABLED", True)


def _cite(doc):
    return {"source_doc": doc, "effective_date": "", "program": "", "chunk_text": "", "heading_path": ""}


def _state(scores, docs=("sop_50_10_8_1.docx",), grounded=True):
    return {
        "grounded": grounded,
        "kept_scores": scores,
        "citations": [_cite(d) for d in docs],
    }


def test_not_grounded_is_not_covered():
    r = assess({"grounded": False})
    assert r["tier"] == "not_covered"
    assert r["label"] == "Not covered"
    assert r["reasons"] == ["No passage in these documents answered the question"]


def test_single_kept_chunk_is_strong():
    r = assess(_state([0.9]))
    assert r["tier"] == "strong"
    assert r["label"] == "Verified · Strong match"


def test_clear_drop_after_top_is_strong():
    assert assess(_state([0.90, 0.80], docs=("a.docx", "a.docx")))["tier"] == "strong"


def test_flat_curve_is_check_sources():
    r = assess(_state([0.90, 0.88], docs=("a.docx", "a.docx")))
    assert r["tier"] == "check_sources"
    assert r["label"] == "Verified · Check sources"
    assert r["reasons"][-1] == "Several passages matched about equally — check the sources"


def test_two_documents_is_check_sources():
    r = assess(_state([0.9, 0.5], docs=("a.docx", "b.pdf")))
    assert r["tier"] == "check_sources"
    assert "Drawn from 2 documents" in r["reasons"]


def test_grounded_with_no_kept_scores_is_check_sources():
    assert assess(_state([]))["tier"] == "check_sources"


def test_two_tier_mode_collapses_to_verified(monkeypatch):
    monkeypatch.setattr(confidence, "THREE_TIERS_ENABLED", False)
    for scores in ([0.9], [0.9, 0.89]):
        r = assess(_state(scores))
        assert r["tier"] == "verified"
        assert r["label"] == "Verified"


def test_reasons_use_document_title():
    r = assess(_state([0.9]))
    assert r["reasons"] == [
        "Checked against 1 source passage",
        "All from SBA SOP 50 10 8.1",
        "One passage clearly matched best",
    ]


def test_reasons_fall_back_to_raw_source_doc_and_pluralize():
    r = assess(_state([0.9, 0.5], docs=("unknown.pdf", "unknown.pdf")))
    assert r["reasons"][0] == "Checked against 2 source passages"
    assert r["reasons"][1] == "All from unknown.pdf"


def test_two_tier_mode_omits_flatness_reasons(monkeypatch):
    monkeypatch.setattr(confidence, "THREE_TIERS_ENABLED", False)
    for scores in ([0.9], [0.9, 0.89]):
        reasons = assess(_state(scores))["reasons"]
        assert reasons == ["Checked against 1 source passage", "All from SBA SOP 50 10 8.1"]


def test_three_tiers_argument_overrides_the_flag_for_one_call(monkeypatch):
    monkeypatch.setattr(confidence, "THREE_TIERS_ENABLED", False)
    state = _state([0.9, 0.5])
    assert assess(state)["tier"] == "verified"
    assert assess(state, three_tiers=True)["tier"] == "strong"
    monkeypatch.setattr(confidence, "THREE_TIERS_ENABLED", True)
    assert assess(state, three_tiers=False)["tier"] == "verified"
