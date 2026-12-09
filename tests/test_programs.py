from unittest.mock import Mock, patch

import pytest

from pipeline.programs import is_other_program, programs_in
from pipeline.retrieve import retrieve

WCP_FEES = "Upfront Fee for 7(a) WCP Loans:"
SHORT_TERM = "For loans with a maturity of 12 months or less (Short-term loans):"


@pytest.mark.parametrize(
    "text, expected",
    [
        (WCP_FEES, {"WCP"}),
        ("7(a) Working Capital Pilot (WCP) loans", {"WCP"}),
        ("Export Working Capital Program (EWCP) > Eligibility for EWCP", {"EWCP"}),
        ("For WCP loans, and EWCP loans:", {"WCP", "EWCP"}),
        ("Chapter 2: 7(a) Small & SBA Express", {"7(a) Small", "SBA Express"}),
        ("Chapter 5: 7(a) Export Trade Finance > Export Express", {"Export Express"}),
        ("Chapter 3: 7(a) Manufacturers’ Access To Revolving Credit (MARC)", {"MARC"}),
        ("Chapter 4: 7(a) CAPLines > Working Capital CAPLines", {"CAPLines"}),
        ("International Trade (IT) > Eligibility for International Trade Loans", {"International Trade"}),
        (SHORT_TERM, set()),
        ("SBA 7(a) and 504 Business Loan Requirements > Section A. Core Requirements", set()),
        # Ordinary words that only look like program names.
        ("Can it loans be refinanced? Marc asked about the fee.", set()),
    ],
)
def test_programs_in(text, expected):
    assert programs_in(text) == expected


def test_a_heading_naming_no_program_is_never_other():
    assert not is_other_program(SHORT_TERM, frozenset())
    assert not is_other_program(SHORT_TERM, frozenset({"WCP"}))


def test_a_heading_about_an_unasked_program_is_other():
    assert is_other_program(WCP_FEES, frozenset())
    assert is_other_program(WCP_FEES, frozenset({"EWCP"}))
    assert not is_other_program(WCP_FEES, frozenset({"WCP"}))
    # Any overlap keeps a heading that names several programs.
    assert not is_other_program("Chapter 2: 7(a) Small & SBA Express", frozenset({"7(a) Small"}))


def _run(headings, scores, question, history=None):
    collection = Mock()
    ids = [f"c{i}" for i in range(len(headings))]
    collection.query.return_value = {"ids": [ids]}
    collection.get.return_value = {
        "ids": ids,
        "documents": [f"text {i}" for i in range(len(headings))],
        "metadatas": [
            {"source_doc": "notice.pdf", "effective_date": "2025-08-28", "program": "7(a)", "heading_path": h}
            for h in headings
        ],
    }

    def fake_rerank(_question, candidates, top_k, client=None):
        by_id = {c["chunk_id"]: c for c in candidates}
        return [{**by_id[i], "score": s} for i, s in zip(ids, scores)][:top_k]

    embedder = Mock()
    embedder.embed_query.return_value = [0.1]
    with (
        patch("pipeline.retrieve.get_embedding_model", return_value=embedder),
        patch("pipeline.retrieve.rank_by_bm25", return_value=[]),
        patch("pipeline.retrieve.rerank", side_effect=fake_rerank),
    ):
        return retrieve({"question": question, "history": history or []}, collection=collection)


def _headings(result):
    return [c["heading_path"] for c in result["retrieved_chunks"]]


def test_a_standard_7a_question_drops_the_wcp_section_the_reranker_put_first():
    # notice-05 as measured: WCP fees 0.934, the standard short-term fee 0.911.
    result = _run([WCP_FEES, SHORT_TERM], [0.934, 0.911], "What is the upfront fee for a short-term 7(a) loan?")

    assert _headings(result) == [SHORT_TERM]
    assert result["top_rerank_score"] == 0.911


def test_a_question_naming_wcp_keeps_the_wcp_section():
    result = _run([WCP_FEES, SHORT_TERM], [0.934, 0.911], "What is the upfront fee for a 7(a) WCP loan?")

    assert _headings(result)[0] == WCP_FEES


def test_a_follow_up_keeps_the_program_named_in_an_earlier_turn():
    history = [
        {"role": "human", "content": "What is the upfront fee on a WCP loan of 18 months?"},
        {"role": "ai", "content": "0.525% of the guaranteed portion."},
    ]
    result = _run([WCP_FEES, SHORT_TERM], [0.934, 0.911], "And for 12 months or less?", history)

    assert _headings(result)[0] == WCP_FEES


def test_the_full_ranking_stands_when_nothing_on_program_clears_the_gate():
    # A question can be about a program without naming it; dropping everything
    # would turn an answerable question into a decline.
    result = _run([WCP_FEES, SHORT_TERM], [0.70, 0.05], "What fee applies to the pilot loans?")

    assert _headings(result) == [WCP_FEES]
    assert result["top_rerank_score"] == 0.70


def test_dropping_other_programs_still_fills_up_to_top_k():
    other = [f"Chapter 4: 7(a) CAPLines > CAPLines Section {i}" for i in range(5)]
    on_program = [f"Fees section {i}" for i in range(5)]
    scores = [0.95] * 5 + [0.94, 0.94, 0.93, 0.93, 0.92]

    result = _run(other + on_program, scores, "What fees apply to a 7(a) loan?")

    assert _headings(result) == on_program


def test_only_the_chunks_own_heading_counts_not_the_chapter_above_it():
    # The CAPLines chapter restates general underwriting rules under a plain
    # "Underwriting" heading; that copy still answers a general question.
    chapter_copy = "Section B > Chapter 4: 7(a) CAPLines > Credit Standards for all CAPLines > Underwriting"
    assert not is_other_program(chapter_copy, frozenset())
    assert is_other_program("Chapter 2 > Underwriting > Underwriting SBA Express Loans", frozenset())
