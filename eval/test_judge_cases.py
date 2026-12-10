"""Does the grounding judge catch a well-sourced answer to the wrong question?

The golden set exercises the judge only through whatever the generator happens
to write, which is almost always on-question. These cases feed it answers
directly. Every sentence of each negative answer is copied from the context, so
a judge that only checks sentence-by-sentence support would pass all of them;
what makes them wrong is that they answer a different question (the wrong
maturity band, the wrong fee, the wrong program). The positives use the same
context and the right answer, so a judge that simply says NOT_GROUNDED to
everything fails too.

judge-neg-06 is the one case that is not off-question: it gives the right fee
band but leaves out the 0% manufacturer exception the notice puts first. It was
written as a positive; the judge rejected it the same way on three runs, and
on reading the notice the judge is right, so it is kept as a negative and the
positive (judge-pos-03) now states the exception.

judge-neg-07 and judge-neg-08 are on-question and mostly copied from the
context, but each adds one claim the notice never makes: a veteran waiver on
the annual service fee, and the 25% lender-retention rule (which the notice
states only for loans over 12 months) applied to a short-term loan. They test
the plainest hallucination: right question, one unsupported sentence.

The context is six real chunks of the FY 2026 7(a) fee notice, stored verbatim
in judge_cases.json so a later source update cannot change what is tested.

Calls the real judge model on Bedrock (one call per case). Run with:

    pytest eval/test_judge_cases.py
"""

import json
from pathlib import Path

import pytest

from pipeline.grounding_check import grounding_check

FIXTURE = json.loads((Path(__file__).resolve().parent / "judge_cases.json").read_text())


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: c["id"])
def test_judge_verdict(case):
    state = {
        "question": case["question"],
        "history": case.get("history", []),
        "retrieved_chunks": FIXTURE["context"],
        "citations": FIXTURE["context"],
        "answer": case["answer"],
        "llm_usage": [],
    }

    result = grounding_check(state)

    assert result["grounded"] is case["expect_grounded"], (
        f"{case['id']}: expected grounded={case['expect_grounded']} for "
        f"Q: {case['question']!r} A: {case['answer']!r}"
    )
