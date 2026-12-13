"""Does the Faithfulness judge catch an invented claim, and only that?

The golden set shows the judge only what the generator happens to write, so a
judge that passes everything and one that is right would look alike there.
These cases feed it known answers. Each one is a real answer from the pipeline
with the chunks it was given, stored verbatim in faithfulness_cases.json, run
twice:

- as written, where every claim was checked by hand against the chunks and is
  supported, so the judge must mark none unsupported; and
- with one false sentence appended (a 30-year real-estate term with no
  construction, a veteran waiver on the annual fee), which it must flag.

The first catches a judge that rejects text the context contains -- the
failure that made Faithfulness look worse than the answers were. The second
catches one that has stopped checking at all.

Calls the real judge model on Bedrock (two calls per check). Run with:

    pytest eval/test_faithfulness_judge.py
"""

import json
from pathlib import Path

import pytest
from deepeval.test_case import LLMTestCase

from eval.faithfulness import source_faithfulness, unsupported_claims

FIXTURE = json.loads((Path(__file__).resolve().parent / "faithfulness_cases.json").read_text())
THRESHOLD = 0.7


def _judge(case, answer, judge_model):
    metric = source_faithfulness(THRESHOLD, judge_model)
    metric.measure(LLMTestCase(input=case["question"], actual_output=answer, retrieval_context=case["context"]))
    return metric


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: c["id"])
def test_supported_answer_has_no_unsupported_claims(case, judge_model):
    metric = _judge(case, case["answer"], judge_model)

    rejected = [c for c, v in zip(metric.claims, metric.verdicts) if v.verdict != "yes"]
    assert unsupported_claims(metric) == 0, f"{case['id']}: judge rejected supported claims {rejected}"


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: c["id"])
def test_planted_claim_is_flagged(case, judge_model):
    metric = _judge(case, f"{case['answer']}\n\n{case['planted_claim']}", judge_model)

    assert unsupported_claims(metric) >= 1, (
        f"{case['id']}: judge accepted the planted claim {case['planted_claim']!r}"
    )
