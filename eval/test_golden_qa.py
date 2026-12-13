"""Offline quality evaluation against the golden Q&A set.

Runs every golden question through the real query graph in-process (no HTTP
call -- this is testing pipeline quality, not the API's serialization layer).

Hard gates (fail CI): "answerable" cases must be grounded and must cite the
expected source document -- both come straight from our own deterministic
pipeline state, not an LLM judge, so they're reliable enough to block on.
"should_decline" cases must have grounded=False.

Tracked signals (recorded, never fail CI): Faithfulness, ContextualPrecision
and ContextualRelevancy, scored by a DeepEval/Bedrock judge. Each metric is
measured directly rather than through assert_test, so a score is a value this
suite owns and reports (see conftest.py) instead of warning text buried in the
log. Nothing about them can fail the run, which also removes the need for
DeepEval's `flaky` handling -- that only downgrades assert_test's own
AssertionError and never covered a crash inside metric computation.

All three were tried as hard gates first and dropped to non-blocking after
live investigation showed their failures traced to judge limitations, not
pipeline defects, on this corpus:
- Faithfulness: manually reproducing generate()+grounding_check() 4x on a
  failing case gave the identical, correct answer and GROUNDED=True every
  time -- the pipeline is deterministic and correct. DeepEval's own
  truths-decomposition step, inspected via verbose_mode, silently dropped an
  exception clause that was verbatim present in the context, then flagged an
  accurate claim as unsupported. That extraction is itself LLM-sampled and
  swings between runs on long, multi-chunk contexts.
- ContextualPrecision / ContextualRelevancy: Bedrock's Cohere reranker
  returns near-uniform scores (within ~0.04) across chunks from different
  sections of the same source document on this corpus, including sections
  that don't address the specific question. Provision-aware chunking cleared
  ContextualPrecision entirely but left ContextualRelevancy flat, since that
  measures the proportion of retrieved context that is relevant and retrieval
  still returns a fixed TOP_K however many chunks help. Separately, Haiku as
  judge occasionally returned
  malformed structured output for these metrics' verdict schemas
  (DeepEvalError: invalid JSON; a Pydantic literal_error on a "partial"
  verdict outside the yes/no enum) -- a judge-model reliability limit, not a
  pipeline defect.

DeepEval's NonAdviceMetric was tried and dropped entirely (not made flaky):
it flagged accurate restatements of SOP/CFR policy -- e.g. "the Lender may
reduce the equity injection if it determines the Borrower has sufficient
liquidity" -- as financial/legal advice violations, scoring 0.0. It's tuned
for chatbots giving personalized advice, not for explaining what a
regulation permits; not salvageable by threshold tuning for this domain.

This suite calls real Bedrock models (generation + judge) and is not part of
the default `pytest` run (see pyproject.toml's testpaths). Run explicitly:

    pytest eval/
"""

import json
import os
import time
from pathlib import Path

import pytest
from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import AmazonBedrockModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

from eval.tiers import raw_tier
from pipeline.observability import eval_run_name, record_eval_case, record_query, start_trace, sync_dataset
from pipeline.runner import QueryRun, execute, new_trace_id

GOLDEN_SET_PATH = Path(__file__).resolve().parent / "golden_qa.json"
QUALITY_THRESHOLD = 0.7
METRIC_SCORE_NAMES = {
    "Faithfulness": "faithfulness",
    "Contextual Precision": "contextual_precision",
    "Contextual Relevancy": "contextual_relevancy",
    "Contextual Recall": "contextual_recall",
    "Correctness": "correctness",
}

# Correctness compares the answer with the case's reference_answer. Faithfulness
# only asks whether the answer is supported by what was retrieved, so a wrong
# page copied faithfully scores well there; this asks whether it is right.
# Written as fixed steps rather than a free-form criterion so the judge applies
# the same test to every case.
CORRECTNESS_STEPS = [
    "Compare the facts in 'actual output' with the facts in 'expected output'.",
    "Heavily penalize any figure, percentage, dollar amount, time period or condition in 'actual output' that contradicts 'expected output'.",
    "Penalize omitting a figure, percentage, threshold, exception or condition that 'expected output' states.",
    "Extra detail is acceptable if it does not contradict 'expected output'.",
    "Judge meaning, not wording or order.",
]

GOLDEN_SET = json.loads(GOLDEN_SET_PATH.read_text())
ANSWERABLE_CASES = [c for c in GOLDEN_SET if c["category"] == "answerable"]
DECLINE_CASES = [c for c in GOLDEN_SET if c["category"] == "should_decline"]


# The judge's verdicts come back as structured JSON, and Haiku intermittently
# breaks the schema on the Contextual Precision prompt -- malformed JSON, or a
# "partial" verdict where the enum allows only yes/no. It is sampled output, so
# a second attempt usually succeeds. Set EVAL_JUDGE_MODEL_ID to a stronger model
# to trade eval cost for fewer retries.
JUDGE_ATTEMPTS = 2


@pytest.fixture(scope="module")
def judge_model():
    return AmazonBedrockModel(
        model=(
            os.getenv("EVAL_JUDGE_MODEL_ID")
            or os.getenv("CHAT_MODEL_ID")
            or "us.anthropic.claude-haiku-4-5-20251001-v1:0"
        ),
        region=os.getenv("AWS_REGION") or "us-east-1",
        # DeepEval sends inferenceConfig={**generation_kwargs} and defaults that
        # to {}, so with nothing passed Bedrock applies the model's own default
        # temperature of 1.0 and every verdict is a fresh sample. The pipeline
        # being measured runs at temperature 0; the judge measuring it should
        # too, or its sampling noise is attributed to the code under test.
        generation_kwargs={"temperature": 0},
    )


def _measure(metric, test_case) -> tuple[float | None, str | None, str | None]:
    """Score one metric, retrying a judge that returned unusable output.
    Returns (score, error, the judge's reason for its score)."""
    failure = None
    for _ in range(JUDGE_ATTEMPTS):
        try:
            metric.measure(test_case)
            return metric.score, None, getattr(metric, "reason", None)
        except Exception as exc:
            failure = exc
    return None, repr(failure), None


def _metric_label(metric) -> str:
    # GEval reports "Correctness [GEval]"; every other metric its plain name.
    return metric.name if isinstance(metric, GEval) else metric.__name__


def _tracked_metrics(judge_model):
    return [
        FaithfulnessMetric(threshold=QUALITY_THRESHOLD, model=judge_model, penalize_ambiguous_claims=True),
        ContextualPrecisionMetric(threshold=QUALITY_THRESHOLD, model=judge_model),
        ContextualRelevancyMetric(threshold=QUALITY_THRESHOLD, model=judge_model),
        ContextualRecallMetric(threshold=QUALITY_THRESHOLD, model=judge_model),
        GEval(
            name="Correctness",
            evaluation_steps=CORRECTNESS_STEPS,
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            threshold=QUALITY_THRESHOLD,
            model=judge_model,
        ),
    ]


@pytest.fixture(scope="session")
def run_name() -> str:
    return eval_run_name()


@pytest.fixture(scope="session", autouse=True)
def golden_dataset():
    """Upsert the golden set into Langfuse once per session (no-op without keys)."""
    sync_dataset(GOLDEN_SET)


def _run_traced(question: str, history: list[dict] | None = None) -> tuple[QueryRun, str, float]:
    """Run one question through the traced pipeline; returns (run, trace_id,
    pipeline milliseconds). The time covers the graph only, not trace export."""
    run = QueryRun(trace_id=new_trace_id(), question=question, history=history or [])
    handle = start_trace(run.trace_id)
    start = time.perf_counter()
    for _node in execute(run, handle):
        pass
    elapsed_ms = (time.perf_counter() - start) * 1000
    # Masking can be slow; the eval has no response to hurry, so do it inline.
    record_query(run, handle)
    return run, run.trace_id, elapsed_ms


def _answerable_param(case):
    """A case with a `known_failure` reason runs as a non-strict xfail: it is
    still executed and recorded, but a failure does not break the build."""
    reason = case.get("known_failure")
    if reason:
        return pytest.param(case, id=case["id"], marks=pytest.mark.xfail(reason=reason, strict=False))
    return pytest.param(case, id=case["id"])


@pytest.mark.parametrize("case", [_answerable_param(c) for c in ANSWERABLE_CASES])
def test_answerable_case_is_grounded_and_cites_expected_source(case, judge_model, metric_recorder, run_name):
    run, trace_id, elapsed_ms = _run_traced(case["question"], case.get("history", []))
    metric_recorder.record(case["id"], "Latency", elapsed_ms, 0)
    result = run.state
    citations = result.get("citations", [])
    cited_source_docs = [c["source_doc"] for c in citations]
    contexts = [c["chunk_text"] for c in citations]
    scores: dict[str, float | None] = {
        "grounded": 1.0 if result.get("grounded") else 0.0,
        "cited_expected_source": 1.0 if case["expected_source_doc"] in cited_source_docs else 0.0,
    }
    # Scores are recorded in a finally, so a hard-gate failure still reaches
    # Langfuse and a Langfuse problem (helpers never raise) cannot change the
    # outcome of the assertions.
    try:
        assert result["grounded"], f"{case['id']}: expected a grounded answer"
        assert case["expected_source_doc"] in cited_source_docs, (
            f"{case['id']}: expected a citation from {case['expected_source_doc']}, got {cited_source_docs}"
        )

        # The raw three-tier split, so the report's separation line stays
        # meaningful while the app ships two tiers.
        metric_recorder.record(case["id"], "Tier", None, 0, label=raw_tier(result))

        test_case = LLMTestCase(
            input=case["question"],
            actual_output=result["answer"],
            expected_output=case["reference_answer"],
            retrieval_context=contexts or [""],
        )
        for metric in _tracked_metrics(judge_model):
            # A judge that fails every attempt is recorded and skipped, exactly as a
            # low score would be. These are tracked signals; nothing here fails the
            # run, and a judge-tooling crash must not either.
            score, error, reason = _measure(metric, test_case)
            label = _metric_label(metric)
            metric_recorder.record(case["id"], label, score, QUALITY_THRESHOLD, error=error, reason=reason)
            scores[METRIC_SCORE_NAMES[label]] = score
    finally:
        record_eval_case(case["id"], trace_id, run_name, scores)


@pytest.mark.parametrize("case", DECLINE_CASES, ids=[c["id"] for c in DECLINE_CASES])
def test_should_decline_case_is_not_grounded(case, metric_recorder, run_name):
    run, trace_id, elapsed_ms = _run_traced(case["question"], case.get("history", []))
    metric_recorder.record(case["id"], "Latency", elapsed_ms, 0)
    grounded = run.state.get("grounded")
    try:
        assert grounded is False, f"{case['id']}: expected a decline, but grounded={grounded}"
    finally:
        record_eval_case(case["id"], trace_id, run_name, {"grounded": 1.0 if grounded else 0.0})
