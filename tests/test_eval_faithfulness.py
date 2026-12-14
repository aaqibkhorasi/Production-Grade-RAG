import asyncio
from types import SimpleNamespace

from deepeval.models import DeepEvalBaseLLM

from eval.faithfulness import source_faithfulness, unsupported_claims


class _NoCallJudge(DeepEvalBaseLLM):
    """A judge that must never be called: the truths step is not a model call."""

    def __init__(self):
        super().__init__(model="no-call")

    def load_model(self):
        return None

    def generate(self, *args, **kwargs):
        raise AssertionError("the judge was called")

    async def a_generate(self, *args, **kwargs):
        raise AssertionError("the judge was called")

    def get_model_name(self):
        return "no-call"


def test_claims_are_checked_against_the_retrieved_text_itself():
    # DeepEval would otherwise have the judge summarise the context into
    # "truths" first, and a claim whose sentence the summary dropped is then
    # reported as missing from a context that contains it verbatim.
    metric = source_faithfulness(0.7, model=_NoCallJudge())
    chunks = ["Fee notice chunk with the 0.25% rule.", "SOP chunk on equity injection."]

    assert metric._generate_truths(chunks, False) == chunks
    assert asyncio.run(metric._a_generate_truths(chunks, False)) == chunks


def test_only_yes_counts_as_supported():
    metric = SimpleNamespace(verdicts=[
        SimpleNamespace(verdict="yes"),
        SimpleNamespace(verdict="no"),
        SimpleNamespace(verdict="borderline"),
    ])

    assert unsupported_claims(metric) == 2


def test_no_verdicts_means_no_unsupported_claims():
    assert unsupported_claims(SimpleNamespace(verdicts=None)) == 0


def test_deepeval_still_judges_claims_against_the_truths_we_replace():
    # The fix replaces two private methods. If a DeepEval release renamed them
    # or stopped judging against self.truths, the patch would silently do
    # nothing and Faithfulness would go back to grading a summary.
    import inspect

    from deepeval.metrics import FaithfulnessMetric

    source = inspect.getsource(FaithfulnessMetric)
    assert "self._generate_truths(" in source
    assert "self._a_generate_truths(" in source
    assert '"\\n\\n".join(self.truths)' in source
