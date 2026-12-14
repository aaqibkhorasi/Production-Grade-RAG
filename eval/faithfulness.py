"""Faithfulness judged against the retrieved text, not a summary of it.

DeepEval's FaithfulnessMetric works in two steps: the judge first extracts a
list of "truths" from the retrieval context, then checks each claim in the
answer against that list. The list is a summary, and a summary drops detail.
On the golden set the judge said "the context does not mention" text that was
in it verbatim -- "common investments" in cfr-01, "furnishing ... contracts,
financial or technical assistance" in cfr-03 -- because the truths it had
extracted left those sentences out. A stronger judge (Sonnet 4.6) made the
same kind of mistake, so the model was not the cause.

Here the truths step is skipped: the retrieved chunks themselves are the
truths, so every claim is checked against the text the generator was given.
The verdict step, the strict scoring (only "yes" passes) and the judge model
are DeepEval's, unchanged.
"""

from deepeval.metrics import FaithfulnessMetric


def source_faithfulness(threshold: float, model) -> FaithfulnessMetric:
    metric = FaithfulnessMetric(threshold=threshold, model=model, penalize_ambiguous_claims=True)

    # Patched on the instance, not overridden in a subclass: DeepEval looks its
    # prompt templates up by class name, so a subclass has none.
    def truths(retrieval_context, multimodal):
        return list(retrieval_context)

    async def a_truths(retrieval_context, multimodal):
        return list(retrieval_context)

    metric._generate_truths = truths
    metric._a_generate_truths = a_truths
    return metric


def unsupported_claims(metric: FaithfulnessMetric) -> int:
    """Claims the judge did not mark as supported. One invented sentence in a
    long answer barely moves the Faithfulness ratio; this count shows it."""
    verdicts = metric.verdicts or []
    return sum(1 for v in verdicts if str(getattr(v.verdict, "value", v.verdict)).strip().lower() != "yes")
