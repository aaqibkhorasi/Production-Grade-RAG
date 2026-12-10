import logging
from pathlib import Path

import yaml

from config.settings import get_chat_model
from pipeline.generate import _format_context, with_llm_usage
from pipeline.state import QueryState

_PROMPTS_PATH = Path(__file__).resolve().parent.parent / "config" / "prompts.yaml"

logger = logging.getLogger(__name__)


def _load_prompt() -> dict:
    return yaml.safe_load(_PROMPTS_PATH.read_text())["grounding_check"]


def _decline_message() -> str:
    return yaml.safe_load(_PROMPTS_PATH.read_text())["decline_message"].strip()


def _insufficient_context_marker() -> str:
    return yaml.safe_load(_PROMPTS_PATH.read_text())["insufficient_context_marker"].strip()


def _question_block(state: QueryState) -> str:
    """What the judge checks the draft against. A rewritten query is already
    standalone. Otherwise a follow-up such as "and if the maturity is 12 months
    or less?" means nothing on its own, so the judge also gets the earlier user
    questions -- the same two turns retrieval folds in. Assistant turns are left
    out: they are claims, not the question."""
    search_query = state.get("search_query")
    if search_query:
        return f"Question: {search_query}"
    question = state.get("question", "")
    earlier = [turn["content"] for turn in state.get("history") or [] if turn.get("role") == "human"][-2:]
    if not earlier:
        return f"Question: {question}"
    lines = "\n".join(f"- {turn}" for turn in earlier)
    return f"Earlier questions in this conversation:\n{lines}\nFollow-up question: {question}"


def _is_grounded_verdict(content) -> bool:
    """True only when the reply's first line is exactly GROUNDED (any case,
    surrounding whitespace and one trailing period allowed). Anything else --
    "Grounded? No, ...", "GROUNDED_PARTIALLY", an empty reply -- is not a
    verdict the prompt allows, so it counts as not grounded."""
    if not isinstance(content, str):
        return False
    lines = content.strip().splitlines()
    if not lines:
        return False
    first = lines[0].strip().upper()
    return first.removesuffix(".") == "GROUNDED"


def grounding_check(state: QueryState, chat_model=None) -> QueryState:
    """Post-generation verification: does the draft answer's content actually
    follow from the retrieved chunks? Fail-closed -- any error, exception, or
    unparseable model response defaults to NOT grounded, never to grounded."""
    prompt = _load_prompt()
    chunks = state.get("retrieved_chunks", [])

    # Deterministic decline, checked before the judge runs.
    #
    # `grounded` is a hard gate, and an LLM judge is the wrong thing to hang one
    # on. Observed directly: asked for the 504 interest rate cap, the generator
    # said the documents do not specify one and described 504 debenture pricing
    # instead. The judge called that GROUNDED on one context and NOT_GROUNDED on
    # another, because most of the draft's sentences were individually supported
    # -- the question going unanswered is not a property of any single sentence.
    # Having the generator emit a marker instead makes the decline a fact about
    # the pipeline rather than a judgement, and skips a model call.
    if _insufficient_context_marker() in (state.get("answer") or ""):
        logger.info("grounding_check: generator reported insufficient context, declining")
        return {**state, "answer": _decline_message(), "citations": [], "grounded": False}
    context = _format_context(chunks)
    human = prompt["human_template"].format(
        question_block=_question_block(state), answer=state.get("answer", ""), context=context
    )
    model = chat_model if chat_model is not None else get_chat_model()

    grounded = False
    response = None
    try:
        response = model.invoke([("system", prompt["system"]), ("human", human)])
        grounded = _is_grounded_verdict(response.content)
    except Exception as exc:
        # Type only: provider errors can echo the request text.
        logger.error(
            "grounding_check: model call failed (%s), defaulting to not grounded (fail-closed)",
            type(exc).__name__,
        )

    # The judge was called (even if it failed), so record the call; counts are
    # None when the response carried no usage or never arrived.
    llm_usage = with_llm_usage(state, "grounding_check", response)

    if grounded:
        logger.info("grounding_check: answer is grounded")
        return {**state, "grounded": True, "citations": chunks, "llm_usage": llm_usage}

    logger.info("grounding_check: answer is NOT grounded, declining")
    return {**state, "answer": _decline_message(), "citations": [], "grounded": False, "llm_usage": llm_usage}
