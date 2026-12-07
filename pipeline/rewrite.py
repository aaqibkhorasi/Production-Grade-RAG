import logging

import yaml

from config.settings import get_chat_model
from pipeline.generate import _PROMPTS_PATH, with_llm_usage
from pipeline.state import QueryState

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 500
MAX_HISTORY_TURNS = 4


def _load_prompt() -> dict:
    return yaml.safe_load(_PROMPTS_PATH.read_text())["rewrite_query"]


def _format_history(history: list[dict]) -> str:
    labels = {"human": "User", "ai": "Assistant"}
    return "\n".join(f"{labels.get(t.get('role'), 'User')}: {t.get('content', '')}" for t in history)


def _clean(text) -> str:
    if not isinstance(text, str):
        return ""
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return line.strip("\"'`“”‘’ ").strip()[:MAX_QUERY_CHARS].strip()


def rewrite_query(state: QueryState, chat_model=None) -> QueryState:
    """Restate the question as a standalone search query. Any failure leaves
    `search_query` unset so retrieval falls back to the question."""
    question = state["question"]
    history = (state.get("history") or [])[-MAX_HISTORY_TURNS:]
    attempts = state.get("rewrite_attempts", 0) + 1
    prompt = _load_prompt()
    human = prompt["human_template"].format(question=question, history=_format_history(history))
    messages = [("system", prompt["system"]), ("human", human)]

    try:
        model = chat_model if chat_model is not None else get_chat_model()
        response = model.invoke(messages)
    except Exception as exc:
        # Type only: provider errors can echo the request text.
        logger.error("rewrite_query: model call failed (%s); searching with the original question", type(exc).__name__)
        return {
            **state,
            "rewrite_attempts": attempts,
            "rewrite_failed": True,
            "llm_usage": with_llm_usage(state, "rewrite_query"),
        }

    query = _clean(response.content)
    logger.info(
        "rewrite_query: question_chars=%d query_chars=%d changed=%s",
        len(question),
        len(query),
        bool(query) and query != question,
    )
    new_state = {**state, "rewrite_attempts": attempts, "llm_usage": with_llm_usage(state, "rewrite_query", response)}
    if query:
        new_state["search_query"] = query
    else:
        new_state.pop("search_query", None)
        new_state["rewrite_failed"] = True
    return new_state
