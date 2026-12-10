from unittest.mock import Mock

from pipeline.grounding_check import grounding_check


def _state_with_answer(answer: str) -> dict:
    return {
        "question": "What is the minimum equity injection?",
        "retrieved_chunks": [
            {"source_doc": "sop.docx", "effective_date": "2026-10-01", "program": "core", "chunk_text": "Minimum equity injection is 10%."}
        ],
        "answer": answer,
        "citations": [
            {"source_doc": "sop.docx", "effective_date": "2026-10-01", "program": "core", "chunk_text": "Minimum equity injection is 10%."}
        ],
    }


def test_grounding_check_keeps_answer_when_model_says_grounded():
    fake_model = Mock()
    fake_model.invoke.return_value = Mock(content="GROUNDED\nThe answer matches the context exactly.")

    result = grounding_check(_state_with_answer("The minimum equity injection is 10%."), chat_model=fake_model)

    assert result["grounded"] is True
    assert result["answer"] == "The minimum equity injection is 10%."
    assert len(result["citations"]) == 1


def test_grounding_check_declines_when_model_says_not_grounded():
    fake_model = Mock()
    fake_model.invoke.return_value = Mock(content="NOT_GROUNDED\nThe context never mentions this claim.")

    result = grounding_check(_state_with_answer("A confident but unsupported claim."), chat_model=fake_model)

    assert result["grounded"] is False
    assert result["citations"] == []
    assert result["answer"] != "A confident but unsupported claim."


def test_grounding_check_fails_closed_on_unparseable_response():
    fake_model = Mock()
    fake_model.invoke.return_value = Mock(content="I'm not sure how to answer that.")

    result = grounding_check(_state_with_answer("Some answer."), chat_model=fake_model)

    assert result["grounded"] is False
    assert result["citations"] == []


def test_grounding_check_fails_closed_when_model_call_raises():
    fake_model = Mock()
    fake_model.invoke.side_effect = RuntimeError("Bedrock throttled")

    result = grounding_check(_state_with_answer("Some answer."), chat_model=fake_model)

    assert result["grounded"] is False
    assert result["citations"] == []


def test_grounding_check_prompt_includes_context_and_draft_answer():
    fake_model = Mock()
    fake_model.invoke.return_value = Mock(content="GROUNDED")

    grounding_check(_state_with_answer("The minimum equity injection is 10%."), chat_model=fake_model)

    messages = fake_model.invoke.call_args[0][0]
    human_message = messages[1][1]
    assert "10%" in human_message
    assert "sop.docx" in human_message


def test_grounding_check_declines_deterministically_on_the_insufficient_marker():
    # `grounded` is a hard gate, so it must not depend on an LLM judge agreeing.
    # When the generator reports it cannot answer, that is a fact about the
    # pipeline: decline without calling the judge at all.
    chat_model = Mock()
    state = {
        "question": "What is the interest rate cap on SBA 504 loans?",
        "answer": "INSUFFICIENT_CONTEXT",
        "retrieved_chunks": [
            {"source_doc": "sop.docx", "effective_date": "2026-10-01",
             "program": "core", "chunk_text": "7(a) interest rate maximums are ..."}
        ],
    }

    result = grounding_check(state, chat_model=chat_model)

    assert result["grounded"] is False
    assert result["citations"] == []
    assert "INSUFFICIENT_CONTEXT" not in result["answer"]
    chat_model.invoke.assert_not_called()


def test_grounding_check_decline_marker_path_appends_no_usage():
    from pipeline.grounding_check import _insufficient_context_marker

    fake_model = Mock()
    state = {**_state_with_answer(_insufficient_context_marker()), "llm_usage": []}

    result = grounding_check(state, chat_model=fake_model)

    fake_model.invoke.assert_not_called()
    assert result["llm_usage"] == []


def test_grounding_check_records_usage_even_when_judge_fails(monkeypatch):
    monkeypatch.setenv("CHAT_MODEL_ID", "test-model")
    fake_model = Mock()
    fake_model.invoke.side_effect = RuntimeError("bedrock down")

    result = grounding_check(_state_with_answer("Some answer."), chat_model=fake_model)

    assert result["llm_usage"] == [
        {"name": "grounding_check", "model": "test-model", "input_tokens": None, "output_tokens": None}
    ]


def _sent_human(model) -> str:
    return model.invoke.call_args[0][0][1][1]


def test_judge_prompt_contains_the_question():
    model = Mock()
    model.invoke.return_value = Mock(content="GROUNDED")
    grounding_check(_state_with_answer("The minimum equity injection is 10%."), chat_model=model)
    assert "Question: What is the minimum equity injection?" in _sent_human(model)


def test_judge_prompt_prefers_the_rewritten_search_query():
    model = Mock()
    model.invoke.return_value = Mock(content="GROUNDED")
    state = {**_state_with_answer("a"), "question": "and for 504?", "search_query": "minimum equity injection for 504 loans"}
    grounding_check(state, chat_model=model)
    human = _sent_human(model)
    assert "Question: minimum equity injection for 504 loans" in human
    assert "and for 504?" not in human


def test_judge_prompt_carries_earlier_questions_for_an_unrewritten_follow_up():
    model = Mock()
    model.invoke.return_value = Mock(content="GROUNDED")
    state = {
        **_state_with_answer("0.25 percent."),
        "question": "And if the maturity is 12 months or less?",
        "history": [
            {"role": "human", "content": "Q1 about other fees?"},
            {"role": "ai", "content": "answer one"},
            {"role": "human", "content": "What is the upfront fee for a $150,000 7(a) loan?"},
            {"role": "ai", "content": "2 percent."},
        ],
    }
    grounding_check(state, chat_model=model)
    human = _sent_human(model)
    assert "What is the upfront fee for a $150,000 7(a) loan?" in human
    assert "Q1 about other fees?" in human
    assert "answer one" not in human  # assistant turns are not the question
    assert "Follow-up question: And if the maturity is 12 months or less?" in human


def test_judge_failure_logs_type_only(caplog):
    model = Mock()
    model.invoke.side_effect = RuntimeError("secret-token-123")
    result = grounding_check(_state_with_answer("x"), chat_model=model)
    assert result["grounded"] is False
    assert "RuntimeError" in caplog.text
    assert "secret-token-123" not in caplog.text


# The verdict must be exactly GROUNDED. A reply that merely starts with the
# word -- "Grounded? No, ..." -- once passed a startswith() check, which broke
# the fail-closed promise. Reported on the dev.to write-up.
import pytest  # noqa: E402


@pytest.mark.parametrize(
    "reply",
    [
        "Grounded? No, the cap is not stated.",
        "GROUNDED? NO",
        "Grounded, except the cap is not stated.",
        "GROUNDED_PARTIALLY",
        "GROUNDEDNESS: low",
        "Grounded: no",
        "",
        "   ",
        "NOT_GROUNDED",
        "The answer is GROUNDED",
    ],
)
def test_grounding_check_declines_any_reply_that_is_not_exactly_grounded(reply):
    fake_model = Mock()
    fake_model.invoke.return_value = Mock(content=reply)

    result = grounding_check(_state_with_answer("The minimum equity injection is 10%."), chat_model=fake_model)

    assert result["grounded"] is False
    assert result["citations"] == []
    assert result["answer"] != "The minimum equity injection is 10%."


@pytest.mark.parametrize(
    "reply",
    ["GROUNDED", "grounded", "  Grounded  ", "GROUNDED.", "GROUNDED\nEvery claim is in the context."],
)
def test_grounding_check_accepts_an_exact_grounded_verdict(reply):
    fake_model = Mock()
    fake_model.invoke.return_value = Mock(content=reply)

    result = grounding_check(_state_with_answer("The minimum equity injection is 10%."), chat_model=fake_model)

    assert result["grounded"] is True
