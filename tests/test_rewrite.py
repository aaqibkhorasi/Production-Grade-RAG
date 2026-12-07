import logging
from unittest.mock import Mock

import pytest

from config.settings import rewrite_mode
from pipeline.rewrite import MAX_QUERY_CHARS, rewrite_query

QUESTION = "what is the fee for a short loan?"


def _model(content):
    model = Mock()
    model.invoke.return_value = Mock(content=content, usage_metadata={"input_tokens": 5, "output_tokens": 3})
    return model


def test_rewrite_sets_search_query():
    out = "SBA 7(a) upfront guaranty fee for loans with maturity of 12 months or less"
    result = rewrite_query({"question": QUESTION}, chat_model=_model(out))
    assert result["search_query"] == out
    assert result["rewrite_attempts"] == 1
    assert result["llm_usage"][-1]["name"] == "rewrite_query"
    assert result["llm_usage"][-1]["input_tokens"] == 5


def test_rewrite_takes_first_line_and_caps_length():
    long_line = "x" * 800
    result = rewrite_query({"question": QUESTION}, chat_model=_model(f'\n"{long_line}"\nsecond line'))
    assert "\n" not in result["search_query"]
    assert len(result["search_query"]) <= MAX_QUERY_CHARS
    assert result["search_query"].startswith("x")


def test_rewrite_empty_output_falls_back():
    result = rewrite_query({"question": QUESTION, "rewrite_attempts": 0}, chat_model=_model("  \n"))
    assert not result.get("search_query")
    assert result["rewrite_attempts"] == 1
    assert result["rewrite_failed"] is True


def test_rewrite_exception_falls_back():
    model = Mock()
    model.invoke.side_effect = RuntimeError("boom")
    result = rewrite_query({"question": QUESTION}, chat_model=model)
    assert "search_query" not in result
    assert result["rewrite_attempts"] == 1
    assert result["rewrite_failed"] is True
    entry = result["llm_usage"][-1]
    assert entry["name"] == "rewrite_query"
    assert entry["input_tokens"] is None and entry["output_tokens"] is None


def test_rewrite_passes_history():
    history = [{"role": "human" if i % 2 == 0 else "ai", "content": f"turn-{i}-text"} for i in range(6)]
    model = _model("q")
    rewrite_query({"question": QUESTION, "history": history}, chat_model=model)
    sent = str(model.invoke.call_args[0][0])
    for i in range(2, 6):
        assert f"turn-{i}-text" in sent
    assert "turn-0-text" not in sent and "turn-1-text" not in sent
    assert QUESTION in sent


def test_rewrite_logs_no_text(caplog):
    secret_q = "zebra-question-secret"
    secret_out = "quokka-output-secret"
    with caplog.at_level(logging.DEBUG):
        rewrite_query({"question": secret_q, "history": [{"role": "human", "content": "narwhal-history"}]},
                      chat_model=_model(secret_out))
        failing = Mock()
        failing.invoke.side_effect = RuntimeError(f"bad request: {secret_q}")
        rewrite_query({"question": secret_q}, chat_model=failing)
    assert secret_q not in caplog.text
    assert secret_out not in caplog.text
    assert "narwhal-history" not in caplog.text


def test_rewrite_mode_parsing(monkeypatch):
    monkeypatch.delenv("REWRITE_MODE", raising=False)
    assert rewrite_mode() == "on_weak"
    monkeypatch.setenv("REWRITE_MODE", "off")
    assert rewrite_mode() == "off"
    monkeypatch.setenv("REWRITE_MODE", "ALWAYS")
    assert rewrite_mode() == "always"
    monkeypatch.setenv("REWRITE_MODE", "sometimes")
    with pytest.raises(ValueError, match="off.*on_weak.*always"):
        rewrite_mode()
