from unittest.mock import patch


def _fake_retrieve(state, collection=None):
    return {
        **state,
        "retrieved_chunks": [
            {"source_doc": "sop.docx", "effective_date": "2026-10-01", "program": "core", "chunk_text": "context"}
        ],
        "top_rerank_score": 0.85,
    }


def test_run_query_full_path_when_gate_passes_and_answer_is_grounded():
    def fake_gate(state):
        return {**state, "gate_passed": True}

    def fake_generate(state, chat_model=None):
        return {**state, "answer": "final answer", "citations": state["retrieved_chunks"]}

    def fake_grounding_check(state, chat_model=None):
        return {**state, "grounded": True, "citations": state["citations"]}

    with (
        patch("pipeline.graph.retrieve", side_effect=_fake_retrieve),
        patch("pipeline.graph.grounding_gate", side_effect=fake_gate),
        patch("pipeline.graph.generate", side_effect=fake_generate),
        patch("pipeline.graph.grounding_check", side_effect=fake_grounding_check),
    ):
        from pipeline.graph import run_query

        result = run_query("What is required?")

    assert result["answer"] == "final answer"
    assert result["grounded"] is True
    assert result["citations"][0]["source_doc"] == "sop.docx"


def test_run_query_declines_early_when_gate_fails_without_calling_generate():
    def fake_gate(state):
        return {**state, "gate_passed": False, "answer": "I cannot answer this.", "citations": [], "grounded": False}

    with (
        patch("pipeline.graph.retrieve", side_effect=_fake_retrieve),
        patch("pipeline.graph.grounding_gate", side_effect=fake_gate),
        patch("pipeline.graph.generate") as mock_generate,
        patch("pipeline.graph.grounding_check") as mock_grounding_check,
    ):
        from pipeline.graph import run_query

        result = run_query("What is the capital of France?")

    assert result["answer"] == "I cannot answer this."
    assert result["grounded"] is False
    assert result["citations"] == []
    mock_generate.assert_not_called()
    mock_grounding_check.assert_not_called()


def test_run_query_declines_when_grounding_check_rejects_the_draft_answer():
    def fake_gate(state):
        return {**state, "gate_passed": True}

    def fake_generate(state, chat_model=None):
        return {**state, "answer": "a confident but unsupported answer", "citations": state["retrieved_chunks"]}

    def fake_grounding_check(state, chat_model=None):
        return {**state, "answer": "I cannot verify this answer.", "citations": [], "grounded": False}

    with (
        patch("pipeline.graph.retrieve", side_effect=_fake_retrieve),
        patch("pipeline.graph.grounding_gate", side_effect=fake_gate),
        patch("pipeline.graph.generate", side_effect=fake_generate),
        patch("pipeline.graph.grounding_check", side_effect=fake_grounding_check),
    ):
        from pipeline.graph import run_query

        result = run_query("What is required?")

    assert result["answer"] == "I cannot verify this answer."
    assert result["grounded"] is False
    assert result["citations"] == []


def _stub_nodes(gate_passes: bool):
    def fake_gate(state):
        return {**state, "gate_passed": gate_passes, "grounded": False, "answer": "no", "citations": []}

    def fake_generate(state, chat_model=None):
        return {**state, "answer": "final answer", "citations": []}

    def fake_check(state, chat_model=None):
        return {**state, "grounded": True}

    return (
        patch("pipeline.graph.retrieve", side_effect=_fake_retrieve),
        patch("pipeline.graph.grounding_gate", side_effect=fake_gate),
        patch("pipeline.graph.generate", side_effect=fake_generate),
        patch("pipeline.graph.grounding_check", side_effect=fake_check),
    )


def test_stream_query_yields_nodes_in_order(monkeypatch):
    monkeypatch.setenv("REWRITE_MODE", "off")
    from pipeline.graph import stream_query

    p1, p2, p3, p4 = _stub_nodes(True)
    with p1, p2, p3, p4:
        steps = list(stream_query("q"))
    assert [n for n, _ in steps] == ["retrieve", "grounding_gate", "generate", "grounding_check"]
    assert steps[-1][1]["answer"] == "final answer"


def test_stream_query_stops_after_gate_on_decline(monkeypatch):
    monkeypatch.setenv("REWRITE_MODE", "off")
    from pipeline.graph import stream_query

    p1, p2, p3, p4 = _stub_nodes(False)
    with p1, p2, p3, p4:
        steps = list(stream_query("q"))
    assert [n for n, _ in steps] == ["retrieve", "grounding_gate"]


def test_run_query_returns_final_state():
    from pipeline.graph import run_query

    p1, p2, p3, p4 = _stub_nodes(True)
    with p1, p2, p3, p4:
        result = run_query("q", history=[{"role": "human", "content": "h"}])
    assert result["answer"] == "final answer"
    assert result["grounded"] is True


# --- query rewriting modes ---------------------------------------------------

from pipeline.graph import build_graph  # noqa: E402
from pipeline.grounding_check import _insufficient_context_marker  # noqa: E402


def _run_mode(mode, gate_results=(True,), answers=("final answer",), rewrite_sets_query=True):
    order: list[str] = []
    gates, outs = list(gate_results), list(answers)

    def retrieve(state, collection=None):
        order.append("retrieve")
        return _fake_retrieve(state)

    def rewrite(state, chat_model=None):
        order.append("rewrite_query")
        extra = {"search_query": "rewritten"} if rewrite_sets_query else {}
        return {**state, **extra, "rewrite_attempts": state.get("rewrite_attempts", 0) + 1}

    def gate(state):
        order.append("grounding_gate")
        ok = gates.pop(0) if len(gates) > 1 else gates[0]
        return {**state, "gate_passed": ok, "answer": "decline", "grounded": False, "citations": []}

    def generate(state, chat_model=None):
        order.append("generate")
        ans = outs.pop(0) if len(outs) > 1 else outs[0]
        usage = [*state.get("llm_usage", []), {"name": "generate"}]
        return {**state, "answer": ans, "citations": [], "llm_usage": usage}

    def check(state, chat_model=None):
        order.append("grounding_check")
        return {**state, "grounded": True}

    with (
        patch("pipeline.graph.retrieve", side_effect=retrieve),
        patch("pipeline.graph.rewrite_query", side_effect=rewrite),
        patch("pipeline.graph.grounding_gate", side_effect=gate),
        patch("pipeline.graph.generate", side_effect=generate),
        patch("pipeline.graph.grounding_check", side_effect=check),
    ):
        final = {}
        for _n, s in __import__("pipeline.graph", fromlist=["x"]).stream_query("q", mode=mode):
            final = s
    return order, final


def test_off_mode_graph_unchanged():
    order, _ = _run_mode("off")
    assert order == ["retrieve", "grounding_gate", "generate", "grounding_check"]


def test_always_mode_rewrites_first():
    order, _ = _run_mode("always")
    assert order == ["rewrite_query", "retrieve", "grounding_gate", "generate", "grounding_check"]


def test_on_weak_rewrites_after_gate_failure():
    order, _ = _run_mode("on_weak", gate_results=(False, True))
    assert order == [
        "retrieve", "grounding_gate", "rewrite_query", "retrieve", "grounding_gate", "generate", "grounding_check",
    ]


def test_on_weak_rewrites_after_insufficient_context():
    marker = _insufficient_context_marker()
    order, _ = _run_mode("on_weak", answers=(f"{marker} nope", "good answer"))
    assert order == [
        "retrieve", "grounding_gate", "generate", "rewrite_query", "retrieve", "grounding_gate", "generate",
        "grounding_check",
    ]


def test_on_weak_retries_at_most_once():
    order, final = _run_mode("on_weak", gate_results=(False,))
    assert order.count("rewrite_query") == 1
    assert order[-1] == "grounding_gate"
    assert final["answer"] == "decline"


def test_on_weak_second_insufficient_context_goes_to_check_without_rewriting_again():
    marker = _insufficient_context_marker()
    order, _ = _run_mode("on_weak", answers=(marker,))
    assert order.count("rewrite_query") == 1
    assert order[-1] == "grounding_check"


def test_not_grounded_does_not_trigger_rewrite():
    order: list[str] = []

    def check(state, chat_model=None):
        order.append("grounding_check")
        return {**state, "grounded": False, "answer": "I cannot verify this answer.", "citations": []}

    def retrieve(state, collection=None):
        order.append("retrieve")
        return _fake_retrieve(state)

    with (
        patch("pipeline.graph.retrieve", side_effect=retrieve),
        patch("pipeline.graph.rewrite_query") as rw,
        patch("pipeline.graph.grounding_gate", side_effect=lambda s: {**s, "gate_passed": True}),
        patch("pipeline.graph.generate", side_effect=lambda s, chat_model=None: {**s, "answer": "draft"}),
        patch("pipeline.graph.grounding_check", side_effect=check),
    ):
        from pipeline.graph import stream_query

        final = {}
        for _n, st in stream_query("q", mode="on_weak"):
            final = st
    rw.assert_not_called()
    assert order == ["retrieve", "grounding_check"]
    assert final["answer"] == "I cannot verify this answer."


def test_on_weak_failed_rewrite_after_gate_failure_ends_without_second_search():
    order, final = _run_mode("on_weak", gate_results=(False,), rewrite_sets_query=False)
    assert order == ["retrieve", "grounding_gate", "rewrite_query"]
    assert final["answer"] == "decline"


def test_on_weak_failed_rewrite_after_marker_goes_to_check_without_second_search():
    marker = _insufficient_context_marker()
    order, _ = _run_mode("on_weak", answers=(marker,), rewrite_sets_query=False)
    assert order == ["retrieve", "grounding_gate", "generate", "rewrite_query", "grounding_check"]


def test_always_mode_retrieves_even_if_rewrite_sets_no_query():
    order, _ = _run_mode("always", rewrite_sets_query=False)
    assert order[:2] == ["rewrite_query", "retrieve"]


def test_llm_usage_keeps_both_attempts():
    marker = _insufficient_context_marker()
    _, final = _run_mode("on_weak", answers=(marker, "good answer"))
    assert [u["name"] for u in final["llm_usage"]] == ["generate", "generate"]


def test_default_mode_comes_from_settings(monkeypatch):
    monkeypatch.setenv("REWRITE_MODE", "always")
    order, _ = _run_mode(None)
    assert order[0] == "rewrite_query"


def test_run_query_declines_when_the_judge_reply_only_starts_with_grounded():
    """End to end through the real grounding_check: a judge reply of
    "Grounded? No, ..." must reach the caller as a decline, not an answer."""
    from unittest.mock import Mock

    from pipeline.grounding_check import _decline_message

    def fake_gate(state):
        return {**state, "gate_passed": True}

    def fake_generate(state, chat_model=None):
        return {**state, "answer": "The 504 interest rate cap is 6%.", "citations": state["retrieved_chunks"]}

    judge = Mock()
    judge.invoke.return_value = Mock(content="Grounded? No, the cap is not stated.", usage_metadata=None)

    with (
        patch("pipeline.graph.retrieve", side_effect=_fake_retrieve),
        patch("pipeline.graph.grounding_gate", side_effect=fake_gate),
        patch("pipeline.graph.generate", side_effect=fake_generate),
        patch("pipeline.grounding_check.get_chat_model", return_value=judge),
    ):
        from pipeline.graph import build_graph

        result = build_graph("off").invoke({"question": "What is the 504 interest rate cap?"})

    judge.invoke.assert_called_once()
    assert result["grounded"] is False
    assert result["citations"] == []
    assert result["answer"] == _decline_message()
