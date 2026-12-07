from collections.abc import Iterator

from langgraph.graph import END, StateGraph

from config.settings import rewrite_mode
from pipeline.generate import generate
from pipeline.grounding_check import _insufficient_context_marker, grounding_check
from pipeline.grounding_gate import grounding_gate
from pipeline.retrieve import retrieve
from pipeline.rewrite import rewrite_query
from pipeline.state import QueryState


def _route_after_gate(state: QueryState) -> str:
    return "generate" if state.get("gate_passed") else END


def _route_after_gate_on_weak(state: QueryState) -> str:
    if state.get("gate_passed"):
        return "generate"
    return "rewrite_query" if state.get("rewrite_attempts", 0) == 0 else END


def _route_after_generate(state: QueryState) -> str:
    if _insufficient_context_marker() in (state.get("answer") or "") and state.get("rewrite_attempts", 0) == 0:
        return "rewrite_query"
    return "grounding_check"


def _route_after_rewrite(state: QueryState) -> str:
    if state.get("search_query"):
        return "retrieve"
    # Rewrite failed or came back empty: a second search would repeat the first.
    return END if state.get("gate_passed") is False else "grounding_check"


def build_graph(mode: str | None = None):
    mode = mode if mode is not None else rewrite_mode()
    graph = StateGraph(QueryState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grounding_gate", grounding_gate)
    graph.add_node("generate", generate)
    graph.add_node("grounding_check", grounding_check)
    graph.add_edge("retrieve", "grounding_gate")
    graph.add_edge("grounding_check", END)
    if mode == "off":
        graph.set_entry_point("retrieve")
        graph.add_conditional_edges("grounding_gate", _route_after_gate, {"generate": "generate", END: END})
        graph.add_edge("generate", "grounding_check")
    elif mode == "always":
        graph.add_node("rewrite_query", rewrite_query)
        graph.set_entry_point("rewrite_query")
        graph.add_edge("rewrite_query", "retrieve")
        graph.add_conditional_edges("grounding_gate", _route_after_gate, {"generate": "generate", END: END})
        graph.add_edge("generate", "grounding_check")
    elif mode == "on_weak":
        graph.add_node("rewrite_query", rewrite_query)
        graph.set_entry_point("retrieve")
        graph.add_conditional_edges(
            "rewrite_query",
            _route_after_rewrite,
            {"retrieve": "retrieve", "grounding_check": "grounding_check", END: END},
        )
        graph.add_conditional_edges(
            "grounding_gate",
            _route_after_gate_on_weak,
            {"generate": "generate", "rewrite_query": "rewrite_query", END: END},
        )
        graph.add_conditional_edges(
            "generate",
            _route_after_generate,
            {"rewrite_query": "rewrite_query", "grounding_check": "grounding_check"},
        )
    else:
        raise ValueError(f"unknown rewrite mode {mode!r}")
    return graph.compile()


def stream_query(
    question: str, history: list[dict] | None = None, mode: str | None = None
) -> Iterator[tuple[str, QueryState]]:
    app = build_graph(mode)
    initial = {"question": question, "history": history or []}
    for chunk in app.stream(initial, stream_mode="updates"):
        for node_name, state in chunk.items():
            yield node_name, state


def run_query(question: str, history: list[dict] | None = None) -> QueryState:
    final: QueryState = {"question": question, "history": history or []}
    for _node, state in stream_query(question, history):
        final = state
    return final
