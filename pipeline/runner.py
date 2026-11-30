import secrets
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from pipeline.graph import stream_query
from pipeline.state import QueryState


def new_trace_id() -> str:
    return secrets.token_hex(16)


@dataclass
class QueryRun:
    trace_id: str
    question: str
    history: list[dict]
    state: QueryState = field(default_factory=dict)
    node_durations_ms: dict[str, float] = field(default_factory=dict)


def execute(run: QueryRun) -> Iterator[str]:
    """Drive the graph, yielding each node name as it completes."""
    last = time.perf_counter()
    for node, state in stream_query(run.question, run.history):
        now = time.perf_counter()
        run.node_durations_ms[node] = (now - last) * 1000
        last = now
        run.state = state
        yield node
