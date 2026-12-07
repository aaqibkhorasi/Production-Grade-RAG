import secrets
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pipeline.graph import stream_query
from pipeline.state import QueryState

if TYPE_CHECKING:
    from pipeline.observability import TraceHandle


def new_trace_id() -> str:
    return secrets.token_hex(16)


@dataclass
class QueryRun:
    trace_id: str
    question: str
    history: list[dict]
    state: QueryState = field(default_factory=dict)
    node_durations_ms: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False
    # (cache key, index generation) captured at lookup; see api.main._cache_store.
    cache_token: tuple[str, int] | None = None
    _finished: bool = field(default=False, init=False, repr=False, compare=False)
    _finish_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    def claim_finish(self) -> bool:
        """True for exactly one caller: the one that should finish the trace.

        Several paths may try (a response's background task, a failed or
        abandoned stream); masking twice would double the cost and the
        trace update."""
        with self._finish_lock:
            if self._finished:
                return False
            self._finished = True
            return True


def execute(run: QueryRun, handle: "TraceHandle | None" = None) -> Iterator[str]:
    """Drive the graph, yielding each node name as it completes.

    Updates only arrive when a node finishes, so a node is taken to start when
    the previous one ended (or when the run started)."""
    last = time.perf_counter()
    last_ns = time.time_ns()
    for node, state in stream_query(run.question, run.history):
        now = time.perf_counter()
        now_ns = time.time_ns()
        run.node_durations_ms[node] = run.node_durations_ms.get(node, 0.0) + (now - last) * 1000
        if handle is not None:
            handle.node_finished(node, last_ns, now_ns)
        last, last_ns = now, now_ns
        run.state = state
        yield node
