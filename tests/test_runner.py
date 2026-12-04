import re
from unittest.mock import patch

from pipeline.runner import QueryRun, execute, new_trace_id


def test_new_trace_id_is_32_lowercase_hex():
    assert re.fullmatch(r"[0-9a-f]{32}", new_trace_id())
    assert new_trace_id() != new_trace_id()


def test_execute_records_a_duration_per_node():
    steps = [("retrieve", {"a": 1}), ("grounding_gate", {"a": 2})]
    run = QueryRun(trace_id="t", question="q", history=[])
    with patch("pipeline.runner.stream_query", return_value=iter(steps)):
        yielded = list(execute(run))
    assert yielded == ["retrieve", "grounding_gate"]
    assert set(run.node_durations_ms) == {"retrieve", "grounding_gate"}
    assert all(d >= 0 for d in run.node_durations_ms.values())
    assert run.state == {"a": 2}
