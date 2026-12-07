import json
import logging
from unittest.mock import patch

import pytest

from pipeline import observability
from pipeline.pii import REDACTION_UNAVAILABLE
from pipeline.runner import QueryRun, execute

TRACE_ID = "0123456789abcdef0123456789abcdef"
QUESTION = "My SSN is 123-45-6789, can I get a 7(a) loan?"
ANSWER = "Yes, the 7(a) program covers that."
HISTORY_TEXT = "an earlier private turn about Jane Roe"
CHUNK_TEXT = "Minimum equity injection is 10% of project cost."


class FakeObservation:
    def __init__(self, client, name, kwargs):
        self.client = client
        self.name = name
        self.kwargs = kwargs
        self.updates: list[dict] = []
        self.children: list[FakeObservation] = []
        self.ended = False
        self.end_time = None

    def start_observation(self, **kwargs):
        child = FakeObservation(self.client, kwargs["name"], kwargs)
        self.children.append(child)
        return child

    def update(self, **kwargs):
        self.updates.append(kwargs)
        return self

    def end(self, *, end_time=None):
        self.ended = True
        self.end_time = end_time
        return self


class FakeLangfuse:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.roots: list[FakeObservation] = []
        self.scores: list[dict] = []

    def start_observation(self, **kwargs):
        if self.fail:
            raise ConnectionError("langfuse down")
        root = FakeObservation(self, kwargs["name"], kwargs)
        self.roots.append(root)
        return root

    def create_score(self, **kwargs):
        if self.fail:
            raise ConnectionError("langfuse down")
        self.scores.append(kwargs)

    def everything_sent(self) -> str:
        """Every value handed to the SDK, serialised, for leak checks."""

        def dump(obs):
            return [obs.kwargs, obs.updates, [dump(c) for c in obs.children]]

        return json.dumps([[dump(r) for r in self.roots], self.scores], default=str)


@pytest.fixture
def fake(monkeypatch):
    client = FakeLangfuse()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.delenv("PII_MASKING", raising=False)
    monkeypatch.delenv("LANGFUSE_TRACING_ENVIRONMENT", raising=False)
    monkeypatch.setattr(observability, "client_factory", lambda: client)
    monkeypatch.setattr(observability, "_client_cache", None)
    return client


def _run() -> QueryRun:
    chunk = {"source_doc": "sop.docx", "effective_date": "2026-10-01", "program": "core", "chunk_text": CHUNK_TEXT, "heading_path": "A"}
    return QueryRun(
        trace_id=TRACE_ID,
        question=QUESTION,
        history=[{"role": "human", "content": HISTORY_TEXT}, {"role": "ai", "content": HISTORY_TEXT}],
        state={
            "question": QUESTION,
            "history": [{"role": "human", "content": HISTORY_TEXT}],
            "answer": ANSWER,
            "citations": [chunk],
            "retrieved_chunks": [chunk],
            "grounded": True,
            "top_rerank_score": 0.91,
            "kept_scores": [0.91, 0.42],
            "llm_usage": [
                {"name": "generate", "model": "m-1", "input_tokens": 120, "output_tokens": 30},
                {"name": "grounding_check", "model": "m-1", "input_tokens": 200, "output_tokens": None},
            ],
        },
        node_durations_ms={"retrieve": 12.0, "generate": 800.0},
    )


def test_start_trace_is_noop_without_keys(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    factory_calls = []
    monkeypatch.setattr(observability, "client_factory", lambda: factory_calls.append(1))
    monkeypatch.setattr(observability, "_client_cache", None)

    handle = observability.start_trace(TRACE_ID)

    assert isinstance(handle, observability.NoopTrace)
    handle.node_finished("retrieve", 1, 2)
    handle.finish(question="q", answer="a", metadata={}, llm_usage=[])
    observability.score_feedback(TRACE_ID, 1, "Other", "comment")
    assert factory_calls == []


def test_start_trace_opens_root_span_on_the_given_trace_id(fake):
    observability.start_trace(TRACE_ID)

    assert len(fake.roots) == 1
    assert fake.roots[0].kwargs["trace_context"] == {"trace_id": TRACE_ID}


def test_start_trace_refuses_to_trace_when_masking_misconfigured(fake, monkeypatch):
    monkeypatch.setenv("PII_MASKING", "off")  # not allowed outside ci

    handle = observability.start_trace(TRACE_ID)

    assert isinstance(handle, observability.NoopTrace)
    assert fake.roots == []


def test_record_query_sends_only_masked_text(fake):
    handle = observability.start_trace(TRACE_ID)
    with patch("pipeline.observability.mask_text", return_value="MASKED") as mask:
        observability.record_query(_run(), handle)

    masked_inputs = [c.args[0] for c in mask.call_args_list]
    assert QUESTION in masked_inputs and ANSWER in masked_inputs
    root = fake.roots[0]
    final = root.updates[-1]
    assert final["input"] == "MASKED"
    assert final["output"] == "MASKED"
    assert root.ended
    sent = fake.everything_sent()
    assert QUESTION not in sent and ANSWER not in sent and "123-45-6789" not in sent


def test_record_query_sends_placeholder_when_masking_fails(fake):
    handle = observability.start_trace(TRACE_ID)
    with patch("pipeline.observability.mask_text", return_value=REDACTION_UNAVAILABLE):
        observability.record_query(_run(), handle)

    final = fake.roots[0].updates[-1]
    assert final["input"] == REDACTION_UNAVAILABLE
    assert final["output"] == REDACTION_UNAVAILABLE
    assert QUESTION not in fake.everything_sent()


@pytest.mark.parametrize("hit", [True, False])
def test_record_query_metadata_carries_cache_hit(fake, hit):
    handle = observability.start_trace(TRACE_ID)
    run = _run()
    run.cache_hit = hit
    with patch("pipeline.observability.mask_text", return_value="MASKED"):
        observability.record_query(run, handle)

    assert fake.roots[0].updates[-1]["metadata"]["cache_hit"] is hit


def test_record_query_never_sends_history_or_chunk_text(fake):
    handle = observability.start_trace(TRACE_ID)
    with patch("pipeline.observability.mask_text", side_effect=lambda t: t):
        observability.record_query(_run(), handle)

    sent = fake.everything_sent()
    assert HISTORY_TEXT not in sent
    assert CHUNK_TEXT not in sent
    metadata = fake.roots[0].updates[-1]["metadata"]
    assert metadata["history_len"] == 2
    assert metadata["chunk_count"] == 1
    assert metadata["source_docs"] == ["sop.docx"]
    assert metadata["grounded"] is True
    assert metadata["tier"] == "verified"
    assert metadata["top_rerank_score"] == 0.91
    assert metadata["kept_scores"] == [0.91, 0.42]
    assert set(metadata) >= {"git_sha", "chat_model", "node_durations_ms"}


def test_record_query_finishes_a_run_at_most_once(fake):
    handle = observability.start_trace(TRACE_ID)
    run = _run()
    with patch("pipeline.observability.mask_text", return_value="MASKED") as mask:
        observability.record_query(run, handle)
        observability.record_query(run, handle)

    assert len(fake.roots[0].updates) == 1
    assert mask.call_count == 2  # question + answer, once


def test_record_query_once_guard_holds_under_concurrency(fake):
    import threading

    handle = observability.start_trace(TRACE_ID)
    run = _run()
    barrier = threading.Barrier(8)

    def go():
        barrier.wait()
        observability.record_query(run, handle)

    with patch("pipeline.observability.mask_text", return_value="MASKED"):
        threads = [threading.Thread(target=go) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert len(fake.roots[0].updates) == 1


def test_query_run_claim_finish_is_true_exactly_once():
    run = _run()
    assert run.claim_finish() is True
    assert run.claim_finish() is False


def test_record_query_swallows_langfuse_errors(fake, caplog):
    handle = observability.start_trace(TRACE_ID)
    fake.roots[0].update = lambda **kw: (_ for _ in ()).throw(ConnectionError("down " + QUESTION))

    with caplog.at_level(logging.DEBUG), patch("pipeline.observability.mask_text", side_effect=lambda t: t):
        observability.record_query(_run(), handle)  # must not raise

    assert "ConnectionError" in caplog.text
    assert QUESTION not in caplog.text
    assert "123-45-6789" not in caplog.text


def test_start_trace_swallows_client_errors(monkeypatch, caplog):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.delenv("PII_MASKING", raising=False)
    monkeypatch.setattr(observability, "client_factory", lambda: FakeLangfuse(fail=True))
    monkeypatch.setattr(observability, "_client_cache", None)

    with caplog.at_level(logging.WARNING):
        handle = observability.start_trace(TRACE_ID)

    assert isinstance(handle, observability.NoopTrace)
    assert "ConnectionError" in caplog.text


def test_generation_observations_carry_usage_not_text(fake):
    handle = observability.start_trace(TRACE_ID)
    with patch("pipeline.observability.mask_text", return_value="MASKED"):
        observability.record_query(_run(), handle)

    gens = [c for c in fake.roots[0].children if c.kwargs.get("as_type") == "generation"]
    assert [g.name for g in gens] == ["generate", "grounding_check"]
    assert gens[0].kwargs["model"] == "m-1"
    assert gens[0].kwargs["usage_details"] == {"input": 120, "output": 30}
    assert gens[1].kwargs["usage_details"] == {"input": 200}
    for g in gens:
        assert "input" not in g.kwargs and "output" not in g.kwargs
        assert g.updates == []
        assert g.ended


def test_node_timings_reach_the_trace(fake):
    handle = observability.start_trace(TRACE_ID)
    steps = [("retrieve", {"a": 1}), ("generate", {"a": 2})]
    run = QueryRun(trace_id=TRACE_ID, question="q", history=[])
    with patch("pipeline.runner.stream_query", return_value=iter(steps)):
        list(execute(run, handle))
    handle.finish(question="MASKED", answer="MASKED", metadata={}, llm_usage=[])

    durations = fake.roots[0].updates[-1]["metadata"]["node_durations_ms"]
    assert list(durations) == ["retrieve", "generate"]
    assert all(d >= 0 for d in durations.values())
    assert fake.roots[0].end_time is not None


def test_execute_reports_contiguous_node_times_to_handle():
    calls = []

    class Recorder:
        def node_finished(self, name, start_ns, end_ns):
            calls.append((name, start_ns, end_ns))

    steps = [("retrieve", {}), ("rerank", {}), ("generate", {})]
    run = QueryRun(trace_id=TRACE_ID, question="q", history=[])
    with patch("pipeline.runner.stream_query", return_value=iter(steps)):
        list(execute(run, Recorder()))

    assert [c[0] for c in calls] == ["retrieve", "rerank", "generate"]
    for (_, start, end) in calls:
        assert start <= end
    assert calls[1][1] == calls[0][2] and calls[2][1] == calls[1][2]


def test_score_feedback_records_value_and_reason(fake):
    with patch("pipeline.observability.mask_text", return_value="masked comment"):
        observability.score_feedback(TRACE_ID, -1, "Missing detail", "please add the fee table")

    by_name = {s["name"]: s for s in fake.scores}
    assert by_name["user_feedback"]["value"] == -1
    assert by_name["user_feedback"]["trace_id"] == TRACE_ID
    assert by_name["user_feedback"]["comment"] == "masked comment"
    assert by_name["feedback_reason"]["value"] == "Missing detail"
    assert by_name["feedback_reason"]["data_type"] == "CATEGORICAL"


def test_score_feedback_drops_comment_when_masking_unavailable(fake):
    with patch("pipeline.observability.mask_text", return_value=REDACTION_UNAVAILABLE):
        observability.score_feedback(TRACE_ID, -1, "Other", "call me on 555-123-4567")

    assert fake.scores
    for score in fake.scores:
        assert score.get("comment") is None
    assert "555-123-4567" not in fake.everything_sent()
    assert REDACTION_UNAVAILABLE not in fake.everything_sent()


def test_score_feedback_swallows_errors(monkeypatch, caplog):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setattr(observability, "client_factory", lambda: FakeLangfuse(fail=True))
    monkeypatch.setattr(observability, "_client_cache", None)

    with caplog.at_level(logging.WARNING):
        observability.score_feedback(TRACE_ID, 1, None, None)

    assert "ConnectionError" in caplog.text


def test_mask_otel_spans_regex_masks_every_string_attribute():
    from langfuse.types import MaskOtelSpansParams, OtelSpanData, OtelSpanIdentifier

    ident = OtelSpanIdentifier(trace_id=TRACE_ID, span_id="0123456789abcdef")
    span = OtelSpanData(
        trace_id=TRACE_ID,
        span_id="0123456789abcdef",
        parent_span_id=None,
        name="query",
        instrumentation_scope_name="langfuse-sdk",
        instrumentation_scope_version=None,
        attributes={
            # The SDK sends str input/output raw, not JSON-encoded.
            "langfuse.observation.input": "mail jane@example.com",
            "langfuse.observation.output": "4111111111111111",
            "langfuse.observation.metadata.question_echo": json.dumps("4111111111111111"),
            "langfuse.observation.metadata.top_rerank_score": json.dumps(0.123456789012345),
            "langfuse.observation.metadata.note": json.dumps({"x": ["ssn 123-45-6789"]}),
            "plain": "card 4111 1111 1111 1111",
            "count": 3,
            "clean": "nothing here",
        },
        resource_attributes={},
    )

    result = observability._mask_otel_spans(params=MaskOtelSpansParams(spans={ident: span}))

    patched = result.span_patches[ident].set_attributes
    assert patched["langfuse.observation.input"] == "mail [EMAIL]"
    # A bare-number string parses as JSON, but it is raw text and must still be masked.
    assert patched["langfuse.observation.output"] == "[CARD]"
    assert json.loads(patched["langfuse.observation.metadata.question_echo"]) == "[CARD]"
    assert json.loads(patched["langfuse.observation.metadata.note"]) == {"x": ["ssn [SSN]"]}
    assert patched["plain"] == "card [CARD]"
    # Numbers and clean strings are left alone (a long float is not a card number).
    assert "langfuse.observation.metadata.top_rerank_score" not in patched
    assert "count" not in patched and "clean" not in patched


def _mask_attrs(attributes: dict) -> dict:
    from langfuse.types import MaskOtelSpansParams, OtelSpanData, OtelSpanIdentifier

    ident = OtelSpanIdentifier(trace_id=TRACE_ID, span_id="0123456789abcdef")
    span = OtelSpanData(
        trace_id=TRACE_ID, span_id="0123456789abcdef", parent_span_id=None, name="query",
        instrumentation_scope_name="langfuse-sdk", instrumentation_scope_version=None,
        attributes=attributes, resource_attributes={},
    )
    result = observability._mask_otel_spans(params=MaskOtelSpansParams(spans={ident: span}))
    patch_ = result.span_patches.get(ident)
    return patch_.set_attributes if patch_ else {}


def test_json_input_is_masked_structurally_so_escapes_cannot_hide_an_identifier():
    # JSON-encoded, "\n" sits right before the SSN and defeats the \b in the regex.
    raw = json.dumps({"q": "line\n123-45-6789"}, separators=(",", ":"))
    assert "123-45-6789" in raw and observability.regex_mask(raw) == raw  # the leak

    patched = _mask_attrs({"langfuse.observation.input": raw})

    assert json.loads(patched["langfuse.observation.input"]) == {"q": "line\n[SSN]"}
    assert "123-45-6789" not in patched["langfuse.observation.input"]


def test_json_input_with_non_ascii_stays_valid_compact_json():
    raw = json.dumps({"q": "café — mail jane@example.com", "k": [1, "x"]}, separators=(",", ":"), ensure_ascii=False)

    out = _mask_attrs({"langfuse.observation.output": raw})["langfuse.observation.output"]

    assert json.loads(out) == {"q": "café — mail [EMAIL]", "k": [1, "x"]}
    assert out == json.dumps(json.loads(out), separators=(",", ":"), ensure_ascii=False)


def test_json_input_masks_keys_and_card_like_integers():
    raw = json.dumps({"jane@example.com": [4111111111111111, 7]}, separators=(",", ":"))

    out = _mask_attrs({"langfuse.observation.input": raw})["langfuse.observation.input"]

    assert json.loads(out) == {"[EMAIL]": ["[CARD]", 7]}


def test_plain_and_bare_number_strings_are_still_regex_masked_raw():
    patched = _mask_attrs(
        {
            "langfuse.observation.input": "ssn 123-45-6789",
            "langfuse.observation.output": "4111111111111111",
            "langfuse.observation.metadata.clean": json.dumps({"a": "fine"}),
        }
    )
    assert patched["langfuse.observation.input"] == "ssn [SSN]"
    assert patched["langfuse.observation.output"] == "[CARD]"
    assert "langfuse.observation.metadata.clean" not in patched


def test_real_sdk_export_contains_no_raw_identifiers(monkeypatch):
    """End to end through the pinned SDK's exporter path, offline."""
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:9")  # never reached
    monkeypatch.delenv("PII_MASKING", raising=False)
    exporter = InMemorySpanExporter()
    client = Langfuse(mask_otel_spans=observability._mask_otel_spans, span_exporter=exporter)
    monkeypatch.setattr(observability, "client_factory", lambda: client)
    monkeypatch.setattr(observability, "_client_cache", None)

    handle = observability.start_trace(TRACE_ID)
    handle.node_finished("retrieve", 1, 2_000_000)
    # Simulate masking having missed everything: the export hook must still scrub.
    handle.finish(
        question="4111111111111111",
        answer="email jane@example.com or ssn 123-45-6789",
        metadata={"top_rerank_score": 0.123456789012345, "note": "card 4111 1111 1111 1111"},
        llm_usage=[{"name": "generate", "model": "m-1", "input_tokens": 10, "output_tokens": 2}],
    )
    client.flush()

    spans = exporter.get_finished_spans()
    assert spans
    exported = json.dumps([dict(s.attributes) for s in spans], default=str)
    for raw in ("4111111111111111", "4111 1111 1111 1111", "jane@example.com", "123-45-6789"):
        assert raw not in exported
    root = next(s for s in spans if s.name == "query")
    assert root.attributes["langfuse.observation.input"] == "[CARD]"
    assert json.loads(root.attributes["langfuse.observation.metadata.top_rerank_score"]) == 0.123456789012345


# --- golden set as a dataset ---------------------------------------------------


class _FakeOtelSpan:
    def __init__(self):
        self.attributes: dict = {}

    def set_attributes(self, attrs):
        self.attributes.update(attrs)


class _FakeDatasets:
    def __init__(self, owner):
        self.owner = owner

    def get(self, dataset_name):
        return type("D", (), {"id": "ds-1"})()


class FakeDatasetLangfuse(FakeLangfuse):
    def __init__(self):
        super().__init__()
        self.datasets: list[dict] = []
        self.items: list[dict] = []
        self.linked: list[FakeObservation] = []
        self.api = type("Api", (), {"datasets": _FakeDatasets(self)})()

    def _get_project_id(self):
        return "proj-1"

    def create_dataset(self, **kwargs):
        self.datasets.append(kwargs)

    def create_dataset_item(self, **kwargs):
        self.items.append(kwargs)

    def start_observation(self, **kwargs):
        obs = super().start_observation(**kwargs)
        obs._otel_span = _FakeOtelSpan()
        obs.id = "obs-1"
        return obs


@pytest.fixture
def ds_fake(monkeypatch):
    client = FakeDatasetLangfuse()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setattr(observability, "client_factory", lambda: client)
    monkeypatch.setattr(observability, "_client_cache", None)
    return client


CASES = [
    {"id": "c1", "category": "answerable", "question": "Q1?", "reference_answer": "A1", "expected_source_doc": "sop.docx"},
    {"id": "c2", "category": "should_decline", "question": "Q2?", "reference_answer": "", "expected_source_doc": ""},
]


def test_eval_run_name_uses_head_ref_on_pull_requests(monkeypatch):
    monkeypatch.setenv("GITHUB_HEAD_REF", "feat/x")
    monkeypatch.setenv("GITHUB_REF_NAME", "123/merge")
    monkeypatch.setenv("GITHUB_SHA", "abcdef0123456789")
    assert observability.eval_run_name() == "feat/x@abcdef0"


def test_eval_run_name_uses_ref_name_on_push(monkeypatch):
    monkeypatch.setenv("GITHUB_HEAD_REF", "")
    monkeypatch.setenv("GITHUB_REF_NAME", "main")
    monkeypatch.setenv("GITHUB_SHA", "abcdef0123456789")
    assert observability.eval_run_name() == "main@abcdef0"


def test_sync_dataset_upserts_one_item_per_case(ds_fake):
    observability.sync_dataset(CASES)

    assert ds_fake.datasets[0]["name"] == "sba-golden"
    assert [i["id"] for i in ds_fake.items] == ["c1", "c2"]
    first = ds_fake.items[0]
    assert first["dataset_name"] == "sba-golden"
    assert first["input"] == "Q1?"
    assert first["expected_output"] == "A1"
    assert first["metadata"] == {"category": "answerable", "expected_source_doc": "sop.docx"}


def test_sync_dataset_puts_history_in_metadata_only_when_present(ds_fake):
    history = [{"role": "human", "content": "Q0"}, {"role": "ai", "content": "A0"}]
    observability.sync_dataset([{**CASES[0], "history": history}, CASES[1]])

    with_history, without = ds_fake.items
    assert with_history["input"] == "Q1?"
    assert with_history["metadata"]["history"] == history
    assert "history" not in without["metadata"]


def test_record_eval_case_skips_none_scores(ds_fake):
    observability.record_eval_case(
        "c1", TRACE_ID, "feat/x@abcdef0",
        {"faithfulness": 0.9, "contextual_precision": None, "grounded": 1.0},
    )

    assert {s["name"]: s["value"] for s in ds_fake.scores} == {"faithfulness": 0.9, "grounded": 1.0}
    assert all(s["trace_id"] == TRACE_ID and s["data_type"] == "NUMERIC" for s in ds_fake.scores)


def test_record_eval_case_links_trace_to_dataset_item_under_run_name(ds_fake):
    observability.record_eval_case("c1", TRACE_ID, "feat/x@abcdef0", {})

    span = ds_fake.roots[0]
    assert span.kwargs["trace_context"] == {"trace_id": TRACE_ID}
    attrs = span._otel_span.attributes
    assert attrs["langfuse.experiment.name"] == "feat/x@abcdef0"
    assert attrs["langfuse.experiment.item.id"] == "c1"
    assert attrs["langfuse.experiment.dataset.id"] == "ds-1"
    assert len(attrs["langfuse.experiment.id"]) == 16
    assert span.ended


@pytest.mark.parametrize("key", [None, ""])
def test_eval_helpers_are_noops_without_keys(monkeypatch, key):
    if key is None:
        monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    else:
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", key)
    calls = []
    monkeypatch.setattr(observability, "client_factory", lambda: calls.append(1))
    monkeypatch.setattr(observability, "_client_cache", None)

    assert isinstance(observability.start_trace(TRACE_ID), observability.NoopTrace)
    observability.sync_dataset(CASES)
    observability.record_eval_case("c1", TRACE_ID, "r", {"grounded": 1.0})
    observability.score_feedback(TRACE_ID, 1, None, None)
    assert calls == []


def test_eval_helpers_swallow_errors(monkeypatch, caplog):
    client = FakeDatasetLangfuse()
    client.fail = True
    client.create_dataset = lambda **k: (_ for _ in ()).throw(ConnectionError("Jane Roe"))
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setattr(observability, "client_factory", lambda: client)
    monkeypatch.setattr(observability, "_client_cache", None)
    with caplog.at_level(logging.WARNING):
        observability.sync_dataset(CASES)
        observability.record_eval_case("c1", TRACE_ID, "r", {"grounded": 1.0})
    assert "Jane Roe" not in caplog.text


def test_record_query_reports_rewrite_metadata_and_masks_search_query(fake, monkeypatch):
    monkeypatch.setenv("REWRITE_MODE", "on_weak")
    handle = observability.start_trace(TRACE_ID)
    run = _run()
    run.state["search_query"] = "rewritten secret query"
    run.state["rewrite_attempts"] = 1
    with patch("pipeline.observability.mask_text", side_effect=lambda t: "M:" + t[:3]) as mask:
        observability.record_query(run, handle)
    metadata = fake.roots[0].updates[-1]["metadata"]
    assert metadata["rewritten"] is True
    assert metadata["rewrite_attempts"] == 1
    assert metadata["rewrite_mode"] == "on_weak"
    assert metadata["search_query"] == "M:rew"
    assert "rewritten secret query" not in fake.everything_sent()
    assert "rewritten secret query" in [c.args[0] for c in mask.call_args_list]


def test_record_query_without_rewrite_does_not_mask_extra_text(fake):
    handle = observability.start_trace(TRACE_ID)
    with patch("pipeline.observability.mask_text", return_value="MASKED") as mask:
        observability.record_query(_run(), handle)
    metadata = fake.roots[0].updates[-1]["metadata"]
    assert metadata["rewritten"] is False
    assert metadata["rewrite_attempts"] == 0
    assert "search_query" not in metadata
    assert mask.call_count == 2
