import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

from pipeline import observability

_spec = importlib.util.spec_from_file_location(
    "export_feedback_cases", Path(__file__).parent.parent / "scripts" / "export_feedback_cases.py"
)
export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export)

ITEM_ID = "abcdef1234567890"


def _item(**overrides):
    item = {
        "id": ITEM_ID,
        "input": "What is the minimum equity injection?",
        "expected_output": "10% of project cost.",
        "metadata": {"category": "answerable", "expected_source_doc": "sop-50-10-8.pdf"},
    }
    item.update(overrides)
    return item


def test_to_golden_case_maps_fields():
    assert export.to_golden_case(_item()) == {
        "id": "fb-abcdef12",
        "category": "answerable",
        "question": "What is the minimum equity injection?",
        "reference_answer": "10% of project cost.",
        "expected_source_doc": "sop-50-10-8.pdf",
    }


def test_to_golden_case_takes_question_from_dict_input():
    case = export.to_golden_case(_item(input={"question": "Q?", "history": []}))
    assert case["question"] == "Q?"


def test_to_golden_case_skips_without_question(caplog):
    with caplog.at_level(logging.WARNING):
        assert export.to_golden_case(_item(input={"foo": "SECRET-TEXT"})) is None
    assert ITEM_ID in caplog.text and "SECRET-TEXT" not in caplog.text


def test_should_decline_without_expected_output_emits_null():
    case = export.to_golden_case(_item(expected_output=None, metadata={"category": "should_decline"}))
    assert case["reference_answer"] is None


def test_non_dict_metadata_treated_as_empty():
    for bad in ("oops", ["x"], 5):
        assert export.to_golden_case(_item(metadata=bad)) is None  # answerable, no source


def test_unknown_category_skipped(caplog):
    with caplog.at_level(logging.WARNING):
        assert export.to_golden_case(_item(metadata={"category": "answerble", "expected_source_doc": "d"})) is None
    assert ITEM_ID in caplog.text


def test_non_string_expected_output_skipped():
    for bad in (123, ["a"], {"a": 1}, "  "):
        assert export.to_golden_case(_item(expected_output=bad)) is None


def test_import_does_not_call_load_dotenv(monkeypatch):
    import dotenv

    calls = []
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: calls.append(1))
    spec = importlib.util.spec_from_file_location("export_fresh", export.__file__)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert calls == []


def test_to_golden_case_skips_missing_expected_output(caplog):
    with caplog.at_level(logging.WARNING):
        assert export.to_golden_case(_item(expected_output=None)) is None
    assert ITEM_ID in caplog.text
    assert "equity injection" not in caplog.text


def test_to_golden_case_skips_answerable_without_source():
    assert export.to_golden_case(_item(metadata={"category": "answerable"})) is None
    assert export.to_golden_case(_item(metadata=None)) is None


def test_should_decline_needs_no_source():
    case = export.to_golden_case(_item(metadata={"category": "should_decline"}))
    assert case["category"] == "should_decline"
    assert case["expected_source_doc"] is None


def test_list_dataset_items_returns_plain_dicts(monkeypatch):
    items = [SimpleNamespace(id="i1", input="q", expected_output="a", metadata={"k": 1})]
    seen = {}

    class Fake:
        def get_dataset(self, name):
            seen["name"] = name
            return SimpleNamespace(items=items)

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setattr(observability, "client_factory", Fake)
    assert observability.list_dataset_items("ds") == [
        {"id": "i1", "input": "q", "expected_output": "a", "metadata": {"k": 1}}
    ]
    assert seen["name"] == "ds"


def test_list_dataset_items_none_when_not_configured(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    assert observability.list_dataset_items("ds") is None
