from eval.conftest import _render


def _row(case_id, metric, score, threshold=0.7):
    return {"case_id": case_id, "metric": metric, "score": score, "threshold": threshold, "error": None, "label": None}


def test_report_summarises_latency_without_adding_per_case_rows():
    rows = [
        _row("sop-01", "Faithfulness", 0.9),
        _row("sop-01", "Latency", 4200.0, 0),
        _row("decline-01", "Latency", 1800.0, 0),
        _row("decline-02", "Latency", 2500.0, 0),
    ]
    report = _render(rows)
    assert "| decline-01 |" not in report
    assert "Pipeline latency over 3 questions" in report
    assert "p50 2.5 s, p95 4.2 s, max 4.2 s" in report


def test_report_names_the_ablation(monkeypatch):
    monkeypatch.setenv("EVAL_ABLATION", "no_bm25")
    assert "Ablation: no_bm25" in _render([_row("sop-01", "Faithfulness", 0.9)])
    monkeypatch.delenv("EVAL_ABLATION")
    assert "Ablation: none (full pipeline)" in _render([_row("sop-01", "Faithfulness", 0.9)])


def test_report_has_columns_for_recall_and_correctness():
    rows = [
        _row("sop-01", "Contextual Recall", 0.5),
        _row("sop-01", "Correctness", 0.9),
    ]
    report = _render(rows)
    assert "| Case | Faithfulness | Contextual Precision | Contextual Relevancy | Contextual Recall | Correctness |" in report
    assert "| Contextual Recall | 1 of 1 | 0.500 |" in report
    assert "| Correctness | 0 of 1 | 0.900 |" in report


def test_session_finish_writes_scores_and_reasons_to_json(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from eval.conftest import MetricRecorder, pytest_sessionfinish

    recorder = MetricRecorder()
    recorder.record("sop-05", "Faithfulness", 0.33, 0.7, reason="The claim about standby debt is not in the context.")
    out = tmp_path / "report.json"
    monkeypatch.setenv("EVAL_REPORT_JSON", str(out))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    session = SimpleNamespace(
        metric_recorder=recorder,
        config=SimpleNamespace(pluginmanager=SimpleNamespace(get_plugin=lambda name: None)),
    )

    pytest_sessionfinish(session, 0)

    rows = json.loads(out.read_text())
    assert rows[0]["case_id"] == "sop-05"
    assert rows[0]["reason"] == "The claim about standby debt is not in the context."


def test_report_counts_answers_with_an_unsupported_claim():
    # One invented sentence among eight true ones still scores 0.88, above the
    # threshold, so the count is what makes it visible.
    rows = [
        _row("cfr-01", "Faithfulness", 0.88),
        _row("cfr-01", "Unsupported claims", 1, 0),
        _row("sop-01", "Faithfulness", 1.0),
        _row("sop-01", "Unsupported claims", 0, 0),
    ]

    report = _render(rows)

    assert "Answers with an unsupported claim: 1 of 2 (cfr-01)" in report
    assert "| Unsupported claims |" not in report  # a summary line, not a column
