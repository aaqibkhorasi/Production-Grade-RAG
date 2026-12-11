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
