from eval.retrieval_metrics import percentile, reciprocal_rank, summarize


def test_reciprocal_rank_uses_the_first_chunk_from_the_expected_document():
    assert reciprocal_rank(["sop", "cfr"], "sop") == 1.0
    assert reciprocal_rank(["cfr", "cfr", "sop", "sop"], "sop") == 1 / 3
    assert reciprocal_rank(["cfr"], "sop") == 0.0
    assert reciprocal_rank([], "sop") == 0.0


def test_percentile_is_nearest_rank():
    values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 100
    assert percentile([7], 95) == 7
    assert percentile([], 50) == 0.0


def test_summarize_counts_hits_mrr_and_gate_behaviour():
    answerable = [
        {"docs": ["sop", "sop"], "expected": "sop", "ms": 100},  # rank 1
        {"docs": ["cfr", "sop"], "expected": "sop", "ms": 200},  # rank 2
        {"docs": ["cfr"], "expected": "sop", "ms": 300},  # miss
        {"docs": [], "expected": "sop", "ms": 400},  # declined by the gate
    ]
    decline = [{"top_score": 0.9, "ms": 50}, {"top_score": 0.05, "ms": 60}]

    s = summarize(answerable, decline, gate_threshold=0.2)

    assert s["hit_rate"] == 0.5
    assert s["top1_correct"] == 0.25
    assert s["mrr"] == (1 + 0.5 + 0 + 0) / 4
    assert s["avg_chunks"] == (2 + 2 + 1 + 0) / 4
    assert s["answerable_gate_declines"] == 1
    assert s["decline_cases_passing_gate"] == 1
    assert s["retrieve_ms_p50"] == 100
    assert s["retrieve_ms_p95"] == 400
