"""Retrieval-only metrics over the golden set: hit rate, MRR and gate behaviour.

Runs `retrieve` alone -- no generation, no judge -- so it costs one embedding
and one rerank call per question. That makes it cheap enough to run under every
EVAL_ABLATION switch (eval/ablation.py) and compare what hybrid search, the
reranker and the relevance floor each contribute to finding the right text.

    python -m eval.retrieval_metrics                       # full pipeline
    python -m eval.retrieval_metrics --ablation no_bm25    # one switch off
    python -m eval.retrieval_metrics --all --json out.json # every configuration

Relevance is judged at document level, because that is the label the golden set
carries (`expected_source_doc`): a hit means a chunk from the expected document
was kept, and MRR uses the rank of the first such chunk. It cannot tell the
right section from a neighbouring one in the same document.

Query rewriting is not applied here (it runs only after a weak retrieval, in the
graph); follow-ups use the same history fold as the first retrieval does.
"""

import argparse
import json
import math
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path

GOLDEN_SET_PATH = Path(__file__).resolve().parent / "golden_qa.json"
CONFIGS = ("full", "no_bm25", "no_vector", "no_reranker", "no_floor")


def reciprocal_rank(retrieved_docs: list[str], expected: str) -> float:
    """1 / rank of the first chunk from the expected document; 0 if none was kept."""
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc == expected:
            return 1.0 / rank
    return 0.0


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(pct / 100 * len(ordered)) - 1))
    return ordered[index]


def summarize(answerable: list[dict], decline: list[dict], gate_threshold: float) -> dict:
    """Aggregate per-case results.

    answerable items: {"docs": [source_doc, ...], "expected": str, "ms": float}
    decline items:    {"top_score": float, "ms": float}
    """
    rr = [reciprocal_rank(c["docs"], c["expected"]) for c in answerable]
    latencies = [c["ms"] for c in [*answerable, *decline]]
    n = len(answerable)
    return {
        "answerable": n,
        "hit_rate": sum(1 for r in rr if r > 0) / n if n else 0.0,
        "top1_correct": sum(1 for r in rr if r == 1.0) / n if n else 0.0,
        "mrr": statistics.mean(rr) if rr else 0.0,
        "avg_chunks": statistics.mean(len(c["docs"]) for c in answerable) if n else 0.0,
        "answerable_gate_declines": sum(1 for c in answerable if not c["docs"]),
        "decline_cases": len(decline),
        "decline_cases_passing_gate": sum(1 for c in decline if c["top_score"] >= gate_threshold),
        "retrieve_ms_p50": percentile(latencies, 50),
        "retrieve_ms_p95": percentile(latencies, 95),
    }


# Back-to-back retrievals reach Bedrock's rerank rate limit long before the full
# eval does (there, generation and judging space the calls out). Pause between
# questions, and back off on a throttle; latency is timed on the attempt that
# succeeded, so waiting never shows up as retrieval time.
PAUSE_S = 1.0
THROTTLE_ATTEMPTS = 6


def _retrieve_with_backoff(retrieve, state: dict) -> tuple[dict, float]:
    for attempt in range(THROTTLE_ATTEMPTS):
        time.sleep(PAUSE_S if attempt == 0 else PAUSE_S * 2**attempt)
        start = time.perf_counter()
        try:
            result = retrieve(state)
        except Exception as exc:
            if "Throttling" not in type(exc).__name__ or attempt == THROTTLE_ATTEMPTS - 1:
                raise
            continue
        return result, (time.perf_counter() - start) * 1000
    raise RuntimeError("unreachable")


def run_config(config: str, cases: list[dict]) -> dict:
    from eval.ablation import apply
    from pipeline.grounding_gate import GROUNDING_GATE_THRESHOLD
    from pipeline.retrieve import retrieve

    answerable, decline = [], []
    with ExitStack() as stack:
        if config != "full":
            apply(config, stack)
        for case in cases:
            state = {"question": case["question"], "history": case.get("history", [])}
            result, ms = _retrieve_with_backoff(retrieve, state)
            docs = [c["source_doc"] for c in result["retrieved_chunks"]]
            if case["category"] == "answerable":
                answerable.append({"id": case["id"], "docs": docs, "expected": case["expected_source_doc"], "ms": ms})
            else:
                decline.append({"id": case["id"], "top_score": result["top_rerank_score"], "ms": ms})
    summary = summarize(answerable, decline, GROUNDING_GATE_THRESHOLD)
    summary["config"] = config
    summary["misses"] = [c["id"] for c in answerable if reciprocal_rank(c["docs"], c["expected"]) == 0]
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ablation", choices=CONFIGS, default="full")
    parser.add_argument("--all", action="store_true", help="run every configuration in turn")
    parser.add_argument("--json", type=Path, help="also write the results here")
    args = parser.parse_args(argv)

    from config.env import load_env

    load_env()
    cases = json.loads(GOLDEN_SET_PATH.read_text())
    configs = CONFIGS if args.all else (args.ablation,)
    results = [run_config(c, cases) for c in configs]

    print("| Config | Hit rate | Top-1 doc | MRR | Avg chunks | Unanswerable passing gate | p50 / p95 ms |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        print(
            f"| {r['config']} | {r['hit_rate']:.3f} | {r['top1_correct']:.3f} | {r['mrr']:.3f} | "
            f"{r['avg_chunks']:.2f} | {r['decline_cases_passing_gate']} of {r['decline_cases']} | "
            f"{r['retrieve_ms_p50']:.0f} / {r['retrieve_ms_p95']:.0f} |"
        )
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
