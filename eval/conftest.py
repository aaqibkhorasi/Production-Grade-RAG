"""Collects tracked-metric scores and renders them as a report.

Without this the scores exist only as pytest warning text buried in the CI log,
which has to be expanded and scrolled to read. On GitHub Actions the table is
written to the job summary so it renders on the run page; locally it prints to
the terminal after the run.
"""

import json
import math
import os
import statistics
from pathlib import Path

import pytest

from config.env import load_env

# `pytest eval/` is an entry point: pick up .env before the eval modules (and
# the clients they build) read the environment. The offline `pytest` run
# (tests/) never loads this file.
load_env()

from deepeval.models import AmazonBedrockModel  # noqa: E402

from eval.tiers import separation  # noqa: E402

METRIC_COLUMNS = ("Faithfulness", "Contextual Precision", "Contextual Relevancy", "Contextual Recall", "Correctness")


class MetricRecorder:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def record(
        self,
        case_id: str,
        metric: str,
        score: float | None,
        threshold: float,
        error: str | None = None,
        label: str | None = None,
        reason: str | None = None,
    ) -> None:
        self.rows.append(
            {
                "case_id": case_id,
                "metric": metric,
                "score": score,
                "threshold": threshold,
                "error": error,
                "label": label,
                "reason": reason,
            }
        )


@pytest.fixture(scope="session", autouse=True)
def ablation():
    """EVAL_ABLATION=<name> switches one retrieval feature off for the whole
    run (eval/ablation.py). Unset, nothing is patched."""
    name = os.getenv("EVAL_ABLATION", "").strip()
    if not name:
        yield None
        return
    from contextlib import ExitStack

    from eval.ablation import apply

    with ExitStack() as stack:
        apply(name, stack)
        yield name


@pytest.fixture(scope="session")
def metric_recorder(request) -> MetricRecorder:
    recorder = MetricRecorder()
    request.session.metric_recorder = recorder
    return recorder


def _cell(row: dict | None) -> str:
    if row is None:
        return "–"
    if row["error"]:
        return "⚠️ judge error"
    score = row["score"]
    if score is None:
        return "–"
    # The threshold is advisory: these metrics are tracked, not gated.
    return f"{score:.2f}" if score >= row["threshold"] else f"{score:.2f} ⚠️"


def _render(rows: list[dict]) -> str:
    by_case: dict[str, dict[str, dict]] = {}
    for row in rows:
        if row["metric"] in ("Latency", "Unsupported claims"):
            continue  # summarised below, not a per-case column
        by_case.setdefault(row["case_id"], {})[row["metric"]] = row

    lines = [
        "## RAG evaluation — tracked metrics",
        "",
        "Advisory signals, judged by an LLM. They do not gate the build; the hard",
        "gates are groundedness and citing the expected source document, which are",
        "ordinary pytest assertions and fail the run on their own.",
        "",
        f"Ablation: {os.getenv('EVAL_ABLATION', '').strip() or 'none (full pipeline)'}",
        "",
        "| Case | " + " | ".join(METRIC_COLUMNS) + " | Tier (three-tier) |",
        "| --- | " + " | ".join("---" for _ in METRIC_COLUMNS) + " | --- |",
    ]
    for case_id in sorted(by_case):
        cells = [_cell(by_case[case_id].get(metric)) for metric in METRIC_COLUMNS]
        tier_row = by_case[case_id].get("Tier")
        tier = (tier_row or {}).get("label") or "–"
        lines.append(f"| {case_id} | " + " | ".join(cells) + f" | {tier} |")

    lines += ["", "| Metric | Below threshold | Mean |", "| --- | --- | --- |"]
    for metric in METRIC_COLUMNS:
        scores = [r["score"] for r in rows if r["metric"] == metric and r["score"] is not None]
        if not scores:
            lines.append(f"| {metric} | – | – |")
            continue
        threshold = next(r["threshold"] for r in rows if r["metric"] == metric)
        below = sum(1 for s in scores if s < threshold)
        lines.append(f"| {metric} | {below} of {len(scores)} | {statistics.mean(scores):.3f} |")

    # One invented sentence in a long answer barely moves the Faithfulness
    # ratio, so count the answers that contain one at all.
    unsupported = [r for r in rows if r["metric"] == "Unsupported claims" and r["score"] is not None]
    if unsupported:
        flagged = sorted(r["case_id"] for r in unsupported if r["score"] > 0)
        lines += [
            "",
            f"Answers with an unsupported claim: {len(flagged)} of {len(unsupported)}"
            + (f" ({', '.join(flagged)})" if flagged else ""),
        ]

    latencies = sorted(r["score"] for r in rows if r["metric"] == "Latency" and r["score"] is not None)
    if latencies:
        def pct(p: float) -> float:
            return latencies[max(0, min(len(latencies) - 1, math.ceil(p / 100 * len(latencies)) - 1))]

        lines += [
            "",
            f"Pipeline latency over {len(latencies)} questions (graph only, no cache): "
            f"p50 {pct(50) / 1000:.1f} s, p95 {pct(95) / 1000:.1f} s, max {latencies[-1] / 1000:.1f} s",
        ]

    sep = separation(rows)
    lines += [
        "",
        f"Tier separation (Faithfulness): n={sep['n']}, n_check={sep['n_check']}, "
        f"below_total={sep['below_total']}, below_check={sep['below_check']}, "
        f"expected_check={sep['expected_check']:.2f}, margin={sep['margin']:.2f}, "
        f"passes={sep['passes']}",
    ]

    errors = [r for r in rows if r["error"]]
    if errors:
        lines += ["", f"{len(errors)} judge call(s) failed and were skipped:", ""]
        lines += [f"- `{r['case_id']}` / {r['metric']}: {r['error']}" for r in errors]
    return "\n".join(lines)


def pytest_sessionfinish(session, exitstatus) -> None:
    recorder = getattr(session, "metric_recorder", None)
    if recorder is None or not recorder.rows:
        return
    report = _render(recorder.rows)

    # Every score with the judge's reason, for reading why a case scored low.
    # The markdown report has no room for reasons; this file does.
    json_path = os.getenv("EVAL_REPORT_JSON")
    if json_path:
        Path(json_path).write_text(json.dumps(recorder.rows, indent=1), encoding="utf-8")

    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as handle:
            handle.write(report + "\n")

    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line("")
        reporter.write_line(report)


@pytest.fixture(scope="session")
def judge_model():
    return AmazonBedrockModel(
        model=(
            os.getenv("EVAL_JUDGE_MODEL_ID")
            or os.getenv("CHAT_MODEL_ID")
            or "us.anthropic.claude-haiku-4-5-20251001-v1:0"
        ),
        region=os.getenv("AWS_REGION") or "us-east-1",
        # DeepEval sends inferenceConfig={**generation_kwargs} and defaults that
        # to {}, so with nothing passed Bedrock applies the model's own default
        # temperature of 1.0 and every verdict is a fresh sample. The pipeline
        # being measured runs at temperature 0; the judge measuring it should
        # too, or its sampling noise is attributed to the code under test.
        generation_kwargs={"temperature": 0},
    )

