"""Keep the offline suite offline, whatever the shell or `.env` holds.

Tracing and masking switch on from environment variables. A developer with
real keys exported (or a test that runs the app's lifespan, which loads
`.env`) would otherwise have `pytest` export traces to a real Langfuse
project and make billed ApplyGuardrail calls.
"""

import os
from pathlib import Path

import pytest

from config import env
from api import limits
from pipeline import observability, pii

# Tests that call POST /ingest send this; see tests/test_api.py.
TEST_INGEST_TOKEN = "t" * 32

_ISOLATED_VARS = (
    "PII_MASKING",
    "LANGFUSE_TRACING_ENVIRONMENT",
    "GIT_SHA",
    "REWRITE_MODE",
    "INGEST_TOKEN",
    "QUERY_RATE_LIMIT_PER_MINUTE",
    "FEEDBACK_RATE_LIMIT_PER_MINUTE",
    "MAX_CONCURRENT_QUERIES",
    "BEDROCK_READ_TIMEOUT_SECONDS",
)
_ISOLATED_PREFIXES = ("LANGFUSE_", "PII_GUARDRAIL_")


def _no_real_client():
    raise RuntimeError("tests must install a fake observability.client_factory")


@pytest.fixture(autouse=True)
def _offline_environment(monkeypatch, tmp_path_factory):
    for name in list(os.environ):
        if name in _ISOLATED_VARS or name.startswith(_ISOLATED_PREFIXES):
            monkeypatch.delenv(name)
    # The lifespan and script entry points call load_env(); point it at a
    # file that does not exist so the real .env never reaches a test.
    monkeypatch.setattr(env, "ENV_FILE", Path(tmp_path_factory.getbasetemp()) / "no-such.env")
    monkeypatch.setattr(observability, "client_factory", _no_real_client)
    monkeypatch.setattr(observability, "_client_cache", None)
    pii.clear_mask_cache()
    monkeypatch.setenv("INGEST_TOKEN", TEST_INGEST_TOKEN)
    limits.query_limiter.reset()
    limits.feedback_limiter.reset()
    yield
