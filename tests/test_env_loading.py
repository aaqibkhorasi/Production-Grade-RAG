"""`.env` is loaded by process entry points, never as a side effect of an import.

Tests import the app; if an import loaded `.env`, real keys there would make
`pytest` build Langfuse clients and call billed APIs.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from config import env
from pipeline import observability

REPO = Path(__file__).resolve().parent.parent

_IMPORT_PROBE = textwrap.dedent(
    """
    import importlib.util, os, sys
    from pathlib import Path

    import dotenv

    # Any load_dotenv call, whatever path it was given, loads the sentinel file.
    real = dotenv.load_dotenv
    dotenv.load_dotenv = lambda *a, **k: real(Path.cwd() / ".env")

    import api.main  # noqa: F401
    import pipeline.observability  # noqa: F401
    spec = importlib.util.spec_from_file_location("export_feedback_cases", sys.argv[1])
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    print("SENTINEL" in os.environ)
    """
)


def test_importing_the_app_does_not_load_dotenv(tmp_path):
    (tmp_path / ".env").write_text("SENTINEL=loaded\n")
    child_env = {k: v for k, v in os.environ.items() if k != "SENTINEL"}
    child_env["PYTHONPATH"] = str(REPO)
    out = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE, str(REPO / "scripts" / "export_feedback_cases.py")],
        cwd=tmp_path,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "False"


def test_load_env_reads_the_given_file_without_overriding(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("ENV_TEST_NEW=from-file\nENV_TEST_SET=from-file\n")
    monkeypatch.delenv("ENV_TEST_NEW", raising=False)
    monkeypatch.setenv("ENV_TEST_SET", "from-shell")

    env.load_env(path)

    assert os.environ["ENV_TEST_NEW"] == "from-file"
    assert os.environ["ENV_TEST_SET"] == "from-shell"
    monkeypatch.delenv("ENV_TEST_NEW")


def test_load_env_in_a_test_never_reads_the_real_dotenv():
    # tests/conftest.py redirects the default path for every test.
    assert env.ENV_FILE != REPO / ".env"
    assert not env.ENV_FILE.exists()


def test_lifespan_loads_env_before_checking_masking(monkeypatch):
    from fastapi.testclient import TestClient

    import api.main

    calls = []
    monkeypatch.setattr(api.main, "load_env", lambda: calls.append("load_env"))
    monkeypatch.setattr(api.main, "masking_mode", lambda: calls.append("masking_mode"))
    with TestClient(api.main.app):
        pass
    assert calls == ["load_env", "masking_mode"]


def test_git_sha_is_read_at_call_time(monkeypatch):
    monkeypatch.setenv("GIT_SHA", "abc1234")
    assert observability.git_sha() == "abc1234"
    monkeypatch.delenv("GIT_SHA")
    assert observability.git_sha() == "unknown"


# --- pytest isolation (tests/conftest.py) -------------------------------------

_ISOLATION_PROBE = textwrap.dedent(
    """
    import os

    from pipeline import observability


    def test_probe():
        assert "LANGFUSE_PUBLIC_KEY" not in os.environ
        assert "PII_GUARDRAIL_ID" not in os.environ
        assert isinstance(observability.start_trace("0" * 32), observability.NoopTrace)
    """
)


def test_tracing_keys_in_the_environment_do_not_reach_tests(tmp_path):
    """Keys exported in the shell (or loaded from .env) are invisible to tests."""
    (tmp_path / "conftest.py").write_text((REPO / "tests" / "conftest.py").read_text())
    (tmp_path / "test_probe.py").write_text(_ISOLATION_PROBE)
    child_env = dict(os.environ)
    child_env.update(
        PYTHONPATH=str(REPO),
        LANGFUSE_PUBLIC_KEY="pk-lf-real-looking",
        LANGFUSE_SECRET_KEY="sk-lf-real-looking",
        PII_GUARDRAIL_ID="gr-real-looking",
    )
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)],
        cwd=tmp_path,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert out.returncode == 0, out.stdout[-3000:]
    assert "1 passed" in out.stdout


def test_isolation_fixture_blocks_real_clients(monkeypatch):
    """A test that sets keys but forgets to install a fake factory gets no client."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    with pytest.raises(RuntimeError):
        observability.client_factory()
    assert isinstance(observability.start_trace("0" * 32), observability.NoopTrace)
