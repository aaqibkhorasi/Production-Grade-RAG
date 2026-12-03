"""Load `.env` into the process environment -- from entry points only.

Never call this at import time: tests import the app, and real keys in `.env`
would then make an offline `pytest` build Langfuse clients and call billed
APIs. The served app (FastAPI lifespan), the command-line entry points and
the `pytest eval/` session call it explicitly.
"""

from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def load_env(path: Path | None = None) -> None:
    """Load `path` (default: the repo's `.env`). Variables already set win."""
    load_dotenv(path or ENV_FILE, override=False)
