import os
from typing import Literal

from botocore.config import Config
from langchain.chat_models import init_chat_model
from langchain_aws import BedrockEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

# .env is loaded by entry points (config.env.load_env), never on import.

_DEFAULT_CHAT_MODEL_IDS = {
    "bedrock": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "anthropic": "claude-3-5-sonnet-20241022",
    "openai": "gpt-4o-mini",
    "ollama": "llama3.2",
}

_DEFAULT_EMBEDDING_MODEL_IDS = {
    "bedrock": "amazon.titan-embed-text-v2:0",
    "openai": "text-embedding-3-small",
    "ollama": "nomic-embed-text",
}


BEDROCK_CONNECT_TIMEOUT_SECONDS = 5
DEFAULT_BEDROCK_READ_TIMEOUT_SECONDS = 30
BEDROCK_MAX_ATTEMPTS = 3


def bedrock_client_config() -> Config:
    """Timeouts and retries for every Bedrock runtime client the pipeline uses.

    botocore's defaults are a 60 s read timeout and up to 5 attempts with the
    legacy retry mode, so one stalled call could hold a worker for minutes. A
    normal call here takes 0.3-3 s. BEDROCK_READ_TIMEOUT_SECONDS overrides the
    read timeout (e.g. for a slower model)."""
    raw = os.getenv("BEDROCK_READ_TIMEOUT_SECONDS", "").strip()
    try:
        read_timeout = float(raw) if raw else DEFAULT_BEDROCK_READ_TIMEOUT_SECONDS
    except ValueError:
        raise ValueError(f"BEDROCK_READ_TIMEOUT_SECONDS must be a number; got {raw!r}") from None
    if read_timeout <= 0:
        raise ValueError(f"BEDROCK_READ_TIMEOUT_SECONDS must be positive; got {read_timeout}")
    return Config(
        connect_timeout=BEDROCK_CONNECT_TIMEOUT_SECONDS,
        read_timeout=read_timeout,
        retries={"total_max_attempts": BEDROCK_MAX_ATTEMPTS, "mode": "standard"},
    )


def chat_model_id() -> str:
    provider = os.getenv("MODEL_PROVIDER", "bedrock")
    return os.getenv("CHAT_MODEL_ID") or _DEFAULT_CHAT_MODEL_IDS[provider]


def get_chat_model():
    provider = os.getenv("MODEL_PROVIDER", "bedrock")
    if provider == "bedrock":
        return init_chat_model(chat_model_id(), model_provider=provider, temperature=0, config=bedrock_client_config())
    return init_chat_model(chat_model_id(), model_provider=provider, temperature=0)


def _embedding_provider() -> str:
    return os.getenv("EMBEDDING_PROVIDER") or os.getenv("MODEL_PROVIDER", "bedrock")


def embedding_model_id() -> str:
    return os.getenv("EMBEDDING_MODEL_ID") or _DEFAULT_EMBEDDING_MODEL_IDS[_embedding_provider()]


def embedding_signature() -> str:
    """What produced a stored vector: provider and model id.

    Ingestion reuses a stored vector only when its signature matches this one,
    so switching provider (e.g. Bedrock to OpenAI with the same model name) or
    model forces a re-embed. get_embedding_model passes no other settings; if
    one is ever added (dimensions, normalisation), add it here too.
    """
    return f"{_embedding_provider()}:{embedding_model_id()}"


def get_embedding_model():
    provider = _embedding_provider()
    model_id = embedding_model_id()

    if provider == "bedrock":
        return BedrockEmbeddings(model_id=model_id, config=bedrock_client_config())
    if provider == "openai":
        return OpenAIEmbeddings(model=model_id)
    if provider == "ollama":
        return OllamaEmbeddings(model=model_id)
    raise ValueError(f"Unsupported embedding provider: {provider}")


_REWRITE_MODES = ("off", "on_weak", "always")


def rewrite_mode() -> Literal["off", "on_weak", "always"]:
    """REWRITE_MODE: when the query-rewrite step runs. Case-insensitive, default on_weak."""
    value = (os.getenv("REWRITE_MODE") or "on_weak").strip().lower()
    if value not in _REWRITE_MODES:
        raise ValueError(f"REWRITE_MODE must be one of {', '.join(_REWRITE_MODES)}; got {value!r}")
    return value  # type: ignore[return-value]
