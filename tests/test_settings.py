import pytest
from unittest.mock import patch

from config.settings import get_chat_model, get_embedding_model


def _assert_bounded(config):
    assert config.connect_timeout == 5
    assert config.read_timeout == 30
    assert config.retries == {"total_max_attempts": 3, "mode": "standard"}


def test_get_chat_model_defaults_to_bedrock(monkeypatch):
    monkeypatch.delenv("MODEL_PROVIDER", raising=False)
    monkeypatch.delenv("CHAT_MODEL_ID", raising=False)
    with patch("config.settings.init_chat_model") as mock_init:
        get_chat_model()
        args, kwargs = mock_init.call_args
        assert args == ("us.anthropic.claude-haiku-4-5-20251001-v1:0",)
        assert kwargs["model_provider"] == "bedrock" and kwargs["temperature"] == 0
        _assert_bounded(kwargs["config"])


def test_get_chat_model_respects_provider_override(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "anthropic")
    monkeypatch.delenv("CHAT_MODEL_ID", raising=False)
    with patch("config.settings.init_chat_model") as mock_init:
        get_chat_model()
        mock_init.assert_called_once_with(
            "claude-3-5-sonnet-20241022",
            model_provider="anthropic",
            temperature=0,
        )


def test_get_embedding_model_defaults_to_bedrock(monkeypatch):
    monkeypatch.delenv("MODEL_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL_ID", raising=False)
    with patch("config.settings.BedrockEmbeddings") as mock_embeddings:
        get_embedding_model()
        kwargs = mock_embeddings.call_args.kwargs
        assert kwargs["model_id"] == "amazon.titan-embed-text-v2:0"
        _assert_bounded(kwargs["config"])


def test_get_embedding_model_follows_model_provider_by_default(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL_ID", raising=False)
    with patch("config.settings.OllamaEmbeddings") as mock_embeddings:
        get_embedding_model()
        mock_embeddings.assert_called_once_with(model="nomic-embed-text")


def test_get_embedding_model_respects_explicit_embedding_provider_override(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "bedrock")
    monkeypatch.delenv("EMBEDDING_MODEL_ID", raising=False)
    with patch("config.settings.BedrockEmbeddings") as mock_embeddings:
        get_embedding_model()
        kwargs = mock_embeddings.call_args.kwargs
        assert kwargs["model_id"] == "amazon.titan-embed-text-v2:0"
        _assert_bounded(kwargs["config"])


def test_get_embedding_model_openai_provider(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "openai")
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL_ID", raising=False)
    with patch("config.settings.OpenAIEmbeddings") as mock_embeddings:
        get_embedding_model()
        mock_embeddings.assert_called_once_with(model="text-embedding-3-small")


def test_chat_model_id_matches_provider_default_and_override(monkeypatch):
    from config.settings import chat_model_id

    monkeypatch.setenv("MODEL_PROVIDER", "openai")
    monkeypatch.delenv("CHAT_MODEL_ID", raising=False)
    assert chat_model_id() == "gpt-4o-mini"
    monkeypatch.setenv("CHAT_MODEL_ID", "custom")
    assert chat_model_id() == "custom"


def test_embedding_signature_names_provider_and_model(monkeypatch):
    from config.settings import embedding_signature

    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL_ID", raising=False)
    monkeypatch.setenv("MODEL_PROVIDER", "bedrock")
    assert embedding_signature() == "bedrock:amazon.titan-embed-text-v2:0"


def test_embedding_signature_changes_with_provider_even_for_the_same_model_id(monkeypatch):
    from config.settings import embedding_signature

    monkeypatch.setenv("EMBEDDING_MODEL_ID", "same-name")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")
    openai_sig = embedding_signature()
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    assert embedding_signature() != openai_sig


def test_bedrock_read_timeout_can_be_overridden(monkeypatch):
    from config.settings import bedrock_client_config

    monkeypatch.setenv("BEDROCK_READ_TIMEOUT_SECONDS", "90")
    assert bedrock_client_config().read_timeout == 90


@pytest.mark.parametrize("value", ["0", "-5", "soon"])
def test_bad_bedrock_read_timeout_is_rejected(monkeypatch, value):
    from config.settings import bedrock_client_config

    monkeypatch.setenv("BEDROCK_READ_TIMEOUT_SECONDS", value)
    with pytest.raises(ValueError, match="BEDROCK_READ_TIMEOUT_SECONDS"):
        bedrock_client_config()


def test_rerank_client_gets_the_bounded_config(monkeypatch):
    from pipeline import rerank

    monkeypatch.delenv("BEDROCK_READ_TIMEOUT_SECONDS", raising=False)
    with patch("pipeline.rerank.boto3.client") as make_client:
        make_client.return_value.meta.region_name = "us-east-1"
        make_client.return_value.rerank.return_value = {"results": []}
        rerank.rerank("q", [{"text": "a"}], top_k=1)
    _assert_bounded(make_client.call_args.kwargs["config"])
