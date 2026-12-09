import pytest

from pipeline import cache as cache_mod
from pipeline import grounding_gate, programs, rerank, retrieve
from pipeline.cache import (
    ResponseCache,
    cache_enabled,
    cache_key,
    index_fingerprint,
    normalise_question,
)


def test_normalise_question():
    assert normalise_question("  What is   the FEE?? ") == normalise_question("what is the fee")
    assert normalise_question("ﬁee") == normalise_question("fiee")


def _set_env(name, value):
    return lambda mp, tmp: mp.setenv(name, value)


def _set_attr(module, name, value):
    return lambda mp, tmp: mp.setattr(module, name, value)


def _other_prompts(mp, tmp):
    other = tmp / "prompts.yaml"
    other.write_text("different: prompts\n")
    mp.setattr(cache_mod, "_PROMPTS_PATH", other)


# One entry per component listed in pipeline.cache.cache_key.
KEY_COMPONENTS = {
    "chat_model": _set_env("CHAT_MODEL_ID", "model-b"),
    "embedding_model": _set_env("EMBEDDING_MODEL_ID", "embed-b"),
    "embedding_provider": _set_env("EMBEDDING_PROVIDER", "ollama"),
    "rerank_model": _set_attr(rerank, "RERANK_MODEL_ID", "rerank-b"),
    "prompts": _other_prompts,
    "top_k": _set_attr(retrieve, "TOP_K", retrieve.TOP_K + 1),
    "candidate_k": _set_attr(retrieve, "CANDIDATE_K", retrieve.CANDIDATE_K + 1),
    "relevance_ratio": _set_attr(retrieve, "RELEVANCE_RATIO", 0.5),
    "cross_source_tie_ratio": _set_attr(retrieve, "CROSS_SOURCE_TIE_RATIO", 0.5),
    "gate_threshold": _set_attr(grounding_gate, "GROUNDING_GATE_THRESHOLD", grounding_gate.GROUNDING_GATE_THRESHOLD + 0.1),
    "rewrite_mode": _set_env("REWRITE_MODE", "always"),
    "program_patterns": _set_attr(programs, "PROGRAM_PATTERNS", {"WCP": "other"}),
}


def test_cache_key_normalises_the_question_and_changes_with_the_fingerprint():
    base = cache_key("what is the fee?", "fp1")
    assert cache_key("What is the fee", "fp1") == base
    assert cache_key("what is the cost?", "fp1") != base
    assert cache_key("what is the fee?", "fp2") != base


@pytest.mark.parametrize("component", sorted(KEY_COMPONENTS))
def test_cache_key_changes_with_each_component(component, monkeypatch, tmp_path):
    monkeypatch.setenv("CHAT_MODEL_ID", "model-a")
    monkeypatch.setenv("EMBEDDING_MODEL_ID", "embed-a")
    monkeypatch.setenv("REWRITE_MODE", "off")
    base = cache_key("what is the fee?", "fp1")
    KEY_COMPONENTS[component](monkeypatch, tmp_path)
    assert cache_key("what is the fee?", "fp1") != base


def test_lru_eviction():
    c = ResponseCache(max_entries=2, ttl_seconds=100)
    c.put("a", {"v": 1})
    c.put("b", {"v": 2})
    assert c.get("a") == {"v": 1}
    c.put("c", {"v": 3})
    assert c.get("b") is None
    assert c.get("a") == {"v": 1}
    assert c.get("c") == {"v": 3}


def test_ttl_expiry():
    now = [0.0]
    c = ResponseCache(max_entries=5, ttl_seconds=10, clock=lambda: now[0])
    c.put("a", {"v": 1})
    now[0] = 9
    assert c.get("a") == {"v": 1}
    now[0] = 11
    assert c.get("a") is None
    assert len(c) == 0


def test_get_returns_copy():
    c = ResponseCache(max_entries=5, ttl_seconds=10)
    src = {"items": [1]}
    c.put("a", src)
    src["items"].append(9)
    got = c.get("a")
    got["items"].append(2)
    assert c.get("a") == {"items": [1]}


class _Coll:
    def __init__(self, ids):
        self._ids = ids

    def count(self):
        return len(self._ids)

    def get(self, include=None):
        return {"ids": self._ids}


class _BrokenColl:
    def get(self, include=None):
        raise RuntimeError("down")

    def count(self):
        raise RuntimeError("down")


def test_index_fingerprint():
    assert index_fingerprint(_Coll(["b", "a"])) == index_fingerprint(_Coll(["a", "b"]))
    assert index_fingerprint(_Coll(["a"])) != index_fingerprint(_Coll(["a", "b"]))
    assert index_fingerprint(_BrokenColl()) is None


def test_index_fingerprint_is_none_for_an_empty_index():
    assert index_fingerprint(_Coll([])) is None


def test_cache_enabled_env(monkeypatch):
    monkeypatch.delenv("CACHE_ENABLED", raising=False)
    assert cache_enabled() is True
    for v in ("off", "OFF", "0", "false", "No"):
        monkeypatch.setenv("CACHE_ENABLED", v)
        assert cache_enabled() is False
    monkeypatch.setenv("CACHE_ENABLED", "on")
    assert cache_enabled() is True


def test_get_response_cache_singleton_from_env(monkeypatch):
    monkeypatch.setattr(cache_mod, "_cache", None)
    monkeypatch.setenv("CACHE_MAX_ENTRIES", "3")
    monkeypatch.setenv("CACHE_TTL_SECONDS", "7")
    c = cache_mod.get_response_cache()
    assert c is cache_mod.get_response_cache()
    assert c.max_entries == 3 and c.ttl_seconds == 7


@pytest.mark.parametrize("value", ["true", "1", "YES", " on "])
def test_cache_enabled_accepts_true_spellings(monkeypatch, value):
    monkeypatch.setenv("CACHE_ENABLED", value)
    assert cache_enabled() is True


@pytest.mark.parametrize("value", ["false", "0", "No", "OFF"])
def test_cache_enabled_accepts_false_spellings(monkeypatch, value):
    monkeypatch.setenv("CACHE_ENABLED", value)
    assert cache_enabled() is False


def test_cache_enabled_rejects_garbage(monkeypatch):
    monkeypatch.setenv("CACHE_ENABLED", "maybe")
    with pytest.raises(ValueError, match="true"):
        cache_enabled()


@pytest.mark.parametrize("name", ["CACHE_MAX_ENTRIES", "CACHE_TTL_SECONDS"])
@pytest.mark.parametrize("value", ["0", "-5"])
def test_get_response_cache_rejects_non_positive(monkeypatch, name, value):
    monkeypatch.setattr(cache_mod, "_cache", None)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        cache_mod.get_response_cache()


def test_cache_key_changes_with_rewrite_mode(monkeypatch):
    monkeypatch.setenv("REWRITE_MODE", "off")
    off = cache_key("what is the fee?", "fp1")
    monkeypatch.setenv("REWRITE_MODE", "always")
    assert cache_key("what is the fee?", "fp1") != off
