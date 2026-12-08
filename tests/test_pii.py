import json
from pathlib import Path

import pytest

from pipeline import pii
from pipeline.pii import REDACTION_UNAVAILABLE, mask_text, masking_mode, regex_mask


class StubClient:
    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.calls = response, exc, []

    def apply_guardrail(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        return self.response


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("PII_GUARDRAIL_ID", "gr-123")
    monkeypatch.setenv("PII_GUARDRAIL_VERSION", "1")
    monkeypatch.delenv("PII_MASKING", raising=False)
    monkeypatch.delenv("LANGFUSE_TRACING_ENVIRONMENT", raising=False)


def test_regex_mask_replaces_ssn_ein_email_phone_card():
    assert regex_mask("SSN 123-45-6789") == "SSN [SSN]"
    assert regex_mask("EIN 12-3456789") == "EIN [EIN]"
    assert regex_mask("a.b@example.com") == "[EMAIL]"
    assert regex_mask("call (555) 123-4567") == "call [PHONE]"
    assert regex_mask("call 555-123-4567") == "call [PHONE]"
    assert regex_mask("card 4111 1111 1111 1111") == "card [CARD]"
    assert regex_mask("card 4111-1111-1111-1111") == "card [CARD]"
    assert regex_mask("4111111111111") == "[CARD]"


@pytest.mark.parametrize("text", ["10%", "$5,000,000", "13 CFR 121.103", "SOP 50 10 8.1"])
def test_regex_mask_leaves_ordinary_text(text):
    assert regex_mask(text) == text


def test_mask_text_returns_guardrail_output_when_intervened():
    c = StubClient({"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": "I'm {NAME}"}]})
    assert mask_text("I'm Jane", client=c) == "I'm {NAME}"
    call = c.calls[0]
    assert call["guardrailIdentifier"] == "gr-123"
    assert call["guardrailVersion"] == "1"
    # The guardrail anonymizes only on the OUTPUT side; on INPUT it returns NONE
    # and leaves names untouched (verified against the real guardrail).
    assert call["source"] == "OUTPUT"
    assert call["content"] == [{"text": {"text": "I'm Jane"}}]


def test_mask_text_applies_regex_after_guardrail():
    c = StubClient({"action": "NONE"})
    assert mask_text("SSN 123-45-6789", client=c) == "SSN [SSN]"


def test_mask_text_returns_input_when_no_intervention():
    assert mask_text("hello", client=StubClient({"action": "NONE"})) == "hello"


def test_mask_text_fails_closed_on_exception():
    assert mask_text("x", client=StubClient(exc=RuntimeError("boom"))) == REDACTION_UNAVAILABLE


def test_mask_text_fails_closed_on_unexpected_response():
    assert mask_text("x", client=StubClient({"action": "GUARDRAIL_INTERVENED"})) == REDACTION_UNAVAILABLE
    assert mask_text("x", client=StubClient({"action": "GUARDRAIL_INTERVENED", "outputs": []})) == REDACTION_UNAVAILABLE
    assert mask_text("x", client=StubClient({"action": "???"})) == REDACTION_UNAVAILABLE


def test_mask_text_fails_closed_without_guardrail_id(monkeypatch):
    monkeypatch.delenv("PII_GUARDRAIL_ID")
    c = StubClient({"action": "NONE"})
    assert mask_text("x", client=c) == REDACTION_UNAVAILABLE
    assert c.calls == []


def test_masking_off_outside_ci_raises(monkeypatch):
    monkeypatch.setenv("PII_MASKING", "off")
    with pytest.raises(RuntimeError):
        masking_mode()


def test_masking_off_in_ci_uses_regex_only(monkeypatch):
    monkeypatch.setenv("PII_MASKING", "off")
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "ci")
    c = StubClient({"action": "NONE"})
    assert masking_mode() == "off"
    assert mask_text("SSN 123-45-6789", client=c) == "SSN [SSN]"
    assert c.calls == []


def test_masking_mode_default_is_guardrail():
    assert masking_mode() == "guardrail"


def test_guardrail_json_lists_required_entities_and_ein_regex():
    spec = json.loads((Path(pii.__file__).resolve().parent.parent / "infra" / "guardrail.json").read_text())
    assert spec["name"] == "sba-assistant-pii"
    cfg = spec["sensitiveInformationPolicyConfig"]
    assert {e["type"] for e in cfg["piiEntitiesConfig"]} == {
        "NAME", "ADDRESS", "EMAIL", "PHONE", "US_SOCIAL_SECURITY_NUMBER", "US_BANK_ACCOUNT_NUMBER",
        "US_BANK_ROUTING_NUMBER", "CREDIT_DEBIT_CARD_NUMBER", "US_INDIVIDUAL_TAX_IDENTIFICATION_NUMBER",
    }
    assert all(e["action"] == "ANONYMIZE" for e in cfg["piiEntitiesConfig"])
    assert cfg["regexesConfig"][0]["name"] == "EIN"
    assert cfg["regexesConfig"][0]["pattern"] == r"\b\d{2}-\d{7}\b"
    assert spec["blockedInputMessaging"] == spec["blockedOutputsMessaging"] == "[blocked]"
    assert "contentPolicyConfig" not in spec and "topicPolicyConfig" not in spec and "wordPolicyConfig" not in spec


def test_real_client_has_short_timeouts_and_no_retries(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    cfg = pii._build_client("us-east-1").meta.config
    assert cfg.connect_timeout == 1
    assert cfg.read_timeout == 2
    assert cfg.retries["total_max_attempts"] == 1


def test_regex_order_matters_card_before_phone_ssn_ein():
    # A phone-first order would split these card numbers.
    assert regex_mask("4111 555 123 4567 123") == "[CARD]"
    assert regex_mask("4111-1111-1111-1111") == "[CARD]"
    # SSN/EIN/phone each keep their own label.
    assert regex_mask("123-45-6789, 12-3456789, 555-123-4567") == "[SSN], [EIN], [PHONE]"


def test_blank_guardrail_version_falls_back_to_draft(monkeypatch):
    monkeypatch.setenv("PII_GUARDRAIL_VERSION", "")
    c = StubClient({"action": "NONE"})
    mask_text("hello", client=c)
    assert c.calls[0]["guardrailVersion"] == "DRAFT"


def test_mask_text_reuses_a_successful_result_for_the_same_text():
    c = StubClient({"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": "I'm {NAME}"}]})
    assert mask_text("I'm Jane", client=c) == "I'm {NAME}"
    assert mask_text("I'm Jane", client=c) == "I'm {NAME}"
    assert len(c.calls) == 1


def test_mask_text_does_not_reuse_a_failure():
    failing = StubClient(exc=RuntimeError("boom"))
    assert mask_text("I'm Jane", client=failing) == REDACTION_UNAVAILABLE
    ok = StubClient({"action": "NONE"})
    assert mask_text("I'm Jane", client=ok) == "I'm Jane"
    assert len(ok.calls) == 1


def test_mask_text_reuse_is_scoped_to_the_guardrail_version(monkeypatch):
    c = StubClient({"action": "NONE"})
    mask_text("hello", client=c)
    monkeypatch.setenv("PII_GUARDRAIL_VERSION", "2")
    mask_text("hello", client=c)
    assert len(c.calls) == 2


def test_mask_cache_is_bounded():
    c = StubClient({"action": "NONE"})
    for i in range(pii.MASK_CACHE_SIZE + 5):
        mask_text(f"text {i}", client=c)
    assert len(pii._mask_cache) == pii.MASK_CACHE_SIZE
