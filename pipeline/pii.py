import hashlib
import logging
import os
import re
import threading
from collections import OrderedDict
from typing import Literal

import boto3
from botocore.config import Config

REDACTION_UNAVAILABLE = "[redaction unavailable]"

logger = logging.getLogger(__name__)

# Successful guardrail results, keyed by a hash of the text and the guardrail
# that masked it. A cached answer is masked again every time it is served (for
# its trace); this makes that free. Only masked text is held, never the input,
# and failures are not kept so a transient error is retried next time.
MASK_CACHE_SIZE = 1000
_mask_cache: "OrderedDict[str, str]" = OrderedDict()
_mask_cache_lock = threading.Lock()


def clear_mask_cache() -> None:
    with _mask_cache_lock:
        _mask_cache.clear()


def _mask_cache_key(text: str, guardrail_id: str, version: str) -> str:
    return hashlib.sha256(f"{guardrail_id}\x00{version}\x00{text}".encode("utf-8")).hexdigest()

# Order matters: longer/more specific shapes first so a card number is not
# partially eaten by the phone pattern, and SSN/EIN are not read as phones.
_PATTERNS = [
    (re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])"), "[CARD]"),
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\b\d{2}-\d{7}\b"), "[EIN]"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    (re.compile(r"(?<![\d-])(?:\+?1[ .-]?)?(?:\(\d{3}\)\s?|\d{3}[ .-])\d{3}[ .-]\d{4}(?!\d)"), "[PHONE]"),
]


def regex_mask(text: str) -> str:
    for pattern, label in _PATTERNS:
        text = pattern.sub(label, text)
    return text


def masking_mode() -> Literal["guardrail", "off"]:
    mode = os.getenv("PII_MASKING", "on").strip().lower()
    if mode == "off":
        if os.getenv("LANGFUSE_TRACING_ENVIRONMENT") != "ci":
            raise RuntimeError("PII_MASKING=off is only allowed when LANGFUSE_TRACING_ENVIRONMENT=ci")
        return "off"
    return "guardrail"


def _build_client(region_name: str | None = None):
    # One attempt total (no retries), ~3 s worst case.
    return boto3.client(
        "bedrock-runtime",
        region_name=region_name or os.getenv("AWS_REGION"),
        config=Config(connect_timeout=1, read_timeout=2, retries={"total_max_attempts": 1, "mode": "standard"}),
    )


def mask_text(text: str, client=None) -> str:
    """Mask personal data before text leaves the system. Fails closed."""
    try:
        if masking_mode() == "off":
            return regex_mask(text)
        guardrail_id = os.getenv("PII_GUARDRAIL_ID")
        if not guardrail_id:
            return REDACTION_UNAVAILABLE
        version = os.getenv("PII_GUARDRAIL_VERSION") or "DRAFT"  # blank counts as unset
        key = _mask_cache_key(text, guardrail_id, version)
        with _mask_cache_lock:
            if key in _mask_cache:
                _mask_cache.move_to_end(key)
                return _mask_cache[key]
        if client is None:
            client = _build_client()
        response = client.apply_guardrail(
            guardrailIdentifier=guardrail_id,
            guardrailVersion=version,
            # ANONYMIZE in the sensitive-information policy applies to the OUTPUT
            # side only: sent as INPUT, the guardrail answers NONE and returns the
            # text untouched. We are masking text, not guarding a prompt, so OUTPUT.
            source="OUTPUT",
            content=[{"text": {"text": text}}],
        )
        action = response.get("action")
        if action == "GUARDRAIL_INTERVENED":
            outputs = response.get("outputs")
            if not outputs or not outputs[0].get("text"):
                return REDACTION_UNAVAILABLE
            masked = outputs[0]["text"]
        elif action == "NONE":
            masked = text
        else:
            return REDACTION_UNAVAILABLE
        result = regex_mask(masked)
        with _mask_cache_lock:
            _mask_cache[key] = result
            _mask_cache.move_to_end(key)
            while len(_mask_cache) > MASK_CACHE_SIZE:
                _mask_cache.popitem(last=False)
        return result
    except Exception as exc:  # fail closed; never log the text itself
        logger.warning("PII masking failed: %s", type(exc).__name__)
        return REDACTION_UNAVAILABLE
