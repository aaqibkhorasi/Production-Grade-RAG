import logging
import os
import re
from typing import Literal

import boto3
from botocore.config import Config

REDACTION_UNAVAILABLE = "[redaction unavailable]"

logger = logging.getLogger(__name__)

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
        if client is None:
            client = _build_client()
        response = client.apply_guardrail(
            guardrailIdentifier=guardrail_id,
            guardrailVersion=os.getenv("PII_GUARDRAIL_VERSION") or "DRAFT",  # blank counts as unset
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
        return regex_mask(masked)
    except Exception as exc:  # fail closed; never log the text itself
        logger.warning("PII masking failed: %s", type(exc).__name__)
        return REDACTION_UNAVAILABLE
