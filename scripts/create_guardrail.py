"""One-time setup: create the PII guardrail and a version, print the env lines."""
import json
import os
import sys
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.env import load_env  # noqa: E402

SPEC = Path(__file__).resolve().parent.parent / "infra" / "guardrail.json"


def main() -> None:
    load_env()
    client = boto3.client("bedrock", region_name=os.getenv("AWS_REGION"))
    created = client.create_guardrail(**json.loads(SPEC.read_text()))
    guardrail_id = created["guardrailId"]
    version = client.create_guardrail_version(guardrailIdentifier=guardrail_id)["version"]
    print(f"PII_GUARDRAIL_ID={guardrail_id}")
    print(f"PII_GUARDRAIL_VERSION={version}")


if __name__ == "__main__":
    main()
