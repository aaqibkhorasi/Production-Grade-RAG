# Deployment notes

Least-privilege IAM for running this app. The README's "Before deploying publicly" section links here.

## Runtime policy

Placeholders: `<ACCOUNT>` is the AWS account id and `<PII_GUARDRAIL_ID>` is the id printed by `scripts/create_guardrail.py`. The Haiku `us.` inference profile can route to us-east-1, us-east-2 and us-west-2, so the foundation-model ARN is listed for each of those regions. Model ids come from `config/settings.py` and `pipeline/rerank.py`; if you override `CHAT_MODEL_ID` or `EMBEDDING_MODEL_ID`, change the ARNs to match.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ChatViaUsInferenceProfile",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": [
        "arn:aws:bedrock:us-east-1:<ACCOUNT>:inference-profile/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0",
        "arn:aws:bedrock:us-east-2::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0",
        "arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-haiku-4-5-20251001-v1:0"
      ]
    },
    {
      "Sid": "EmbeddingsAndRerankModel",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": [
        "arn:aws:bedrock:us-east-1::foundation-model/amazon.titan-embed-text-v2:0",
        "arn:aws:bedrock:us-east-1::foundation-model/cohere.rerank-v3-5:0"
      ]
    },
    { "Sid": "Rerank", "Effect": "Allow", "Action": "bedrock:Rerank", "Resource": "*" },
    {
      "Sid": "PiiGuardrail",
      "Effect": "Allow",
      "Action": "bedrock:ApplyGuardrail",
      "Resource": "arn:aws:bedrock:us-east-1:<ACCOUNT>:guardrail/<PII_GUARDRAIL_ID>"
    }
  ]
}
```

Notes:

- `bedrock:Rerank` is written with `Resource: "*"` because it was not confirmed to support resource-level scoping. Check the IAM service authorization reference for Amazon Bedrock and narrow it if it does.
- Adjust the region in the ARNs if you do not run in us-east-1.
- Do not use `AdministratorAccess` for the app, CI or anything else that runs after setup.

## Separate principals

- **Runtime:** an instance or task role carrying the policy above, not static keys in `.env`.
- **CI eval:** the same policy without `ApplyGuardrail` (CI sets `PII_MASKING=off`). The DeepEval judge uses the same Haiku profile. Prefer GitHub OIDC with `aws-actions/configure-aws-credentials` over long-lived access-key secrets.
- **One-time guardrail setup:** `bedrock:CreateGuardrail` and `bedrock:CreateGuardrailVersion` (used by `scripts/create_guardrail.py`). Run it from an admin session that is not stored in `.env`.
