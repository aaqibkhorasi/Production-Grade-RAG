# Deployment notes

Least-privilege IAM for running this app. The README's "Before deploying publicly" section links here.

## Policies

Two policy files, with placeholders:

| File | For | Grants |
| --- | --- | --- |
| [`infra/iam/runtime-policy.json`](../infra/iam/runtime-policy.json) | The running app (and local development) | Haiku through the `us.` inference profile, Titan embeddings, Cohere rerank, `ApplyGuardrail` on the PII guardrail |
| [`infra/iam/ci-eval-policy.json`](../infra/iam/ci-eval-policy.json) | The CI `eval` job | The same, without `ApplyGuardrail` (CI runs with `PII_MASKING=off`). The DeepEval judge, `eval/test_judge_cases.py` and `eval/test_faithfulness_judge.py` use the same Haiku profile. |

Placeholders: `<ACCOUNT>` is the AWS account id and `<PII_GUARDRAIL_ID>` is the id printed by `scripts/create_guardrail.py`. The Haiku `us.` inference profile can route to us-east-1, us-east-2 and us-west-2, so the foundation-model ARN is listed for each of those regions. Model ids come from `config/settings.py` and `pipeline/rerank.py`; if you override `CHAT_MODEL_ID` or `EMBEDDING_MODEL_ID`, change the ARNs to match. Adjust the region in the ARNs if you do not run in us-east-1.

Both were checked with IAM Access Analyzer (`validate-policy`, no findings) and the IAM policy simulator: every call the app makes is allowed, while other models, `CreateGuardrail`, IAM and S3 are denied, and the CI policy denies `ApplyGuardrail`.

`bedrock:Rerank` is written with `Resource: "*"` because it was not confirmed to support resource-level scoping. The model it can rerank with is still limited by the `InvokeModel` statement on `cohere.rerank-v3-5:0`.

## Replace the admin key

If `.env` or the GitHub secrets hold keys for a user with `AdministratorAccess`, replace them. Anything that can read `.env`, or any workflow that can read the secrets, would otherwise hold full control of the account.

Run these from an admin session (console CloudShell, or a short-lived SSO profile) that is not the key stored in `.env`.

1. Fill in the placeholders:

   ```bash
   ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
   GUARDRAIL=<PII_GUARDRAIL_ID>
   for f in runtime ci-eval; do
     sed -e "s/<ACCOUNT>/${ACCOUNT}/g" -e "s/<PII_GUARDRAIL_ID>/${GUARDRAIL}/g" \
       infra/iam/${f}-policy.json > /tmp/${f}-policy.json
   done
   ```

2. Create one user per principal, each with only its policy:

   ```bash
   aws iam create-user --user-name sba-rag-app
   aws iam put-user-policy --user-name sba-rag-app --policy-name sba-rag-runtime \
     --policy-document file:///tmp/runtime-policy.json

   aws iam create-user --user-name sba-rag-ci
   aws iam put-user-policy --user-name sba-rag-ci --policy-name sba-rag-ci-eval \
     --policy-document file:///tmp/ci-eval-policy.json
   ```

3. Create a key for each and put it where it is used:

   ```bash
   aws iam create-access-key --user-name sba-rag-app   # -> AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY in .env
   aws iam create-access-key --user-name sba-rag-ci    # -> the GitHub secrets below
   gh secret set AWS_ACCESS_KEY_ID      # paste the sba-rag-ci key id
   gh secret set AWS_SECRET_ACCESS_KEY  # paste the sba-rag-ci secret
   ```

4. Check that both work before removing anything:
   - Locally: `python -m ingestion.orchestrator`, then ask one question in the UI with `PII_MASKING=on`.
   - CI: re-run the latest CI run on `main` (`gh run rerun <id>`) and confirm the `eval` job passes.

5. Deactivate the old admin key, then delete it once nothing has broken for a few days:

   ```bash
   aws iam update-access-key --user-name <admin-user> --access-key-id <old-key-id> --status Inactive
   aws iam delete-access-key --user-name <admin-user> --access-key-id <old-key-id>
   ```

The source-watch workflow needs no AWS access: it only downloads, commits and opens a PR, and the eval runs in CI with the CI key.

## Separate principals

- **Runtime:** in a real deployment, an instance or task role carrying `runtime-policy.json` instead of static keys in `.env`.
- **CI eval:** `ci-eval-policy.json`. Better than a long-lived key: GitHub OIDC with `aws-actions/configure-aws-credentials` and a role whose trust policy only accepts this repository.
- **One-time guardrail setup:** `bedrock:CreateGuardrail` and `bedrock:CreateGuardrailVersion` (used by `scripts/create_guardrail.py`). Run it from the admin session, not a key stored in `.env`.
- Do not use `AdministratorAccess` for the app, CI or anything else that runs after setup.
