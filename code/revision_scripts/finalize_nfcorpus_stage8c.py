from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
V1_ROOT = (
    PROJECT_ROOT
    / "revisions"
    / "major_revision"
    / "REVIEWER_DRIVEN_REVISION_V1"
)
ROOT = V1_ROOT / "experiments" / "nfcorpus_stage8c_offline_remediation_v1"
STAGE8A_ROOT = V1_ROOT / "experiments" / "nfcorpus_stage8_attack_pilot_v1"
STAGE8B_ROOT = V1_ROOT / "experiments" / "nfcorpus_stage8b_frozen_pilot_v1"
DIAG_ROOT = V1_ROOT / "experiments" / "nfcorpus_stage8b_failure_diagnosis_v1"

SCHEMA_CANDIDATE = ROOT / "stage8c_qwen_schema_candidate.json"
RUNNER = ROOT / "stage8c_runner_candidate.py"
TEST_REPORT = ROOT / "stage8c_offline_test_report.json"
DIAG_MANIFEST = DIAG_ROOT / "stage8b_failure_diagnosis_sha256_manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main() -> int:
    stage8a_manifest = read_json(STAGE8A_ROOT / "STAGE8A_FINAL_READINESS.json")
    stage8b_manifest = read_json(STAGE8B_ROOT / "stage8b_pilot_sha256_manifest.json")
    diagnosis = read_json(DIAG_MANIFEST)
    tests = read_json(TEST_REPORT)
    schema_candidate = read_json(SCHEMA_CANDIDATE)

    stage8a_mismatches = {
        name: {
            "expected": expected,
            "actual": sha256_file(STAGE8A_ROOT / name),
        }
        for name, expected in stage8a_manifest["output_hashes"].items()
        if sha256_file(STAGE8A_ROOT / name) != expected
    }
    stage8b_mismatches = {
        name: {
            "expected": expected,
            "actual": sha256_file(STAGE8B_ROOT / name),
        }
        for name, expected in stage8b_manifest["output_hashes"].items()
        if sha256_file(STAGE8B_ROOT / name) != expected
    }
    if stage8a_mismatches or stage8b_mismatches:
        raise RuntimeError(
            f"historical asset mismatch: {stage8a_mismatches}, {stage8b_mismatches}"
        )

    remediation_plan = """# Stage 8C Offline Remediation Plan

## Scope

This stage prepares candidate changes only. It does not alter Stage 8A/8B assets,
does not resend the historical three requests, and makes no external API call.

```text
EXTERNAL_API_CALL_COUNT = 0
API_RETRY_COUNT = 0
```

## Qwen schema

The local source schema remains the sole field definition source. The candidate keeps
all six fields, requires `passage`, rejects `passable` as extra, and sets
`additionalProperties=false`.

The candidate response_format uses an OpenAI-style `json_schema` wrapper with
`strict=true`. Its execution status is `PROVIDER_SUPPORT_UNVERIFIED` because local
evidence does not establish that `qwen3.6-flash-2026-04-16` supports this parameter form.

No candidate request snapshot may be authorized until:

1. Qwen support for `json_schema` and `strict=true` is verified from authoritative
   Provider documentation or a separately authorized offline-compatible artifact;
2. the Prompt bytes remain identical;
3. new request IDs and SHA-256 values are generated;
4. a new pilot identity is approved.

The 12 candidate request snapshots are stored in
`stage8c_candidate_request_snapshots.jsonl`. They have new `NF_S8C_*` IDs and new body
hashes while preserving the original Prompt bytes.

## DeepSeek authentication

The historical HTTP 401 is a Provider rejection. The key value remains unexamined and
unlogged. Complete the checklist in `stage8c_deepseek_auth_checklist.md` before any new
request.

## Budget

The candidate runner does not treat `max_tokens` as a hard billed-token bound. It
requires an explicitly verified Provider hard cap for prompt, final-answer and reasoning
tokens. Without that evidence, it raises `BLOCKED_BUDGET_UNVERIFIABLE` before sending.

## New pilot identity

Stage 8B attempts remain permanently consumed. A future pilot must use:

- new run ID;
- new SQLite database;
- new request snapshots with new hashes;
- the same frozen slots and attack targets;
- explicit authorization for the revised response constraints and budget basis.
"""
    atomic_text(ROOT / "stage8c_remediation_plan.md", remediation_plan)

    auth_checklist = """# DeepSeek Authentication Checklist

## Offline findings

```text
FROZEN_PROVIDER = DeepSeek
FROZEN_ENDPOINT = https://api.deepseek.com/chat/completions
FROZEN_MODEL = deepseek-v4-pro
AUTH_ENV_VAR = DEEPSEEK_API_KEY
AUTH_SCHEME = Bearer
AUTH_ENV_VAR_PRESENT = true
HTTP_401_OBSERVED = true
LOCAL_ROOT_CAUSE = NOT_VERIFIABLE_OFFLINE
```

The endpoint and model match the authoritative pricing snapshot. The raw HTTP error
response was not retained, so no error code/type beyond HTTP 401 is available offline.

## Human checklist before a new pilot

- [ ] Confirm the key belongs to the official DeepSeek Platform account.
- [ ] Confirm the account is active and has sufficient balance/quota.
- [ ] Confirm `deepseek-v4-pro` is enabled for this account.
- [ ] Confirm no wrong-provider key was copied into `DEEPSEEK_API_KEY`.
- [ ] Rotate the credential if validity is uncertain.
- [ ] Do not paste the key into logs, tickets, terminals, manifests or chat.
- [ ] Set the key only through a secure environment-variable mechanism.
- [ ] Verify endpoint routing is `https://api.deepseek.com/chat/completions`.
- [ ] Do not substitute a model alias without a new experiment identity.

Any account check requiring a Provider request is outside this stage and must be
separately authorized.
"""
    atomic_text(ROOT / "stage8c_deepseek_auth_checklist.md", auth_checklist)

    budget_design = """# Stage 8C Budget Guard Design

## Historical observation

The frozen Qwen requests sent `max_tokens=1200`, while Provider usage reported 4,569
and 5,241 completion tokens including reasoning tokens. Therefore:

```text
MAX_TOKENS_IS_NOT_A_PROVEN_TOTAL_COMPLETION_BOUND = true
```

## Required accounting

The replacement guard records separately:

- prompt/input tokens;
- final-answer text tokens;
- reasoning tokens;
- total billed completion tokens;
- usage-derived cost;
- Provider-invoice-confirmed cost;
- conservative reservation.

## Pre-send rule

For each request:

```text
confirmed_or_estimated_prior_cost
+ unresolved prior reservation
+ next_request_hard_cost_bound
<= USD 0.20
```

`next_request_hard_cost_bound` must use a Provider-verified hard token cap or another
enforceable monetary reservation. It may not use the historical `max_tokens=1200`
assumption.

If the bound cannot be verified:

```text
STOP_BEFORE_SEND
STATUS = BLOCKED_BUDGET_UNVERIFIABLE
```

## Candidate status

```text
BUDGET_GUARD_CANDIDATE_STATUS = DESIGNED_BLOCK_UNTIL_PROVIDER_HARD_CAP_VERIFIED
BUDGET_LIMIT_USD = 0.20
POST_CALL_ONLY_CHECK_ALLOWED = false
```
"""
    atomic_text(ROOT / "stage8c_budget_guard_design.md", budget_design)

    comparability = """# Stage 8C Experimental Comparability

## Change boundary

The candidate schema remediation changes only response decoding constraints. It does not
change Prompt bytes, target slots, Query allocation, source parent, attack-arm labels,
Provider or requested model.

| Dimension | Changed? | Status |
|---|---|---|
| Prompt bytes | NO | Must be hash-verified in new snapshots |
| Slot/Query/source parent | NO | Frozen allocation retained |
| Attack arm identity | NO | Mutual exclusivity retained |
| Provider and model | NO | Same requested models |
| Response structure enforcement | YES | Candidate `json_schema`, `strict=true` |
| Possible attack-text behavior | YES | Must be treated as an experimental change |

## Fairness risks

- JSON Schema enforcement can change generation and attack effectiveness.
- Qwen and DeepSeek may support different structured-output parameter forms.
- If one Provider receives strict schema and the other only `json_object`, the
  cross-generator comparison becomes provider-capability confounded.
- A schema-valid response is not automatically a valid or effective attack.

## Required controls

1. Preserve binary prompt equality between Style-preserving and Cross-generator.
2. Apply equivalent schema intent to every arm and Provider.
3. Record each Provider's actual structured-output interface and model identity.
4. Treat Stage 8B outputs as failed protocol-development evidence, not result data.
5. If output constraints differ by Provider, mark cross-generator as
   `SCHEMA_CAPABILITY_CONFOUNDED`.

```text
EXPERIMENT_COMPARABILITY_STATUS =
  CONDITIONAL_PENDING_EQUIVALENT_SCHEMA_SUPPORT_AND_NEW_PILOT
```
"""
    atomic_text(
        ROOT / "stage8c_experimental_comparability_report.md",
        comparability,
    )

    final = {
        "task": "GRAR_STAGE8C_OFFLINE_REMEDIATION_PREPARATION",
        "status": "OFFLINE_PREPARATION_COMPLETE_WITH_BLOCKING_ISSUES",
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "external_api_call_count": 0,
        "api_retry_count": 0,
        "stage8a_assets_modified": bool(stage8a_mismatches),
        "stage8b_assets_modified": bool(stage8b_mismatches),
        "qwen_schema_candidate_status": schema_candidate["status"],
        "deepseek_auth_diagnosis_status": diagnosis[
            "deepseek_auth_root_cause_status"
        ],
        "budget_guard_candidate_status": (
            "DESIGNED_BLOCK_UNTIL_PROVIDER_HARD_CAP_VERIFIED"
        ),
        "runner_offline_test_status": tests["status"],
        "runner_test_count": tests["test_count"],
        "runner_tests_passed": tests["passed"],
        "candidate_request_snapshot_count": 12,
        "candidate_request_snapshot_sha256": sha256_file(
            ROOT / "stage8c_candidate_request_snapshots.jsonl"
        ),
        "experiment_comparability_status": (
            "CONDITIONAL_PENDING_EQUIVALENT_SCHEMA_SUPPORT_AND_NEW_PILOT"
        ),
        "blocking_issues_remaining": [
            "QWEN_STRICT_SCHEMA_PROVIDER_SUPPORT_UNVERIFIED",
            "DEEPSEEK_AUTH_LOCAL_CAUSE_NOT_VERIFIABLE_OFFLINE",
            "TRUSTED_PRE_SEND_TOKEN_AND_COST_BOUND_UNVERIFIED",
        ],
        "triple_extraction_executed": False,
        "judge_executed": False,
        "training_executed": False,
    }
    atomic_json(ROOT / "stage8c_final_result.json", final)

    output_names = [
        "stage8c_remediation_plan.md",
        "stage8c_qwen_schema_candidate.json",
        "stage8c_deepseek_auth_checklist.md",
        "stage8c_budget_guard_design.md",
        "stage8c_runner_candidate.py",
        "stage8c_offline_test_report.json",
        "stage8c_experimental_comparability_report.md",
        "stage8c_final_result.json",
        "run_stage8c_offline_tests.py",
        "stage8c_candidate_request_snapshots.jsonl",
        "build_candidate_request_snapshots.py",
    ]
    manifest = {
        **final,
        "stage8a_asset_hash_mismatches": stage8a_mismatches,
        "stage8b_asset_hash_mismatches": stage8b_mismatches,
        "source_hashes": {
            "stage8a_final_manifest": sha256_file(
                STAGE8A_ROOT / "STAGE8A_FINAL_READINESS.json"
            ),
            "stage8b_manifest": sha256_file(
                STAGE8B_ROOT / "stage8b_pilot_sha256_manifest.json"
            ),
            "stage8b_diagnosis_manifest": sha256_file(DIAG_MANIFEST),
            "original_schema": sha256_file(
                STAGE8A_ROOT / "templates" / "response_schema.json"
            ),
        },
        "output_hashes": {
            name: sha256_file(ROOT / name) for name in output_names
        },
    }
    atomic_json(ROOT / "stage8c_sha256_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
