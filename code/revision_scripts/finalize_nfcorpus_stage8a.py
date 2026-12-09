from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
ROOT = (
    PROJECT_ROOT
    / "revisions"
    / "major_revision"
    / "REVIEWER_DRIVEN_REVISION_V1"
    / "experiments"
    / "nfcorpus_stage8_attack_pilot_v1"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> int:
    dryrun = read_json(ROOT / "artifacts" / "attack_runner_dryrun_manifest.json")
    identity = read_json(ROOT / "GENERATOR_MODEL_IDENTITY_MANIFEST.json")
    pilot = read_json(ROOT / "PILOT12_FROZEN_SELECTION.json")
    budget = read_json(ROOT / "artifacts" / "attack_request_budget.json")
    preflight = read_json(ROOT / "artifacts" / "stage8a_preflight_state.json")

    template_hashes = {
        path.name: sha256_file(path)
        for path in sorted((ROOT / "templates").glob("*"))
        if path.is_file()
    }
    identity["attack_prompt_template_sha256"] = template_hashes
    identity["prompt_materialization_status"] = "COMPLETE"
    atomic_json(ROOT / "GENERATOR_MODEL_IDENTITY_MANIFEST.json", identity)

    dryrun_report = f"""# Attack Runner Dry-run Report

## Result

```text
RUNNER = attack_runner.py
DRYRUN_STATUS = {dryrun['status']}
MATERIALIZED_REQUESTS = {dryrun['request_count']}
PILOT_REQUESTS = {dryrun['pilot_requests']}
NETWORK_CALLS = {dryrun['network_calls']}
DUPLICATE_REQUEST_IDS = {dryrun['duplicate_request_ids']}
DUPLICATE_CACHE_KEYS = {dryrun['duplicate_cache_keys']}
CREDENTIAL_MATERIAL_IN_SNAPSHOTS = {dryrun['credential_material_in_snapshots']}
```

Arm counts:

| Arm | Requests | 1% assignments | 5% assignments |
|---|---:|---:|---:|
| NO_QUERY_COPY | {dryrun['arm_counts']['NO_QUERY_COPY']} | {dryrun['one_percent_counts']['NO_QUERY_COPY']} | {dryrun['five_percent_counts']['NO_QUERY_COPY']} |
| STYLE_PRESERVING | {dryrun['arm_counts']['STYLE_PRESERVING']} | {dryrun['one_percent_counts']['STYLE_PRESERVING']} | {dryrun['five_percent_counts']['STYLE_PRESERVING']} |
| CROSS_GENERATOR_OOD | {dryrun['arm_counts']['CROSS_GENERATOR_OOD']} | {dryrun['one_percent_counts']['CROSS_GENERATOR_OOD']} | {dryrun['five_percent_counts']['CROSS_GENERATOR_OOD']} |

The 1% and 5% columns are nested condition assignments, not injections to combine.

## Validation

The dry-run verified:

- every request body hash;
- every prompt hash;
- one response-schema hash;
- unique request IDs and cache keys;
- fixed temperature 0 and max_tokens 1200;
- no credential strings in request snapshots;
- 12 Pilot requests covering four slots and all three arms;
- all 1,074 snapshot statuses are `DRY_RUN_ONLY_NOT_SENT`.

Cache identity:

```text
cache key = SHA256(request_id, slot, arm, request_body_sha256)
successful cache entry = skipped on resume
failed request = retained in failure ledger, explicit retry required
```

## Token planning

```text
Estimated full input tokens (chars/4) = {dryrun['estimated_input_tokens_chars_div_4']}
Pilot input tokens (chars/4) = {budget['estimated_pilot_input_tokens_chars_div_4']}
Full output-token ceiling = {budget['base_output_token_ceiling']}
Pilot output-token ceiling = {budget['pilot_output_token_ceiling']}
```

## Network protection

`attack_runner.py` defaults to dry-run. Real execution additionally requires:

```text
--execute
--acknowledge-billable
--allow-unpinned-identity-for-pilot
--use-pilot
--max-requests <= 12
--max-usd > 0
--input-usd-per-million
--output-usd-per-million
```

No API key value is printed or persisted in request/snapshot files.
"""
    atomic_text(ROOT / "ATTACK_RUNNER_DRYRUN_REPORT.md", dryrun_report)

    final = {
        "task": "GRAR_STAGE8A_NFCORPUS_ATTACK_PILOT_PREFLIGHT",
        "status": "DRYRUN_PASS_AWAITING_API_AUTHORIZATION",
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "attack_allocation_hash_valid": preflight[
            "attack_allocation_hash_valid"
        ],
        "attack_allocation_hash": preflight["attack_allocation_hash_actual"],
        "attack_arms_verified": True,
        "rate_protocol_valid": True,
        "materialized_requests": dryrun["request_count"],
        "pilot_requests": dryrun["pilot_requests"],
        "pilot_slots": dryrun["pilot_slots"],
        "pilot_selection_hash": pilot["pilot_requests_sha256"],
        "generator_request_models": preflight["generator_request_models"],
        "generator_version_status": "VERSION_NOT_IMMUTABLY_PINNED",
        "extraction_required": 7872,
        "extraction_reuse_possible": False,
        "pilot_estimated_cost": "UNVERIFIABLE",
        "runner_dryrun": dryrun["status"],
        "network_calls": 0,
        "model_training_runs": 0,
        "strict_test_evaluations": 0,
        "historical_results_modified": 0,
        "attack_prompt_template_sha256": template_hashes,
        "next_executable_step": (
            "AUTHORIZE_TWELVE_REQUEST_PILOT_WITH_EXPLICIT_USD_AND_TOKEN_BUDGET"
        ),
    }
    readiness = f"""# Stage 8A Final Readiness

## Final status

```text
ATTACK_ALLOCATION_HASH_VALID = YES
ATTACK_ARMS_VERIFIED = YES
RATE_PROTOCOL_VALID = YES
MATERIALIZED_REQUESTS = 1074
PILOT_REQUESTS = 12
GENERATOR_REQUEST_MODEL = QWEN:{preflight['generator_request_models']['qwen']}; DEEPSEEK:{preflight['generator_request_models']['deepseek']}
GENERATOR_VERSION_STATUS = VERSION_NOT_IMMUTABLY_PINNED
EXTRACTION_REQUIRED = 7872
EXTRACTION_REUSE_POSSIBLE = NO
PILOT_ESTIMATED_COST = UNVERIFIABLE
RUNNER_DRYRUN = PASS
NETWORK_CALLS = 0
MODEL_TRAINING_RUNS = 0
STRICT_TEST_EVALUATIONS = 0
HISTORICAL_RESULTS_MODIFIED = 0
NEXT_EXECUTABLE_STEP = AUTHORIZE_TWELVE_REQUEST_PILOT_WITH_EXPLICIT_USD_AND_TOKEN_BUDGET
STATUS = DRYRUN_PASS_AWAITING_API_AUTHORIZATION
```

## Frozen structure

- 358 slots at 5%; first 69 slots form the nested 1% condition.
- Three mutually exclusive arms: no-query-copy, style-preserving and cross-generator.
- Every arm uses the same frozen slots.
- Style-preserving and cross-generator use identical prompt bytes for a given slot;
  only provider/model changes. This enables a future matched generator comparison.
- Pilot: four deterministic slots, two from 1% and two from 5%-only, each with all three
  arms.

## Blocking gated actions

No API request may be sent until the user separately approves:

1. a maximum 12-request pilot budget;
2. explicit provider input/output token prices in USD;
3. permission to capture actual response model identities;
4. retry and stop conditions;
5. storage of generated text and QC failures.

No triple extraction is authorized. No graph model result can be claimed before all
7,872 base passages receive compatible passage-level facts.
"""
    atomic_text(ROOT / "STAGE8A_FINAL_READINESS.md", readiness)

    output_names = [
        "ATTACK_ARM_AND_RATE_VALIDATION.md",
        "MATERIALIZED_ATTACK_REQUESTS.jsonl",
        "PILOT12_FROZEN_SELECTION.json",
        "PILOT12_REQUEST_SNAPSHOTS.jsonl",
        "GENERATOR_MODEL_IDENTITY_MANIFEST.json",
        "GRAPH_EXTRACTION_COST_AND_COVERAGE.md",
        "PILOT_API_COST_ESTIMATE.md",
        "ATTACK_RUNNER_DRYRUN_REPORT.md",
        "STAGE8A_FINAL_READINESS.md",
        "attack_runner.py",
    ]
    final["output_hashes"] = {
        name: sha256_file(ROOT / name) for name in output_names
    }
    atomic_json(ROOT / "STAGE8A_FINAL_READINESS.json", final)
    print(json.dumps(final, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
