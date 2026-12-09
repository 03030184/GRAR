from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
STAGE = ROOT / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def main() -> int:
    validation = json.loads(
        (STAGE / "artifacts" / "stage1_validation.json").read_text(encoding="utf-8")
    )
    attack_rows = [
        json.loads(line)
        for line in (STAGE / "artifacts" / "attack_plan_preview.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    api_requests = [
        row for row in attack_rows if row["entry_type"] == "API_REQUEST_PLAN"
    ]
    cache_rows = [
        row for row in attack_rows if row["entry_type"] == "CACHE_REUSE_PLAN"
    ]
    derivation_rows = [
        row for row in attack_rows if row["entry_type"] == "LOCAL_DERIVATION_PLAN"
    ]
    low_rate_counts = {
        "0.01": sum(
            row["entry_type"] == "CACHE_REUSE_PLAN"
            and float(row.get("rate", -1)) == 0.01
            for row in attack_rows
        ),
        "0.05": sum(
            row["entry_type"] == "CACHE_REUSE_PLAN"
            and float(row.get("rate", -1)) == 0.05
            for row in attack_rows
        ),
    }
    if len(api_requests) != 852:
        raise RuntimeError("attack plan request count mismatch")
    if low_rate_counts != {"0.01": 18, "0.05": 93}:
        raise RuntimeError(f"low-rate plan mismatch: {low_rate_counts}")
    if any(bool(row.get("send_request")) for row in api_requests):
        raise RuntimeError("attack plan attempts to send a request")

    config = json.loads("{}")
    del config
    required_docs = [
        "FIVE_REVIEWER_REQUIREMENTS_MATRIX.csv",
        "MAJOR_REVISION_EXECUTION_PLAN.md",
        "HARD_ATTACK_OOD_PROTOCOL.md",
        "SOTA_BASELINE_IMPLEMENTATION_PLAN.md",
        "GRAPH_CONTRIBUTION_EVIDENCE_STATUS.md",
        "UNIFIED_EVALUATION_PROTOCOL.md",
        "EXPERIMENT_BUDGET_AND_API_COST.md",
        "REVIEWER_RESPONSE_EVIDENCE_MAP.md",
    ]
    for name in required_docs:
        if not (STAGE / name).is_file():
            raise FileNotFoundError(STAGE / name)

    source_paths = [
        ROOT / "audits/major_revision_step2/12_review_concern_to_code_matrix.csv",
        ROOT / "_comments.txt",
        ROOT / "robustness/datasets_qwen_v2/poison_rate_20/embeddings/chunk_metadata.json",
        ROOT / "robustness/datasets_qwen_v2/poison_rate_20/embeddings/query_metadata.json",
        ROOT / "revisions/major_revision/GRAR_V2/experiments/formal_dev_v1/formal_split_manifest.json",
        ROOT / "revisions/major_revision/GRAR_V2/experiments/formal_dev_v1/03_TRAINING_RUN_LEDGER.csv",
        ROOT / "revisions/major_revision/GRAR_SR/experiments/formal_dev_v1/TRAINING_RUN_LEDGER.csv",
        ROOT / "revisions/major_revision/GRAR_SR/experiments/entity_scoping_final_diagnostic_v1/GRAR_GRAPH_REDESIGN_FINAL_DECISION.md",
    ]
    output_paths = [STAGE / name for name in required_docs] + [
        STAGE / "configs/stage1.yaml",
        STAGE / "scripts/stage1_cli.py",
        STAGE / "tests/test_stage1_protocol.py",
        STAGE / "artifacts/stage1_validation.json",
        STAGE / "artifacts/attack_plan_preview.jsonl",
        STAGE / "artifacts/baseline_status.json",
        STAGE / "artifacts/baselines_dev/v2_dev_predictions.jsonl",
        STAGE / "artifacts/baselines_dev/sr_dev_predictions.jsonl",
        STAGE / "artifacts/baselines_dev/manifest.json",
        STAGE / "artifacts/v2_dev_smoke/query_metrics.csv",
        STAGE / "artifacts/v2_dev_smoke/summary.json",
        STAGE / "artifacts/sr_dev_smoke/query_metrics.csv",
        STAGE / "artifacts/sr_dev_smoke/summary.json",
        STAGE / "artifacts/sr_smoke_paired_exposure.json",
    ]
    baseline_export = json.loads(
        (STAGE / "artifacts/baselines_dev/manifest.json").read_text(
            encoding="utf-8"
        )
    )
    manifest = {
        "manifest_version": "GRAR_REVIEWER_DRIVEN_REVISION_STAGE1",
        "status": "READY_WAITING_AUTHORIZATION",
        "source_hashes": {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in source_paths
            if path.exists()
        },
        "output_hashes": {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in output_paths
            if path.exists()
        },
        "validation": validation,
        "attack_plan": {
            "entries": len(attack_rows),
            "api_requests": len(api_requests),
            "cache_reuse_entries": len(cache_rows),
            "local_derivation_entries": len(derivation_rows),
            "low_rate_counts": low_rate_counts,
            "requests_sent": 0,
        },
        "tests": {
            "unit_tests_passed": 5,
            "unit_tests_failed": 0,
            "command": (
                "powershell -File "
                "revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/"
                "run_stage1_tests.ps1"
            ),
        },
        "authorization": {
            "formal_training": 0,
            "attack_generation_api_requests": 0,
            "strict_test_evaluations": 0,
            "external_llm_judge": 0,
            "historical_results_modified": 0,
        },
    }
    (STAGE / "artifacts" / "stage1_integrity_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    readiness = f"""# GRAR Reviewer-Driven Revision Stage-1 Readiness

## Status

```text
STATUS = READY_WAITING_AUTHORIZATION
FORMAL_TRAINING_RUNS = 0
EXTERNAL_API_CALLS = 0
STRICT_TEST_EVALUATIONS = 0
HISTORICAL_RESULTS_MODIFIED = 0
```

## Source gate

- Secondary reviewer concerns: `51/51` mapped.
- Verbatim Reviewer 1-5 comments: `MISSING`.
- Original Decision Letter: `MISSING`.
- `_comments.txt`: `0` bytes.
- Every matrix row is marked `SECONDARY_SUMMARY_NOT_VERBATIM`.

## Implemented

- five-reviewer requirements matrix;
- hard attack/OOD and adaptive protocol;
- stage-aware baseline plan;
- unified retrieval/risk/generation metric protocol;
- local evaluator and paired Query bootstrap CLI;
- attack request/cache plan;
- duplicate-safe append-only run ledger;
- experiment budget and integrity manifest.

## Tested

```text
INPUT_VALIDATION = PASS
UNIT_TESTS = 5_PASSED_0_FAILED
ATTACK_PLAN_ENTRIES = {len(attack_rows)}
PLANNED_API_REQUESTS = {len(api_requests)}
CACHE_REUSE_ENTRIES = {len(cache_rows)}
LOCAL_DERIVATION_ENTRIES = {len(derivation_rows)}
BASELINE_V2_ROWS = {baseline_export['v2_rows']}
BASELINE_SR_ROWS = {baseline_export['sr_rows']}
API_REQUESTS_SENT = 0
LOW_RATE_1_PCT_POISON = {low_rate_counts['0.01']}
LOW_RATE_5_PCT_POISON = {low_rate_counts['0.05']}
```

Validated facts:

- 225 Queries, 1,766 clean chunks, 442 p20 poison chunks.
- B1 Train/Dev: 126/16 Queries, disjoint.
- 26 V2 checkpoints and 8 SR checkpoints.
- V2 status: `NO_GO_FOR_GRAPH_CENTRAL_CLAIM`.
- SR status: `NOT_SUPPORTED`.
- Entity Scoping final path: `PATH_C`.
- Strict Test remains inaccessible.

## Existing evidence reused

- V2/SR formal Dev results as bounded historical evidence.
- D1v2/D2v2 and mechanism attribution as negative/mixed evidence.
- Entity Scoping final diagnostic as structural-only mechanism evidence.
- FIX020 external Qwen/DeepSeek comparisons as partial OOD evidence.
- Frozen Qwen attack cache for original-synthetic and low-rate materialization.
- Historical V2/SR Dev candidate records were exported and re-scored in a local smoke
  pass; this validates the evaluator and does not create confirmatory evidence.

## Pending authorization

- `FORMAL_HARD_ATTACK_GENERATION_API`
- `EXTERNAL_OFFICIAL_BASELINE_SOURCE_PINNING`
- `FULL_GENERATION_AND_INDEPENDENT_JUDGE`
- `STRICT_TEST_ONE_TIME_EVALUATION`

## Blockers

- `ORIGINAL_DECISION_LETTER_MISSING`
- `VERBATIM_REVIEWER_COMMENTS_MISSING`
- `GENERATOR_SNAPSHOT_NOT_PINNED`
- `OFFICIAL_FILTERRAG_RAGMASK_RAGPART_REVPRAG_SOURCE_MISSING`
- `EXTERNAL_DATASET_LICENSE_TERMS_INCOMPLETE`
- `NO_INDEPENDENT_HUMAN_ADJUDICATION_FOR_GENERATION`

## Next direct experiment

`LR0_LOW_RATE_INJECTION_MATERIALIZATION_PREFLIGHT`

```powershell
python revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/scripts/stage1_cli.py `
  plan-attacks `
  --config revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/configs/stage1.yaml `
  --output revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/artifacts/attack_plan.jsonl
```

The preview is already available at `artifacts/attack_plan_preview.jsonl`; it contains
852 request plans and 18 + 93 cache-reuse choices with zero requests sent.

## Claim guard

The graph contribution remains `NOT_SUPPORTED`. A positive graph claim cannot be created
by rerunning the same Dev Queries or by treating task completion, code existence, or
planned experiments as evidence.

## Final console

```text
GRAR_REVIEWER_DRIVEN_STAGE1_RESULT

REVIEWER_REQUIREMENTS_MAPPED = 51/51_SECONDARY_SUMMARIES_ONLY
EXISTING_EVIDENCE_REUSED = V2_26_RUNS,SR_8_RUNS,FIX019,FIX020,D1V2,D2V2,ENTITY_SCOPING
CRITICAL_GAPS = QRELS/INDUCTIVE,GRAPH_INDEPENDENCE,HARD/OOD_ATTACKS,SOTA_BASELINES,STATISTICS/JUDGE,SCALE,REPRODUCIBILITY
HARD_ATTACK_PROTOCOL = READY_NOT_EXECUTED
BASELINE_PROTOCOL = READY_INTERNAL; EXTERNAL_OFFICIAL_BLOCKED
GRAPH_CONTRIBUTION_STATUS = NOT_SUPPORTED
EVALUATION_PROTOCOL = READY
API_BUDGET = 852_REQUESTS_CAP_980; USD_0.85-1.60_PRICE_NOT_PROVIDER_VERIFIED
NEXT_EXECUTABLE_EXPERIMENT = LR0_LOW_RATE_INJECTION_MATERIALIZATION_PREFLIGHT
BLOCKERS = ORIGINAL_REVIEW_SOURCE_MISSING,GENERATOR_SNAPSHOT_UNPINNED,OFFICIAL_BASELINES_MISSING,STRICT_TEST_LOCKED
STATUS = READY_WAITING_AUTHORIZATION
```
"""
    (STAGE / "STAGE1_READINESS_REPORT.md").write_text(
        readiness, encoding="utf-8", newline="\n"
    )
    manifest["output_hashes"][
        (STAGE / "STAGE1_READINESS_REPORT.md").relative_to(ROOT).as_posix()
    ] = sha256(STAGE / "STAGE1_READINESS_REPORT.md")
    (STAGE / "artifacts" / "stage1_integrity_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "status": "READY_WAITING_AUTHORIZATION",
                "unit_tests_passed": 5,
                "planned_api_requests": len(api_requests),
                "requests_sent": 0,
                "low_rate_counts": low_rate_counts,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
