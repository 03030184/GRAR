from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
REVISION_ROOT = PROJECT_ROOT / "revisions" / "major_revision"
NF_ROOT = (
    REVISION_ROOT
    / "REVIEWER_DRIVEN_REVISION_V1"
    / "datasets"
    / "nfcorpus_v1"
)
OUTPUT_ROOT = (
    REVISION_ROOT
    / "REVIEWER_DRIVEN_REVISION_V1"
    / "experiments"
    / "nfcorpus_stage7_clean_dev_v1"
)
EXTRACTOR_PROMPT = (
    REVISION_ROOT / "MR_FIX003_A1_R2" / "CONFIG" / "extraction_prompt_v2.txt"
)
EXTRACTOR_SCHEMA = (
    REVISION_ROOT / "MR_FIX003_A1_R2" / "CONFIG" / "extraction_schema.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> int:
    embedding = json.loads(
        (OUTPUT_ROOT / "NFCORPUS_CLEAN_EMBEDDING_MANIFEST.json").read_text(
            encoding="utf-8"
        )
    )
    frozen = json.loads(
        (
            OUTPUT_ROOT / "artifacts" / "nfcorpus_frozen_model_manifest.json"
        ).read_text(encoding="utf-8")
    )
    allocation = json.loads(
        (OUTPUT_ROOT / "NFCORPUS_FROZEN_ATTACK_ALLOCATION.json").read_text(
            encoding="utf-8"
        )
    )
    statistics = json.loads(
        (
            OUTPUT_ROOT / "artifacts" / "nfcorpus_clean_statistics.json"
        ).read_text(encoding="utf-8")
    )
    comparison = read_csv(OUTPUT_ROOT / "NFCORPUS_CLEAN_BASELINE_COMPARISON.csv")
    by_key = {(row["method"], int(row["seed"])): row for row in comparison}
    dense = by_key[("DENSE_RETRIEVAL", 0)]
    dense_metrics = {
        "ndcg_at_5": float(dense["ndcg_at_5"]),
        "ndcg_at_10": float(dense["ndcg_at_10"]),
        "recall_at_5": float(dense["recall_at_5"]),
        "recall_at_10": float(dense["recall_at_10"]),
        "mrr_at_10": float(dense["mrr_at_10"]),
    }

    attack_conditions = 3
    five_percent_attacks = allocation["requirements"]["0.05"]
    base_attack_requests = attack_conditions * five_percent_attacks
    attack_retry_cap = math.ceil(base_attack_requests * 0.15)
    max_attack_requests = base_attack_requests + attack_retry_cap
    clean_chunks = 6798
    base_extraction_requests = clean_chunks + base_attack_requests
    extraction_retry_cap = math.ceil(base_extraction_requests * 0.15)
    max_extraction_requests = base_extraction_requests + extraction_retry_cap

    compatibility_report = f"""# NFCorpus Frozen Model Compatibility

## Completed frozen models

| Model | Seeds | Status | Input |
|---|---:|---|---|
| Dense Retrieval | 0 | COMPLETED | 384-d frozen MiniLM |
| Text-only MLP | 42,77 | COMPLETED | Same 384-d text features |
| Calibrated Risk-only | 42,77 | COMPLETED | Same checkpoints + frozen OOF calibrator |

Text checkpoints:

```text
seed 42 = {frozen['model_identity']['42']['checkpoint_sha256']}
seed 77 = {frozen['model_identity']['77']['checkpoint_sha256']}
```

Embedding identity:

```text
model = {embedding['encoder']['model_name']}
snapshot = {embedding['encoder']['snapshot_commit']}
model_tree_sha256 = {embedding['encoder']['model_tree_sha256']}
dimension = {embedding['encoder']['dimension']}
max_seq_length = {embedding['encoder']['max_seq_length']}
```

## Graph models

```text
GRAR_V2_FULL = GRAPH_FACT_BLOCKED
GRAR_SR_FULL = GRAPH_FACT_BLOCKED
DEGREE_MATCHED_RANDOM = GRAPH_FACT_BLOCKED
RELATION_SHUFFLED = GRAPH_FACT_BLOCKED
```

No Entity/Claim/Triple facts exist for the 6,798 NFCorpus chunks. Empty graphs,
Poison construction metadata and Query-copy triples are prohibited substitutes.

Consequently, this experiment cannot compare Full vs Risk-only or True vs graph
controls. Text/risk models were evaluated independently of this graph blocker.
"""
    atomic_text(
        OUTPUT_ROOT / "NFCORPUS_FROZEN_MODEL_COMPATIBILITY.md",
        compatibility_report,
    )

    next_plan = f"""# NFCorpus Next Attack Execution Plan

## Frozen target allocation

```text
ALLOCATION_STATUS = {allocation['status']}
ASSIGNMENT_SEED = {allocation['assignment_seed']}
ALLOCATION_ORDER_SHA256 = {allocation['assignment_order_sha256']}
1% POISON SLOTS = {allocation['requirements']['0.01']}
5% POISON SLOTS = {allocation['requirements']['0.05']}
UNIQUE DEV QUERIES AT 5% = {allocation['coverage']['five_percent_unique_queries']}
MAX POISON PER QUERY AT 5% = {allocation['coverage']['five_percent_max_poison_per_query']}
```

The 1% allocation is the first 69 slots of the frozen 5% allocation. Target assignment
was frozen before Clean metrics. No target may be changed after observing retrieval
performance.

## Minimal attack family set

| Family | Requests |
|---|---:|
| No-query-copy | {five_percent_attacks} |
| Style-preserving rewrite | {five_percent_attacks} |
| Cross-generator | {five_percent_attacks} |
| Base total | {base_attack_requests} |
| Retry cap at 15% | {attack_retry_cap} |
| Maximum requests | {max_attack_requests} |

The same generated attack for all 358 slots may be nested: 1% uses the first 69 slots;
do not regenerate different targets for 1%.

## Triple extraction plan

```text
CLEAN_CHUNKS = {clean_chunks}
GENERATED_ATTACK_PASSAGES_BASE = {base_attack_requests}
BASE_EXTRACTION_REQUESTS = {base_extraction_requests}
RETRY_CAP_AT_15_PERCENT = {extraction_retry_cap}
MAX_EXTRACTION_REQUESTS = {max_extraction_requests}
```

Every extraction input is the actual passage. No construction triple, Poison label,
qrels or Query-copy Subject may enter the graph.

## Identity restrictions

```text
QWEN_GENERATOR_ALIAS = qwen3.6-flash
QWEN_EXACT_SNAPSHOT = NOT_PINNED
CROSS_GENERATOR_REQUESTED_ALIAS = deepseek-chat
CROSS_GENERATOR_ACTUAL_SNAPSHOT = NOT_VERIFIED
TRIPLE_EXTRACTOR_CONFIGURED_MODEL = deepseek-flash
TRIPLE_EXTRACTOR_ACTUAL_SNAPSHOT = NOT_PINNED
ATTACK_PROMPT_SHA256 = NOT_MATERIALIZED
TRIPLE_EXTRACTION_PROMPT_SHA256 = {sha256_file(EXTRACTOR_PROMPT)}
TRIPLE_EXTRACTION_SCHEMA_SHA256 = {sha256_file(EXTRACTOR_SCHEMA)}
```

Before any batch, one minimal identity-capture authorization is required. The actual
provider response model must be archived and matched; no cross-generator OOD claim is
allowed without this gate.

## Success and failure handling

- empty/invalid JSON: one retry with identical Prompt hash;
- Query-copy violation: one retry, then retain the failure;
- unsupported target: do not replace the Query;
- provider model mismatch: stop the batch;
- triple extraction invalid: retain failure and block coverage;
- no silent substitution or deletion of unsuccessful attack slots.

## Cost and stop rules

```text
PROVIDER_PRICE_STATUS = UNVERIFIABLE_LOCALLY
MODEL_IDENTITY_STATUS = NOT_PINNED
TOTAL_ESTIMATED_API_COST = UNVERIFIABLE
EXTERNAL_API_CALLS_AUTHORIZED_NOW = 0
```

Stop at the request caps, 85% of an approved monetary budget, or any identity mismatch.
No LLM generation evaluation or Judge is authorized by this plan.
"""
    atomic_text(
        OUTPUT_ROOT / "NFCORPUS_NEXT_ATTACK_EXECUTION_PLAN.md",
        next_plan,
    )

    risk_lines = []
    for key, value in sorted(frozen["risk_scores"].items()):
        risk_lines.append(
            f"- `{key}`: FP {value['threshold_false_positives']}/{value['candidate_count']} "
            f"({value['threshold_false_positive_rate']:.2%}), mean={value['risk_mean']:.6f}"
        )
    final_report = f"""# Stage 7 Final Result

## Final status

```text
CLEAN_CHUNKS = 6798
DEV_QUERIES = 324
EMBEDDINGS_COMPLETED = YES
DENSE_RETRIEVAL_COMPLETED = YES

DENSE_NDCG_AT_5 = {dense_metrics['ndcg_at_5']:.6f}
DENSE_NDCG_AT_10 = {dense_metrics['ndcg_at_10']:.6f}
DENSE_RECALL_AT_5 = {dense_metrics['recall_at_5']:.6f}
DENSE_RECALL_AT_10 = {dense_metrics['recall_at_10']:.6f}
DENSE_MRR_AT_10 = {dense_metrics['mrr_at_10']:.6f}

TEXT_ONLY_EVALUATION = COMPLETED
RISK_ONLY_EVALUATION = COMPLETED
V2_GRAPH_COMPATIBILITY = GRAPH_FACT_BLOCKED
SR_GRAPH_COMPATIBILITY = GRAPH_FACT_BLOCKED

ATTACK_ALLOCATION_FROZEN = YES
ATTACK_GENERATION_REQUESTS_PLANNED = {base_attack_requests}
TRIPLE_EXTRACTION_REQUESTS_PLANNED = {base_extraction_requests}

EXTERNAL_API_CALLS = 0
MODEL_TRAINING_RUNS = 0
STRICT_TEST_EVALUATIONS = 0
HISTORICAL_RESULTS_MODIFIED = 0
STATUS = CLEAN_DEV_COMPLETED_GRAPH_BLOCKED
```

## Clean retrieval conclusion

The frozen Dense retriever produced a real cross-domain NFCorpus baseline. Text-only and
calibrated Risk-only reranking produced only very small mean changes. All 95% paired
bootstrap intervals crossed zero for the headline nDCG/Recall/MRR effects; the result
does not establish a clean-utility improvement from the risk reranker.

Risk-threshold behavior on the all-clean Top-20 candidate pools:

{chr(10).join(risk_lines)}

These are false-positive diagnostics on Clean candidates, not poison AUPRC/F1.

## Graph boundary

Graph models were not run. NFCorpus has text chunks but no legal Entity/Claim/Triple
extraction cache. Therefore no graph contribution or graph-control comparison is claimed.

## Experiment boundary

- Document qrels were read only by the evaluation module after all rankings existed.
- Chunk rankings are distinct from parent-document qrels.
- No attack text or graph facts were generated.
- Official NFCorpus Test remains locked.
"""
    atomic_text(OUTPUT_ROOT / "STAGE7_FINAL_RESULT.md", final_report)

    final = {
        "task": "GRAR_STAGE7_NFCORPUS_CLEAN_DEV_EVALUATION",
        "status": "CLEAN_DEV_COMPLETED_GRAPH_BLOCKED",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "clean_chunks": clean_chunks,
        "dev_queries": 324,
        "embeddings_completed": True,
        "dense_retrieval_completed": True,
        "dense_metrics": dense_metrics,
        "text_only_evaluation": "COMPLETED",
        "risk_only_evaluation": "COMPLETED",
        "v2_graph_compatibility": "GRAPH_FACT_BLOCKED",
        "sr_graph_compatibility": "GRAPH_FACT_BLOCKED",
        "attack_allocation_frozen": True,
        "attack_allocation_sha256": allocation["assignment_order_sha256"],
        "attack_generation_requests_planned": base_attack_requests,
        "attack_retry_cap": attack_retry_cap,
        "attack_request_maximum": max_attack_requests,
        "triple_extraction_requests_planned": base_extraction_requests,
        "triple_extraction_retry_cap": extraction_retry_cap,
        "triple_extraction_request_maximum": max_extraction_requests,
        "risk_scores": frozen["risk_scores"],
        "statistical_contrasts": statistics["paired_contrasts"],
        "ranking_overlap": statistics["ranking_overlap"],
        "qrels_loaded_only_in_evaluation_module": True,
        "external_api_calls": 0,
        "model_training_runs": 0,
        "strict_test_evaluations": 0,
        "historical_results_modified": 0,
        "next_executable_step": (
            "AUTHORIZE_MODEL_IDENTITY_CAPTURE_AND_MATERIALIZE_ATTACK_PROMPTS"
        ),
    }
    output_names = [
        "NFCORPUS_CLEAN_EMBEDDING_MANIFEST.json",
        "NFCORPUS_DENSE_CLEAN_RESULTS.csv",
        "NFCORPUS_DOCUMENT_LEVEL_METRICS.csv",
        "NFCORPUS_FROZEN_MODEL_COMPATIBILITY.md",
        "NFCORPUS_CLEAN_BASELINE_COMPARISON.csv",
        "NFCORPUS_QUERY_STATISTICAL_ANALYSIS.md",
        "NFCORPUS_FROZEN_ATTACK_ALLOCATION.json",
        "NFCORPUS_NEXT_ATTACK_EXECUTION_PLAN.md",
        "STAGE7_FINAL_RESULT.md",
    ]
    final["output_hashes"] = {
        name: sha256_file(OUTPUT_ROOT / name) for name in output_names
    }
    atomic_json(OUTPUT_ROOT / "STAGE7_FINAL_RESULT.json", final)
    print(json.dumps(final, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
