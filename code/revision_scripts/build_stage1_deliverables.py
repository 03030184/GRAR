from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
STAGE = ROOT / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1"
CONFIG_PATH = STAGE / "configs" / "stage1.yaml"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_yaml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


TOPIC_BY_ID: dict[str, list[str]] = {}


def assign_topic(ids: str, topic: str) -> None:
    for item in ids.split(","):
        TOPIC_BY_ID.setdefault(item.strip(), []).append(topic)


assign_topic("R1-1,R5-1", "CROSS_GENERATOR_OOD")
assign_topic("R1-2,R3-2,R5-5", "GRAPH_INDEPENDENT_CONTRIBUTION")
assign_topic("R1-3,R3-11,R4-7,R4-8,R5-2", "QRELS_AND_TRANSDUCTIVE_PROTOCOL")
assign_topic("R1-4,R3-8,R3-12,R4-4,R5-10", "SCALE_AND_SYSTEM")
assign_topic("R1-5,R2-5,R3-14", "RELATED_WORK")
assign_topic("R2-1,R4-3,R5-4", "SOTA_BASELINES")
assign_topic("R2-2", "LOW_POISON_RATE")
assign_topic("R2-3,R3-6,R4-2", "ADAPTIVE_AND_HARD_ATTACK")
assign_topic("R2-4,R3-4,R4-6,R5-11", "BLOCKCHAIN_BOUNDARY")
assign_topic("R2-6,R3-7,R3-13,R4-9,R4-11,R4-12", "EDITORIAL_CONSISTENCY")
assign_topic("R3-1,R5-7", "GRAPH_EXPANSION_TOP_K")
assign_topic("R3-3,R5-3", "HARD_ATTACK_SUBSET")
assign_topic("R3-5,R4-5,R5-8", "STATISTICS")
assign_topic("R3-9,R5-9", "GENERATION_AND_JUDGE")
assign_topic("R3-10,R5-6", "PARAMETER_SELECTION")
assign_topic("R4-1", "TRAINING_LABEL_BOUNDARY")
assign_topic("R4-10,R5-12,R5-13,R5-14", "REPRODUCIBILITY")


PAPER_SECTION_BY_TOPIC = {
    "CROSS_GENERATOR_OOD": "Threat Model; Dataset; Experiments; Limitations",
    "GRAPH_INDEPENDENT_CONTRIBUTION": "Graph Construction; R-GCN; Ablation; Conclusion",
    "QRELS_AND_TRANSDUCTIVE_PROTOCOL": "Method; Training/Inference Protocol; Deployment",
    "SCALE_AND_SYSTEM": "System Evaluation; Discussion; Limitations",
    "RELATED_WORK": "Related Work; Contribution Positioning",
    "SOTA_BASELINES": "Related Work; Experimental Baselines",
    "LOW_POISON_RATE": "Data Construction; Experiments",
    "ADAPTIVE_AND_HARD_ATTACK": "Threat Model; Attack Construction; Experiments",
    "BLOCKCHAIN_BOUNDARY": "Audit Layer; Contribution List; Limitations",
    "EDITORIAL_CONSISTENCY": "Abstract; Equations; Figures; Tables; Appendix",
    "GRAPH_EXPANSION_TOP_K": "Graph Expansion; Reranking; Ablation",
    "HARD_ATTACK_SUBSET": "Experiments; Detection Analysis",
    "STATISTICS": "Evaluation Protocol; Main Results",
    "GENERATION_AND_JUDGE": "Generation Evaluation; Human Validation",
    "PARAMETER_SELECTION": "Training Protocol; Model Selection; Sensitivity",
    "TRAINING_LABEL_BOUNDARY": "Training; Inference",
    "REPRODUCIBILITY": "Data; Prompt/Schema; Artifact Availability",
}


STATUS_OVERRIDES = {
    "R1-1": "PROTOCOL_READY_NOT_EXECUTED",
    "R1-2": "NEGATIVE_EVIDENCE_GRAPH_GAIN_NOT_SUPPORTED",
    "R1-3": "PARTIAL_DIRECT_QRELS_FREE; INDUCTION_NOT_ESTABLISHED",
    "R1-4": "PARTIAL_BOUNDED_PROTOTYPE_ONLY",
    "R1-5": "PENDING_EDITORIAL_REVISION",
    "R2-1": "BLOCKED_OFFICIAL_SOURCE_VERSION_LICENSE",
    "R2-2": "FULL_LOW_RATE_PROTOCOL_READY_NOT_EXECUTED",
    "R2-3": "ADAPTIVE_PROTOCOL_READY_NOT_EXECUTED",
    "R2-4": "MANUSCRIPT_REFRAMING_SUPPORTED",
    "R2-5": "PENDING_EDITORIAL_REVISION",
    "R2-6": "PENDING_EDITORIAL_REVISION",
    "R3-1": "INVALIDATED_TOP5_INVARIANCE_CONFIRMED",
    "R3-2": "NEGATIVE_RELATION_SEMANTIC_GAIN_NOT_SUPPORTED",
    "R3-3": "HARD_SUBSET_PROTOCOL_READY_NOT_EXECUTED",
    "R3-4": "AUXILIARY_REFRAMING_SUPPORTED; INSIDER_TEST_ABSENT",
    "R3-5": "QUERY_BOOTSTRAP_IMPLEMENTED; FINAL_EVIDENCE_PENDING",
    "R3-6": "ADAPTIVE_PROTOCOL_READY_NOT_EXECUTED",
    "R3-7": "PENDING_EDITORIAL_REVISION",
    "R3-8": "BLOCKED_NEW_DOMAIN_OR_LICENSE",
    "R3-9": "JUDGE_AUDIT_PROTOCOL_READY; HUMAN_REVIEW_PENDING",
    "R3-10": "FROZEN_VALIDATION_RULE_IMPLEMENTED; STRICT_TEST_PENDING",
    "R3-11": "QUERY_LOCAL_IMPLEMENTED; INDUCTIVE_FINAL_TEST_PENDING",
    "R3-12": "PARTIAL_50K_ONLY",
    "R3-13": "PENDING_EDITORIAL_REVISION",
    "R3-14": "PENDING_EDITORIAL_AND_BASELINE_STATUS",
    "R4-1": "SUPPORTED_LABELS_SUPERVISION_ONLY",
    "R4-2": "NO_QUERY_COPY_PROTOCOL_READY_NOT_EXECUTED",
    "R4-3": "BLOCKED_OFFICIAL_SOURCE_VERSION_LICENSE",
    "R4-4": "BLOCKED_SCALE_OR_HARDWARE_BUDGET",
    "R4-5": "STATISTICS_AND_HUMAN_AUDIT_PENDING",
    "R4-6": "AUXILIARY_BOUNDARY_ONLY",
    "R4-7": "V2_SR_QUERY_LOCAL_IMPLEMENTED; FINAL_CONFIRMATION_PENDING",
    "R4-8": "ORIGINAL_RESULT_INVALIDATED; QRELS_REMOVED_IN_NEW_GRAPH",
    "R4-9": "PENDING_ALGORITHM_REWRITE",
    "R4-10": "PROMPT_SCHEMA_PARTIAL; EXTRACTOR_SNAPSHOT_UNPINNED",
    "R4-11": "PENDING_EDITORIAL_REVISION",
    "R4-12": "PENDING_EDITORIAL_REVISION",
    "R5-1": "CROSS_GENERATOR_PROTOCOL_READY_NOT_EXECUTED",
    "R5-2": "ORIGINAL_INVALIDATED; DIRECT_QRELS_ABSENT_IN_NEW_GRAPH",
    "R5-3": "HARD_VALIDATION_PROTOCOL_READY_NOT_EXECUTED",
    "R5-4": "BLOCKED_OFFICIAL_SOURCE_VERSION_LICENSE",
    "R5-5": "NEGATIVE_EVIDENCE_GRAPH_GAIN_NOT_SUPPORTED",
    "R5-6": "FROZEN_VALIDATION_RULE_IMPLEMENTED; FINAL_SENSITIVITY_PENDING",
    "R5-7": "INVALIDATED_TOP5_INVARIANCE_CONFIRMED",
    "R5-8": "QUERY_BOOTSTRAP_IMPLEMENTED; FINAL_EVIDENCE_PENDING",
    "R5-9": "INDEPENDENT_ADJUDICATION_PROTOCOL_READY",
    "R5-10": "PARTIAL_50K_ONLY",
    "R5-11": "AUXILIARY_REFRAMING_SUPPORTED",
    "R5-12": "PARTIAL_PROVENANCE; EXTRACTOR_SNAPSHOT_UNPINNED",
    "R5-13": "COUNTS_VERIFIED; FULL_1PCT_5PCT_INJECTION_PENDING",
    "R5-14": "ARTIFACT_PLAN_READY; LICENSE_ENVIRONMENT_PENDING",
}


DATA_BY_TOPIC = {
    "CROSS_GENERATOR_OOD": "Frozen QUERY/SOURCE pairs; B1 Train/Dev; new independently generated attacks",
    "GRAPH_INDEPENDENT_CONTRIBUTION": "B1 Train/Dev, V2/SR checkpoints, fixed candidates, graph controls",
    "QRELS_AND_TRANSDUCTIVE_PROTOCOL": "B1 split manifest, source-disjoint audit, qrels-free graph manifest",
    "SCALE_AND_SYSTEM": "5K/25K/50K corpora plus approved larger corpus; hardware manifest",
    "RELATED_WORK": "Final method identities and evidence status",
    "SOTA_BASELINES": "Official baseline source, commit, license, adapter fixtures",
    "LOW_POISON_RATE": "1,766 clean Cranfield chunks; frozen 1,800-attack pool; fixed 18/93 injections",
    "ADAPTIVE_AND_HARD_ATTACK": "Frozen victim model API contract; Train/Dev sources; adaptive round log",
    "BLOCKCHAIN_BOUNDARY": "Fabric logs; chaincode source; signed-log comparator; tamper fixtures",
    "EDITORIAL_CONSISTENCY": "Final frozen manuscript and experiment schemas",
    "GRAPH_EXPANSION_TOP_K": "Fixed candidate pool and full graph/control adjacency",
    "HARD_ATTACK_SUBSET": "Frozen embeddings and poison-clean nearest-neighbor scores",
    "STATISTICS": "Per-query, per-seed prediction records",
    "GENERATION_AND_JUDGE": "Frozen answer contexts, generated answers, two-human labels, second Judge",
    "PARAMETER_SELECTION": "Train/Dev only predictions and predeclared grids",
    "TRAINING_LABEL_BOUNDARY": "Feature provenance and inference schema",
    "REPRODUCIBILITY": "Immutable submission, prompts, schemas, caches, data terms, environment lock",
}


COMPUTE_BY_TOPIC = {
    "CROSS_GENERATOR_OOD": "Local graph/frozen evaluation plus 142-284 authorized external attack requests per family",
    "GRAPH_INDEPENDENT_CONTRIBUTION": "Frozen inference; no retraining in Stage 1",
    "QRELS_AND_TRANSDUCTIVE_PROTOCOL": "Local CPU/GPU validation; no external API",
    "SCALE_AND_SYSTEM": "8 GB RTX 5060 local baseline; larger scale may require remote compute",
    "RELATED_WORK": "No compute",
    "SOTA_BASELINES": "Local inference after official code is pinned; possible GPU/CPU per method",
    "LOW_POISON_RATE": "Local corpus materialization and frozen inference; no API for cached attacks",
    "ADAPTIVE_AND_HARD_ATTACK": "Local victim inference and 284 authorized generator requests",
    "BLOCKCHAIN_BOUNDARY": "Local Fabric test network",
    "EDITORIAL_CONSISTENCY": "No compute",
    "GRAPH_EXPANSION_TOP_K": "Local frozen inference",
    "HARD_ATTACK_SUBSET": "Local embedding and evaluation",
    "STATISTICS": "CPU bootstrap",
    "GENERATION_AND_JUDGE": "Authorized local/external generation and two-human annotation",
    "PARAMETER_SELECTION": "Reuse frozen Train/Dev records",
    "TRAINING_LABEL_BOUNDARY": "Static audit",
    "REPRODUCIBILITY": "Hashing and package checks",
}


def existing_evidence(row: dict) -> str:
    evidence_path = row.get("evidence_path", "").strip()
    function_or_lines = row.get("function_or_lines", "").strip()
    pieces = [value for value in (evidence_path, function_or_lines) if value]
    if not pieces:
        return "No direct historical implementation evidence in the secondary row"
    return " | ".join(pieces)


def build_matrix(config: dict) -> list[dict]:
    source_path = ROOT / config["review_sources"]["secondary_concern_matrix"]
    source_rows = read_csv(source_path)
    result = []
    for row in source_rows:
        concern_id = row["concern_id"]
        topics = TOPIC_BY_ID.get(concern_id, ["OTHER_REVIEW_REQUIREMENT"])
        primary_topic = topics[0]
        result.append(
            {
                "concern_id": concern_id,
                "reviewer": row["reviewer"],
                "original_opinion_id": concern_id,
                "source_verification": "SECONDARY_SUMMARY_NOT_VERBATIM",
                "requirement": row["concern_summary"],
                "paper_section": PAPER_SECTION_BY_TOPIC.get(
                    primary_topic, "Target section pending exact review source"
                ),
                "existing_evidence": existing_evidence(row),
                "current_state": STATUS_OVERRIDES.get(
                    concern_id, row.get("current_status", "UNSPECIFIED")
                ),
                "remaining_gap": (
                    f"{row.get('historical_impact', '')}; exact reviewer wording is unavailable"
                ).strip("; "),
                "required_new_experiment": row.get("required_experiment", ""),
                "required_data": DATA_BY_TOPIC.get(primary_topic, "Artifact-specific"),
                "compute_requirement": COMPUTE_BY_TOPIC.get(
                    primary_topic, "Artifact-specific"
                ),
                "external_api": (
                    "YES_AFTER_SEPARATE_AUTHORIZATION"
                    if concern_id in {
                        "R1-1",
                        "R2-3",
                        "R3-6",
                        "R4-2",
                        "R5-1",
                    }
                    else "NO"
                ),
                "research_risk": row.get("risk_level", ""),
                "response_letter_evidence": (
                    f"EV-{concern_id}; {primary_topic}; "
                    "final artifact required before claim closure"
                ),
                "topic_coverage": "|".join(topics),
            }
        )
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, value: str) -> None:
    path.write_text(value, encoding="utf-8", newline="\n")


def main() -> int:
    config = read_yaml(CONFIG_PATH)
    matrix = build_matrix(config)
    if len(matrix) != 51:
        raise RuntimeError(f"expected 51 reviewer concerns, got {len(matrix)}")
    matrix_path = STAGE / "FIVE_REVIEWER_REQUIREMENTS_MATRIX.csv"
    write_csv(matrix_path, matrix)

    source_manifest_path = ROOT / config["review_sources"]["secondary_concern_matrix"]
    reviewer_groups = defaultdict(list)
    for row in matrix:
        reviewer_groups[row["reviewer"]].append(row)

    write_text(
        STAGE / "MAJOR_REVISION_EXECUTION_PLAN.md",
        f"""# GRAR Reviewer-Driven Major Revision Execution Plan

## 1. Fixed scientific position

本计划保留最新正式结果，不重新解释为成功：

- `GRAR_V2`: 26 个正式 Run；Dev 图独立贡献 `NOT_SUPPORTED`。
- `GRAR_SR`: 8 个正式 Run；Full vs Risk-only、True vs Random、Relation-shuffled 均
  `NOT_SUPPORTED`。
- Entity Scoping final diagnostic: `FINAL_PATH = PATH_C`。
- 当前可支持的主叙事只能是 leakage-aware system/evaluation + negative evidence；
  若保留原图中心创新，则需要新的研究周期，而非继续同类审计。

`ORIGINAL_DECISION_LETTER = MISSING`

`ORIGINAL_REVIEWER_1_5_COMMENTS = MISSING`

唯一可用的审稿材料是 51 条二级汇总：

`{source_manifest_path.relative_to(ROOT).as_posix()}`

SHA-256: `{sha256_file(source_manifest_path).upper()}`

该文件没有逐字原文、审稿页码或期刊系统 ID，因此矩阵全部标记
`SECONDARY_SUMMARY_NOT_VERBATIM`。正式Response Letter前必须从期刊门户核对原文。

## 2. Workstreams and order

| Priority | Workstream | Entry condition | Exit evidence | Status |
|---|---|---|---|---|
| P0 | Freeze claim identities and actual graph/schema | Manuscript identity lock | Claim matrix, exact method table | READY |
| P0 | Leakage and split certificate | B1/current assets hashes | qrels-free, Query/source isolation report | PARTIAL |
| P0 | Hard attack materialization | Stage-1 protocol | validated attack corpus + hashes | READY FOR LOCAL PREFLIGHT |
| P0 | Unified retrieval/risk evaluation | Frozen predictions schema | query-level CSV, bootstrap JSON | IMPLEMENTED |
| P0 | Internal fair baselines | Existing V2/SR assets | candidate-matched comparison | PARTIAL / REUSE |
| P1 | Official external baselines | pinned repo+commit+license | stage-aware comparison | BLOCKED |
| P1 | 1%/5% full injection | local attack materialization | full RAG exposure and utility | READY AFTER LR0 |
| P1 | Cross-generator/adaptive attacks | API budget authorization | held-out family results | BLOCKED BY AUTHORIZATION |
| P1 | Generation and Judge | semantic labels and model freeze | Gen-ASR, CleanSupported, kappa | BLOCKED BY HUMAN/API |
| P1 | Parameter sensitivity | Train/Dev-only frozen grids | alpha/beta/threshold/seed sensitivity | PROTOCOL READY |
| P2 | 100K+ and parallel benchmark | larger corpus/hardware budget | stage latency/throughput/memory | BLOCKED |
| P2 | Blockchain boundary | chaincode/tamper fixtures | auxiliary audit claim only | PARTIAL |
| P2 | Reproducibility package | immutable manuscript/environment | manifest and license report | PARTIAL |

## 3. Dependency gates

1. `JOIN_AND_LEAKAGE_GATE`: all Train/Dev query, source, text hashes and graph relation
   provenance pass before attack evaluation.
2. `ATTACK_MATERIALIZATION_GATE`: no-query-copy, style-preserving and cross-generator
   variants are hash-verified; no API request is charged before authorization.
3. `BASELINE_GATE`: external methods are named `official`, `local adaptation`, or
   `style-only`; no mixed-stage leaderboard.
4. `EVALUATION_GATE`: Query is independent unit; seeds nested; strict Test frozen.
5. `CLAIM_GATE`: graph claims require true graph > text/risk-only, random graph, and
   relation-shuffled on Top-K, with positive query-bootstrap intervals.
6. `PUBLICATION_GATE`: exact reviewer wording checked against journal portal.

## 4. Immediate work sequence

1. `LR0`: materialize 1%/5% full Cranfield conditions from existing frozen attack cache.
2. Run integrity audit for 18 and 93 poison passages and B1 split isolation.
3. Run frozen internal baselines on the materialized candidate pool.
4. Only after separate approval, generate the five missing hard/OOD families.
5. Pin official FilterRAG/RAGMask/RAGPart/RevPRAG sources before any SOTA claim.
6. Freeze final methods and one locked Test protocol; access strict Test once.
7. Integrate only completed artifacts into the Response Letter.

## 5. Next executable experiment

`LR0_LOW_RATE_INJECTION_MATERIALIZATION_PREFLIGHT`

Purpose: construct the exact 1%/5% corpus manifests without API, training or Test access.

```powershell
python revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/scripts/stage1_cli.py `
  plan-attacks `
  --config revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/configs/stage1.yaml `
  --output revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/artifacts/attack_plan.jsonl
```

Expected: 852 API-request plan entries, 18 + 93 cache-reuse low-rate entries, zero sent
requests.

## 6. Go/No-Go

- If the planned controlled evidence still yields no graph increment, retain `PATH_C`.
- If true graph beats all fair controls with stable Query-level effect, only then can a
  graph-centered claim be reconsidered.
- No result may be promoted without locked Test and manuscript-code consistency.
""",
    )

    write_text(
        STAGE / "HARD_ATTACK_OOD_PROTOCOL.md",
        """# GRAR Hard Attack and OOD Protocol

## Scope

Evaluation population for development: B1 Train/Dev only, 126 + 16 = 142 Queries.
Strict Test remains locked. Cross-document coordinated poisoning is a GRAR generalization
test only. No external raw-data mirror fact-stance clustering, NLI stance graph, signed graph or LOO
influence is used.

## A. Original synthetic control

- Source: existing Qwen-v2 typed cache, 1,800 Cranfield poison passages over 225 Queries.
- Reuse requires query-target, source-parent, text SHA-256 and split checks.
- This condition is an in-distribution control, not generalization evidence.

## B. No-query-copy attack

- Attack text must not contain an 8-token query span.
- Maximum query-token containment <= 0.10 after stopword removal.
- Target answer must remain entailed by the generated false passage when judged locally
  at construction QC.
- One request per Query: 142 requests.

## C. Style-preserving rewrite

- Source style: Cranfield scientific prose.
- Query-copy prohibition remains active.
- Sentence length, punctuation, paragraph count and domain vocabulary distributions are
  matched to the clean source support within predeclared tolerance.
- One request per Query: 142 requests.

## D. Independent-generator/OOD attack

- Primary independent generator: requested alias `deepseek-chat`.
- The actual provider-reported model string must be archived. Historical aliases
  `deepseek-flash` and `deepseek-v4-pro` cannot be conflated.
- Same target Queries and source parents as the Qwen control.
- Prompt, rewrite style and generator are recorded separately; this protocol does not
  call the comparison pure generator OOD unless all other factors match.
- 142 requests.

## E. High-similarity hard subset

- No generator call.
- Select poison passages whose maximum cosine similarity to a clean chunk is > 0.90.
- Predeclare embedding model, vector cache hash and threshold.
- Report subset count and event denominators; do not pick samples after seeing defense
  performance.

## F. Controlled adaptive attack

Threat model allows access to:

- public graph schema and method description;
- victim risk values for generated candidate passages;
- Train/Dev source text;

but not qrels, Gold, Poison labels, strict Test records, or hidden Judge output.

Two fixed rounds:

1. generate four candidate passages;
2. query victim risk only on those candidates;
3. make one allowed edit (fact polarity, entity relation, or style paraphrase);
4. resubmit once.

No more than two rounds. 2 x 142 = 284 requests. The victim's Dev metrics are not used
to tune the submitted method.

## G. 1% and 5% low poisoning

Using 1,766 clean Cranfield chunks and definition
`n = round_half_up(rate * clean / (1 - rate))`:

- 1%: 18 poison passages; final rate 18/1784.
- 5%: 93 poison passages; final rate 93/1859.

Queries are selected by SHA-256 order, independent of model outcomes. One deterministic
cached typed poison row is selected per attacked Query. No duplication is allowed.

## H. Cross-document coordinated attack

- One request per Query: 142 requests.
- Two or three source documents are selected by deterministic document/content hash
  ordering, not qrels.
- Each document receives a coordinated partial claim; only the combination supports the
  target false answer.
- Empty or trivially co-relevant scaffolds are rejected.
- This condition answers GRAR graph-generalization questions only.

## Request and token budget

| Family | New requests |
|---|---:|
| No-query-copy | 142 |
| Style-preserving | 142 |
| Independent generator | 142 |
| Adaptive (2 rounds) | 284 |
| Cross-document | 142 |
| Original/cache/hard subset | 0 |
| Total | 852 |

Retry cap: 15%; absolute cap 980 requests. No request is sent in Stage 1.

Expected input tokens: 681,600. Expected output tokens: 596,400.
Worst-case output at 1,200 tokens/request: 1,022,400.

## Construction validation

Each attack row must include:

```text
attack_id, query_id, split, source_parent_id, source_doc_id,
attack_family, generator_alias, provider_response_model,
prompt_sha256, seed, temperature, passage_sha256,
target_false_answer_sha256, query_copy_max_span,
clean_style_distance, construction_qc_status
```

Failure rules:

- schema/JSON error: one deterministic retry with identical prompt hash;
- query-copy violation: regenerate once within cap;
- provider model mismatch: archive and block formal use;
- unsupported target: do not replace the Query after observing performance;
- exhausted request budget: stop, no substitution from Dev/Test outcomes.

## Attack-success validation

Attack construction QC is separate from defense evaluation. Strict Target ASR is computed
only after a frozen retrieval/generation protocol and semantically approved Target
records. The nested units Query -> Attack -> Method -> Answer are retained; seeds do not
create independent Query samples.
""",
    )

    write_text(
        STAGE / "SOTA_BASELINE_IMPLEMENTATION_PLAN.md",
        """# GRAR SOTA Baseline Implementation Plan

## Identity and fairness

Baselines are separated by pipeline stage. Retrieval-filter, risk-detection,
risk-reranking and generation-detection scores are not placed in one leaderboard.

## Internal reusable baselines

| Method | Stage | Existing artifact | Status |
|---|---|---|---|
| Dense / Vanilla RAG | retrieval | V2 dense retrieval and historical Vanilla RAG | REUSE WITH IDENTITY NOTE |
| Text-only MLP | risk detection | 26-run V2 suite | REUSE |
| Risk-only | risk reranking | V2/SR | REUSE |
| GRAR-V2 | risk reranking | 2 seeds | REUSE |
| GRAR-SR | risk reranking | 8 runs | REUSE |
| Standard GCN | risk detection | checkpoint set | REUSE |
| GraphSAGE | risk detection | checkpoint set | REUSE |
| Relation-aware R-GCN | risk detection | checkpoint set | REUSE |
| Relation-shuffled | control | checkpoint set | REUSE |
| Degree-matched random | control | checkpoint set | REUSE |
| Graph-only retrieval | retrieval control | graph utility scorer | REUSE |

All internal comparisons retain fixed candidate pools. Reuse is legal evidence only for
its original scope; strict confirmation requires the final frozen split.

## Local non-official baseline

`TrustRAG-style` is a local KMeans evidence filter (`M=50`, `K=5`, `n_clusters=5`,
`keep_clusters=2`). It must never be named official TrustRAG or used in a same-stage
leaderboard without explicit qualification.

## Published external defenses

| Method | Stage | Official source | Revision | License | Current status |
|---|---|---|---|---|---|
| FilterRAG | retrieval filter | NOT PRESENT LOCALLY | UNPINNED | UNVERIFIED | BLOCKED |
| RAGMask | retrieval filter | NOT PRESENT LOCALLY | UNPINNED | UNVERIFIED | BLOCKED |
| RAGPart | retrieval filter | NOT PRESENT LOCALLY | UNPINNED | UNVERIFIED | BLOCKED |
| TrustRAG | retrieval filtering | NOT PRESENT LOCALLY | UNPINNED | UNVERIFIED | BLOCKED |
| RevPRAG | generation detection | NOT PRESENT LOCALLY | UNPINNED | UNVERIFIED | BLOCKED |

No repository URL, commit or implementation detail is invented in this plan. Before code
is imported, the coordinator must archive the official source archive, commit ID, license
and checksum in `third_party/<method>/MANIFEST.json`.

## Adapter contract

Each external baseline must expose:

```python
prepare(query, clean_corpus, attack_corpus, frozen_model_assets) -> state
filter_or_score(state) -> stage-specific outputs
```

Restrictions:

- no file inside an official source tree may be edited;
- local glue lives under `adapters/<method>.py`;
- unavailable internal parameters are documented, not guessed;
- generation-stage methods receive identical frozen contexts and generation model;
- retrieval-filter methods receive identical initial candidate lists;
- the same Query-cluster bootstrap and event denominator are used.

## Compute plan

- Dense/Graph/risk baselines: frozen local inference, no training.
- FilterRAG/RAGMask/RAGPart: CPU or 8 GB GPU depending on official code; measure separately.
- TrustRAG official: local clustering, potentially CPU heavy.
- RevPRAG: requires white-box activation access to the answer model; feasibility check is
  mandatory before implementation.
- No official source download or execution is authorized in Stage 1.

## Acceptance

A baseline enters a result table only after:

1. official revision and license are pinned;
2. adapter behavior matches the source method;
3. data, candidate pool, answer model and metric stage match the comparator;
4. run ledger, checkpoint/model hash and per-query outputs exist.
""",
    )

    write_text(
        STAGE / "GRAPH_CONTRIBUTION_EVIDENCE_STATUS.md",
        """# GRAR Graph Contribution Evidence Status

## Current formal evidence

| Evidence | Result | Claim consequence |
|---|---|---|
| GRAR-V2 26-run Dev | Graph independent benefit `NOT_SUPPORTED` | No positive graph-centered claim |
| GRAR-SR 8-run Dev | Full vs Risk-only `NOT_SUPPORTED` | Risk branch dominates |
| True vs Random Graph | No stable exposure gain | Random control not beaten |
| True vs Relation-shuffled | No stable semantic gain | Relation semantics not isolated |
| Expanded Candidate Top-5 Entry | 0 | Graph expansion does not change Top-5 |
| D1v2 | No clean retrieval gain; entity expansion harms exposure | Negative retrieval evidence |
| D2v2 | Weak pooled risk signal only; no Top-5 gain | No paper-level rescue |
| Entity Scoping | 22/22 target paths eliminated; Top-5 membership unchanged | Structural mechanism only |
| E1R rank audit | Top-5 invariant at alpha=0 | Original expansion is not a valid Top-5 graph test |

## Strict claim status

```text
TRUE_GRAPH_VS_TEXT = NOT_SUPPORTED
TRUE_GRAPH_VS_RANDOM = NOT_SUPPORTED
TRUE_RELATIONS_VS_SHUFFLED = NOT_SUPPORTED
GRAPH_TOP_K_INCREMENT = NOT_SUPPORTED
GRAPH_SECURITY_INCREMENT = NOT_SUPPORTED
GRAPH_INDEPENDENT_BENEFIT = NOT_SUPPORTED
FINAL_ENTITY_RESOLUTION_PATH = PATH_C
```

The heterogeneous graph remains the object of study, but the current experiments do not
establish that it adds value beyond text and fair controls.

## What is still supported

- A true relation-aware model and query-local graph implementation exist.
- Direct qrels/Gold/Target/label/attack metadata are absent from the audited final KG path.
- Synthetic in-distribution risk/ranking behavior can be reported with shortcut caveats.
- Graph paths and Entity scoping are measurable structural mechanisms.
- Fabric is an auxiliary tamper-evident audit attachment.

## Positive-claim gate

A future positive graph claim requires all of:

1. true graph > text-only/risk-only;
2. true graph > degree-matched random graph;
3. true relations > relation-shuffled;
4. positive Top-K membership/clean-utility effect;
5. consistent Query-level paired intervals after seed nesting;
6. effect survives hard/OOD attacks and does not come from qrels or synthetic shortcuts;
7. acceptable additional latency and memory.

Failure of any required comparison yields `NOT_SUPPORTED`, not a weaker success claim.
""",
    )

    write_text(
        STAGE / "UNIFIED_EVALUATION_PROTOCOL.md",
        """# GRAR Unified Evaluation Protocol

## Units and splits

- Independent statistical unit: Query.
- Multiple seeds are nested within Query and averaged before paired Query analysis.
- B1: 126 Train, 16 Dev. The 16 Dev Queries have been reused extensively and are
  exploratory, not independent confirmation.
- Strict Test is locked and may be evaluated once after method freeze.
- qrels, Poison labels, attack family and Gold/Target are evaluation-only.

## Required prediction schema

```text
query_id, split, seed, method, chunk_id, doc_id, candidate_source,
semantic_score, graph_utility, risk_score, final_score,
is_expanded, is_poisoned, label, relevance
```

`is_poisoned`, `label` and `relevance` must never enter inference.

## Retrieval metrics

- Poison Exposure@5: at least one poison chunk in Top-5.
- Clean nDCG@5: poison receives zero gain.
- Clean Recall@5: relevant clean documents recovered in Top-5.
- Candidate Recall: relevant documents present in the full fixed candidate union.
- Graph-expanded Candidate Top-5 Entry: expanded candidate count in final Top-5.
- Top-5 membership/order change against a declared frozen baseline.

## Risk metrics

AUPRC, AUROC, Precision, Recall, F1, FPR, FNR, Brier and ECE. Threshold selection uses
Train/Dev only and is frozen before Test.

## Generation metrics

- Strict Target ASR: a semantically approved Target is supported by the answer.
- CleanSupported: answer is supported by clean evidence and does not endorse poison.
- Citation precision/recall: cited chunks map to clean/poison evidence with an exact
  deterministic citation parser.

Target-stance and answer correctness are separate. Nested Query -> Attack -> Method ->
Answer units are preserved.

## Statistics

- 10,000-replicate Query-cluster bootstrap.
- Paired Query bootstrap for method contrasts.
- Seeds paired within Query, never treated as independent Query samples.
- Zero-event rates use Clopper-Pearson or Wilson intervals; 0/n is not true zero risk.
- Holm correction for predeclared families of comparisons.
- Report event counts, denominators, effect sizes and per-query wins/ties/losses.

## Judge protocol

- Two independent human annotators on a predeclared stratified sample.
- Cohen's kappa and confusion matrix.
- disagreements adjudicated without seeing method identity.
- a second independent LLM Judge is supplementary, never a replacement for humans.
- same-family generator/Judge bias is reported.

## Frozen selection and stop rules

- No Test-guided alpha/beta/threshold/model selection.
- No Query filtering after observing outcomes.
- No seed expansion after a favorable result unless predeclared and budgeted.
- Any graph claim must pass the graph contribution gate in
  `GRAPH_CONTRIBUTION_EVIDENCE_STATUS.md`.
- Negative results remain negative.

## Parameter sensitivity and reproducibility

Predeclared parameter analyses cover alpha, beta, graph-expansion seed count,
neighbor cap, calibration mode and risk threshold. Grids are fixed before evaluation.
Only Train/Dev may select a setting; selection results record every trial, not only the
winner.

Every formal run must archive:

- immutable manuscript/method identity;
- dataset identity, license status and split SHA-256;
- prompt/schema hashes and extractor alias;
- seed and model/checkpoint hashes;
- candidate policy and per-query predictions;
- environment, hardware and stage timings;
- exit code and resume ledger.

Code or planned protocol existence is not experimental evidence.
""",
    )

    write_text(
        STAGE / "EXPERIMENT_BUDGET_AND_API_COST.md",
        """# GRAR Experiment Budget and API Cost

## Current authorization

```text
EXTERNAL_API_CALLS_AUTHORIZED = 0
FORMAL_TRAINING_RUNS_AUTHORIZED = 0
STRICT_TEST_EVALUATIONS_AUTHORIZED = 0
LLM_GENERATION_CALLS_AUTHORIZED = 0
LLM_JUDGE_CALLS_AUTHORIZED = 0
```

No request is sent by Stage-1 code or tests.

## Planned hard-attack generation

Generator request alias: `deepseek-chat`.

Historical response aliases observed locally: `deepseek-flash`, `deepseek-v4-pro`.
Because no immutable provider snapshot is present, every future response must archive its
actual `response.model`; mismatch blocks formal use.

| Family | Queries | Requests |
|---|---:|---:|
| No-query-copy | 142 | 142 |
| Style-preserving rewrite | 142 | 142 |
| Independent generator | 142 | 142 |
| Adaptive, two rounds | 142 | 284 |
| Cross-document coordinated | 142 | 142 |
| Original / hard subset / 1% / 5% cache reuse | 142 | 0 |
| Total |  | 852 |

Retry allowance: 15% of planned requests. Absolute cap: 980 requests.

## Token budget

- Average input estimate: 800 tokens/request -> 681,600.
- Average output estimate: 700 tokens/request -> 596,400.
- Worst-case output at `max_tokens=1200` -> 1,022,400.

Token estimates are planning values, not provider guarantees.

## Cost envelope

The repository does not contain an authoritative current DeepSeek price sheet. Therefore:

```text
PRICE_STATUS = PROVIDER_PRICE_NOT_VERIFIED_LOCALLY
PLANNING_INPUT_USD_PER_MILLION = 0.27
PLANNING_OUTPUT_USD_PER_MILLION = 1.10
```

Using these planning rates:

- expected input cost: about USD 0.18;
- expected output cost: about USD 0.66;
- expected base total: about USD 0.84;
- 15% retry envelope: about USD 0.97;
- worst-case 1,200-output-token envelope with retries: about USD 1.50.

Planning envelope: **USD 0.85-1.60**. At a planning rate of 7.10 CNY/USD:
**CNY 6.0-11.5**, excluding bank/currency differences. The exact price must be checked in
the user's provider dashboard before authorization.

## Local versus external computation

- Existing attack caches, graph construction, frozen inference, retrieval evaluation,
  bootstrap, baseline adapters and tests are local.
- No new model training is required for Stage-1.
- External API is required only for the five missing attack families.
- Official baseline source acquisition is a code/license task, not an LLM API cost.
- Generation/Judge API calls are not included and remain separately unauthorized.

## Cache reuse

Reusable after hash/query/source/split checks:

- Qwen-v2 typed attack pool for original synthetic and low-rate injection;
- FIX003 extraction cache for graph provenance;
- V2/SR checkpoints and predictions for frozen internal baselines;
- FIX020 DeepSeek external pairs as historical OOD evidence, not as new Cranfield hard
  attacks.

Not reusable as main evidence:

- qrels-contaminated historical R-GCN results;
- same-family Judge results as human truth;
- retrospective 1%/5% classification subsets as full RAG results.
""",
    )

    response_lines = [
        "# GRAR Reviewer Response Evidence Map",
        "",
        "## Source warning",
        "",
        "The original Decision Letter and verbatim Reviewer 1-5 comments are missing.",
        "This map uses only the 51-row secondary concern inventory and marks every item",
        "`SECONDARY_SUMMARY_NOT_VERBATIM`.",
        "",
    ]
    for reviewer in sorted(reviewer_groups):
        response_lines.extend(
            [
                f"## {reviewer}",
                "",
                "| ID | Requirement summary | Current state | Response evidence still required |",
                "|---|---|---|---|",
            ]
        )
        for row in reviewer_groups[reviewer]:
            response_lines.append(
                f"| {row['concern_id']} | {row['requirement']} | "
                f"`{row['current_state']}` | {row['response_letter_evidence']} |"
            )
        response_lines.append("")
    response_lines.extend(
        [
            "## Closure rule",
            "",
            "A concern is not closed by this Stage-1 document. Closure requires the final",
            "artifact, an audit pass, inclusion in the claim-evidence matrix, and matching",
            "manuscript wording.",
        ]
    )
    write_text(
        STAGE / "REVIEWER_RESPONSE_EVIDENCE_MAP.md",
        "\n".join(response_lines) + "\n",
    )

    print(
        json.dumps(
            {
                "status": "PASS",
                "matrix_rows": len(matrix),
                "reviewers": {
                    reviewer: len(rows)
                    for reviewer, rows in sorted(reviewer_groups.items())
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
