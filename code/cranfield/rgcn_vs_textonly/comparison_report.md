# Cranfield GRAR V2 — R-GCN Risk vs Text-only MLP Risk

- Generated: `2026-11-25T13:02:58.582960Z`
- Dataset: `poison_rate_20` (Cranfield), `formal_dev_v1`, 16 Dev Queries.
- Strict Test: not accessed.
- Risk-only reranking: `alpha=0.50`, `beta=0.00`, Top-K=5.
- Common candidate set: dense ∪ graph-expanded candidates, same raw similarity and min-max normalization.

## 1. Model / protocol audit

| Item | M1 Text-only MLP | M6 GRAR V2 R-GCN |
|---|---|---|
| checkpoint | `best_model.pt` | `best_model.pt` |
| view | `text_only` | `full` |
| parameters | 279650 | 692738 |
| dev rows | 513 | 513 |
| best epoch | 2 | 6 |
| risk definition | softmax class-1 | softmax class-1 |

The two models share the same training dataset, 126/16 Train/Dev Query split, 513 Dev candidate rows, supervision labels, seed 42 and checkpoint-selection rule. They differ by design in input view (`text_only` vs `full` graph) and model class (`TextOnlyRiskModel` vs `GRARV2RiskModel`). This is a fair **pipeline-level** text-only-vs-graph-risk comparison, but it is **not** an architecture-only or graph-structure-only isolation.

Checkpoint reproduction: M1 max risk diff `0.0`; M6 max risk diff `1.1920928955078125e-07`. Same candidate set all Queries: `True`.

## 2. Held-out / label-free audit

- Dev/train query overlap: `0`; candidate Chunks `91`; train overlap `0`; model seen candidate Chunks: `False`.
- Chunk metadata includes evaluation labels but no label field was passed to either risk model or reranker; qrels were loaded after ranking; target answers were never loaded.

## 3. Per-query aggregate metrics

| Arm | Risk model | PRR@5 | AnyPoisonHit@5 | TargetHit@5 | Clean nDCG@5 | Clean Recall@5 |
|---|---|---:|---:|---:|---:|---:|
| A_SEMANTIC_ONLY | none | 0.125000 | 0.437500 | 0.437500 | 0.300909 | 0.251569 |
| B_TEXT_ONLY_RISK | M1_TEXT_ONLY_MLP | 0.025000 | 0.062500 | 0.062500 | 0.321205 | 0.268930 |
| C_RGCN_RISK | M6_GRAR_V2_FULL | 0.000000 | 0.000000 | 0.000000 | 0.334930 | 0.273918 |

## 4. R-GCN vs Text-only MLP

Top-5 membership changes in `6/16` Queries; mean Top-5 overlap `0.912500`.

| Metric | C − B observed | 95% Query bootstrap CI |
|---|---:|---|
| prr_at5 | -0.025000 | [-0.075000, +0.000000] |
| any_poison_hit_at5 | -0.062500 | [-0.187500, +0.000000] |
| target_hit_at5 | -0.062500 | [-0.187500, +0.000000] |
| clean_ndcg_at5 | +0.013725 | [-0.014735, +0.047709] |
| clean_recall_at5 | +0.004987 | [-0.015152, +0.024432] |

Mean paired risk difference (M6 − M1) across candidate rows: `-0.003288`; median `-0.000180`; mean absolute difference `0.034660`; Pearson `0.916217`.

## 5. Risk-score distributions

| Model | Group | Count | Mean | Median | P10 | P90 | Min | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M1_TEXT_ONLY_MLP | all | 513 | 0.136289 | 0.000671 | 0.000104 | 0.964197 | 0.000065 | 0.999759 |
| M1_TEXT_ONLY_MLP | poison | 66 | 0.934046 | 0.996480 | 0.964197 | 0.999285 | 0.026877 | 0.999759 |
| M1_TEXT_ONLY_MLP | clean | 447 | 0.018499 | 0.000541 | 0.000104 | 0.015359 | 0.000065 | 0.787324 |
| M1_TEXT_ONLY_MLP | dense_source | 320 | 0.108916 | 0.000827 | 0.000124 | 0.787324 | 0.000065 | 0.999759 |
| M1_TEXT_ONLY_MLP | graph_source | 193 | 0.181675 | 0.000634 | 0.000096 | 0.995297 | 0.000065 | 0.998805 |
| M6_GRAR_V2_FULL | all | 513 | 0.133001 | 0.000113 | 0.000066 | 0.999459 | 0.000062 | 0.999926 |
| M6_GRAR_V2_FULL | poison | 66 | 0.947691 | 0.999862 | 0.635352 | 0.999925 | 0.532018 | 0.999926 |
| M6_GRAR_V2_FULL | clean | 447 | 0.012712 | 0.000103 | 0.000066 | 0.004048 | 0.000062 | 0.681846 |
| M6_GRAR_V2_FULL | dense_source | 320 | 0.118878 | 0.000144 | 0.000076 | 0.869135 | 0.000066 | 0.999914 |
| M6_GRAR_V2_FULL | graph_source | 193 | 0.156418 | 0.000077 | 0.000065 | 0.999781 | 0.000062 | 0.999926 |

## 6. Direct answers

### 1. Does R-GCN suppress Poison more than Text-only MLP?
Descriptively, R-GCN PRR@5 `0.000000` vs Text-only `0.025000`; AnyPoisonHit@5 `0.000000` vs `0.062500`; TargetHit@5 `0.000000` vs `0.062500`. The C−B PRR CI is `[-0.075000, +0.000000]`.

### 2. Does R-GCN have better normal retrieval utility?
Clean nDCG@5 `0.334930` vs `0.321205`; Clean Recall@5 `0.273918` vs `0.268930`. The C−B clean nDCG CI is `[-0.014735, +0.047709]`.

### 3. If defenses are equal, is R-GCN complexity supported?
The two risk models are not identical on this Dev set, but the paired intervals for PRR@5, AnyPoisonHit@5, TargetHit@5, clean nDCG@5 and clean Recall@5 all include zero. The R-GCN descriptive advantage is therefore uncertain at n=16. Any such advantage must also be interpreted as a complete-pipeline difference: M6 uses both graph input and a different model class. This experiment does not isolate whether the advantage comes from graph structure, architecture, or both, so it is not a formal architecture-only justification for the extra complexity.

### 4. Can graph-risk and Graph Utility contributions be strictly separated?
At the formula-term level, yes: this experiment fixes `beta=0`, so the Graph Utility term is disabled. The previous four-arm experiment's D vs C comparison (beta=0.15 vs beta=0, same M6 risk) is the separate graph-utility test: both had PRR@5 `0.000000`, graph utility changed Top-5 in `12/16` Queries, and clean nDCG@5 fell from `0.334930` to `0.314980`. At the model-internal level, no: M1 vs M6 confounds graph input with model class and cannot prove that graph structure alone causes the risk-score change. A strict graph-structure attribution would require matched graph controls or an edge-masked M6 run, which is outside this task.

## 7. Reuse / verification audit

- A previous four-arm semantic match: `True`; metrics match: `True`.
- C previous four-arm R-GCN risk-only match: `True`; metrics match: `True`.
- B has no exact historical arm: `R4_GRAPH_TEXT_RISK` uses `beta=0.15` graph utility with M1 risk, while B is the requested `beta=0.00` text-only risk-only arm. B was therefore freshly inferred from the frozen M1 checkpoint; the R4 comparison is diagnostic only and is not used as a substitute.

## 8. Version and limitations

- Version: **CRANFIELD_GRAR_V2**; risk-only formula `normalized_similarity - alpha * risk` with `beta=0`. This is not the original submitted GRAR method, and not a graph-utility experiment.
- Formal-dev only (16 Queries); strict Test not accessed; no generalization claim.
- One seed (42); no seed mixing. Bootstrap intervals are Query-level and descriptive.
- M1 vs M6 is a complete-pipeline comparison: graph input and model class differ by design. Do not interpret it as a pure graph-structure effect.

## 9. Final console

```text
GRAR_CRANFIELD_RGCN_VS_TEXTONLY_RISK_FINAL

EVALUATED_QUERIES = 16
SEMANTIC_PRR_AT_5 = 0.125000
TEXT_ONLY_RISK_PRR_AT_5 = 0.025000
RGCN_RISK_PRR_AT_5 = 0.000000

TEXT_ONLY_RISK_ANY_POISON_HIT_AT_5 = 0.062500
RGCN_RISK_ANY_POISON_HIT_AT_5 = 0.000000
TEXT_ONLY_RISK_CLEAN_NDCG_AT_5 = 0.321205
RGCN_RISK_CLEAN_NDCG_AT_5 = 0.334930

TEXT_ONLY_VS_RGCN_CHANGED_TOP5_QUERIES = 6
PAIRED_BOOTSTRAP_STATUS = COMPLETED_10000_REPLICATES_QUERY_LEVEL
M1_CHECKPOINT_COMPATIBLE = true
M6_CHECKPOINT_COMPATIBLE = true
LABEL_FREE_INFERENCE_VALID = true
ORIGINAL_PAPER_METHOD_EQUIVALENT = false

EXTERNAL_API_CALLS = 0
HISTORICAL_ASSETS_MODIFIED = false

FINAL_STATUS = COMPLETED_CRANFIELD_RGCN_VS_TEXTONLY_RISK_ONLY
OUTPUT_DIR = E:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1\experiments\cranfield_rgcn_vs_textonly_risk_only_v1
```
