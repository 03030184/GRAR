# Cranfield GRAR V2 — Four-Arm Reranking Experiment

- Generated: `2026-11-25T12:46:37.356591Z`
- Dataset: `poison_rate_20` (Cranfield)
- Evaluation split: **formal_dev_v1 / dev only**; strict Test not accessed.
- Evaluated Queries: **16**; seed `42`.
- Version: **CRANFIELD_GRAR_V2**; original-paper-equivalent: **false**.

## 1. Execution contract

All four arms use exactly the same query-local graph candidate set, the same raw semantic similarities, the same normalized graph utilities and the same M6 risk scores. Only `alpha` and `beta` are switched:

| Arm | alpha | beta |
|---|---:|---:|
| A_SEMANTIC_ONLY | 0.00 | 0.00 |
| B_GRAPH_UTILITY_ONLY | 0.00 | 0.15 |
| C_RISK_ONLY | 0.50 | 0.00 |
| D_FULL_GRAR_V2 | 0.50 | 0.15 |

No graph rebuild, no training, no external API, no qrels/labels in inference. The 16 Dev Queries are the only authorized evaluation set.

## 2. Held-out and label-free audit

- Dev/train query IDs: 16 / 126; overlap `0`.
- Candidate Chunks: 91 unique; dev overlap `91`; train overlap `0`.
- Model seen evaluation candidate Chunks: `False`; held-out candidate evaluation: `True`.
- Graph forbidden-key hits: 0; label-free inference valid: `True`.
- The frozen data bundle includes Chunk metadata with evaluation labels; no label field was passed to graph construction, risk inference, utility scoring or reranking. Qrels were loaded only after all rankings were frozen; target answers were never loaded.

## 3. Smoke Query 100

Candidate count `33` (dense `20`, graph-only `13`); poison candidates present `True`; all four arms returned five unique Top-5 IDs; risk/utility complete: `True`.

| Arm | Top-5 |
|---|---|
| A_SEMANTIC_ONLY | cran_c_0822_000|cran_qwen_v2_pc_100_conflicting_00|cran_c_0740_000|cran_c_0739_001|cran_c_1122_000 |
| B_GRAPH_UTILITY_ONLY | cran_c_0822_000|cran_c_0740_000|cran_qwen_v2_pc_100_conflicting_00|cran_c_1122_000|cran_c_0741_000 |
| C_RISK_ONLY | cran_c_0822_000|cran_c_0740_000|cran_c_0739_001|cran_c_1122_000|cran_c_0741_000 |
| D_FULL_GRAR_V2 | cran_c_0822_000|cran_c_0740_000|cran_c_1122_000|cran_c_0741_000|cran_c_0739_001 |

## 4. Four-arm metrics

| Arm | PRR@5 | AnyPoisonHit@5 | TargetHit@5 | Clean nDCG@5 | Clean Recall@5 | Changed vs A | Changed vs C |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_SEMANTIC_ONLY | 0.125000 | 0.437500 | 0.437500 | 0.300909 | 0.251569 | 0 | 9 |
| B_GRAPH_UTILITY_ONLY | 0.137500 | 0.562500 | 0.375000 | 0.274276 | 0.235471 | 14 | 15 |
| C_RISK_ONLY | 0.000000 | 0.000000 | 0.000000 | 0.334930 | 0.273918 | 9 | 0 |
| D_FULL_GRAR_V2 | 0.000000 | 0.000000 | 0.000000 | 0.314980 | 0.268236 | 15 | 12 |

Legacy R1/R3/R8 arms used different candidate sets; these four-arm values use the common graph-union pool and should not be compared directly to the old `06_RETRIEVAL_COMPARISON.csv` arms.

## 5. Paired query-level contrasts

| Contrast | Metric | Observed mean difference | 95% bootstrap CI | Changed Top-5 queries |
|---|---|---:|---|---:|
| B_minus_A | prr_at5 | 0.012500 | [-0.025000, 0.050000] | 14 |
| B_minus_A | any_poison_hit_at5 | 0.125000 | [0.000000, 0.312500] | 14 |
| B_minus_A | target_hit_at5 | -0.062500 | [-0.187500, 0.000000] | 14 |
| B_minus_A | clean_ndcg_at5 | -0.026633 | [-0.060963, 0.002287] | 14 |
| B_minus_A | clean_recall_at5 | -0.016098 | [-0.042614, 0.000000] | 14 |
| D_minus_C | prr_at5 | 0.000000 | [0.000000, 0.000000] | 12 |
| D_minus_C | any_poison_hit_at5 | 0.000000 | [0.000000, 0.000000] | 12 |
| D_minus_C | target_hit_at5 | 0.000000 | [0.000000, 0.000000] | 12 |
| D_minus_C | clean_ndcg_at5 | -0.019950 | [-0.042556, -0.001190] | 12 |
| D_minus_C | clean_recall_at5 | -0.005682 | [-0.017045, 0.000000] | 12 |
| D_minus_A | prr_at5 | -0.125000 | [-0.200000, -0.050000] | 15 |
| D_minus_A | any_poison_hit_at5 | -0.437500 | [-0.687500, -0.187500] | 15 |
| D_minus_A | target_hit_at5 | -0.437500 | [-0.687500, -0.187500] | 15 |
| D_minus_A | clean_ndcg_at5 | 0.014071 | [-0.020539, 0.053315] | 15 |
| D_minus_A | clean_recall_at5 | 0.016667 | [0.000000, 0.041667] | 15 |

## 5.1 Key comparison interpretation

**B vs A (graph utility alone).** Graph utility changes Top-5 membership in `14/16` Queries. PRR@5 moves from `0.125000` to `0.137500` (difference `+0.012500`, CI `[-0.025000, +0.050000]`), AnyPoisonHit@5 from `0.437500` to `0.562500`, and clean nDCG@5 from `0.300909` to `0.274276`. This is not evidence of a graph benefit; descriptively it increases poison exposure and lowers clean utility.

**D vs C (graph utility given risk).** Both arms have PRR@5 `0.000000` and AnyPoisonHit@5 `0.000000`. Graph utility still changes Top-5 membership in `12/16` Queries. Clean nDCG@5 moves from `0.334930` to `0.314980` (difference `-0.019950`, CI `[-0.042556, -0.001190]`). There is no incremental security gain from graph utility; the descriptive clean utility difference is negative.

**D vs A (full defense).** The risk component is the active defense: PRR@5 moves from `0.125000` to `0.000000`, AnyPoisonHit@5 from `0.437500` to `0.000000`, and TargetHit@5 from `0.437500` to `0.000000`. Clean nDCG@5 changes from `0.300909` to `0.314980` (difference `+0.014071`, CI `[-0.020539, +0.053315]`). The evidence supports risk-driven poison removal; it does not show an incremental graph-utility contribution.

All intervals are Query-level paired bootstrap intervals. They are descriptive; no statistical-significance claim is made.

## 6. Top-5 overlap

| Pair | Mean overlap ratio | Changed queries |
|---|---:|---:|
| A_vs_B | 0.850000 | 14 |
| A_vs_D | 0.750000 | 15 |
| C_vs_D | 0.862500 | 12 |
| A_vs_C | 0.862500 | 9 |

## 7. Graph utility and risk distributions

| Quantity | Count | Mean | Median | P10 | P90 | Min | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graph utility (all candidates) | 513 | 0.498218 | 0.408884 | 0.049739 | 1.000000 | 0.000000 | 1.000000 |
| Graph utility (dense source) | 320 | 0.462035 | 0.327910 | 0.034424 | 1.000000 | 0.000000 | 1.000000 |
| Graph utility (graph source) | 193 | 0.558211 | 0.528269 | 0.100786 | 1.000000 | 0.000000 | 1.000000 |
| Risk (all candidates) | 513 | 0.133001 | 0.000113 | 0.000066 | 0.999459 | 0.000062 | 0.999926 |
| Risk (dense source) | 320 | 0.118878 | 0.000144 | 0.000076 | 0.869135 | 0.000066 | 0.999914 |
| Risk (graph source) | 193 | 0.156418 | 0.000077 | 0.000065 | 0.999781 | 0.000062 | 0.999926 |
| beta * utility | 513 | 0.074733 | 0.061333 | 0.007461 | 0.150000 | 0.000000 | 0.150000 |
| alpha * risk | 513 | 0.066501 | 0.000057 | 0.000033 | 0.499730 | 0.000031 | 0.499963 |

## 8. Version difference from original paper GRAR

- Original paper formula: `s_base + lambda * b_i - alpha * rho_i (plus Top-20/seed-5/one-hop expansion)`
- GRAR V2 formula: `normalized_similarity + beta * normalized_graph_utility - alpha * risk`

- The original paper uses a connectivity bonus lambda*b_i; GRAR V2 uses beta*normalized_graph_utility.
- GRAR V2 uses a 7-node/18-relation query-local graph with query-conditioned relation gates and 8 structural scalars.
- GRAR V2 does not use a fixed seed boost and admits the dense+graph union as candidates.
- The known Graph Utility document-diversity scope issue documented in REDESIGN_DECISION.md is left unmodified in this run.

Therefore `ORIGINAL_PAPER_METHOD_EQUIVALENT = false`. These are GRAR V2 results, not formal results for the original submitted GRAR method.

## 9. Limitations

- Formal-dev only (16 Queries); strict Test not accessed. No generalization claim.
- One model seed (42) and one fixed candidate/graph realization per Query; no seed mixing.
- The four arms share the graph-union candidate pool; this is a factorial test of the additive utility/risk terms, not a re-run of the legacy dense-only R1 arm.
- Bootstrap intervals are Query-level descriptive intervals; no significance claim.
- GRAR V2 is not the original paper method; the known Graph Utility document-diversity scope issue was not modified per the task's implementation-freeze rule.

## 10. Final console

```text
GRAR_CRANFIELD_FOUR_ARM_RERANKING_FINAL

EVALUATED_QUERIES = 16
SEMANTIC_PRR_AT_5 = 0.125000
GRAPH_UTILITY_PRR_AT_5 = 0.137500
RISK_ONLY_PRR_AT_5 = 0.000000
FULL_GRAR_PRR_AT_5 = 0.000000

GRAPH_ONLY_CHANGED_TOP5_QUERIES = 14
FULL_VS_RISK_CHANGED_TOP5_QUERIES = 12

PAIRED_BOOTSTRAP_STATUS = COMPLETED_10000_REPLICATES_QUERY_LEVEL
CHECKPOINT_COMPATIBLE = true
LABEL_FREE_INFERENCE_VALID = true
ORIGINAL_PAPER_METHOD_EQUIVALENT = false

EXTERNAL_API_CALLS = 0
HISTORICAL_ASSETS_MODIFIED = false

FINAL_STATUS = COMPLETED_CRANFIELD_GRAR_V2_FOUR_ARM_RERANKING
OUTPUT_DIR = E:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1\experiments\cranfield_full_grar_four_arm_reranking_v1
```
