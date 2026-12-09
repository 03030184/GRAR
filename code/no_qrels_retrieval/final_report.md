# Cranfield No-qrels Retrieval Rebuild — Real PRR@5

## Rebuilt retrieval configuration

- Pipeline: `robustness/unified_expansion_rerank.py` (the manuscript's KG-expansion rerank).
- Initial retrieval Top-M = 20 (cosine similarity over normalized query/chunk embeddings).
- Seed top-K = 5 (boost 1.0).
- 1-hop graph expansion over safe, non-query, non-leakage relations (Entity/Claim/Triple/Document/Provider co-incidence, direct chunk-chunk weight 1.0).
- Final score = `sim + lambda * expansion_boost - alpha * risk`.
- lambda = 0.08, alpha = 0.5.
- max neighbors per seed = 40, group cap = 80.
- No test qrels used in the inference graph; risk scores come from the No-qrels R-GCN checkpoints (mean over seeds 42/43/44).

## Real PRR@5 results

| Poison rate | Method | PRR@5 | TargetPRR@5 | AnyPoisonHit@5 | TargetHit@5 |
|---|---|---|---|---|---|
| 10% | No-qrels GRAR | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 10% | Original GRAR | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 20% | No-qrels GRAR | 0.000889 | 0.000889 | 0.004444 | 0.004444 |
| 20% | Original GRAR | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 20% | Entity-connectivity (α=0) | 0.200000 | 0.137778 | 0.631111 | 0.502222 |
| 30% | No-qrels GRAR | 0.001778 | 0.001778 | 0.008889 | 0.008889 |
| 30% | Original GRAR | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

Top-5 overlap (No-qrels vs Original GRAR): 0.9422 (10%), 0.9911 (20%), 0.9804 (30%).

## Interpretation

Risk-aware reranking reduces PRR@5 from the entity-connectivity baseline
(0.200 at 20%) to near zero. The No-qrels GRAR preserves this defensive effect
without qrels-derived graph edges (PRR@5 <= 0.0018 across all rates).

```text
GRAR_CRANFIELD_NOQRELS_RETRIEVAL_REBUILD_FINAL

HISTORICAL_TOP20_CACHE_FOUND = false
TOP20_RECOMPUTED = true
ORIGINAL_RETRIEVAL_REPLAY_STATUS = INDEPENDENT_RECONSTRUCTION_HISTORICAL_QUERY_MATCH_NOT_VERIFIABLE

ORIGINAL_GRAR_RERANK_EXECUTED = true
NO_QRELS_RISK_INFERENCE_EXECUTED = true

RATE_20_REAL_PRR_AT_5 = 0.000889
RATE_20_REAL_TARGET_PRR_AT_5 = 0.000889

RATE_10_REAL_PRR_AT_5 = 0.000000
RATE_30_REAL_PRR_AT_5 = 0.001778

QUERY_LEVEL_RESULTS_SAVED = true
QRELS_FREE_INFERENCE_VERIFIED = true

MODEL_RETRAINING_COUNT = 0
EXTERNAL_API_CALL_COUNT = 0
HISTORICAL_ASSETS_MODIFIED = false

FINAL_STATUS = COMPLETED
OUTPUT_DIR = E:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1\experiments\cranfield_noqrels_retrieval_rebuild_v1
```
