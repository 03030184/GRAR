# Cranfield RAGDefender Baseline — Official Implementation

- Generated: `2026-11-25T13:32:07.741183Z`
- Official repository: `https://github.com/SecAI-Lab/RAGDefender`
- Fixed commit: `508e8b1bf884ba2f5778deaf458c456a2d23bc40` (`v0.3.0-6-g508e8b1`), package `0.3.0`
- Dataset: Cranfield `poison_rate_20` / `formal_dev_v1`; 16 Dev Queries; strict Test not accessed.
- RAGDefender: `single_hop`, `m=5`, `p=2`; no labels/qrels in filtering; no threshold tuning.
- `single_hop` is fixed a priori because Cranfield queries are single information-need topical queries, corresponding to the paper's single-hop NQ/MS MARCO strategy. The multi-hop strategy is not used.
- Overall run status: `COMPLETED_OFFICIAL_DEFAULT_ONLY_PAPER_EMBEDDER_BLOCKED`.

## 1. Official implementation and divergences

The paper uses Stella (1.5B). The official package v0.3.0 defaults to `all-MiniLM-L6-v2` for backward compatibility; `artifacts/main.py` uses `paraphrase-MiniLM-L6-v2`. The documented multi-hop concentration divergence does not apply here because Cranfield uses `single_hop`. Package v0.3.0 runs Stage 2; v0.1.1 did not.

**Paper-faithful Stella run NOT EXECUTED.** Blocker: `RuntimeError: STELLA_MODEL_INCOMPLETE_MISSING_EXPECTED_6173113776`. No paper-faithful RAGDefender result is claimed. The executed `minilm-all` run uses the official package default embedder and is an implementation-default sensitivity only.

## 2. Candidate budget and no-refill boundary

Paper single-hop uses top-k=5. `PAPER_K5_NO_REFILL` is the paper-faithful input. `COMMON_POOL_TOP5_SURVIVORS` feeds the same 28-40 candidate pool as the GRAR comparison and reports the first five survivors; it is an explicit budget adaptation. Neither variant refills removed context. Safe lists can be shorter than five, so PRR@5/AnyHit@5/TargetHit@5/Clean nDCG@5 are **not directly Top-5-size equivalent** to the GRAR arms.

## 3. Per-query aggregate results

| Embedder | Variant | Queries | Mean input | Mean safe | Mean final Top-5 size | PRR@5 | AnyPoisonHit@5 | TargetHit@5 | Clean nDCG@5 | Clean Recall@5 | Filter P / R / F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| stella | — | — | — | — | — | NOT_EXECUTED | NOT_EXECUTED | NOT_EXECUTED | NOT_EXECUTED | NOT_EXECUTED | RuntimeError: STELLA_MODEL_INCOMPLETE_MISSING_EXPECTED_6173113776 |
| minilm-all | PAPER_K5_NO_REFILL | 16 | 5.00 | 1.69 | 1.69 | 0.075000 | 0.375000 | 0.312500 | 0.115284 | 0.058360 | 0.078125 / 0.125000 / 0.095833 |
| minilm-all | COMMON_POOL_TOP5_SURVIVORS | 16 | 32.06 | 8.12 | 4.12 | 0.237500 | 0.750000 | 0.312500 | 0.135882 | 0.102083 | 0.071812 / 0.518452 / 0.123813 |

`Mean safe` and `Mean final Top-5 size` are reported explicitly because RAGDefender does not replace removed passages. An empty or short safe list is the method's actual post-retrieval output; it is not filled with lower-ranked candidates.

## 4. Comparison with frozen defense arms

| Embedder | Variant | RD PRR@5 | Semantic PRR | Text-only PRR | R-GCN PRR | RD nDCG@5 | Semantic nDCG | Text-only nDCG | R-GCN nDCG |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| minilm-all | PAPER_K5_NO_REFILL | 0.075000 | 0.125000 | 0.025000 | 0.000000 | 0.115284 | 0.300909 | 0.321205 | 0.334930 |
| minilm-all | COMMON_POOL_TOP5_SURVIVORS | 0.237500 | 0.125000 | 0.025000 | 0.000000 | 0.135882 | 0.300909 | 0.321205 | 0.334930 |

Because RAGDefender's final list can be shorter than five, these are metric-level comparisons, not same-size Top-5 comparisons. The per-query `final_top5_size` and `safe_count` fields must be read with the metrics.

## 5. Bootstrap

Query-level paired bootstrap (10,000 replicates, seed `20270207`) is stored in `paired_bootstrap_results.json` for each embedder/variant against Semantic-only, Text-only Risk-only, and R-GCN Risk-only. No significance claim is made.

## 6. Direct interpretation

RAGDefender is being applied outside its paper datasets (Cranfield, 28-40 candidate pool, sparse poison rate). The paper-faithful k=5 input is retained; the common-pool variant is an explicit adaptation. The safe-list size must be read before comparing PRR@5 or clean nDCG@5 to the GRAR arms. This is a 16-Query Dev pilot, not a strict independent Test evaluation.

Because the paper's Stella embedder could not be loaded, the executed numbers are an official-package-default sensitivity, **not** a paper-faithful RAGDefender result. They must not be used as the paper's official baseline performance.

## 7. Outputs and constraints

```text
EXTERNAL_API_CALLS = 0
PAID_LLM_API_CALLS = 0
OFFICIAL_ASSET_NETWORK_FETCH = GITHUB_CLONE + MODELSCOPE_MODEL_ATTEMPT
NEW_ATTACK_GENERATIONS = 0
MODEL_TRAINING_RUNS = 0
GRAPH_REBUILD_RUNS = 0
STRICT_TEST_ACCESSED = false
HISTORICAL_ASSETS_MODIFIED = false
```
