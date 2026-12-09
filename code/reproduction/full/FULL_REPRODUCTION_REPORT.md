# Full Detection / Retrieval Reproduction — All Datasets and Rates

Date: 2026-12-01  
Scope: Cranfield + MS MARCO-5K; poison rates 1%, 5%, 10%, 20%, 30%; R-GCN,
text-only MLP, relation-shuffled controls; 3 seeds per run. This is the full-grid
reproduction requested after the one-rate spot check.

## Coverage

| Dataset | Rates | Detection runs | Retrieval runs |
|---|---|---|---|
| Cranfield | 01/05/10/20/30 | R-GCN 5, MLP 5, shuffled 3 | R-GCN 5, MLP 5, shuffled 3 |
| MS MARCO-5K | 01/05/10/20/30 | R-GCN 5, MLP 5, shuffled 5 | R-GCN 5, MLP 5, shuffled 5 |

All reproduction outputs are under `experiments/reproduction_full/`; original
artifacts were not overwritten. The original aggregate index files were rebuilt from
the original per-run summaries after the training scripts' global-index side effect
(`restore_aggregates.py`).

## Leakage correction (2026-12-01)

The reproduced MS MARCO R-GCN 1.0000 AP/AUC is contaminated. Poison chunks are the
only chunks connected to `malicious_provider_robust` by `UPLOADS`, have `MENTIONS`
edges while clean chunks have none, and have exact-1 claim/triple degree. The training
filter does not exclude these relations. Retraining with UPLOADS/MENTIONS removed still
reaches 1.0000 at 5-30% (0.8377 at 1%), so other structural shortcuts remain.

A content-only graph (only `SEMANTIC_SIMILAR`) gives mean AP 0.0414 / 0.0987 / 0.3888 /
0.7391 / 0.8698 at 1/5/10/20/30%. These are the valid content-detection numbers. See
`MSMARCO_LEAKAGE_AUDIT.md`. Do not report the 1.0000 values.

Cranfield also needs a leakage-qualified result: its main graph contains `RELEVANT_TO`
qrels edges (poison chunks have zero qrels in-degree). The completed control grid
(`CRANFIELD_LEAKAGE_AUDIT.md`) shows qrels removal barely changes 5-30% AP:
qrels-free / text-structure / semantic-kNN-only mean AP at 5% is 0.968 / 0.971 / 0.863,
and at 20% is 0.999 / 0.999 / 0.992. At 1%, semantic-only drops to 0.077, so the low-rate regime remains weak. `text_struct`
is not a clean content graph either: poison claim/triple nodes have different degree
from clean nodes and non-chunk nodes have no text features. Use semantic-kNN as the fair
content lower bound; `text_struct` is only a structure-aware upper bound. Downstream
retrieval/answer must be rerun with a qrels-free graph.

## Detection results

- **Cranfield:** `CRANFIELD_DETECTION_REPRO.md`
  - R-GCN 01/05 match exactly; 10/20/30 differ by ≤0.0021 AP (GPU nondeterminism).
  - MLP and shuffled controls are close (largest shuffled 20% ΔAP +0.070).
- **MS MARCO:** `MSMARCO_DETECTION_REPRO.md`
  - R-GCN is 1.0000 AP/AUC at all five rates, identical to the original.
  - MLP is close (largest 1% ΔAP −0.024); shuffled controls are close and near chance.

## Retrieval results (alpha=0.5)

- **Cranfield:** `CRANFIELD_RETRIEVAL_REPRO.md`
  - R-GCN 10/20/30 original PRR@5 0 vs repro 0/0.00089/0.00178 (1–2 events among 225).
  - Low-rate and MLP values are close; shuffled differences ≤0.016 PRR.
- **MS MARCO:** `MSMARCO_RETRIEVAL_REPRO.md`
  - R-GCN 01/05/10 exactly 0; 20/30 differ by 1–2 events.
  - MLP is slightly lower in reproduction (largest 30% ΔPRR −0.019).
  - Shuffled is close (largest 30% ΔPRR −0.025).

The MS MARCO retrieval reproduction uses the unified expansion reranker
(`robustness/unified_expansion_rerank.py`) because the original Neo4j-backed
`13_run_real_gnn_risk_aware_graphrag_qwen_v2.py` server was not available. It is a
same-code-path graph reranker, not the exact Neo4j expansion; small differences are
expected and should be labeled this way.

## What is still not fully regenerated

- LLM poison generation and Gen-ASR answers (cached/frozen).
- strict58 NLI/claim extraction (frozen).
- Fabric/blockchain audit experiment.
- KG extractor snapshot pinning.

## Files

- `run_cranfield_detection.sh`, `run_cranfield_retrieval.sh`
- `run_msmarco_detection.sh`, `run_msmarco_retrieval.sh`
- `summarize_cranfield_detection.py`, `summarize_cranfield_retrieval.py`
- `summarize_msmarco_detection.py`, `summarize_msmarco_retrieval.py`
- `restore_aggregates.py`
- `CRANFIELD_DETECTION_REPRO.md`, `CRANFIELD_RETRIEVAL_REPRO.md`
- `MSMARCO_DETECTION_REPRO.md`, `MSMARCO_RETRIEVAL_REPRO.md`
