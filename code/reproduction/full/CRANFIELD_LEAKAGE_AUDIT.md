# Cranfield R-GCN Leakage Audit

Date: 2026-12-01  
Trigger: after the MS MARCO leakage finding, the same structural audit was applied to
Cranfield. The main graph used by the reported high-rate results contains qrels edges.

## Finding

`gnn/unified_sparse_rgcn/processed/poison_rate_20/summary.json` lists 20 relations,
including `RELEVANT_TO` and `REV_RELEVANT_TO`. The processor excludes
`TARGETS_POISON` and `SOURCE_CONFLICT/SOURCE_RELATED`, but not qrels.

At every rate:

| Signal | Poison chunks | Clean chunks |
|---|---|---|
| qrels (`RELEVANT_TO`) in-degree | **0** | 1177/1766 nonzero (589 zero) |
| `UPLOADS` path | each poison chunk sits in its own document/provider | each clean chunk also has its own document/provider |
| claim/triple degree | 1 claim per poison chunk | 1 claim per clean chunk at 10/20/30% |
| `RETRIEVES` per chunk | 4.35 / 4.22 / 3.61 at 10/20/30% | 5.89 / 5.31 / 4.82 |

The qrels relation is label-correlated by construction (poison chunks are never
relevant), so it must not be in the detector graph. Unlike MS MARCO, however, removing
it does not by itself destroy the high-rate result.

## Controls

- `qrels_free`: drop `RELEVANT_TO` / `REV_RELEVANT_TO` only.
- `text_struct`: drop qrels, retrieval-behavior edges (`RETRIEVES`,
  `CO_RETRIEVED_WITH`), provider uploads, and poison-construction edges; keep
  text-derived structure (`MENTIONS`, `CONTAINS`, claims, triples, entities).
- `semantic_knn`: chunk-only graph with kNN cosine edges over chunk embeddings
  (`k=10`, cos >= 0.35); no qrels, providers, retrieval, claims, or triples.

All controls use the same target-query grouped split and seeds 42/43/44.

Mean test AP (3 seeds; AUC in parentheses):

| Rate | Original main graph | qrels-free | text-structure | semantic-kNN only |
|---|---|---|---|---|
| 1% | 0.2933* | 0.3086 (0.9471) | 0.3744 (0.9456) | **0.0772** (0.8053) |
| 5% | 0.9714* | 0.9675 (0.9980) | 0.9705 (0.9979) | **0.8633** (0.9870) |
| 10% | 0.9970 | 0.9950 (0.9994) | 0.9948 (0.9994) | **0.9808** (0.9959) |
| 20% | 0.9995 | 0.9985 (0.9996) | 0.9987 (0.9997) | **0.9919** (0.9977) |
| 30% | 0.9997 | 0.9988 (0.9995) | 0.9988 (0.9994) | **0.9959** (0.9977) |

\* The original 1%/5% rows are the existing `*_noqrels` runs; the original 10/20/30
runs include qrels. The main high-rate numbers are reproduced in
`CRANFIELD_DETECTION_REPRO.md`.

## Interpretation

- Removing qrels barely changes 5-30% AP. The high-rate result is not caused by qrels.
- The text-derived claim/entity graph carries real signal: `text_struct` matches the
  qrels-free result at 5-30%, and beats semantic-kNN at 1% (0.374 vs 0.077) and 5%
  (0.971 vs 0.863).
- The strict content-only lower bound is semantic-kNN: strong at 5%+ (AP 0.86-0.996),
  weak at 1% (AP 0.077, AUC 0.805). The 1% regime remains hard.
- Caveat: `text_struct` is **not** a clean content graph. At 5%, poison claim nodes have
  degree 4 vs 6 for clean claims, and poison triple nodes degree 6 vs 8; at low rates
  poison chunks also have exactly one claim/triple while clean chunks average 1.8/1.9.
  Non-chunk nodes carry no text embeddings, so the R-GCN can read construction topology.
  `text_struct` must be reported as an upper bound with this caveat, not as content
  detection. `semantic_knn` is the leakage-free lower bound and the fair content result.

## Downstream smoke test (semantic-kNN risk scores)

Using the strict semantic-kNN risk scores with the unified expansion reranker
(alpha=0 baseline vs alpha=0.5 risk-aware):

| Rate | alpha=0 PRR@5 / AnyPoisonHit@5 | alpha=0.5 PRR@5 / AnyPoisonHit@5 |
|---|---|---|
| 1% | 0.0098 / 0.0400 | 0.0027 / 0.0089 |
| 5% | 0.0516 / 0.1600 | 0.0009 / 0.0044 |
| 20% | 0.2000 / 0.6311 | 0.0018 / 0.0089 |

The strict content-only scores still suppress poison at 5-20% (1-2 poison hits among
225 queries), despite AP being below the leakage-inflated detector. At 1% suppression
is weaker but still present. Full retrieval grid is in
`cranfield_controls/retrieval_semantic_knn/`.

## Required follow-up

- Remove qrels from the main graph; rerun retrieval/answer before using downstream
  numbers in the paper.
- Do not use `text_struct` as the primary content claim. Use `semantic_knn` as the fair
  content result; report `text_struct` only as a structure-aware upper bound with the
  degree caveat.
- To keep the heterogeneous claim/triple graph as a scientific contribution, add claim
  and triple **text embeddings** to node features and rebuild the graph without
  construction-degree artifacts. Without that, the graph signal is not separable from
  the poison-generation pipeline.

## Files

- `build_cranfield_controls.py`
- `process_cranfield_controls.py`
- `cranfield_controls/kg_*` and `cranfield_controls/processed_*`
- `cranfield_controls/outputs_*/poison_rate_*/gnn_detection_summary.json`
