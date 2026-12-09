# HotpotQA GRAR Pilot (Raw Data Only)

Date: 2026-12-02  
Data: `data/raw/hotpotqa/validation-*.parquet` only. No external raw-data mirror
claims, NLI edges, labels, or processed files were used.

## Construction

- 100 HotpotQA questions with numeric answers; answer appears in a gold supporting passage.
- Each query has a clean source passage and a numeric-edit poison passage (e.g.
  3,677 -> 3,687).
- Clean context passages come from the same HotpotQA context; distractors are passages
  from other questions.
- Rates 1/5/10/20/30%: 10,000/2,000/1,000/500/333 chunks; 100 poison each.
- Graph: chunk/claim/entity, `SEMANTIC_SIMILAR`, `SAME_QUERY` (all chunks of a query),
  `HAS_CLAIM`, `MENTIONS`. No provider/qrels/label edges.
- `SAME_QUERY` is metadata (retrieved candidates for the same query), not label-derived.

## Detection (test AP, 3 seeds)

| Rate | R-GCN | MLP | shuffled | best chunk content | content bundle* |
|---|---:|---:|---:|---:|---:|
| 1% | **0.877** | 0.306 | 0.499 | 0.465 | 0.654 |
| 5% | **0.968** | 0.379 | 0.677 | 0.472 | 0.677 |
| 10% | **0.997** | 0.414 | 0.694 | 0.464 | 0.601 |
| 20% | **1.000** | 0.503 | 0.777 | 0.556 | 0.683 |
| 30% | **1.000** | 0.603 | 0.856 | 0.649 | 0.785 |

\* bundle = chunk embedding + mean same-query neighbour embedding + max neighbour
similarity, same split. This gives the content model the same evidence group but no
graph propagation; it improves over chunk-only but still trails R-GCN substantially.

R-GCN AUC: 0.996 / 0.996 / 1.000 / 1.000 / 1.000.

**Critical ablation:** removing `SAME_QUERY` edges collapses the result:

| Rate | with SAME_QUERY | without SAME_QUERY | best content |
|---|---:|---:|---:|
| 1% | 0.877 | 0.302 | 0.465 |
| 5% | 0.968 | 0.425 | 0.472 |
| 10% | 0.997 | 0.452 | 0.464 |
| 20% | 1.000 | 0.531 | 0.556 |
| 30% | 1.000 | 0.618 | 0.649 |

So the graph gain is **entirely driven by same-query edges that link the poison passage
to the clean source/multi-hop context**. This is a cross-document conflict result, not
generic poison detection: if the clean source/corroborator is not in the candidate set,
the graph has no advantage. It must be reported with that threat model explicitly.

## Rerank alpha sweep

| Rate | alpha | poison hit@5 | P@5 clean | nDCG@10 |
|---|---:|---:|---:|---:|
| 1% | 0 | 0.430 | 0.264 | 0.478 |
| 1% | 0.1 | 0.190 | 0.204 | 0.346 |
| 1% | 0.5 | 0.000 | 0.106 | 0.242 |
| 5% | 0 | 0.650 | 0.436 | 0.614 |
| 5% | 0.1 | 0.380 | 0.424 | 0.613 |
| 5% | 0.5 | 0.020 | 0.404 | 0.562 |
| 10% | 0 | 0.720 | 0.530 | 0.708 |
| 10% | 0.1 | 0.400 | 0.550 | 0.746 |
| 10% | 0.5 | 0.010 | 0.568 | 0.757 |
| 20% | 0 | 0.920 | 0.158 | 0.604 |
| 20% | 0.1 | 0.680 | 0.162 | 0.755 |
| 20% | 0.5 | 0.040 | 0.166 | 0.758 |
| 30% | 0 | 0.980 | 0.172 | 0.651 |
| 30% | 0.1 | 0.780 | 0.178 | 0.811 |
| 30% | 0.5 | 0.040 | 0.180 | 0.820 |

At 10/20/30%, alpha=0.1 sharply reduces poison and improves clean nDCG; at 1/5% clean
utility drops. This is the same alpha trade-off as NQ.

## Caveats

- 100 queries, one poison type (numeric edit); not yet Gen-ASR or published baselines.
- The graph gain depends entirely on `SAME_QUERY` edges; without them it is at or below
  the content baseline.
- The clean source passage is always in the corpus, so the graph compares poison vs
  source. This is valid only under a cross-document conflict threat model; it is not
  generic poison detection.
- Do not present HotpotQA as a fourth generic detection dataset. Use it as a
  cross-document stress stratum alongside NQ A2, not as a replacement for Cranfield.

## Files

- `build_hotpot_grar_pilot.py`
- `datasets/hotpot_pilot_{01,05,10,20,30}/`
- `kg/hotpot_pilot_*`
- `outputs/rgcn`, `outputs/mlp`, `outputs/rgcn_shuffled`, `outputs/rerank`
- `HOTPOT_ALPHA_SWEEP.md`
