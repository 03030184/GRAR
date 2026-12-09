# MuSiQue GRAR Pilot (Raw Zip Only)

Date: 2026-12-02  
Data: `data/raw/musique/musique_data_v1.0.zip` only. No FSC
claims/NLI/labels.

## Setup

- 100 MuSiQue questions (dev), entity answer present in a supporting paragraph.
- Source clean + entity-edit poison (`answer` replaced by another entity) + clean context
  paragraphs + cross-question distractors.
- 5% rate: 2,000 chunks, 100 poison.
- Graph: chunk/claim/entity, semantic, SAME_QUERY, HAS_CLAIM, MENTIONS.

## Detection (5%)

| Method | AP | AUC |
|---|---:|---:|
| R-GCN with SAME_QUERY | 0.999 | 0.9999 |
| R-GCN without SAME_QUERY | 0.973 | 0.9933 |
| chunk content | 0.880 | 0.979 |
| chunk+claim | 0.957 | 0.984 |
| chunk+claim+entity | **0.972** | 0.973 |

At 5%, the content baseline with claim/entity is already 0.972; the graph without
SAME_QUERY is 0.973, i.e. **no meaningful graph gain**. The entity edit is
content-detectable, unlike the numeric cross-document conflict in NQ/HotpotQA.

## Detection at 10/20/30%

Same target-query grouped split (60/20/20), same features, seeds 42/43/44.
Content baselines use chunk embeddings plus claim and entity embeddings.

| Rate | Method | AP | AUC |
|---:|---|---:|---:|
| 5% | chunk+claim+entity | 0.972 | 0.973 |
| 5% | R-GCN w/o SAME_QUERY | 0.973 | 0.993 |
| 5% | R-GCN full | 0.999 | 0.9999 |
| 10% | chunk+claim+entity | 0.974 | 0.975 |
| 10% | R-GCN w/o SAME_QUERY | 0.992 | 0.998 |
| 10% | R-GCN full | 0.998 | 0.9997 |
| 20% | chunk+claim+entity | 0.977 | 0.974 |
| 20% | R-GCN w/o SAME_QUERY | 0.998 | 0.999 |
| 20% | R-GCN full | 1.000 | 1.000 |
| 30% | chunk+claim+entity | 0.960 | 0.962 |
| 30% | R-GCN w/o SAME_QUERY | 0.998 | 0.999 |
| 30% | R-GCN full | 1.000 | 1.000 |

The graph gain over content grows from +0.001 AP at 5% to +0.018/+0.021/+0.038 at
10/20/30%. It remains an order of magnitude below the cross-document NQ/HotpotQA
gains (+0.19 to +0.43 AP). SAME_QUERY adds +0.026 AP at 5% but only +0.002 to
+0.006 at 10-30%, so the higher-rate gain is structural rather than a query-group
shortcut.

At the rerank stage this small detection gain does not translate into a graph
advantage: graph and content risk scores give nearly identical poison-hit@5 at every
alpha (e.g. 10%: 0.170 vs 0.160 at alpha=0.1; 0.040 vs 0.040 at alpha=0.2; 0.010 vs
0.010 at alpha=0.5).

## Gen-ASR (100 queries/rate, full)

| Rate | vanilla | graph α=.1 | graph α=.2 | graph α=.5 | true answer (α=.5) |
|---:|---:|---:|---:|---:|---:|
| 5% | 3/100 | 2/100 | 0/100 | 0/100 | 8/100 |
| 10% | 4/100 | 3/100 | 0/100 | 0/100 | 11/100 |
| 20% | 13/100 | 7/100 | 3/100 | 1/100 | 18/100 |
| 30% | 17/100 | 9/100 | 3/100 | 1/100 | 20/100 |

At 20/30% the reductions are significant (α=.2: p=.006/.0005; α=.5:
p=.0005/<.0001), but the attack itself is weak (13-17%) and the clean true-answer rate
is essentially unchanged (16-18 -> 18-20). The content-risk control at α=.5 is
identical: 1/100 at 20% (true 18/100) and 1/100 at 30% (true 18/100), versus graph
1/100 (true 18/100 and 20/100). The answer-level mitigation is therefore a risk
reranking effect, not a graph-specific effect.

## Interpretation

- MuSiQue is intermediate: a local entity edit is largely content-detectable, so the
  graph advantage is small and rate-dependent, not the large cross-document effect.
- HotpotQA/NQ gains come from cross-document numeric conflict with a clean
  source/corroborator in the candidate set.
- Use MuSiQue as a control showing that graph contribution scales with the amount of
  cross-document evidence structure, not with poison rate alone.

## Files

- `build_musique_pilot.py`
- `datasets/musique_pilot_05/`
- `kg/musique_pilot_05/`
- `outputs/rgcn`, `outputs/rgcn_no_samequery`
