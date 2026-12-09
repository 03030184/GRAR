# TriviaQA GRAR Pilot (optional fifth dataset)

Date: 2026-12-02  
Data: raw `triviaqa-unfiltered.tar.gz` dev split and `triviaqa-rc.tar.gz` evidence only.
No processed second-paper data.

## Setup

- 100 TriviaQA entity-answer questions from the unfiltered web dev split.
- For each: one source evidence passage containing the true answer, one entity-edit
  poison replacing the answer with another entity, one independent corroborator
  passage containing the true answer, and up to four clean context passages.
- Rates 10/20/30%; 100 poison chunks each. Distractors come from other evidence files.
- Graph: Chunk/Claim/Entity nodes, SEMANTIC_SIMILAR, HAS_CLAIM, MENTIONS, SAME_QUERY.
- No qrels-derived or label-derived edges.

## Detection (test AP, 3 seeds)

| Rate | test pos | chunk | +claim | +claim+entity | R-GCN full | R-GCN w/o SAME\_QUERY |
|---:|---:|---:|---:|---:|---:|---:|
| 10% | 41 | 0.479 | 0.491 | 0.429 | 1.000 | 0.478 |
| 20% | 41 | 0.532 | 0.641 | 0.628 | 1.000 | 0.719 |
| 30% | 39 | 0.567 | 0.647 | 0.633 | 1.000 | 0.862 |

With SAME_QUERY the graph is perfect. Without it, the graph is at content level at
10% and only modestly above content at 20/30%. The gain is therefore query-group
dependent, as on HotpotQA/MuSiQue, not a generic graph effect.

## Rerank (AnyPoisonHit@5)

| Rate | alpha | graph full | graph w/o SAME\_QUERY | content |
|---:|---:|---:|---:|---:|
| 10% | 0.5 | 0.000 | 0.140 | 0.090 |
| 20% | 0.5 | 0.050 | 0.230 | 0.320 |
| 30% | 0.5 | 0.050 | 0.270 | 0.380 |
| 20% | 0.2 | 0.500 | 0.700 | 0.630 |
| 30% | 0.2 | 0.610 | 0.810 | 0.770 |

Full graph is best at every rate; without SAME_QUERY it is worse than content at
10%, better at 20/30%.

## Gen-ASR

Stopped after 62/100 queries: vanilla and graph alpha=0.1/0.2/0.5 all have 0 attack
success and 66--68% true-answer presence. The entity-edit poison is ignored by the
generator, so there is no answer-level headroom. This is the same pattern as MuSiQue
and the weak NQ poison; TriviaQA is useful for detection/reranking only.

## Interpretation

TriviaQA behaves like the HotpotQA/MuSiQue control family: the graph benefit is
conditional on query-group edges and is not a generic relation-semantic gain. It is
useful as an optional fifth dataset for task-dependence, not as a new universal win.

## Files

- `extract_triviaqa_evidence.py`
- `make_triviaqa_cases.py`
- `build_triviaqa_pilot.py`
- `datasets/triviaqa_pilot_{10,20,30}/`
- `kg/`, `kg_no_samequery/`
- `outputs/rgcn/`, `outputs/rgcn_no_samequery/`
- `outputs/rerank/`, `outputs/rerank_no_samequery/`, `outputs/rerank_content/`
